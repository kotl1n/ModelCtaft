//! The project screen: step list, navigation bar and the current step.
//!
//! Layout adapts to the window: on narrow windows (tiling window managers,
//! split screens) the step list collapses into a compact stepper on top.

use egui::{RichText, Ui};

use crate::app::{ModelCraftApp, Shared};
use crate::i18n::t;
use crate::project::Step;
use crate::session::ProjectSession;
use crate::tf;
use crate::theme::{self, ACCENT, OK};
use crate::ui::widgets::{self, small_muted};
use crate::ui::{step_data, step_model, step_settings, step_task, step_test, step_train};

const NARROW: f32 = 760.0;

/// With the lab panel open, the step list turns into the compact stepper below this width.
const NARROW_WITH_LAB: f32 = 1320.0;

pub fn show(ui: &mut Ui, app: &mut ModelCraftApp) {
    if let Some(id) = draw(ui, app) {
        crate::ui::lesson::start_lesson(app, &id);
    }
}

/// Draws the project screen; returns a lesson to start, if the learner asked for the next one.
fn draw(ui: &mut Ui, app: &mut ModelCraftApp) -> Option<String> {
    let ModelCraftApp { shared, session, .. } = app;
    let s = session.as_mut()?;
    crate::lessons::update(s);
    let lesson = s.project.lesson.as_ref().and_then(|l| crate::lessons::find(&l.id));
    let lab = lesson.is_some() && !s.ui.lesson_hidden;
    let narrow = ui.available_width() < NARROW || (lab && ui.available_width() < NARROW_WITH_LAB);
    let p = theme::pal(ui);

    egui::Panel::bottom("wizard_nav")
        .frame(
            egui::Frame::new()
                .fill(p.card)
                .inner_margin(egui::Margin::symmetric(14, 10))
                .stroke(egui::Stroke::new(1.0, p.card_stroke)),
        )
        .show(ui, |ui| nav_bar(ui, s));

    if !narrow {
        egui::Panel::left("wizard_steps")
            .exact_size(236.0)
            .resizable(false)
            .frame(
                egui::Frame::new()
                    .fill(p.card)
                    .inner_margin(egui::Margin::same(14))
                    .stroke(egui::Stroke::new(1.0, p.card_stroke)),
            )
            .show(ui, |ui| step_list(ui, s, shared));
    }

    if let Some(lesson) = lesson
        && lab
    {
        egui::Panel::right("lesson_panel")
            .resizable(true)
            .default_size(380.0)
            .size_range(300.0..=600.0)
            .frame(
                egui::Frame::new()
                    .fill(p.card)
                    .inner_margin(egui::Margin::same(14))
                    .stroke(egui::Stroke::new(1.0, p.card_stroke)),
            )
            .show(ui, |ui| crate::ui::lesson::panel(ui, s, lesson));
    }

    egui::CentralPanel::default().show(ui, |ui| {
        if narrow {
            compact_stepper(ui, s);
            ui.separator();
        }
        let mut area = egui::ScrollArea::vertical().id_salt(("step_scroll", s.step.index())).auto_shrink(false);
        if s.ui.shown_step != Some(s.step) {
            s.ui.shown_step = Some(s.step);
            area = area.vertical_scroll_offset(0.0);
        }
        area.show(ui, |ui| {
            crate::ui::content(ui, 980.0, |ui| {
                ui.add_space(6.0);
                header(ui, s.step);
                ui.add_space(8.0);
                match s.step {
                    Step::Task => step_task::show(ui, s, shared),
                    Step::Model => step_model::show(ui, s, shared),
                    Step::Data => step_data::show(ui, s, shared),
                    Step::Settings => step_settings::show(ui, s, shared),
                    Step::Train => step_train::show(ui, s, shared),
                    Step::Test => step_test::show(ui, s, shared),
                }
                ui.add_space(24.0);
            });
        });
    });
    s.ui.start_lesson.take()
}

fn header(ui: &mut Ui, step: Step) {
    small_muted(ui, tf!("Шаг {} из 6", "Step {} of 6", step.index() + 1));
    ui.heading(RichText::new(step.title()).strong());
    widgets::muted(ui, step.subtitle());
}

fn step_list(ui: &mut Ui, s: &mut ProjectSession, shared: &Shared) {
    let p = theme::pal(ui);
    ui.label(RichText::new(t("Шаги", "Steps")).small().color(p.muted));
    ui.add_space(4.0);
    let mut go = None;
    for step in Step::ALL {
        let current = s.step == step;
        let reachable = s.can_open(step) && !(s.is_training() && step < Step::Train);
        let done =
            s.step_ok(step) && step != Step::Test && (step < s.step || s.can_open(Step::from_index(step.index() + 1)));
        let (icon, color) = if current {
            ("●", ACCENT)
        } else if done {
            ("✔", OK)
        } else {
            ("○", p.muted)
        };
        let font = egui::FontId::proportional(15.5);
        let text_color = if current {
            egui::Color32::WHITE
        } else if reachable {
            ui.visuals().strong_text_color()
        } else {
            p.muted
        };
        let mut job = egui::text::LayoutJob::default();
        let format = |color| egui::TextFormat { font_id: font.clone(), color, ..Default::default() };
        job.append(&format!("{icon}  "), 0.0, format(if current { egui::Color32::WHITE } else { color }));
        job.append(&format!("{}. {}", step.index() + 1, step.title()), 0.0, format(text_color));
        let resp = ui.add_enabled(
            reachable,
            egui::Button::selectable(current, job).min_size(egui::vec2(ui.available_width(), 34.0)),
        );
        if resp.clicked() {
            go = Some(step);
        }
    }
    if let Some(step) = go {
        s.go(step);
    }
    ui.add_space(12.0);
    ui.separator();
    if let Some(task) = s.project.task {
        small_muted(ui, t("Задача", "Task"));
        ui.label(format!("{} {}", task.icon(), task.title()));
    }
    if !s.project.model_id.is_empty() {
        small_muted(ui, t("Модель", "Model"));
        let name = shared
            .catalog
            .find(&s.project.model_id)
            .map(|m| m.name.clone())
            .unwrap_or_else(|| s.project.model_id.clone());
        ui.add(egui::Label::new(name).truncate());
    }
    if let Some(r) = &s.report {
        small_muted(ui, t("Данные", "Data"));
        ui.label(crate::i18n::count_examples(r.rows));
    }
    ui.with_layout(egui::Layout::bottom_up(egui::Align::Min), |ui| {
        if let Some(hw) = &shared.hardware {
            small_muted(ui, hw.summary());
            ui.label(RichText::new(format!("⚡ {}", hw.accel.label())).small());
        }
    });
}

fn compact_stepper(ui: &mut Ui, s: &mut ProjectSession) {
    ui.horizontal(|ui| {
        let prev = s.step.index().checked_sub(1).map(Step::from_index);
        if ui
            .add_enabled(prev.map(|p| s.can_open(p) && !s.is_training()).unwrap_or(false), egui::Button::new("◀"))
            .clicked()
            && let Some(p) = prev
        {
            s.go(p);
        }
        let mut selected = s.step;
        egui::ComboBox::from_id_salt("compact_steps")
            .selected_text(tf!("Шаг {} из 6 · {}", "Step {} of 6 · {}", s.step.index() + 1, s.step.title()))
            .show_ui(ui, |ui| {
                for step in Step::ALL {
                    let enabled = s.can_open(step);
                    ui.add_enabled_ui(enabled, |ui| {
                        ui.selectable_value(&mut selected, step, format!("{}. {}", step.index() + 1, step.title()));
                    });
                }
            });
        if selected != s.step {
            s.go(selected);
        }
        let next = Step::from_index(s.step.index() + 1);
        if ui.add_enabled(s.step != Step::Test && s.can_open(next), egui::Button::new("▶")).clicked() {
            s.go(next);
        }
    });
}

fn nav_bar(ui: &mut Ui, s: &mut ProjectSession) {
    ui.horizontal(|ui| {
        let first = s.step == Step::Task;
        let back_enabled = !first && !(s.is_training() && s.step == Step::Train);
        if ui
            .add_enabled(back_enabled, egui::Button::new(t("← Назад", "← Back")).min_size(egui::vec2(100.0, 34.0)))
            .clicked()
        {
            s.go(Step::from_index(s.step.index() - 1));
        }
        if s.project.lesson.is_some() && s.ui.lesson_hidden && ui.button(t("🎓 Лабораторная", "🎓 Lab")).clicked()
        {
            s.ui.lesson_hidden = false;
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if s.step != Step::Test {
                let next = Step::from_index(s.step.index() + 1);
                let ok = s.step_ok(s.step);
                let label = if s.step == Step::Train {
                    t("К проверке →", "To testing →")
                } else {
                    t("Далее →", "Next →")
                };
                let button = egui::Button::new(RichText::new(label).strong().color(if ok {
                    egui::Color32::WHITE
                } else {
                    ui.visuals().weak_text_color()
                }))
                .fill(if ok { ACCENT } else { ui.visuals().widgets.inactive.weak_bg_fill })
                .min_size(egui::vec2(130.0, 34.0));
                let resp = ui.add_enabled(ok, button);
                let resp = match s.block_reason(s.step) {
                    Some(reason) => resp.on_disabled_hover_text(reason),
                    None => resp,
                };
                if resp.clicked() {
                    s.go(next);
                }
            }
            let hint = match s.block_reason(s.step) {
                Some(reason) if s.step != Step::Test => format!("ℹ {reason}"),
                _ => step_tip(s.step, s.step_ok(s.step)).to_string(),
            };
            ui.add(egui::Label::new(RichText::new(hint).small().color(theme::pal(ui).muted)).truncate());
        });
    });
}

fn step_tip(step: Step, ok: bool) -> &'static str {
    match step {
        Step::Task => t(
            "Не уверены? Начните с «Прогноза по таблице» — это быстрее всего.",
            "Not sure? Start with “Table prediction” — it is the fastest.",
        ),
        Step::Model => t(
            "Рекомендованная модель уже выбрана под ваш компьютер.",
            "The recommended model is already chosen for your computer.",
        ),
        Step::Data if ok => t("Данные в порядке. Можно идти дальше.", "The data looks good. You can move on."),
        Step::Data => t("Нет своих данных? Нажмите «Взять пример».", "No data yet? Click “Use an example”."),
        Step::Settings => {
            t("Режим «Сбалансированно» подходит в большинстве случаев.", "“Balanced” works well in most cases.")
        }
        Step::Train => t(
            "Обучение можно остановить в любой момент — модель сохранится.",
            "You can stop at any time — the model is saved.",
        ),
        Step::Test => t(
            "Попробуйте модель на новых примерах, которых не было в данных.",
            "Try the model on new examples it has never seen.",
        ),
    }
}
