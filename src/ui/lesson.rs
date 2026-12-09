//! Lab lessons in the UI: the lesson cards on the home screen and the lab panel
//! that sits next to the wizard — theory, self-checking practice tasks and a quiz
//! for the step the learner is on.

use egui::{Color32, RichText, Ui};

use crate::app::{ModelCraftApp, ToastKind};
use crate::i18n::t;
use crate::lessons::{self, Block, Lesson, LessonProgress};
use crate::project::{Preset, Project, Step};
use crate::session::ProjectSession;
use crate::tf;
use crate::theme::{self, ACCENT, INFO, OK, WARN};
use crate::ui::widgets::{self, badge, card_frame, chip, primary_button, small_muted, title};

// ---------------------------------------------------------------------- home screen

/// "Lessons" on the home screen: one card per lesson with its progress.
pub fn home_section(ui: &mut Ui, app: &mut ModelCraftApp) {
    title(ui, t("🎓 Уроки: учитесь на практике", "🎓 Lessons: learn by doing"));
    small_muted(
        ui,
        t(
            "Каждый урок — лабораторная работа: вы обучаете настоящую модель, а рядом объясняется теория именно того шага, на котором вы находитесь.",
            "Each lesson is a lab: you train a real model while the theory for exactly the step you are on is explained alongside.",
        ),
    );
    ui.add_space(6.0);
    let mut start: Option<&'static str> = None;
    let cols = if ui.available_width() >= 720.0 { 2 } else { 1 };
    for row in lessons::all().chunks(cols) {
        ui.columns(cols, |columns| {
            for (ui, lesson) in columns.iter_mut().zip(row) {
                let progress =
                    app.home.projects.iter().find_map(|p| p.lesson.as_ref().filter(|l| l.id == lesson.id)).cloned();
                if lesson_card(ui, lesson, progress.as_ref()) {
                    start = Some(lesson.id.as_str());
                }
            }
        });
        ui.add_space(4.0);
    }
    if let Some(id) = start {
        start_lesson(app, id);
    }
}

fn lesson_card(ui: &mut Ui, lesson: &Lesson, progress: Option<&LessonProgress>) -> bool {
    let mut clicked = false;
    card_frame(ui).show(ui, |ui| {
        ui.set_width(ui.available_width());
        // Columns are justified; the card text should not be.
        ui.with_layout(egui::Layout::top_down(egui::Align::Min), |ui| {
            ui.horizontal(|ui| {
                badge(ui, tf!("Урок {}", "Lesson {}", lessons::number(&lesson.id)), ACCENT);
                ui.label(RichText::new(format!("{} {}", lesson.task.icon(), lesson.task.title())).small());
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    small_muted(ui, tf!("≈ {} мин", "≈ {} min", lesson.minutes));
                });
            });
            ui.add_space(2.0);
            ui.label(RichText::new(lesson.title.get()).strong().size(17.0));
            ui.add(egui::Label::new(RichText::new(lesson.summary.get()).color(theme::pal(ui).muted)).wrap());
            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                for skill in &lesson.skills {
                    chip(ui, skill.get());
                }
            });
            ui.add_space(6.0);
            match progress {
                Some(p) if p.finished(lesson) => {
                    ui.horizontal(|ui| {
                        badge(ui, t("✔ Пройден", "✔ Completed"), OK);
                        if ui.button(t("Открыть", "Open")).clicked() {
                            clicked = true;
                        }
                    });
                }
                Some(p) => {
                    widgets::progress(ui, p.fraction(lesson), tf!("{:.0}%", "{:.0}%", p.fraction(lesson) * 100.0));
                    if primary_button(ui, t("Продолжить →", "Continue →")).clicked() {
                        clicked = true;
                    }
                }
                None => {
                    small_muted(
                        ui,
                        tf!(
                            "{} разделов · {} заданий · {} вопросов",
                            "{} sections · {} tasks · {} questions",
                            lesson.sections.len(),
                            lesson.task_count(),
                            lesson.quiz_count()
                        ),
                    );
                    if primary_button(ui, t("Начать урок", "Start the lesson")).clicked() {
                        clicked = true;
                    }
                }
            }
        });
    });
    clicked
}

/// Opens the lesson's project, creating it on first start.
pub fn start_lesson(app: &mut ModelCraftApp, id: &str) {
    app.home.refresh(&app.shared);
    if let Some(p) = app.home.projects.iter().find(|p| p.lesson.as_ref().is_some_and(|l| l.id == id)).cloned() {
        app.open_project(p);
        return;
    }
    let Some(lesson) = lessons::find(id) else { return };
    let name = tf!("Урок {}. {}", "Lesson {}. {}", lessons::number(id), lesson.title.get());
    match Project::create(&app.shared.settings.projects_dir, &name) {
        Ok(mut p) => {
            p.task = Some(lesson.task);
            p.model_id = lesson.model.clone();
            p.train = crate::presets::config_for(
                lesson.task,
                Preset::Balanced,
                app.shared.catalog.find(&lesson.model),
                app.shared.hardware.as_ref(),
            );
            p.lesson = Some(LessonProgress::new(id));
            p.step = Step::Task;
            p.touch_and_save();
            app.open_project(p);
        }
        Err(e) => app.shared.toast(
            ToastKind::Error,
            format!("{}: {e}", t("Не удалось создать проект урока", "Could not create the lesson project")),
        ),
    }
}

// ---------------------------------------------------------------------- lab panel

/// The lab panel next to the wizard.
pub fn panel(ui: &mut Ui, s: &mut ProjectSession, lesson: &'static Lesson) {
    let Some(mut progress) = s.project.lesson.clone() else { return };
    let count = lesson.sections.len();
    progress.section = progress.section.min(count);

    // Moving forward in the wizard moves the lab forward too (but not back: the learner
    // may want to re-read an earlier section while staying on the current step).
    if s.ui.lesson_seen_step != Some(s.step) {
        s.ui.lesson_seen_step = Some(s.step);
        if lesson.sections.get(progress.section).is_some_and(|sec| sec.step < s.step)
            && let Some(i) = lesson.sections.iter().position(|sec| sec.step >= s.step)
        {
            progress.section = i;
        }
    }

    let p = theme::pal(ui);
    ui.add_space(4.0);
    ui.horizontal(|ui| {
        ui.label(
            RichText::new(tf!("🎓 Урок {} · лабораторная", "🎓 Lesson {} · lab", lessons::number(&lesson.id)))
                .small()
                .color(p.muted),
        );
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui
                .small_button("🗙")
                .on_hover_text(t(
                    "Скрыть. Вернуть — кнопкой «🎓 Лабораторная» внизу",
                    "Hide. Bring it back with “🎓 Lab” below",
                ))
                .clicked()
            {
                s.ui.lesson_hidden = true;
            }
        });
    });
    ui.add(egui::Label::new(RichText::new(lesson.title.get()).strong().size(17.0)).wrap());
    let done = progress.done_count(lesson);
    let total = lesson.task_count() + lesson.quiz_count();
    widgets::progress(ui, progress.fraction(lesson), tf!("выполнено {} из {}", "{} of {} done", done, total));
    ui.add_space(4.0);

    // Section navigation.
    let mut target: Option<usize> = None;
    ui.horizontal(|ui| {
        if ui
            .add_enabled(progress.section > 0, egui::Button::new("‹"))
            .on_hover_text(t("Предыдущий раздел", "Previous section"))
            .clicked()
        {
            target = Some(progress.section - 1);
        }
        let label = match lesson.sections.get(progress.section) {
            Some(sec) => {
                tf!("Раздел {} из {} · {}", "Section {} of {} · {}", progress.section + 1, count, sec.step.title())
            }
            None => t("Итоги урока", "Lesson summary").to_string(),
        };
        ui.label(RichText::new(label).small().strong());
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui
                .add_enabled(progress.section < count, egui::Button::new("›"))
                .on_hover_text(t("Следующий раздел", "Next section"))
                .clicked()
            {
                target = Some(progress.section + 1);
            }
        });
    });
    ui.separator();

    egui::ScrollArea::vertical().id_salt(("lesson_scroll", &lesson.id, progress.section)).auto_shrink(false).show(
        ui,
        |ui| {
            if progress.section < count {
                if let Some(next) = section_view(ui, s, lesson, &mut progress) {
                    target = Some(next);
                }
            } else {
                if let Some(back) = summary(ui, s, lesson, &progress) {
                    target = Some(back);
                }
            }
            ui.add_space(12.0);
        },
    );

    if let Some(next) = target {
        progress.section = next.min(count);
        // Opening a section also opens its wizard step, when that step is available.
        if let Some(sec) = lesson.sections.get(progress.section)
            && sec.step != s.step
            && s.can_open(sec.step)
            && !s.is_training()
        {
            s.go(sec.step);
            s.ui.lesson_seen_step = Some(s.step);
        }
    }
    if s.project.lesson.as_ref() != Some(&progress) {
        s.project.lesson = Some(progress);
        s.project.touch_and_save();
    }
}

/// One section: theory, practice, quiz. Returns the section to open next, if asked.
fn section_view(ui: &mut Ui, s: &mut ProjectSession, lesson: &Lesson, progress: &mut LessonProgress) -> Option<usize> {
    let index = progress.section;
    let sec = &lesson.sections[index];
    let mut next = None;
    ui.add_space(4.0);
    ui.add(egui::Label::new(RichText::new(sec.title.get()).size(20.0).strong()).wrap());
    ui.add_space(4.0);

    if sec.step != s.step {
        widgets::notice(ui, INFO, "➤", |ui| {
            ui.label(tf!("Этот раздел — про шаг «{}».", "This section is about the “{}” step.", sec.step.title()));
            if s.can_open(sec.step) && !s.is_training() {
                if primary_button(ui, &tf!("Перейти к шагу «{}»", "Go to the “{}” step", sec.step.title())).clicked()
                {
                    s.go(sec.step);
                    s.ui.lesson_seen_step = Some(s.step);
                }
            } else {
                small_muted(ui, t("Сначала закончите предыдущие шаги.", "Finish the previous steps first."));
            }
        });
        ui.add_space(4.0);
    }

    for block in &sec.theory {
        theory_block(ui, block);
        ui.add_space(6.0);
    }

    if !sec.tasks.is_empty() {
        ui.add_space(4.0);
        ui.label(RichText::new(t("🔬 Практика", "🔬 Practice")).strong().size(16.0));
        for (ti, task) in sec.tasks.iter().enumerate() {
            let done = progress.is_done(index, ti);
            ui.horizontal_top(|ui| {
                ui.label(RichText::new(if done { "✔" } else { "○" }).color(if done {
                    OK
                } else {
                    theme::pal(ui).muted
                }));
                let text = RichText::new(task.text.get());
                ui.add(egui::Label::new(if done { text.color(theme::pal(ui).muted) } else { text }).wrap());
            });
        }
    }

    if let Some(q) = &sec.quiz {
        ui.add_space(8.0);
        ui.label(RichText::new(t("❓ Проверьте себя", "❓ Check yourself")).strong().size(16.0));
        ui.add(egui::Label::new(q.question.get()).wrap());
        let chosen = progress.answers.get(&index).copied();
        for (oi, option) in q.options.iter().enumerate() {
            if ui.radio(chosen == Some(oi), option.get()).clicked() {
                progress.answers.insert(index, oi);
            }
        }
        match progress.answers.get(&index) {
            Some(a) if *a == q.answer => widgets::notice(ui, OK, "✔", |ui| {
                ui.label(RichText::new(t("Верно!", "Correct!")).strong());
                rich(ui, q.explain.get(), None);
            }),
            Some(_) => widgets::notice(ui, WARN, "✖", |ui| {
                ui.label(t(
                    "Не совсем. Подумайте ещё и выберите другой вариант.",
                    "Not quite. Think again and pick another option.",
                ));
            }),
            None => {}
        }
    }

    ui.add_space(10.0);
    let complete = progress.section_complete(lesson, index);
    let last = index + 1 == lesson.sections.len();
    let label = if last {
        t("К итогам урока →", "To the lesson summary →")
    } else {
        t("Следующий раздел →", "Next section →")
    };
    let button = if complete { primary_button(ui, label) } else { ui.button(label) };
    if button.clicked() {
        next = Some(index + 1);
    }
    if !complete {
        small_muted(
            ui,
            t("Можно идти дальше и вернуться к заданиям позже.", "You can move on and come back to the tasks later."),
        );
    }
    next
}

/// The end of the lesson. Returns a section to go back to, if one was clicked.
fn summary(ui: &mut Ui, s: &mut ProjectSession, lesson: &Lesson, progress: &LessonProgress) -> Option<usize> {
    let mut back = None;
    ui.add_space(4.0);
    let finished = progress.finished(lesson);
    ui.label(
        RichText::new(if finished {
            t("🏆 Урок пройден!", "🏆 Lesson completed!")
        } else {
            t("🏁 Итоги урока", "🏁 Lesson summary")
        })
        .size(20.0)
        .strong(),
    );
    ui.add_space(4.0);
    ui.label(tf!("Задания: {} из {}", "Tasks: {} of {}", progress.done.len(), lesson.task_count()));
    ui.label(tf!(
        "Вопросы: верно {} из {}",
        "Questions: {} of {} correct",
        progress.correct_answers(lesson),
        lesson.quiz_count()
    ));
    if !finished {
        ui.add_space(4.0);
        small_muted(ui, t("Осталось доделать:", "Still to do:"));
        for (i, sec) in lesson.sections.iter().enumerate() {
            if progress.section_complete(lesson, i) {
                continue;
            }
            let open_tasks = (0..sec.tasks.len()).filter(|&ti| !progress.is_done(i, ti)).count();
            let mut what = Vec::new();
            if open_tasks > 0 {
                what.push(tf!("заданий: {}", "tasks: {}", open_tasks));
            }
            if !progress.quiz_ok(lesson, i) {
                what.push(t("вопрос", "question").to_string());
            }
            let text = tf!("○ Раздел {} · {} — {}", "○ Section {} · {} — {}", i + 1, sec.step.title(), what.join(", "));
            if ui.link(text).clicked() {
                back = Some(i);
            }
        }
    }
    ui.add_space(8.0);
    ui.label(RichText::new(t("Что вы узнали", "What you learned")).strong());
    for skill in &lesson.skills {
        ui.horizontal_top(|ui| {
            ui.label(RichText::new("✔").color(OK));
            ui.add(egui::Label::new(skill.get()).wrap());
        });
    }
    ui.add_space(8.0);
    widgets::notice(ui, INFO, "💡", |ui| {
        ui.add(egui::Label::new(t(
            "Теперь попробуйте то же самое на своих данных: создайте новый проект на главном экране — шаги будут те же.",
            "Now try the same with your own data: create a new project on the home screen — the steps are the same.",
        )).wrap());
    });
    let position = lessons::all().iter().position(|l| l.id == lesson.id).unwrap_or(0);
    if let Some(next) = lessons::all().get(position + 1) {
        ui.add_space(8.0);
        small_muted(ui, t("Следующий урок", "Next lesson"));
        ui.label(RichText::new(tf!("{}. {}", "{}. {}", position + 2, next.title.get())).strong());
        if primary_button(ui, t("Начать следующий урок →", "Start the next lesson →")).clicked()
        {
            s.ui.start_lesson = Some(next.id.clone());
        }
    }
    back
}

fn theory_block(ui: &mut Ui, block: &Block) {
    let p = theme::pal(ui);
    match block {
        Block::P { text } => rich(ui, text.get(), None),
        Block::Term { term, text } => {
            egui::Frame::new()
                .fill(ACCENT.gamma_multiply(0.10))
                .stroke(egui::Stroke::new(1.0, ACCENT.gamma_multiply(0.35)))
                .corner_radius(8)
                .inner_margin(egui::Margin::symmetric(10, 8))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.label(RichText::new(format!("🔑 {}", term.get())).strong().color(theme::text_tone(ui, ACCENT)));
                    rich(ui, text.get(), None);
                });
        }
        Block::Tip { text } => widgets::notice(ui, INFO, "💡", |ui| rich(ui, text.get(), None)),
        Block::Formula { formula, text } => {
            egui::Frame::new().fill(p.track).corner_radius(8).inner_margin(egui::Margin::symmetric(10, 8)).show(
                ui,
                |ui| {
                    ui.set_width(ui.available_width());
                    ui.vertical_centered(|ui| {
                        ui.label(RichText::new(formula).monospace().size(16.0).strong());
                    });
                    rich(ui, text.get(), Some(p.muted));
                },
            );
        }
    }
}

/// Wrapped text where `**…**` is highlighted.
fn rich(ui: &mut Ui, text: &str, color: Option<Color32>) {
    let font = egui::TextStyle::Body.resolve(ui.style());
    let normal = egui::TextFormat {
        font_id: font.clone(),
        color: color.unwrap_or_else(|| ui.visuals().text_color()),
        line_height: Some(font.size * 1.35),
        ..Default::default()
    };
    let strong = egui::TextFormat { color: ui.visuals().strong_text_color(), ..normal.clone() };
    let mut job = egui::text::LayoutJob::default();
    for (i, part) in text.split("**").enumerate() {
        if !part.is_empty() {
            job.append(part, 0.0, if i % 2 == 1 { strong.clone() } else { normal.clone() });
        }
    }
    ui.add(egui::Label::new(job).wrap());
}
