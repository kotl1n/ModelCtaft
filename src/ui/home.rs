//! Home screen: welcome, projects, hardware overview.

use egui::{RichText, Ui};

use crate::app::{ModelCraftApp, Shared, ToastKind};
use crate::i18n::{self, t};
use crate::project::{Project, RunStatus, Step};
use crate::tf;
use crate::theme::{self, ACCENT, OK, WARN};
use crate::ui::widgets::{self, badge, card, muted, primary_button, small_muted, title};

#[derive(Default)]
pub struct HomeState {
    pub projects: Vec<Project>,
    pub new_name: Option<String>,
    pub confirm_delete: Option<Project>,
}

impl HomeState {
    pub fn refresh(&mut self, shared: &Shared) {
        self.projects = Project::list(&shared.settings.projects_dir);
        // Projects opened from other folders.
        for dir in &shared.settings.recent_projects {
            if !dir.starts_with(&shared.settings.projects_dir)
                && let Ok(p) = Project::load(dir)
            {
                self.projects.push(p);
            }
        }
        self.projects.sort_by_key(|p| std::cmp::Reverse(p.modified));
    }
}

pub fn show(ui: &mut Ui, app: &mut ModelCraftApp) {
    egui::CentralPanel::default().show(ui, |ui| {
        egui::ScrollArea::vertical().id_salt("home_scroll").auto_shrink(false).show(ui, |ui| {
            crate::ui::content(ui, 1040.0, |ui| {
                ui.add_space(8.0);
                hero(ui, app);
                ui.add_space(10.0);
                how_it_works(ui);
                ui.add_space(14.0);
                // Newcomers see the lessons first; returning users see their projects first.
                let lessons_first = app.home.projects.is_empty();
                if lessons_first {
                    crate::ui::lesson::home_section(ui, app);
                    ui.add_space(14.0);
                }
                projects(ui, app);
                ui.add_space(14.0);
                if !lessons_first {
                    crate::ui::lesson::home_section(ui, app);
                    ui.add_space(14.0);
                }
                hardware(ui, &app.shared);
                ui.add_space(20.0);
            });
        });
    });
    dialogs(ui.ctx(), app);
}

fn hero(ui: &mut Ui, app: &mut ModelCraftApp) {
    let frame = widgets::card_frame(ui).fill(if ui.visuals().dark_mode {
        egui::Color32::from_rgb(36, 34, 78)
    } else {
        egui::Color32::from_rgb(238, 238, 255)
    });
    frame.show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.add_space(6.0);
        ui.label(
            RichText::new(t("Обучите свою нейросеть — без программирования", "Train your own AI — no coding required"))
                .text_style(theme::big_font())
                .strong(),
        );
        ui.add_space(2.0);
        muted(
            ui,
            t(
                "Выберите задачу, покажите примеры — ModelCraft сам подберёт модель под ваш компьютер, установит всё нужное и обучит её шаг за шагом.",
                "Pick a task, show examples — ModelCraft picks a model that fits your computer, installs everything needed and trains it step by step.",
            ),
        );
        ui.add_space(10.0);
        ui.horizontal_wrapped(|ui| {
            if widgets::big_primary_button(ui, t("➕ Новый проект", "➕ New project")).clicked() {
                app.home.new_name = Some(next_project_name(&app.home.projects));
            }
            if ui.button(t("📂 Открыть проект…", "📂 Open project…")).clicked()
                && let Some(dir) = crate::ui::pick_path(&mut app.shared, true, &[])
            {
                match Project::load(&dir) {
                    Ok(p) => app.open_project(p),
                    Err(_) => app.shared.toast(
                        ToastKind::Error,
                        t("В этой папке нет проекта ModelCraft (project.json).", "This folder has no ModelCraft project (project.json)."),
                    ),
                }
            }
        });
        ui.add_space(4.0);
    });
}

fn how_it_works(ui: &mut Ui) {
    let steps = [
        ("1", t("Задача", "Task"), "🎯"),
        ("2", t("Модель", "Model"), "📦"),
        ("3", t("Данные", "Data"), "📁"),
        ("4", t("Настройка", "Settings"), "⚙"),
        ("5", t("Обучение", "Training"), "🚀"),
        ("6", t("Проверка", "Testing"), "✅"),
    ];
    ui.horizontal_wrapped(|ui| {
        small_muted(ui, t("Как это работает:", "How it works:"));
        for (i, (n, name, icon)) in steps.iter().enumerate() {
            widgets::chip(ui, format!("{icon} {n}. {name}"));
            if i + 1 < steps.len() {
                small_muted(ui, "→");
            }
        }
    });
}

fn projects(ui: &mut Ui, app: &mut ModelCraftApp) {
    title(ui, t("Ваши проекты", "Your projects"));
    if app.home.projects.is_empty() {
        card(ui, |ui| {
            ui.vertical_centered(|ui| {
                ui.add_space(10.0);
                ui.label(RichText::new("🌱").size(36.0));
                ui.label(RichText::new(t("Пока нет ни одного проекта", "No projects yet")).strong());
                muted(
                    ui,
                    t(
                        "Создайте первый — с готовым примером данных это займёт пару минут.",
                        "Create your first one — with built-in example data it takes a couple of minutes.",
                    ),
                );
                ui.add_space(10.0);
            });
        });
        return;
    }
    let (cols, width) = widgets::grid_columns(ui, 300.0, 3);
    let mut open = None;
    let mut delete = None;
    for row in app.home.projects.chunks(cols) {
        ui.horizontal_top(|ui| {
            for p in row {
                // Cards sit in a row, but each card's content flows top-down.
                let column = egui::UiBuilder::new().layout(egui::Layout::top_down(egui::Align::Min));
                ui.scope_builder(column, |ui| {
                    widgets::card_frame(ui).show(ui, |ui| {
                        ui.set_width(width - 34.0);
                        ui.horizontal(|ui| {
                            let icon = p.task.map(|t| t.icon()).unwrap_or("🆕");
                            ui.label(RichText::new(icon).size(22.0));
                            ui.vertical(|ui| {
                                ui.add(egui::Label::new(RichText::new(&p.name).strong()).truncate());
                                small_muted(
                                    ui,
                                    p.task.map(|t| t.title()).unwrap_or(t("Задача не выбрана", "No task yet")),
                                );
                            });
                        });
                        if !p.model_id.is_empty() {
                            let name =
                                app.shared.catalog.find(&p.model_id).map(|m| m.name.as_str()).unwrap_or(&p.model_id);
                            ui.add(egui::Label::new(RichText::new(format!("📦 {name}")).small()).truncate());
                        }
                        ui.horizontal(|ui| {
                            match p.runs.last() {
                                Some(r) => {
                                    let color = match r.status {
                                        RunStatus::Done => OK,
                                        RunStatus::Stopped | RunStatus::Running => WARN,
                                        RunStatus::Failed => theme::ERR,
                                    };
                                    badge(ui, r.status.label(), color);
                                }
                                None => {
                                    badge(ui, format!("{} {}/6", t("шаг", "step"), p.step.index() + 1), ACCENT);
                                }
                            }
                            small_muted(ui, p.modified.format("%d.%m.%Y %H:%M").to_string());
                        });
                        ui.horizontal(|ui| {
                            if widgets::primary_button(ui, t("Открыть", "Open")).clicked() {
                                open = Some(p.clone());
                            }
                            if ui
                                .button("📂")
                                .on_hover_text(t("Открыть папку проекта", "Open project folder"))
                                .clicked()
                            {
                                let _ = open::that_detached(&p.dir);
                            }
                            if ui.button("🗑").on_hover_text(t("Удалить проект", "Delete project")).clicked()
                            {
                                delete = Some(p.clone());
                            }
                        });
                    })
                });
            }
        });
    }
    if let Some(p) = open {
        app.open_project(p);
    }
    if delete.is_some() {
        app.home.confirm_delete = delete;
    }
}

fn hardware(ui: &mut Ui, shared: &Shared) {
    title(ui, t("Ваш компьютер", "Your computer"));
    card(ui, |ui| match &shared.hardware {
        None => {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label(t("Определяем оборудование…", "Detecting hardware…"));
            });
        }
        Some(hw) => {
            egui::Grid::new("hw").num_columns(2).spacing([16.0, 6.0]).show(ui, |ui| {
                small_muted(ui, t("Процессор", "CPU"));
                ui.label(format!("{} · {} {}", hw.cpu_short(), hw.cores, t("ядер", "cores")));
                ui.end_row();
                small_muted(ui, t("Память", "Memory"));
                ui.label(crate::tf!("{:.0} ГБ оперативной памяти", "{:.0} GB RAM", hw.ram_gb));
                ui.end_row();
                small_muted(ui, t("Видеокарта", "GPU"));
                if hw.gpus.is_empty() {
                    ui.label(t("не найдена — обучение пойдёт на процессоре", "not found — training will use the CPU"));
                } else {
                    ui.label(
                        hw.gpus
                            .iter()
                            .map(|g| format!("{} ({:.0} GB)", g.name, g.vram_gb))
                            .collect::<Vec<_>>()
                            .join(", "),
                    );
                }
                ui.end_row();
                small_muted(ui, t("Ускорение", "Acceleration"));
                let color = if hw.accel.is_gpu() { OK } else { WARN };
                badge(ui, hw.accel.label(), color);
                ui.end_row();
                small_muted(ui, t("Свободно на диске", "Free disk space"));
                ui.label(i18n::gigabytes(hw.disk_free_gb));
                ui.end_row();
                small_muted(ui, t("Система", "System"));
                ui.label(match &hw.display_server {
                    Some(ds) => format!("{} · {}", hw.os, ds),
                    None => hw.os.clone(),
                });
                ui.end_row();
            });
            if !hw.accel.is_gpu() {
                ui.add_space(4.0);
                small_muted(
                    ui,
                    t(
                        "Без видеокарты отлично обучаются таблицы, картинки и классификация текстов. Для чат-ботов выбирайте самые маленькие модели.",
                        "Without a GPU, tables, images and text classification train fine. For chat bots, choose the smallest models.",
                    ),
                );
            }
        }
    });
}

fn next_project_name(existing: &[Project]) -> String {
    let base = t("Мой проект", "My project");
    (1..)
        .map(|i| format!("{base} {i}"))
        .find(|n| !existing.iter().any(|p| &p.name == n))
        .unwrap_or_else(|| base.to_string())
}

fn dialogs(ctx: &egui::Context, app: &mut ModelCraftApp) {
    if let Some(mut name) = app.home.new_name.take() {
        let mut keep = true;
        let mut create = false;
        widgets::modal(ctx, "new_project", t("Новый проект", "New project"), |ui| {
            ui.label(t("Как назовём проект?", "What should we call it?"));
            let resp = ui.add(egui::TextEdit::singleline(&mut name).desired_width(f32::INFINITY));
            resp.request_focus();
            if resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                create = true;
            }
            small_muted(
                ui,
                tf!("Будет сохранён в: {}", "Will be saved in: {}", app.shared.settings.projects_dir.display()),
            );
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                if primary_button(ui, t("Создать", "Create")).clicked() {
                    create = true;
                }
                if ui.button(t("Отмена", "Cancel")).clicked() || ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                    keep = false;
                }
            });
        });
        if create && !name.trim().is_empty() {
            keep = false;
            match Project::create(&app.shared.settings.projects_dir, &name) {
                Ok(mut p) => {
                    p.step = Step::Task;
                    app.open_project(p);
                }
                Err(e) => app.shared.toast(
                    ToastKind::Error,
                    format!("{}: {e}", t("Не удалось создать проект", "Could not create the project")),
                ),
            }
        }
        if keep {
            app.home.new_name = Some(name);
        }
    }
    if let Some(p) = app.home.confirm_delete.clone() {
        let mut close = false;
        widgets::modal(ctx, "delete_project", t("Удалить проект?", "Delete the project?"), |ui| {
            ui.label(tf!(
                "Проект «{}» и все обученные в нём модели будут удалены без возможности восстановления.",
                "Project “{}” and all models trained in it will be permanently deleted.",
                p.name
            ));
            small_muted(ui, p.dir.display().to_string());
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                if widgets::danger_button(ui, t("Удалить", "Delete")).clicked() {
                    match std::fs::remove_dir_all(&p.dir) {
                        Ok(()) => app.shared.toast(ToastKind::Ok, t("Проект удалён", "Project deleted")),
                        Err(e) => app.shared.toast(ToastKind::Error, e.to_string()),
                    }
                    app.shared.settings.recent_projects.retain(|d| d != &p.dir);
                    let _ = app.shared.settings.save(&app.shared.paths);
                    close = true;
                }
                if ui.button(t("Отмена", "Cancel")).clicked() {
                    close = true;
                }
            });
        });
        if close {
            app.home.confirm_delete = None;
            app.home.refresh(&app.shared);
        }
    }
}
