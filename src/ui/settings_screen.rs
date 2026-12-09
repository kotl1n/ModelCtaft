//! Settings: language, look, folders, Python environment, network.

use egui::{RichText, Ui};

use crate::app::{ModelCraftApp, ToastKind};
use crate::i18n::{self, Lang, t};
use crate::paths;
use crate::python_env::{self, Profile};
use crate::settings::{RendererChoice, ThemeChoice};
use crate::tf;
use crate::theme::{self, ERR, OK};
use crate::ui::widgets::{self, card, help, small_muted, title};

#[derive(Default)]
pub struct SettingsState {
    pub confirm_remove_env: bool,
    pub show_token: bool,
    pub runtime_size: Option<u64>,
    pub models_size: Option<u64>,
    pub confirm_clear_models: bool,
}

pub fn show(ui: &mut Ui, app: &mut ModelCraftApp) {
    let before = app.shared.settings.clone();
    egui::CentralPanel::default().show(ui, |ui| {
        egui::ScrollArea::vertical().id_salt("settings_scroll").auto_shrink(false).show(ui, |ui| {
            crate::ui::content(ui, 860.0, |ui| {
                ui.add_space(8.0);
                ui.heading(RichText::new(t("Настройки", "Settings")).strong());
                ui.add_space(6.0);
                appearance(ui, app);
                ui.add_space(10.0);
                folders(ui, app);
                ui.add_space(10.0);
                environment(ui, app);
                ui.add_space(10.0);
                network(ui, app);
                ui.add_space(10.0);
                about(ui, app);
                ui.add_space(20.0);
            });
        });
    });
    if app.shared.settings != before {
        app.shared.save_settings();
        if before.projects_dir != app.shared.settings.projects_dir {
            app.home.refresh(&app.shared);
        }
        if before.renderer != app.shared.settings.renderer {
            app.shared
                .toast(ToastKind::Info, t("Изменится после перезапуска программы.", "Takes effect after a restart."));
        }
    }
    if app.settings_ui.confirm_clear_models {
        let mut close = false;
        widgets::modal(
            ui.ctx(),
            "clear_models",
            t("Удалить скачанные модели?", "Delete downloaded models?"),
            |ui| {
                ui.label(t(
                "Будут удалены готовые модели, скачанные из интернета. Ваши проекты и обученные модели останутся. При следующем обучении нужная модель скачается заново.",
                "Pretrained models downloaded from the internet will be removed. Your projects and trained models stay. The model you need is downloaded again on the next training.",
            ));
                ui.horizontal(|ui| {
                    if widgets::danger_button(ui, t("Удалить", "Delete")).clicked() {
                        let busy = app.session.as_ref().is_some_and(|s| s.run.is_some() || s.serve.is_some());
                        if busy {
                            app.shared.toast(
                                ToastKind::Error,
                                t(
                                    "Сначала остановите обучение и песочницу.",
                                    "Stop training and the playground first.",
                                ),
                            );
                        } else {
                            let dir = app.shared.paths.models_cache_dir();
                            match std::fs::remove_dir_all(&dir) {
                                Ok(()) => app.shared.toast(ToastKind::Ok, t("Модели удалены", "Models deleted")),
                                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                                Err(e) => app.shared.toast(ToastKind::Error, e.to_string()),
                            }
                            app.settings_ui.models_size = None;
                        }
                        close = true;
                    }
                    if ui.button(t("Отмена", "Cancel")).clicked() {
                        close = true;
                    }
                });
            },
        );
        if close {
            app.settings_ui.confirm_clear_models = false;
        }
    }
    if app.settings_ui.confirm_remove_env {
        let mut close = false;
        widgets::modal(
            ui.ctx(),
            "remove_env",
            t("Удалить Python-среду?", "Delete the Python environment?"),
            |ui| {
                ui.label(t(
                "Будут удалены Python и все скачанные библиотеки. Ваши проекты и обученные модели останутся. При следующем обучении всё нужное скачается заново.",
                "Python and all downloaded libraries will be removed. Your projects and trained models stay. Everything needed is downloaded again on the next training.",
            ));
                ui.horizontal(|ui| {
                    if widgets::danger_button(ui, t("Удалить", "Delete")).clicked() {
                        match python_env::remove_runtime(&app.shared.paths) {
                            Ok(()) => app.shared.toast(ToastKind::Ok, t("Среда удалена", "Environment removed")),
                            Err(e) => app.shared.toast(ToastKind::Error, e.to_string()),
                        }
                        app.settings_ui.runtime_size = None;
                        app.shared.recheck_env();
                        close = true;
                    }
                    if ui.button(t("Отмена", "Cancel")).clicked() {
                        close = true;
                    }
                });
            },
        );
        if close {
            app.settings_ui.confirm_remove_env = false;
        }
    }
}

fn appearance(ui: &mut Ui, app: &mut ModelCraftApp) {
    let s = &mut app.shared.settings;
    title(ui, t("Внешний вид", "Appearance"));
    card(ui, |ui| {
        egui::Grid::new("appearance").num_columns(2).spacing([16.0, 10.0]).show(ui, |ui| {
            ui.label(t("Язык", "Language"));
            egui::ComboBox::from_id_salt("lang")
                .selected_text(match s.lang {
                    None => t("Как в системе", "System").to_string(),
                    Some(l) => l.label().to_string(),
                })
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut s.lang, None, t("Как в системе", "System"));
                    ui.selectable_value(&mut s.lang, Some(Lang::Ru), Lang::Ru.label());
                    ui.selectable_value(&mut s.lang, Some(Lang::En), Lang::En.label());
                });
            ui.end_row();

            ui.label(t("Тема", "Theme"));
            ui.horizontal(|ui| {
                ui.selectable_value(&mut s.theme, ThemeChoice::System, t("Как в системе", "System"));
                ui.selectable_value(&mut s.theme, ThemeChoice::Light, t("☀ Светлая", "☀ Light"));
                ui.selectable_value(&mut s.theme, ThemeChoice::Dark, t("🌙 Тёмная", "🌙 Dark"));
            });
            ui.end_row();

            ui.label(t("Масштаб интерфейса", "Interface scale"));
            ui.horizontal(|ui| {
                let mut scale = s.ui_scale;
                let resp = ui.add(egui::Slider::new(&mut scale, 0.7..=2.0).step_by(0.05).custom_formatter(|v, _| format!("{:.0}%", v * 100.0)));
                // Apply on release so the slider does not jump under the mouse.
                if resp.drag_stopped() || (resp.changed() && !resp.dragged()) {
                    s.ui_scale = scale;
                }
                help(ui, t(
                    "Увеличьте, если текст мелкий (например, на 4K-мониторе или в X11 без настройки DPI). Ctrl + колёсико тоже работает.",
                    "Increase if text is small (e.g. on a 4K screen or X11 without DPI setup). Ctrl + mouse wheel works too.",
                ));
            });
            ui.end_row();

            ui.label(t("Отрисовка", "Renderer"));
            ui.horizontal(|ui| {
                ui.selectable_value(&mut s.renderer, RendererChoice::Auto, t("Авто (Vulkan/Metal/DX12)", "Auto (Vulkan/Metal/DX12)"));
                ui.selectable_value(&mut s.renderer, RendererChoice::OpenGl, "OpenGL");
                help(ui, t(
                    "Если окно чёрное или мерцает (старая видеокарта, виртуальная машина, удалённый рабочий стол) — выберите OpenGL. Нужен перезапуск.",
                    "If the window is black or flickers (old GPU, virtual machine, remote desktop) choose OpenGL. Requires a restart.",
                ));
            });
            ui.end_row();
        });
    });
}

fn folders(ui: &mut Ui, app: &mut ModelCraftApp) {
    title(ui, t("Папки", "Folders"));
    let mut pick = false;
    card(ui, |ui| {
        let s = &mut app.shared.settings;
        ui.label(t("Папка для проектов", "Projects folder"));
        ui.horizontal(|ui| {
            let mut text = s.projects_dir.to_string_lossy().to_string();
            if ui.add(egui::TextEdit::singleline(&mut text).desired_width(ui.available_width() - 200.0)).lost_focus()
                && !text.trim().is_empty()
            {
                s.projects_dir = text.trim().into();
            }
            pick = ui.button(t("Выбрать…", "Browse…")).clicked();
            if ui.button("📂").on_hover_text(t("Открыть", "Open")).clicked() {
                let _ = std::fs::create_dir_all(&s.projects_dir);
                let _ = open::that_detached(&s.projects_dir);
            }
        });
        small_muted(ui, tf!("Данные программы: {}", "App data: {}", app.shared.paths.data_dir.display()));
    });
    if pick && let Some(dir) = crate::ui::pick_path(&mut app.shared, true, &[]) {
        app.shared.settings.projects_dir = dir;
    }
}

fn environment(ui: &mut Ui, app: &mut ModelCraftApp) {
    title(ui, t("Python-среда", "Python environment"));
    let shared = &mut app.shared;
    card(ui, |ui| {
        if let Some(p) = &shared.env.python_path {
            ui.horizontal(|ui| {
                widgets::badge(ui, t("✔ готова", "✔ ready"), OK);
                ui.label(format!("Python {}", shared.env.python_version));
            });
            small_muted(ui, p.display().to_string());
            if let Some(torch) = &shared.env.torch {
                ui.label(format!("PyTorch {} · {}", torch.version, torch.device));
            }
        } else if shared.env_checking() {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label(t("Проверяем…", "Checking…"));
            });
        } else {
            ui.label(t(
                "Среда ещё не установлена — это произойдёт автоматически перед первым обучением.",
                "Not installed yet — this happens automatically before the first training.",
            ));
        }
        if let Some(e) = &shared.env.error {
            ui.colored_label(ERR, RichText::new(e).small().monospace());
        }
        ui.add_space(4.0);
        // The package lists wrap instead of stretching the card past the others.
        let packages_width = (ui.available_width() - 330.0).max(160.0);
        let muted = theme::pal(ui).muted;
        egui::Grid::new("profiles").num_columns(3).spacing([12.0, 4.0]).max_col_width(packages_width).show(ui, |ui| {
            for p in Profile::ALL {
                let ok = shared.env.has(p);
                ui.label(if ok { "✔" } else { "○" });
                ui.label(p.label());
                let packages = p.packages(shared.hardware.as_ref()).join(", ");
                ui.add(egui::Label::new(RichText::new(packages).small().color(muted)).wrap());
                ui.end_row();
            }
        });
        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| {
            if ui.button(t("↻ Проверить", "↻ Check")).clicked() {
                shared.recheck_env();
            }
            if ui
                .add_enabled(!shared.installing(), egui::Button::new(t("⬇ Установить всё", "⬇ Install everything")))
                .on_hover_text(t(
                    "Скачать компоненты для всех задач заранее",
                    "Download components for all tasks in advance",
                ))
                .clicked()
            {
                shared.start_install(Profile::ALL.to_vec(), Vec::new());
            }
            if ui.button(t("📂 Открыть папку", "📂 Open folder")).clicked() {
                let _ = std::fs::create_dir_all(shared.paths.runtime_dir());
                let _ = open::that_detached(shared.paths.runtime_dir());
            }
            if ui.button(t("📏 Размер", "📏 Size")).clicked() {
                app.settings_ui.runtime_size = Some(paths::dir_size(&shared.paths.runtime_dir()));
            }
            if let Some(size) = app.settings_ui.runtime_size {
                ui.label(i18n::gigabytes(size as f64 / 1024f64.powi(3)));
            }
            if widgets::danger_button(ui, t("🗑 Удалить среду", "🗑 Delete environment")).clicked() {
                app.settings_ui.confirm_remove_env = true;
            }
        });
        if shared.installing() {
            crate::ui::install_panel(ui, shared, &[]);
        }
        ui.add_space(6.0);
        ui.horizontal_wrapped(|ui| {
            ui.label(t("Скачанные модели:", "Downloaded models:"));
            help(ui, t(
                "Готовые модели, которые программа скачала для дообучения. Удалённые модели скачаются заново при следующем обучении. Ваши обученные модели лежат в папках проектов и не удаляются.",
                "Pretrained models downloaded for fine-tuning. Deleted models are downloaded again next time. Your trained models live in project folders and are not deleted.",
            ));
            if ui.button(t("📂 Открыть", "📂 Open")).clicked() {
                let _ = std::fs::create_dir_all(shared.paths.models_cache_dir());
                let _ = open::that_detached(shared.paths.models_cache_dir());
            }
            if ui.button(t("📏 Размер", "📏 Size")).clicked() {
                app.settings_ui.models_size = Some(paths::dir_size(&shared.paths.models_cache_dir()));
            }
            if let Some(size) = app.settings_ui.models_size {
                ui.label(i18n::gigabytes(size as f64 / 1024f64.powi(3)));
            }
            if widgets::danger_button(ui, t("🗑 Очистить", "🗑 Clear")).clicked() {
                app.settings_ui.confirm_clear_models = true;
            }
        });
        ui.separator();
        ui.collapsing(t("Для опытных", "Advanced"), |ui| {
            let s = &mut shared.settings;
            ui.horizontal(|ui| {
                ui.label(t("Свой Python:", "Own Python:"));
                ui.add(
                    egui::TextEdit::singleline(&mut s.custom_python)
                        .hint_text(t("пусто = управляемая среда (рекомендуется)", "empty = managed environment (recommended)"))
                        .desired_width(360.0),
                );
                help(ui, t(
                    "Путь к python/python.exe вашего окружения (venv/conda). Пакеты будут ставиться через pip в это окружение.",
                    "Path to python/python.exe of your environment (venv/conda). Packages are installed there with pip.",
                ));
            });
            ui.horizontal(|ui| {
                ui.label(t("Сборка PyTorch:", "PyTorch build:"));
                egui::ComboBox::from_id_salt("torch_backend").selected_text(&s.torch_backend).show_ui(ui, |ui| {
                    for v in ["auto", "cpu", "cu126", "cu128", "cu130", "rocm6.4"] {
                        ui.selectable_value(&mut s.torch_backend, v.to_string(), v);
                    }
                });
                help(ui, t(
                    "«auto» — ModelCraft выберет сам по вашей видеокарте. Меняйте, только если знаете, зачем. Чтобы применить, удалите среду и установите заново.",
                    "“auto” — ModelCraft decides by your GPU. Change only if you know why. To apply, delete the environment and install again.",
                ));
            });
        });
    });
}

fn network(ui: &mut Ui, app: &mut ModelCraftApp) {
    title(ui, t("Модели и сеть", "Models & network"));
    let st = &mut app.settings_ui;
    card(ui, |ui| {
        let s = &mut app.shared.settings;
        egui::Grid::new("network").num_columns(2).spacing([16.0, 10.0]).show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(t("Токен Hugging Face", "Hugging Face token"));
                help(ui, t(
                    "Нужен только для «закрытых» моделей (например, Llama): примите условия на странице модели и создайте токен на huggingface.co/settings/tokens. Хранится только на этом компьютере.",
                    "Only needed for gated models (e.g. Llama): accept the terms on the model page and create a token at huggingface.co/settings/tokens. Stored on this computer only.",
                ));
            });
            ui.horizontal(|ui| {
                ui.add(egui::TextEdit::singleline(&mut s.hf_token).password(!st.show_token).hint_text("hf_…").desired_width(300.0));
                if ui.button(if st.show_token { "🙈" } else { "👁" }).clicked() {
                    st.show_token = !st.show_token;
                }
            });
            ui.end_row();
            ui.horizontal(|ui| {
                ui.label(t("Зеркало", "Mirror"));
                help(ui, t(
                    "Если huggingface.co недоступен в вашей сети, укажите адрес зеркала, например https://hf-mirror.com",
                    "If huggingface.co is not reachable from your network, set a mirror such as https://hf-mirror.com",
                ));
            });
            ui.add(egui::TextEdit::singleline(&mut s.hf_endpoint).hint_text("https://huggingface.co").desired_width(300.0));
            ui.end_row();
            ui.label(t("Офлайн-режим", "Offline mode"));
            ui.checkbox(&mut s.offline, t("Не выходить в интернет (модели должны быть уже скачаны)", "Do not use the internet (models must be downloaded already)"));
            ui.end_row();
        });
    });
}

fn about(ui: &mut Ui, app: &mut ModelCraftApp) {
    title(ui, t("О программе", "About"));
    card(ui, |ui| {
        ui.label(format!("ModelCraft {}", env!("CARGO_PKG_VERSION")));
        small_muted(
            ui,
            t(
                "Всё обучение происходит на вашем компьютере. Данные никуда не отправляются; интернет нужен только для скачивания Python, библиотек и моделей.",
                "All training happens on your computer. Your data never leaves it; the internet is only used to download Python, libraries and models.",
            ),
        );
        if let Some(hw) = &app.shared.hardware {
            small_muted(ui, format!("{} · {} · {}", hw.os, hw.arch, hw.summary()));
        }
        if let Some(e) = &app.shared.worker_error {
            ui.colored_label(ERR, e);
        }
    });
}
