//! Step 2 — choose the base model, with hardware-fit hints.

use egui::{RichText, Ui};

use crate::app::Shared;
use crate::catalog::{Fit, ModelInfo, TaskKind};
use crate::i18n::{self, t};
use crate::session::ProjectSession;
use crate::theme::{ERR, GOLD, OK, WARN};
use crate::ui::widgets::{self, badge, chip, help, small_muted};

fn fit_color(fit: Fit) -> egui::Color32 {
    match fit {
        Fit::Great | Fit::Compressed | Fit::CpuOk => OK,
        Fit::Slow => WARN,
        Fit::NoMemory => ERR,
    }
}

pub fn show(ui: &mut Ui, s: &mut ProjectSession, shared: &mut Shared) {
    let task = s.task();
    let hw = shared.hardware.clone();
    let mut models: Vec<ModelInfo> = shared.catalog.for_task(task).cloned().collect();
    if let Some(hw) = &hw {
        models.sort_by_key(|m| (m.fit(hw), !m.recommended));
    }
    if task == TaskKind::Tabular {
        widgets::notice(ui, crate::theme::INFO, "ℹ", |ui| {
            ui.label(t(
                "Для таблиц нейросеть не нужна: эти алгоритмы обучаются за секунды и часто точнее. Видеокарта не требуется.",
                "Tables don't need a neural network: these algorithms train in seconds and are often more accurate. No GPU needed.",
            ));
        });
    }
    let mut chosen = None;
    let (cols, width) = widgets::grid_columns(ui, 360.0, 2);
    for row in models.chunks(cols) {
        ui.horizontal_top(|ui| {
            for m in row {
                let selected = !s.project.custom_model && s.project.model_id == m.id;
                let fit = hw.as_ref().map(|h| m.fit(h));
                let resp = widgets::choice_card(ui, ("model", &m.id), selected, width, |ui| {
                    ui.set_min_height(128.0);
                    ui.horizontal(|ui| {
                        widgets::title(ui, &m.name);
                        if m.recommended {
                            badge(ui, t("★ рекомендуем", "★ recommended"), GOLD);
                        }
                    });
                    ui.horizontal_wrapped(|ui| {
                        if m.params != "—" && !m.params.is_empty() {
                            chip(ui, format!("{} {}", m.params, t("параметров", "params")));
                        }
                        if m.download_gb > 0.0 {
                            chip(ui, format!("⬇ {}", i18n::gigabytes(m.download_gb)));
                        }
                        for l in &m.languages {
                            chip(ui, l);
                        }
                    });
                    ui.label(m.desc.get());
                    ui.horizontal_wrapped(|ui| {
                        if let Some(fit) = fit {
                            badge(ui, fit.label(), fit_color(fit));
                        }
                        if !m.license.is_empty() {
                            small_muted(ui, format!("{} {}", t("Лицензия:", "License:"), m.license));
                        }
                    });
                });
                if resp.clicked() {
                    chosen = Some(m.id.clone());
                }
            }
        });
    }
    if let Some(id) = chosen {
        s.set_model(&id, false, shared);
    }

    if matches!(task, TaskKind::Chat | TaskKind::TextClassification) {
        ui.add_space(8.0);
        egui::CollapsingHeader::new(
            RichText::new(t("🔧 Для опытных: своя модель", "🔧 Advanced: your own model")).strong(),
        )
        .default_open(s.project.custom_model)
        .show(ui, |ui| custom_model(ui, s, shared));
    }

    if let (Some(hw), Some(m)) = (&hw, shared.catalog.find(&s.project.model_id))
        && !s.project.custom_model
    {
        ui.add_space(8.0);
        match m.fit(hw) {
            Fit::NoMemory => widgets::notice(ui, ERR, "✖", |ui| {
                ui.label(t(
                    "Этой модели не хватит памяти вашего компьютера — обучение, скорее всего, прервётся. Выберите модель поменьше.",
                    "Your computer does not have enough memory for this model — training will likely fail. Choose a smaller one.",
                ));
            }),
            Fit::Slow => widgets::notice(ui, WARN, "⚠", |ui| {
                ui.label(t(
                    "Без подходящей видеокарты эта модель будет учиться очень долго (часы). Для пробы возьмите модель с пометкой «Пойдёт на процессоре».",
                    "Without a suitable GPU this model will train for a very long time (hours). For a try, pick one marked “Runs on your CPU”.",
                ));
            }),
            Fit::Compressed => widgets::notice(ui, OK, "ℹ", |ui| {
                ui.label(t(
                    "Модель будет сжата до 4 бит при обучении (QLoRA) — так она поместится в память видеокарты почти без потери качества.",
                    "The model will be compressed to 4 bits for training (QLoRA) so it fits your GPU memory with almost no quality loss.",
                ));
            }),
            _ => {}
        }
    }
}

fn custom_model(ui: &mut Ui, s: &mut ProjectSession, shared: &mut Shared) {
    ui.horizontal(|ui| {
        ui.label(t("Модель с Hugging Face или папка:", "Hugging Face model or folder:"));
        help(ui, t(
            "Укажите идентификатор вида «автор/модель» (например, Qwen/Qwen2.5-0.5B-Instruct) или путь к папке со скачанной моделью в формате transformers.",
            "Enter an id like “author/model” (e.g. Qwen/Qwen2.5-0.5B-Instruct) or a path to a downloaded model folder in transformers format.",
        ));
    });
    ui.horizontal(|ui| {
        ui.add(
            egui::TextEdit::singleline(&mut s.ui.custom_model)
                .hint_text("author/model")
                .desired_width(ui.available_width() - 230.0),
        );
        if ui.button(t("📁 Папка…", "📁 Folder…")).clicked()
            && let Some(dir) = crate::ui::pick_path(shared, true, &[])
        {
            s.ui.custom_model = dir.to_string_lossy().to_string();
        }
        let valid = {
            let v = s.ui.custom_model.trim();
            std::path::Path::new(v).is_dir() || (v.contains('/') && !v.contains(' ') && v.len() > 3)
        };
        if ui.add_enabled(valid, egui::Button::new(t("Использовать", "Use"))).clicked() {
            let id = s.ui.custom_model.trim().to_string();
            s.set_model(&id, true, shared);
        }
    });
    if s.project.custom_model {
        ui.label(
            RichText::new(format!("✔ {}: {}", t("Выбрана своя модель", "Using your own model"), s.project.model_id))
                .color(OK),
        );
        small_muted(
            ui,
            t(
                "Совместимость и требования к памяти для своих моделей не проверяются.",
                "Compatibility and memory requirements are not checked for custom models.",
            ),
        );
    }
}
