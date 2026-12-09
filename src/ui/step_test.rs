//! Step 6 — look at the results, try the model, export it.

use std::collections::BTreeMap;
use std::path::Path;

use egui::{Color32, RichText, Ui};
use serde_json::{Value, json};

use crate::app::Shared;
use crate::catalog::TaskKind;
use crate::i18n::t;
use crate::session::ProjectSession;
use crate::tf;
use crate::theme::{self, ACCENT, ERR, INFO, OK, WARN};
use crate::ui::widgets::{self, card, metric_tile, primary_button, small_muted, title};

pub fn show(ui: &mut Ui, s: &mut ProjectSession, shared: &mut Shared) {
    let runs: Vec<_> = s.project.runs.iter().filter(|r| r.has_model()).cloned().collect();
    if runs.is_empty() {
        widgets::notice(ui, WARN, "⚠", |ui| {
            ui.label(t(
                "Пока нет обученной модели — вернитесь на шаг «Обучение».",
                "No trained model yet — go back to the Training step.",
            ));
        });
        return;
    }
    if s.selected_run.as_ref().map(|id| !runs.iter().any(|r| &r.id == id)).unwrap_or(true) {
        s.selected_run = runs.last().map(|r| r.id.clone());
    }
    if runs.len() > 1 {
        ui.horizontal(|ui| {
            ui.label(t("Модель из запуска:", "Model from run:"));
            let current = s.selected_run.clone().unwrap_or_default();
            egui::ComboBox::from_id_salt("run_select").selected_text(&current).show_ui(ui, |ui| {
                for r in runs.iter().rev() {
                    let label = format!("{} · {}", r.started.format("%d.%m %H:%M"), r.status.label());
                    if ui.selectable_label(r.id == current, label).clicked() && r.id != current {
                        s.selected_run = Some(r.id.clone());
                        s.stop_playground();
                    }
                }
            });
        });
    }
    let Some(dir) = s.selected_model_dir() else { return };
    if s.ui.meta.as_ref().map(|(p, _)| p != &dir).unwrap_or(true) {
        let meta = std::fs::read_to_string(dir.join("modelcraft.json"))
            .ok()
            .and_then(|t| serde_json::from_str(&t).ok())
            .unwrap_or(Value::Null);
        s.ui.meta = Some((dir.clone(), meta));
        s.ui.form.clear();
    }
    let meta = s.ui.meta.as_ref().map(|(_, m)| m.clone()).unwrap_or(Value::Null);

    results(ui, s.task(), &meta);
    ui.add_space(10.0);
    title(ui, t("🔬 Попробуйте модель", "🔬 Try the model"));
    playground(ui, s, shared, &meta);
    ui.add_space(10.0);
    export(ui, s, shared, &dir, &meta);
}

fn num(meta: &Value, key: &str) -> Option<f64> {
    meta["metrics"][key].as_f64()
}

fn results(ui: &mut Ui, task: TaskKind, meta: &Value) {
    title(ui, t("📈 Результаты на проверочных данных", "📈 Results on held-out data"));
    ui.horizontal_wrapped(|ui| {
        if let Some(acc) = num(meta, "accuracy") {
            let hint = match num(meta, "baseline_accuracy") {
                Some(b) => tf!("если угадывать наугад — {:.0}%", "random guessing gives {:.0}%", b * 100.0),
                None => t("доля верных ответов", "share of correct answers").to_string(),
            };
            let color = if acc > 0.85 {
                OK
            } else if acc > 0.6 {
                WARN
            } else {
                ERR
            };
            metric_tile(ui, t("Точность", "Accuracy"), &format!("{:.1}%", acc * 100.0), Some(&hint), color);
        }
        if let Some(f1) = num(meta, "f1") {
            metric_tile(
                ui,
                "F1",
                &format!("{f1:.2}"),
                Some(t("1.0 — идеально по всем категориям", "1.0 = perfect for every category")),
                INFO,
            );
        }
        if let Some(r2) = num(meta, "r2") {
            metric_tile(
                ui,
                "R²",
                &format!("{r2:.2}"),
                Some(t(
                    "1.0 — идеальный прогноз, 0 — не лучше среднего",
                    "1.0 = perfect, 0 = no better than the average",
                )),
                if r2 > 0.7 { OK } else { WARN },
            );
        }
        if let Some(mae) = num(meta, "mae") {
            let hint = match num(meta, "baseline_mae") {
                Some(b) => tf!(
                    "в среднем ошибается на столько; без модели — {:.3}",
                    "average miss; without a model — {:.3}",
                    b
                ),
                None => t("в среднем ошибается на столько", "average miss").to_string(),
            };
            metric_tile(ui, t("Средняя ошибка", "Mean error"), &format!("{mae:.3}"), Some(&hint), INFO);
        }
        if let Some(p) = num(meta, "perplexity") {
            metric_tile(
                ui,
                t("Перплексия", "Perplexity"),
                &format!("{p:.1}"),
                Some(t("меньше — модель увереннее в правильных ответах", "lower = more confident in correct answers")),
                INFO,
            );
        }
        if let Some(l) = num(meta, "val_loss")
            && task == TaskKind::Chat
        {
            metric_tile(ui, t("Ошибка (проверка)", "Validation loss"), &format!("{l:.3}"), None, ACCENT);
        }
    });
    if let (Some(acc), Some(base)) = (num(meta, "accuracy"), num(meta, "baseline_accuracy")) {
        let text = if acc - base > 0.15 {
            t(
                "Модель заметно лучше случайного угадывания — она действительно чему-то научилась ✔",
                "The model is clearly better than guessing — it really learned something ✔",
            )
        } else {
            t(
                "Модель почти не лучше угадывания. Попробуйте добавить данных или режим «Максимальное качество».",
                "The model is barely better than guessing. Try more data or the “Best quality” preset.",
            )
        };
        small_muted(ui, text);
    }
    confusion(ui, meta);
    importances(ui, meta);
    if let Some(samples) = meta["samples"].as_array().filter(|a| !a.is_empty()) {
        ui.collapsing(
            t("Примеры ответов после обучения", "Sample answers after training"),
            |ui| {
                for smp in samples {
                    ui.label(RichText::new(smp["prompt"].as_str().unwrap_or("")).strong());
                    ui.label(smp["answer"].as_str().unwrap_or(""));
                    ui.separator();
                }
            },
        );
    }
}

fn confusion(ui: &mut Ui, meta: &Value) {
    let (Some(matrix), Some(classes)) = (meta["confusion"].as_array(), meta["classes"].as_array()) else { return };
    if classes.len() < 2 || classes.len() > 12 {
        return;
    }
    ui.collapsing(
        t("Где модель ошибается (матрица ошибок)", "Where the model is wrong (confusion matrix)"),
        |ui| {
            small_muted(
                ui,
                t(
                    "Строки — правильный ответ, столбцы — ответ модели. Чем ярче диагональ, тем лучше.",
                    "Rows = correct answer, columns = model's answer. A bright diagonal is good.",
                ),
            );
            let max = matrix
                .iter()
                .flat_map(|r| r.as_array().into_iter().flatten())
                .filter_map(|v| v.as_f64())
                .fold(1.0, f64::max);
            egui::Grid::new("confusion").spacing([4.0, 4.0]).show(ui, |ui| {
                ui.label("");
                for c in classes {
                    ui.add_sized(
                        [70.0, 18.0],
                        egui::Label::new(RichText::new(c.as_str().unwrap_or("")).small()).truncate(),
                    );
                }
                ui.end_row();
                for (i, row) in matrix.iter().enumerate() {
                    ui.add_sized(
                        [90.0, 24.0],
                        egui::Label::new(RichText::new(classes.get(i).and_then(|c| c.as_str()).unwrap_or("")).small())
                            .truncate(),
                    );
                    for (j, v) in row.as_array().into_iter().flatten().enumerate() {
                        let v = v.as_f64().unwrap_or(0.0);
                        let base = if i == j { OK } else { ERR };
                        let alpha = if v == 0.0 { 0.05 } else { 0.15 + 0.85 * (v / max) as f32 };
                        let (rect, _) = ui.allocate_exact_size(egui::vec2(70.0, 24.0), egui::Sense::hover());
                        ui.painter().rect_filled(rect, 4.0, base.gamma_multiply(alpha));
                        ui.painter().text(
                            rect.center(),
                            egui::Align2::CENTER_CENTER,
                            format!("{v:.0}"),
                            egui::FontId::proportional(13.0),
                            ui.visuals().text_color(),
                        );
                    }
                    ui.end_row();
                }
            });
        },
    );
}

fn importances(ui: &mut Ui, meta: &Value) {
    let Some(items) = meta["importances"].as_array().filter(|a| !a.is_empty()) else { return };
    ui.collapsing(
        t("Что сильнее всего влияет на прогноз", "What affects the prediction most"),
        |ui| {
            let max = items.iter().filter_map(|i| i["value"].as_f64()).fold(1e-9, f64::max);
            for item in items.iter().take(12) {
                let v = item["value"].as_f64().unwrap_or(0.0);
                widgets::bar(
                    ui,
                    item["name"].as_str().unwrap_or(""),
                    (v / max).max(0.0) as f32,
                    &format!("{v:.3}"),
                    ACCENT,
                    180.0,
                );
            }
        },
    );
}

fn playground(ui: &mut Ui, s: &mut ProjectSession, shared: &mut Shared, meta: &Value) {
    let task = s.task();
    if !crate::ui::install_panel(ui, shared, task.profiles()) {
        return;
    }
    card(ui, |ui| {
        let Some(serve) = &mut s.serve else {
            ui.horizontal(|ui| {
                ui.label(t(
                    "Модель нужно загрузить в память, чтобы с ней поработать.",
                    "The model needs to be loaded into memory to try it.",
                ));
            });
            if primary_button(ui, t("▶ Загрузить модель", "▶ Load the model")).clicked() {
                s.start_playground(shared);
            }
            return;
        };
        if let Some(err) = &serve.error {
            widgets::notice(ui, ERR, "✖", |ui| {
                ui.label(&err.msg);
                if let Some(h) = &err.hint {
                    ui.label(h);
                }
                if let Some(d) = &err.detail {
                    ui.collapsing(t("Подробности", "Details"), |ui| {
                        ui.label(RichText::new(d).monospace().small());
                    });
                }
            });
            if ui.button(t("↻ Попробовать снова", "↻ Try again")).clicked() {
                s.start_playground(shared);
            }
            return;
        }
        if !serve.is_ready() {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label(&serve.status);
            });
            if let Some((d, total)) = serve.download
                && total > 0
            {
                widgets::progress(
                    ui,
                    d as f32 / total as f32,
                    format!("{:.0} / {:.0} MB", d as f64 / 1e6, total as f64 / 1e6),
                );
            }
            return;
        }
        if let Some(e) = &serve.request_error {
            ui.colored_label(ERR, e);
        }
        match task {
            TaskKind::Chat => chat(ui, s, meta),
            TaskKind::TextClassification => text_predict(ui, s),
            TaskKind::ImageClassification => image_predict(ui, s, shared),
            TaskKind::Tabular => table_predict(ui, s, meta),
        }
    });
}

fn chat(ui: &mut Ui, s: &mut ProjectSession, meta: &Value) {
    let Some(serve) = &mut s.serve else { return };
    let p = theme::pal(ui);
    // A model trained on plain documents continues text instead of answering in a dialogue.
    let text_mode = meta.get("layout").and_then(Value::as_str) == Some("text");
    let width = ui.available_width();
    egui::ScrollArea::vertical()
        .id_salt("chat")
        .auto_shrink([false, true])
        .min_scrolled_height(280.0)
        .max_height(420.0)
        .stick_to_bottom(true)
        .show(ui, |ui| {
        ui.set_max_width(width);
        if serve.chat.is_empty() {
            small_muted(
                ui,
                if text_mode {
                    t(
                        "Модель училась на ваших текстах: напишите начало фразы, и она продолжит его в том же стиле.",
                        "The model learned from your documents: write the start of a sentence and it continues in the same style.",
                    )
                } else {
                    t(
                        "Напишите сообщение — например, вопрос из вашей темы, которого не было в данных.",
                        "Write a message — e.g. a question from your topic that was not in the data.",
                    )
                },
            );
        }
        let gap = ui.spacing().item_spacing.x;
        for m in &serve.chat {
            if m.role == "user" {
                // The user's messages on the right, like in any messenger.
                bubble(ui, ACCENT, true, width * 0.75, None, &m.content);
                continue;
            }
            ui.horizontal_top(|ui| {
                // Side by side when comparing: the two answers share the row.
                let share = if m.base_content.is_some() { (width - gap) / 2.0 - 26.0 } else { width * 0.75 };
                bubble(ui, p.track, false, share, Some(t("дообученная", "fine-tuned")), &m.content);
                if let Some(base) = &m.base_content {
                    bubble(ui, p.card_stroke, false, share, Some(t("исходная модель", "original model")), base);
                }
            });
        }
        if serve.is_busy() {
            ui.spinner();
        }
    });
    ui.separator();
    let busy = serve.is_busy();
    let mut send = false;
    ui.horizontal(|ui| {
        let resp = ui.add(
            egui::TextEdit::singleline(&mut s.ui.chat_input)
                .hint_text(if text_mode {
                    t("Начало текста…", "Start of the text…")
                } else {
                    t("Ваше сообщение…", "Your message…")
                })
                .desired_width(ui.available_width() - 120.0),
        );
        if resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
            send = true;
            resp.request_focus();
        }
        if ui
            .add_enabled(
                !busy,
                egui::Button::new(if text_mode {
                    t("Продолжить ➤", "Continue ➤")
                } else {
                    t("Отправить ➤", "Send ➤")
                })
                .fill(ACCENT),
            )
            .clicked()
        {
            send = true;
        }
    });
    ui.horizontal_wrapped(|ui| {
        ui.label(t("Креативность:", "Creativity:"));
        ui.add(egui::Slider::new(&mut s.ui.temperature, 0.0..=1.5).step_by(0.05));
        widgets::help(
            ui,
            t(
                "0 — всегда самый вероятный ответ; больше — разнообразнее, но иногда фантазирует.",
                "0 = always the most likely answer; higher = more varied but may make things up.",
            ),
        );
        ui.label(t("Длина:", "Length:"));
        ui.add(egui::Slider::new(&mut s.ui.max_tokens, 32..=1024).logarithmic(true));
        ui.checkbox(&mut s.ui.compare, t("Сравнить с исходной моделью", "Compare with the original model"));
        if ui.button(t("🗑 Очистить", "🗑 Clear")).clicked() {
            serve.chat.clear();
        }
    });
    if send && !busy && !s.ui.chat_input.trim().is_empty() {
        let text = std::mem::take(&mut s.ui.chat_input);
        serve.chat(text.trim().to_string(), s.ui.temperature, s.ui.max_tokens, s.ui.compare);
    }
}

fn bubble(ui: &mut Ui, fill: Color32, user: bool, max_width: f32, caption: Option<&str>, text: &str) {
    // User bubbles hug the right edge; inside every bubble the caption goes above the text.
    let side = if user { egui::Align::Max } else { egui::Align::Min };
    ui.scope_builder(egui::UiBuilder::new().layout(egui::Layout::top_down(side)), |ui| {
        egui::Frame::new().fill(fill).corner_radius(12).inner_margin(egui::Margin::symmetric(12, 8)).show(ui, |ui| {
            // Lay the text out first so a short message gets a small bubble instead of a wide one.
            let text = if text.is_empty() { "…" } else { text };
            let color = if user { Color32::WHITE } else { ui.visuals().text_color() };
            let caption_color = if user { Color32::WHITE } else { theme::pal(ui).muted };
            let wrap = Some(egui::TextWrapMode::Wrap);
            let body = egui::WidgetText::from(RichText::new(text).color(color)).into_galley(
                ui,
                wrap,
                max_width,
                egui::TextStyle::Body,
            );
            let caption = caption.map(|c| {
                egui::WidgetText::from(RichText::new(c).small().color(caption_color)).into_galley(
                    ui,
                    wrap,
                    max_width,
                    egui::TextStyle::Small,
                )
            });
            let width = caption.as_ref().map_or(0.0, |c| c.size().x).max(body.size().x).min(max_width);
            ui.set_max_width(width);
            ui.with_layout(egui::Layout::top_down(egui::Align::Min), |ui| {
                if let Some(c) = caption {
                    ui.label(c);
                }
                ui.add(egui::Label::new(body).selectable(true));
            });
        });
    });
}

fn probabilities(ui: &mut Ui, result: &Value) {
    if let Some(pred) = result.get("prediction") {
        let text = match pred {
            Value::String(s) => s.clone(),
            Value::Number(n) => format!("{:.4}", n.as_f64().unwrap_or(0.0)),
            other => other.to_string(),
        };
        ui.horizontal(|ui| {
            ui.label(t("Ответ модели:", "Model answer:"));
            ui.label(RichText::new(text).size(22.0).strong().color(ACCENT));
        });
    }
    if let Some(probs) = result["probabilities"].as_array() {
        for p in probs.iter().take(6) {
            let v = p["p"].as_f64().unwrap_or(0.0);
            widgets::bar(
                ui,
                p["label"].as_str().unwrap_or(""),
                v as f32,
                &format!("{:.1}%", v * 100.0),
                if v > 0.5 { OK } else { INFO },
                160.0,
            );
        }
    }
}

fn text_predict(ui: &mut Ui, s: &mut ProjectSession) {
    let Some(serve) = &mut s.serve else { return };
    ui.add(
        egui::TextEdit::multiline(&mut s.ui.text_input)
            .desired_rows(3)
            .desired_width(f32::INFINITY)
            .hint_text(t("Введите текст для проверки…", "Type a text to classify…")),
    );
    if ui
        .add_enabled(
            !serve.is_busy() && !s.ui.text_input.trim().is_empty(),
            egui::Button::new(t("🔍 Определить категорию", "🔍 Classify")).fill(ACCENT),
        )
        .clicked()
    {
        serve.predict(json!({"text": s.ui.text_input.trim()}));
    }
    if let Some(r) = &serve.result {
        ui.separator();
        probabilities(ui, r);
    }
}

fn image_predict(ui: &mut Ui, s: &mut ProjectSession, shared: &mut Shared) {
    let mut pick = false;
    ui.horizontal(|ui| {
        pick = ui.button(t("🖼 Выбрать картинку…", "🖼 Choose a picture…")).clicked();
        small_muted(ui, t("или перетащите картинку в окно", "or drop a picture into the window"));
    });
    if pick
        && let Some(p) = crate::ui::pick_path(shared, false, &[(t("Картинки", "Images"), &crate::dataset::IMAGE_EXTS)])
    {
        s.ui.image_path = p.to_string_lossy().to_string();
    }
    let Some(serve) = &mut s.serve else { return };
    if !s.ui.image_path.is_empty() {
        let path = s.ui.image_path.clone();
        ui.horizontal_top(|ui| {
            ui.add(
                egui::Image::new(format!("file://{path}"))
                    .fit_to_exact_size(egui::vec2(200.0, 200.0))
                    .maintain_aspect_ratio(true)
                    .corner_radius(10),
            );
            ui.vertical(|ui| {
                if ui
                    .add_enabled(
                        !serve.is_busy(),
                        egui::Button::new(t("🔍 Что на картинке?", "🔍 What is it?")).fill(ACCENT),
                    )
                    .clicked()
                {
                    serve.predict(json!({"path": path}));
                }
                if let Some(r) = &serve.result {
                    probabilities(ui, r);
                }
            });
        });
    }
}

fn table_predict(ui: &mut Ui, s: &mut ProjectSession, meta: &Value) {
    let Some(serve) = &mut s.serve else { return };
    let Some(features) = meta["features"].as_array() else {
        small_muted(ui, t("В описании модели нет списка признаков.", "The model has no feature list."));
        return;
    };
    let form = &mut s.ui.form;
    small_muted(
        ui,
        t(
            "Измените значения и посмотрите, как меняется прогноз:",
            "Change the values and watch the prediction change:",
        ),
    );
    egui::Grid::new("table_form").num_columns(2).spacing([16.0, 6.0]).show(ui, |ui| {
        for f in features {
            let name = f["name"].as_str().unwrap_or("").to_string();
            let default = match &f["default"] {
                Value::String(s) => s.clone(),
                Value::Null => String::new(),
                Value::Number(n) => {
                    let v = n.as_f64().unwrap_or(0.0);
                    if v.fract() == 0.0 { format!("{v:.0}") } else { format!("{v:.2}") }
                }
                other => other.to_string(),
            };
            let value = form.entry(name.clone()).or_insert(default);
            ui.label(&name);
            match f["choices"].as_array().filter(|c| !c.is_empty()) {
                Some(choices) => {
                    egui::ComboBox::from_id_salt(("feat", &name)).selected_text(value.as_str()).show_ui(ui, |ui| {
                        for c in choices {
                            let c = c.as_str().map(str::to_string).unwrap_or_else(|| c.to_string());
                            ui.selectable_value(value, c.clone(), c);
                        }
                    });
                }
                None => {
                    let hint = match (f["min"].as_f64(), f["max"].as_f64()) {
                        (Some(a), Some(b)) => format!("{a:.1} … {b:.1}"),
                        _ => String::new(),
                    };
                    ui.add(egui::TextEdit::singleline(value).hint_text(hint).desired_width(200.0));
                }
            }
            ui.end_row();
        }
    });
    if ui.add_enabled(!serve.is_busy(), egui::Button::new(t("🔮 Предсказать", "🔮 Predict")).fill(ACCENT)).clicked()
    {
        let values: BTreeMap<String, String> = form.clone();
        serve.predict(json!({"values": values}));
    }
    if let Some(r) = &serve.result {
        ui.separator();
        probabilities(ui, r);
    }
}

fn export(ui: &mut Ui, s: &mut ProjectSession, shared: &mut Shared, dir: &Path, meta: &Value) {
    let task = s.task();
    title(ui, t("📦 Сохранить и использовать", "📦 Save and use"));
    card(ui, |ui| {
        let busy = s.export.as_ref().map(|e| e.is_running()).unwrap_or(false);
        ui.horizontal_wrapped(|ui| {
            if ui.button(t("📂 Открыть папку модели", "📂 Open model folder")).clicked() {
                let _ = open::that_detached(dir);
            }
            if ui.add_enabled(!busy, egui::Button::new(t("📦 Сохранить как .zip…", "📦 Save as .zip…"))).clicked() {
                let name = format!("{}-model.zip", crate::paths::slugify(&s.project.name));
                let opened = std::time::Instant::now();
                if let Some(dest) = rfd::FileDialog::new().set_file_name(&name).add_filter("ZIP", &["zip"]).save_file() {
                    s.start_zip(dest, shared);
                } else if opened.elapsed() < std::time::Duration::from_millis(250) {
                    // The dialog could not open at all (e.g. no XDG portal): save next to the project.
                    let dest = s.project.dir.join(&name);
                    s.start_zip(dest, shared);
                }
            }
            match task {
                TaskKind::Chat => {
                    if ui
                        .add_enabled(!busy, egui::Button::new(t("🔧 Собрать полную модель (Ollama / LM Studio)", "🔧 Build the full model (Ollama / LM Studio)")))
                        .on_hover_text(t(
                            "Объединяет обученную «насадку» LoRA с исходной моделью в одну обычную модель, которую понимают другие программы.",
                            "Merges the trained LoRA add-on with the base model into one regular model other apps understand.",
                        ))
                        .clicked()
                    {
                        s.start_export("merged", t("Полная модель", "Full model").into(), shared);
                    }
                }
                _ => {
                    // skl2onnx cannot convert gradient boosting that splits on categories natively.
                    let onnx_blocked = meta.get("model_id").and_then(Value::as_str) == Some("hist_gb")
                        && meta
                            .get("features")
                            .and_then(Value::as_array)
                            .is_some_and(|f| f.iter().any(|f| f.get("kind").and_then(Value::as_str) == Some("cat")));
                    let resp = ui
                        .add_enabled(!busy && !onnx_blocked, egui::Button::new(t("📦 Экспорт в ONNX", "📦 Export to ONNX")))
                        .on_hover_text(t("Универсальный формат: работает в C#, C++, JavaScript, на телефонах.", "A universal format: works from C#, C++, JavaScript, on phones."))
                        .on_disabled_hover_text(if onnx_blocked {
                            t(
                                "ONNX недоступен для Gradient Boosting с текстовыми столбцами-категориями. Чтобы получить ONNX, обучите «Random Forest» или линейную модель.",
                                "ONNX is not available for Gradient Boosting with category columns. Train “Random Forest” or the linear model to get ONNX.",
                            )
                        } else {
                            t("Подождите, идёт сохранение.", "Please wait, saving is in progress.")
                        });
                    if resp.clicked() {
                        s.start_export("onnx", "ONNX".into(), shared);
                    }
                }
            }
        });
        if let Some(job) = &s.export {
            let mut install = None;
            match &job.result {
                None => {
                    ui.horizontal(|ui| {
                        ui.spinner();
                        ui.label(format!(
                            "{}: {}{}",
                            job.label,
                            job.status,
                            job.progress.map(|p| format!(" {:.0}%", p * 100.0)).unwrap_or_default()
                        ));
                    });
                }
                Some(Ok(path)) => {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(tf!("✔ {}: готово", "✔ {}: done", job.label)).color(OK));
                        if ui.small_button(t("📂 Открыть", "📂 Open")).clicked() {
                            let target = if path.is_dir() { path.as_path() } else { path.parent().unwrap_or(path) };
                            let _ = open::that_detached(target);
                        }
                        if ui.small_button(t("📋 Путь", "📋 Path")).on_hover_text(path.display().to_string()).clicked()
                        {
                            ui.ctx().copy_text(path.display().to_string());
                        }
                    });
                    // Long paths are shown shortened; the full one is in the tooltip and the copy button.
                    ui.add(
                        egui::Label::new(RichText::new(path.display().to_string()).small().color(theme::pal(ui).muted))
                            .truncate(),
                    )
                    .on_hover_text(path.display().to_string());
                }
                Some(Err(f)) => {
                    widgets::notice(ui, ERR, "✖", |ui| {
                        ui.label(&f.msg);
                        if let Some(h) = &f.hint {
                            ui.label(h);
                        }
                        if let Some(pkg) = &f.package
                            && primary_button(ui, &tf!("⬇ Установить {}", "⬇ Install {}", pkg)).clicked()
                        {
                            install = Some(pkg.clone());
                        }
                    });
                }
            }
            if let Some(pkg) = install {
                shared.start_install(Vec::new(), vec![pkg]);
                s.export = None;
            }
        }
        ui.add_space(4.0);
        ui.collapsing(
            t("🐍 Как использовать модель в своём коде", "🐍 Use the model from your own code"),
            |ui| {
                let code = snippet(task, dir, meta);
                if ui.small_button(t("📋 Копировать", "📋 Copy")).clicked() {
                    ui.ctx().copy_text(code.clone());
                }
                ui.add(egui::TextEdit::multiline(&mut code.as_str()).code_editor().desired_width(f32::INFINITY));
            },
        );
    });
}

fn snippet(task: TaskKind, dir: &Path, meta: &Value) -> String {
    let d = dir.display().to_string().replace('\\', "\\\\");
    match task {
        TaskKind::Tabular => {
            let example: Vec<String> = meta["features"]
                .as_array()
                .map(|fs| {
                    fs.iter()
                        .take(6)
                        .map(|f| format!("    {:?}: {},", f["name"].as_str().unwrap_or(""), f["default"]))
                        .collect()
                })
                .unwrap_or_default();
            format!(
                "import joblib\nimport pandas as pd\n\nmodel = joblib.load(r\"{d}/model.joblib\")\nrow = pd.DataFrame([{{\n{}\n}}])\nprint(model.predict(row))\n",
                example.join("\n")
            )
        }
        TaskKind::TextClassification => format!(
            "from transformers import pipeline\n\nclassifier = pipeline(\"text-classification\", model=r\"{d}\")\nprint(classifier(\"Ваш текст здесь\"))\n"
        ),
        TaskKind::ImageClassification => format!(
            "import json, torch\nfrom PIL import Image\nfrom torchvision import models, transforms as T\n\nmeta = json.load(open(r\"{d}/modelcraft.json\", encoding=\"utf-8\"))\nmodel = models.get_model(meta[\"arch\"], weights=None, num_classes=len(meta[\"classes\"]))\nmodel.load_state_dict(torch.load(r\"{d}/model.pt\", map_location=\"cpu\"))\nmodel.eval()\n\nsize = meta[\"image_size\"]\nprep = T.Compose([T.Resize(int(size * 1.14)), T.CenterCrop(size), T.ToTensor(), T.Normalize(meta[\"mean\"], meta[\"std\"])])\nx = prep(Image.open(\"photo.jpg\").convert(\"RGB\")).unsqueeze(0)\nwith torch.no_grad():\n    probs = model(x).softmax(-1)[0]\nprint(meta[\"classes\"][int(probs.argmax())], float(probs.max()))\n"
        ),
        TaskKind::Chat => format!(
            "from peft import AutoPeftModelForCausalLM\nfrom transformers import AutoTokenizer\n\nmodel = AutoPeftModelForCausalLM.from_pretrained(r\"{d}/adapter\")\ntokenizer = AutoTokenizer.from_pretrained(r\"{d}/adapter\")\n\nmessages = [{{\"role\": \"user\", \"content\": \"Привет!\"}}]\ninputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors=\"pt\")\noutput = model.generate(inputs, max_new_tokens=200)\nprint(tokenizer.decode(output[0][inputs.shape[1]:], skip_special_tokens=True))\n"
        ),
    }
}
