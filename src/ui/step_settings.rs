//! Step 4 — training mode presets and advanced parameters.

use egui::{RichText, Ui};

use crate::app::Shared;
use crate::catalog::TaskKind;
use crate::hardware::Accelerator;
use crate::i18n::{self, t};
use crate::presets;
use crate::project::{DevicePref, Preset};
use crate::session::ProjectSession;
use crate::tf;
use crate::theme::{ACCENT, WARN};
use crate::ui::widgets::{self, card, help, small_muted, title};

fn estimate_text(s: &ProjectSession, shared: &Shared, cfg: &crate::project::TrainConfig) -> Option<String> {
    let model = shared.catalog.find(&s.project.model_id);
    let rows = s.report.as_ref().map(|r| r.rows).unwrap_or(100);
    let (lo, hi) = presets::estimate_seconds(s.task(), cfg, model, shared.hardware.as_ref(), rows)?;
    Some(if hi < 60.0 {
        t("меньше минуты", "under a minute").to_string()
    } else {
        format!("{} – {}", i18n::duration(lo.max(60.0)), i18n::duration(hi))
    })
}

pub fn show(ui: &mut Ui, s: &mut ProjectSession, shared: &mut Shared) {
    let task = s.task();
    let model = shared.catalog.find(&s.project.model_id).cloned();
    let (cols, width) = widgets::grid_columns(ui, 260.0, 3);
    let mut chosen = None;
    for row in Preset::ALL.chunks(cols) {
        ui.horizontal_top(|ui| {
            for preset in row {
                let selected = s.project.train.preset == *preset && !s.project.train.customized;
                let cfg = presets::config_for(task, *preset, model.as_ref(), shared.hardware.as_ref());
                let estimate = estimate_text(s, shared, &cfg);
                let resp = widgets::choice_card(ui, ("preset", *preset), selected, width, |ui| {
                    ui.set_min_height(120.0);
                    widgets::title(ui, preset.title());
                    ui.label(preset.description());
                    if let Some(e) = estimate {
                        ui.label(RichText::new(format!("⏱ ~{e}")).color(ACCENT));
                    }
                });
                if resp.clicked() {
                    chosen = Some(*preset);
                }
            }
        });
    }
    if let Some(p) = chosen {
        s.apply_preset(p, shared, true);
    }
    if s.project.train.customized {
        ui.horizontal(|ui| {
            widgets::badge(ui, t("✏ Настроено вручную", "✏ Customised"), WARN);
            if ui.small_button(t("↺ Вернуть пресет", "↺ Back to preset")).clicked() {
                s.apply_preset(s.project.train.preset, shared, true);
            }
        });
    }

    ui.add_space(10.0);
    summary(ui, s, shared);
    ui.add_space(10.0);

    let before = s.project.train.clone();
    egui::CollapsingHeader::new(RichText::new(t("⚙ Расширенные настройки", "⚙ Advanced settings")).strong())
        .default_open(s.ui.show_advanced)
        .show(ui, |ui| {
            s.ui.show_advanced = true;
            card(ui, |ui| advanced(ui, s, shared, task));
        });
    if s.project.train != before {
        s.project.train.customized = true;
        s.project.touch_and_save();
    }
}

fn summary(ui: &mut Ui, s: &ProjectSession, shared: &Shared) {
    let task = s.task();
    let c = &s.project.train;
    let rows = s.report.as_ref().map(|r| r.rows).unwrap_or(0);
    let val = (rows as f32 * s.project.data.val_split).round() as u64;
    let model_name =
        shared.catalog.find(&s.project.model_id).map(|m| m.name.clone()).unwrap_or_else(|| s.project.model_id.clone());
    let device = match (c.device, shared.hardware.as_ref().map(|h| h.accel)) {
        (DevicePref::Cpu, _) | (_, Some(Accelerator::Cpu)) => {
            t("Обучение пойдёт на процессоре.", "Training runs on the CPU.").to_string()
        }
        (_, Some(a)) => tf!("Обучение пойдёт на видеокарте: {}.", "Training runs on the GPU: {}.", a.label()),
        _ => String::new(),
    };
    title(ui, t("Что произойдёт", "What will happen"));
    card(ui, |ui| {
        let what = match task {
            TaskKind::Tabular => tf!(
                "Алгоритм «{}» изучит {} и построит {} деревьев решений.",
                "“{}” will study {} and build {} decision trees.",
                model_name,
                i18n::count_examples(rows.saturating_sub(val)),
                c.n_estimators
            ),
            _ => tf!(
                "Модель «{}» дообучится на {} и просмотрит их все {} {} (эпохи).",
                "“{}” will be fine-tuned on {}, going through all of them {} {} (epochs).",
                model_name,
                i18n::count_examples(rows.saturating_sub(val)),
                c.epochs,
                if i18n::is_ru() {
                    i18n::plural_ru(c.epochs as u64, "раз", "раза", "раз")
                } else if c.epochs == 1 {
                    "time"
                } else {
                    "times"
                }
            ),
        };
        ui.label(what);
        ui.label(tf!(
            "Проверка качества — на {}, которых модель не видела.",
            "Quality is checked on {} it has never seen.",
            i18n::count_examples(val)
        ));
        if task != TaskKind::Tabular {
            ui.label(device.as_str());
        }
        if task == TaskKind::Chat {
            small_muted(
                ui,
                t(
                    "Используется LoRA: обучаются небольшие «насадки» к модели, а не все миллиарды параметров. Это в десятки раз быстрее и экономнее.",
                    "LoRA is used: small add-on weights are trained instead of all billions of parameters. Dozens of times faster and lighter.",
                ),
            );
        }
        if let Some(e) = estimate_text(s, shared, c) {
            ui.label(RichText::new(tf!("⏱ Примерное время: {}", "⏱ Estimated time: {}", e)).strong());
            small_muted(
                ui,
                t(
                    "Оценка грубая: первая загрузка модели может занять дополнительное время.",
                    "A rough estimate: the first model download may take extra time.",
                ),
            );
        }
    });
}

fn row(ui: &mut Ui, label: &str, tip: &str, add: impl FnOnce(&mut Ui)) {
    ui.horizontal(|ui| {
        ui.label(label);
        help(ui, tip);
    });
    add(ui);
    ui.end_row();
}

fn advanced(ui: &mut Ui, s: &mut ProjectSession, shared: &Shared, task: TaskKind) {
    let cuda = shared.hardware.as_ref().map(|h| h.accel == Accelerator::Cuda).unwrap_or(false);
    let c = &mut s.project.train;
    egui::Grid::new("advanced").num_columns(2).spacing([18.0, 10.0]).show(ui, |ui| {
        if task == TaskKind::Tabular {
            row(ui, t("Количество деревьев", "Number of trees"), t(
                "Сколько «маленьких решающих правил» объединит модель. Больше — точнее, но дольше. 100–1000 обычно достаточно.",
                "How many small decision rules the model combines. More = more accurate but slower. 100–1000 is usually enough.",
            ), |ui| {
                ui.add(egui::Slider::new(&mut c.n_estimators, 10..=3000).logarithmic(true));
            });
            if s.project.model_id == "hist_gb" {
                row(ui, t("Скорость обучения", "Learning rate"), t(
                    "Насколько сильно каждое новое дерево исправляет ошибки предыдущих. Меньше — аккуратнее, но нужно больше деревьев.",
                    "How strongly each new tree corrects the previous ones. Lower = more careful but needs more trees.",
                ), |ui| {
                    ui.add(egui::Slider::new(&mut c.learning_rate, 0.005..=0.5).logarithmic(true));
                });
            }
            if s.project.model_id != "linear" {
                row(ui, t("Глубина деревьев", "Tree depth"), t(
                    "Насколько сложные правила может выучить каждое дерево. 0 — подобрать автоматически.",
                    "How complex each tree's rules may be. 0 = automatic.",
                ), |ui| {
                    ui.add(egui::Slider::new(&mut c.max_depth, 0..=32));
                });
            }
        } else {
            row(ui, t("Эпохи", "Epochs"), t(
                "Сколько раз модель просмотрит все примеры. Мало — недоучится, слишком много — начнёт «зубрить» и хуже работать на новых данных.",
                "How many times the model goes through all examples. Too few = undertrained, too many = it memorises and does worse on new data.",
            ), |ui| {
                ui.add(egui::Slider::new(&mut c.epochs, 1..=50));
            });
            row(ui, t("Скорость обучения", "Learning rate"), t(
                "Размер шага, которым модель исправляет ошибки. Слишком большой — обучение «скачет», слишком маленький — идёт медленно.",
                "The step size of corrections. Too large = unstable training, too small = slow progress.",
            ), |ui| {
                ui.add(egui::Slider::new(&mut c.learning_rate, 1e-6..=1e-2).logarithmic(true).custom_formatter(|v, _| format!("{v:.1e}")));
            });
            row(ui, t("Размер пакета", "Batch size"), t(
                "Сколько примеров модель обрабатывает за раз. Больше — быстрее, но нужно больше памяти. Если не хватает памяти — уменьшите.",
                "How many examples are processed at once. Larger = faster but needs more memory. Lower it on out-of-memory errors.",
            ), |ui| {
                ui.add(egui::Slider::new(&mut c.batch_size, 1..=128).logarithmic(true));
            });
            row(ui, t("Накопление градиента", "Gradient accumulation"), t(
                "Позволяет «склеить» несколько маленьких пакетов в один большой без лишней памяти.",
                "Glues several small batches into one large one without extra memory.",
            ), |ui| {
                ui.add(egui::Slider::new(&mut c.grad_accum, 1..=32));
            });
        }
        match task {
            TaskKind::Chat | TaskKind::TextClassification => {
                row(ui, t("Макс. длина текста (токены)", "Max text length (tokens)"), t(
                    "Тексты длиннее будут обрезаны. Токен — примерно ¾ слова. Больше — больше памяти и времени.",
                    "Longer texts are cut. A token is about ¾ of a word. Larger = more memory and time.",
                ), |ui| {
                    ui.add(egui::Slider::new(&mut c.max_length, 64..=4096).logarithmic(true));
                });
            }
            TaskKind::ImageClassification => {
                row(ui, t("Размер картинок", "Image size"), t(
                    "До какого размера (в пикселях) уменьшаются картинки. Больше — детальнее, но медленнее.",
                    "Pictures are resized to this many pixels. Larger = more detail but slower.",
                ), |ui| {
                    ui.add(egui::Slider::new(&mut c.image_size, 96..=384).step_by(32.0));
                });
                row(ui, t("Аугментация", "Augmentation"), t(
                    "Случайно поворачивает, отражает и меняет яркость картинок — модель учится узнавать объекты в разных условиях.",
                    "Randomly flips, crops and changes brightness — the model learns to recognise objects in different conditions.",
                ), |ui| {
                    ui.checkbox(&mut c.augment, t("включить", "enable"));
                });
                row(ui, t("Учить только «голову»", "Train only the head"), t(
                    "Заморозить основную часть модели и учить только последний слой. В 5–10 раз быстрее, особенно без видеокарты.",
                    "Freeze the main part of the model and train only the last layer. 5–10× faster, especially without a GPU.",
                ), |ui| {
                    ui.checkbox(&mut c.freeze_backbone, t("быстрее", "faster"));
                });
            }
            TaskKind::Tabular => {}
        }
        if task == TaskKind::Chat {
            row(ui, t("Ранг LoRA", "LoRA rank"), t(
                "Размер обучаемых «насадок». Больше — модель запомнит больше нюансов, но нужно больше памяти и данных.",
                "Size of the trainable add-ons. Larger = more nuance, but more memory and data needed.",
            ), |ui| {
                let mut r = c.lora_r;
                if ui.add(egui::Slider::new(&mut r, 4..=128).logarithmic(true)).changed() {
                    c.lora_r = r;
                    c.lora_alpha = r * 2;
                }
            });
            row(ui, t("Сжатие 4-bit (QLoRA)", "4-bit compression (QLoRA)"), t(
                "Хранит модель в сжатом виде, экономя ~60% видеопамяти. Только для видеокарт NVIDIA.",
                "Keeps the model compressed, saving ~60% of GPU memory. NVIDIA GPUs only.",
            ), |ui| {
                ui.add_enabled(cuda, egui::Checkbox::new(&mut c.use_4bit, t("включить", "enable")))
                    .on_disabled_hover_text(t("Нужна видеокарта NVIDIA", "Requires an NVIDIA GPU"));
            });
        }
        if task != TaskKind::Tabular {
            row(ui, t("Устройство", "Device"), t(
                "«Авто» использует видеокарту, если она есть. Процессор — медленнее, но работает везде.",
                "“Auto” uses the GPU if available. CPU is slower but works everywhere.",
            ), |ui| {
                ui.horizontal(|ui| {
                    ui.selectable_value(&mut c.device, DevicePref::Auto, t("Авто", "Auto"));
                    ui.selectable_value(&mut c.device, DevicePref::Cpu, t("Только процессор", "CPU only"));
                });
            });
        }
        row(ui, t("Случайное зерно", "Random seed"), t(
            "Одинаковое число даёт одинаковый результат при повторном обучении на тех же данных.",
            "The same number gives the same result when retraining on the same data.",
        ), |ui| {
            ui.add(egui::DragValue::new(&mut c.seed));
        });
    });
    let _ = shared;
}
