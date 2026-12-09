//! Step 3 — pick and check the training data.

use egui::{RichText, Ui};

use crate::app::Shared;
use crate::catalog::TaskKind;
use crate::dataset::{ChatLayout, DataFormat, DataReport};
use crate::i18n::{self, t};
use crate::project::ProblemKind;
use crate::session::ProjectSession;
use crate::tf;
use crate::theme::{self, ACCENT, ERR, INFO};
use crate::ui::widgets::{self, card, chip, help, small_muted, title};

pub fn show(ui: &mut Ui, s: &mut ProjectSession, shared: &mut Shared) {
    let task = s.task();
    format_help(ui, task);
    ui.add_space(8.0);
    source(ui, s, shared);
    ui.add_space(8.0);
    if s.ui.hf_open || s.fetch.is_some() {
        hf_panel(ui, s, shared);
        ui.add_space(8.0);
    }

    if s.inspecting() {
        card(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label(t("Читаем и проверяем данные…", "Reading and checking the data…"));
            });
        });
        return;
    }
    if let Some(err) = &s.report_error {
        widgets::notice(ui, ERR, "✖", |ui| {
            ui.label(RichText::new(t("Не удалось прочитать данные", "Could not read the data")).strong());
            ui.label(err);
        });
        return;
    }
    let Some(report) = s.report.take() else { return };
    let mut changed = false;
    let mut sheet_changed = false;

    card(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            chip(ui, format!("📄 {}", report.format.label()));
            chip(ui, i18n::count_examples(report.rows));
            if report.is_tabular() {
                chip(ui, tf!("{} столбцов", "{} columns", report.columns.len()));
            }
            if report.encoding != "UTF-8" {
                chip(ui, report.encoding);
            }
            if let Some(layout) = report.chat_layout
                && task == TaskKind::Chat
            {
                chip(ui, layout.label());
            }
            if report.text_chars > 0 {
                chip(ui, format!("{} KB", report.text_chars / 1024));
            }
        });
        if report.format == DataFormat::Excel && report.sheets.len() > 1 {
            ui.horizontal(|ui| {
                ui.label(t("Лист:", "Sheet:"));
                let current = if s.project.data.sheet.is_empty() {
                    report.sheets[0].clone()
                } else {
                    s.project.data.sheet.clone()
                };
                egui::ComboBox::from_id_salt("sheet").selected_text(&current).show_ui(ui, |ui| {
                    for sheet in &report.sheets {
                        if ui.selectable_label(*sheet == current, sheet).clicked() && *sheet != current {
                            s.project.data.sheet = sheet.clone();
                            sheet_changed = true;
                        }
                    }
                });
            });
        }
        mapping(ui, s, &report, task, &mut changed);
    });

    if sheet_changed {
        // Another Excel sheet = other columns: read the file again.
        s.project.data.target_col.clear();
        s.project.data.text_col.clear();
        s.project.data.label_col.clear();
        s.project.data.ignored_cols.clear();
        s.project.touch_and_save();
        s.inspect_data(shared);
        return;
    }
    if changed {
        s.report = Some(report);
        s.revalidate();
        s.project.touch_and_save();
        return;
    }

    ui.add_space(8.0);
    title(ui, t("Проверка данных", "Data check"));
    card(ui, |ui| widgets::issues(ui, &s.issues));

    distribution(ui, s, &report, task);
    if !report.sample_images.is_empty() {
        thumbnails(ui, &report);
    }
    if report.is_tabular() || report.format == DataFormat::PlainText || report.format == DataFormat::TextFolder {
        preview(ui, &report);
    }

    if !(task == TaskKind::ImageClassification && report.has_val_split) {
        ui.add_space(8.0);
        card(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(t("Отложить для проверки:", "Hold out for checking:"));
                let mut pct = s.project.data.val_split * 100.0;
                if ui.add(egui::Slider::new(&mut pct, 5.0..=40.0).step_by(5.0).suffix("%")).changed() {
                    s.project.data.val_split = pct / 100.0;
                    s.project.touch_and_save();
                }
                help(ui, t(
                    "Эту часть примеров модель не увидит при обучении. На ней ModelCraft честно проверит, насколько хорошо модель справляется с новыми данными.",
                    "The model never sees this part during training. ModelCraft uses it to honestly check how well the model handles new data.",
                ));
            });
            let val = (report.rows as f32 * s.project.data.val_split).round() as u64;
            small_muted(
                ui,
                tf!(
                    "≈ {} на обучение, {} на проверку",
                    "≈ {} for training, {} for checking",
                    i18n::count_examples(report.rows.saturating_sub(val)),
                    i18n::count_examples(val)
                ),
            );
        });
    }
    s.report = Some(report);
}

fn format_help(ui: &mut Ui, task: TaskKind) {
    let (text, example) = match task {
        TaskKind::Chat => (
            t(
                "Таблица (CSV/Excel) с двумя столбцами — вопрос и ответ, — или JSONL с диалогами. Можно просто текстовый файл: модель переймёт его стиль.",
                "A table (CSV/Excel) with two columns — question and answer — or JSONL with conversations. A plain text file works too: the model adopts its style.",
            ),
            t(
                "вопрос,ответ\nВо сколько вы открываетесь?,Мы работаем с 8:00 до 23:00.\nЕсть доставка?,\"Да, бесплатно от 700 руб.\"",
                "question,answer\nWhen do you open?,We are open 8 am – 11 pm.\nDo you deliver?,\"Yes, free over $10.\"",
            ),
        ),
        TaskKind::TextClassification => (
            t(
                "Таблица: в одном столбце текст, в другом — его категория.",
                "A table: one column with text, another with its category.",
            ),
            t(
                "текст,категория\nТовар пришёл разбитым,жалоба\nСпасибо, всё отлично!,благодарность",
                "text,category\nThe item arrived broken,complaint\nThanks, all great!,praise",
            ),
        ),
        TaskKind::ImageClassification => (
            t(
                "Папка, внутри которой по папке на каждую категорию. Название папки = название категории.",
                "A folder with one sub-folder per category. Folder name = category name.",
            ),
            t(
                "мои_фото/\n  кошки/   001.jpg 002.jpg …\n  собаки/  001.jpg 002.jpg …",
                "my_photos/\n  cats/  001.jpg 002.jpg …\n  dogs/  001.jpg 002.jpg …",
            ),
        ),
        TaskKind::Tabular => (
            t(
                "Таблица Excel или CSV: строки — примеры, столбцы — признаки. Один столбец — то, что нужно предсказывать.",
                "An Excel or CSV table: rows are examples, columns are features. One column is what to predict.",
            ),
            t(
                "площадь,комнат,район,цена\n54,2,центр,9.5\n38,1,север,5.2",
                "area,rooms,district,price\n54,2,center,9.5\n38,1,north,5.2",
            ),
        ),
    };
    let p = theme::pal(ui);
    widgets::card_frame(ui).fill(p.soft_accent).show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.horizontal_top(|ui| {
            ui.label(RichText::new("💡").size(20.0));
            ui.vertical(|ui| {
                ui.label(RichText::new(t("Какие данные нужны", "What data is needed")).strong());
                ui.label(text);
                ui.label(RichText::new(example).monospace().small());
            });
        });
    });
}

fn source(ui: &mut Ui, s: &mut ProjectSession, shared: &mut Shared) {
    let task = s.task();
    let hovering_files = ui.ctx().input(|i| !i.raw.hovered_files.is_empty());
    let p = theme::pal(ui);
    let frame = widgets::card_frame(ui).stroke(egui::Stroke::new(
        if hovering_files { 2.5 } else { 1.5 },
        if hovering_files { ACCENT } else { p.card_stroke },
    ));
    frame.show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.vertical_centered(|ui| {
            ui.label(RichText::new(if hovering_files { "📥" } else { "📂" }).size(28.0));
            ui.label(
                RichText::new(if task == TaskKind::ImageClassification {
                    t("Перетащите сюда папку с картинками", "Drop a folder with pictures here")
                } else {
                    t("Перетащите сюда файл с данными", "Drop your data file here")
                })
                .strong(),
            );
            small_muted(ui, t("или", "or"));
            ui.horizontal(|ui| {
                // Center the button row.
                let w = 660.0f32.min(ui.available_width());
                ui.add_space(((ui.available_width() - w) / 2.0).max(0.0));
                let wants_folder = task == TaskKind::ImageClassification;
                if !wants_folder && ui.button(t("📄 Выбрать файл…", "📄 Choose file…")).clicked() {
                    let filters: &[(&str, &[&str])] = &[
                        (
                            t("Данные", "Data"),
                            &["csv", "tsv", "txt", "xlsx", "xls", "xlsm", "ods", "json", "jsonl", "md"],
                        ),
                        (t("Все файлы", "All files"), &["*"]),
                    ];
                    if let Some(path) = crate::ui::pick_path(shared, false, filters) {
                        s.set_data_path(path, shared);
                    }
                }
                if (wants_folder || task == TaskKind::Chat)
                    && ui.button(t("📁 Выбрать папку…", "📁 Choose folder…")).clicked()
                    && let Some(path) = crate::ui::pick_path(shared, true, &[])
                {
                    s.set_data_path(path, shared);
                }
                if widgets::primary_button(ui, t("✨ Взять пример", "✨ Use an example"))
                    .on_hover_text(t(
                        "Создать небольшой готовый набор данных, чтобы попробовать весь процесс",
                        "Create a small ready-made dataset to try the whole process",
                    ))
                    .clicked()
                {
                    s.use_demo(shared);
                }
                if ui
                    .selectable_label(s.ui.hf_open, t("🌐 С Hugging Face", "🌐 From Hugging Face"))
                    .on_hover_text(t(
                        "Скачать готовый открытый набор данных из каталога huggingface.co",
                        "Download a ready open dataset from the huggingface.co catalog",
                    ))
                    .clicked()
                {
                    s.ui.hf_open = !s.ui.hf_open;
                }
            });
        });
        ui.add_space(6.0);
        let mut path = s.project.data.path.clone();
        ui.horizontal(|ui| {
            ui.label(t("Путь:", "Path:"));
            let resp = ui.add(
                egui::TextEdit::singleline(&mut path)
                    .hint_text(t(
                        "или вставьте путь к файлу / папке и нажмите Enter",
                        "or paste a path to a file / folder and press Enter",
                    ))
                    .desired_width(ui.available_width() - 40.0),
            );
            if ui.button("↻").on_hover_text(t("Перечитать", "Re-read")).clicked() && !path.trim().is_empty()
            {
                s.inspect_data(shared);
            }
            if resp.lost_focus() && path.trim() != s.project.data.path {
                let cleaned = path.trim().trim_matches('"').trim_start_matches("file://").to_string();
                if !cleaned.is_empty() {
                    s.set_data_path(cleaned.into(), shared);
                }
            }
        });
    });
}

/// Ready datasets that are small, open and convert cleanly: (id, Russian note, English note).
fn hf_suggestions(task: TaskKind) -> &'static [(&'static str, &'static str, &'static str)] {
    match task {
        TaskKind::Tabular => &[
            (
                "scikit-learn/iris",
                "вид ириса по размерам цветка · 150 строк",
                "iris species from flower sizes · 150 rows",
            ),
            (
                "scikit-learn/adult-census-income",
                "доход выше 50 тыс. $ по данным переписи · 32 тыс. строк",
                "income above $50K from census data · 32K rows",
            ),
        ],
        TaskKind::TextClassification => &[
            (
                "ai-forever/kinopoisk-sentiment-classification",
                "отзывы «Кинопоиска»: хороший / нейтральный / плохой · RU",
                "Kinopoisk film reviews: good / neutral / bad · RU",
            ),
            (
                "dair-ai/emotion",
                "эмоция короткого сообщения, 6 классов · EN",
                "emotion of a short message, 6 classes · EN",
            ),
            ("stanfordnlp/imdb", "отзывы о фильмах IMDb: + / − · EN", "IMDb film reviews: + / − · EN"),
        ],
        TaskKind::ImageClassification => &[
            ("ylecun/mnist", "рукописные цифры 0–9", "handwritten digits 0–9"),
            ("zalando-datasets/fashion_mnist", "10 видов одежды, чёрно-белые", "10 kinds of clothing, greyscale"),
            ("uoft-cs/cifar10", "самолёты, кошки, корабли… — 10 классов", "planes, cats, ships… — 10 classes"),
        ],
        TaskKind::Chat => &[
            ("IlyaGusev/ru_turbo_saiga", "диалоги с ассистентом · RU", "assistant conversations · RU"),
            (
                "HuggingFaceH4/no_robots",
                "инструкции и ответы, написанные людьми · EN",
                "human-written instructions and answers · EN",
            ),
            ("databricks/databricks-dolly-15k", "вопрос — ответ · EN", "question — answer · EN"),
        ],
    }
}

fn hf_browse_url(task: TaskKind) -> &'static str {
    match task {
        TaskKind::Tabular => "https://huggingface.co/datasets?modality=modality:tabular&sort=trending",
        TaskKind::TextClassification => {
            "https://huggingface.co/datasets?task_categories=task_categories:text-classification&sort=trending"
        }
        TaskKind::ImageClassification => {
            "https://huggingface.co/datasets?task_categories=task_categories:image-classification&sort=trending"
        }
        TaskKind::Chat => {
            "https://huggingface.co/datasets?task_categories=task_categories:text-generation&sort=trending"
        }
    }
}

fn default_max_rows(task: TaskKind) -> u32 {
    match task {
        TaskKind::Tabular => 20_000,
        TaskKind::TextClassification => 5_000,
        TaskKind::ImageClassification | TaskKind::Chat => 2_000,
    }
}

/// "Download from Hugging Face": pick a ready dataset or enter any id, then it is saved
/// as an ordinary file in the project and checked like a file picked by hand.
fn hf_panel(ui: &mut Ui, s: &mut ProjectSession, shared: &mut Shared) {
    let task = s.task();
    if s.ui.hf_max_rows == 0 {
        s.ui.hf_max_rows = default_max_rows(task);
    }
    card(ui, |ui| {
        ui.horizontal(|ui| {
            ui.label(RichText::new(t("🌐 Набор данных с Hugging Face", "🌐 Dataset from Hugging Face")).strong());
            help(ui, t(
                "Hugging Face — крупнейший открытый каталог моделей и наборов данных. ModelCraft скачает набор, сохранит его обычным файлом в папке проекта и сразу проверит.",
                "Hugging Face is the largest open catalog of models and datasets. ModelCraft downloads the dataset, saves it as an ordinary file in the project folder and checks it right away.",
            ));
        });
        ui.add_space(4.0);

        // The download runs in Python and needs the `datasets` package.
        let has_datasets =
            shared.env.has(crate::python_env::Profile::Base) && shared.env.packages.contains_key("datasets");
        if !has_datasets {
            if shared.installing() || shared.env_checking() || !shared.env.checked {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label(t("Готовим Python…", "Preparing Python…"));
                });
            } else {
                widgets::notice(ui, INFO, "ℹ", |ui| {
                    ui.label(t(
                        "Для загрузки нужен Python-пакет datasets (≈ 50 МБ). Он установится один раз.",
                        "Downloading needs the Python package “datasets” (≈ 50 MB). It is installed once.",
                    ));
                    if widgets::primary_button(ui, t("⬇ Установить", "⬇ Install")).clicked() {
                        shared.start_install(vec![crate::python_env::Profile::Base], vec!["datasets".into()]);
                    }
                });
            }
            return;
        }

        let running = s.fetch.as_ref().is_some_and(|f| f.is_running());
        small_muted(ui, t("Готовые наборы для этой задачи:", "Ready datasets for this task:"));
        for (id, ru, en) in hf_suggestions(task) {
            ui.horizontal(|ui| {
                if ui.add_enabled(!running, egui::Button::new(*id).small()).clicked() {
                    s.ui.hf_repo = (*id).to_string();
                    s.ui.hf_config.clear();
                    s.ui.hf_split.clear();
                }
                small_muted(ui, if i18n::is_ru() { *ru } else { *en });
            });
        }
        ui.add_space(6.0);
        ui.horizontal(|ui| {
            ui.label(t("Набор:", "Dataset:"));
            ui.add_enabled(
                !running,
                egui::TextEdit::singleline(&mut s.ui.hf_repo)
                    .hint_text(t("автор/набор или ссылка на страницу", "author/dataset or a page link"))
                    .desired_width((ui.available_width() - 250.0).max(180.0)),
            );
            let ready = !s.ui.hf_repo.trim().is_empty() && !running;
            if ui.add_enabled(ready, egui::Button::new(t("⬇ Скачать", "⬇ Download"))).clicked() {
                let (repo, config, split, max) =
                    (s.ui.hf_repo.clone(), s.ui.hf_config.clone(), s.ui.hf_split.clone(), s.ui.hf_max_rows);
                s.start_fetch(&repo, &config, &split, max, shared);
            }
            if ui.button(t("🔎 Найти ещё", "🔎 Find more")).on_hover_text(hf_browse_url(task)).clicked() {
                let _ = open::that_detached(hf_browse_url(task));
            }
        });
        let mut cancel = false;
        let mut install: Option<String> = None;
        if let Some(job) = &s.fetch {
            ui.add_space(6.0);
            match &job.result {
                None => {
                    ui.horizontal(|ui| {
                        ui.spinner();
                        ui.label(&job.status);
                        if ui.button(t("Отмена", "Cancel")).clicked() {
                            cancel = true;
                        }
                    });
                    if let Some(p) = job.progress {
                        widgets::progress(ui, p, format!("{:.0}%", p * 100.0));
                    }
                }
                Some(Err(f)) if f.code.as_deref() == Some("cancelled") => {
                    small_muted(ui, &f.msg);
                }
                Some(Err(f)) => {
                    widgets::notice(ui, ERR, "✖", |ui| {
                        ui.label(&f.msg);
                        if let Some(h) = &f.hint {
                            small_muted(ui, h);
                        }
                        if let Some(pkg) = &f.package
                            && widgets::primary_button(ui, &tf!("⬇ Установить {}", "⬇ Install {}", pkg)).clicked()
                        {
                            install = Some(pkg.clone());
                        }
                    });
                }
                Some(Ok(_)) => {}
            }
        }
        if cancel && let Some(job) = &mut s.fetch {
            job.cancel();
        }
        if let Some(pkg) = install {
            shared.start_install(vec![crate::python_env::Profile::Base], vec![pkg]);
            s.fetch = None;
        }
        ui.collapsing(t("Дополнительно", "More options"), |ui| {
            egui::Grid::new("hf_opts").num_columns(2).spacing([12.0, 6.0]).show(ui, |ui| {
                ui.label(t("Не больше примеров:", "At most examples:"));
                ui.horizontal(|ui| {
                    ui.add(egui::DragValue::new(&mut s.ui.hf_max_rows).range(100..=500_000).speed(50));
                    help(ui, t(
                        "Большие наборы обрезаются до этого числа случайных примеров: так обучение не растянется на часы.",
                        "Large datasets are cut down to this many random examples, so training does not take hours.",
                    ));
                });
                ui.end_row();
                ui.label(t("Вариант (config):", "Subset (config):"));
                ui.add(egui::TextEdit::singleline(&mut s.ui.hf_config).hint_text(t("по умолчанию", "default")));
                ui.end_row();
                ui.label(t("Часть (split):", "Split:"));
                ui.add(egui::TextEdit::singleline(&mut s.ui.hf_split).hint_text("train"));
                ui.end_row();
            });
        });
    });
}

fn column_combo(
    ui: &mut Ui,
    id: &str,
    label: &str,
    tip: &str,
    value: &mut String,
    columns: &[String],
    changed: &mut bool,
) {
    ui.horizontal(|ui| {
        ui.label(label);
        help(ui, tip);
    });
    egui::ComboBox::from_id_salt(id)
        .selected_text(if value.is_empty() { t("— выберите —", "— choose —") } else { value.as_str() })
        .width(260.0)
        .show_ui(ui, |ui| {
            for c in columns {
                if ui.selectable_label(value == c, c).clicked() && value != c {
                    *value = c.clone();
                    *changed = true;
                }
            }
        });
    ui.end_row();
}

fn mapping(ui: &mut Ui, s: &mut ProjectSession, report: &DataReport, task: TaskKind, changed: &mut bool) {
    let d = &mut s.project.data;
    let cols = &report.columns;
    match task {
        TaskKind::TextClassification => {
            egui::Grid::new("map").num_columns(2).spacing([16.0, 8.0]).show(ui, |ui| {
                column_combo(
                    ui,
                    "text_col",
                    t("Столбец с текстом", "Text column"),
                    t("Что модель будет читать.", "What the model reads."),
                    &mut d.text_col,
                    cols,
                    changed,
                );
                column_combo(
                    ui,
                    "label_col",
                    t("Столбец с категорией", "Category column"),
                    t(
                        "Правильный ответ для каждого текста — то, чему учится модель.",
                        "The correct answer for each text — what the model learns.",
                    ),
                    &mut d.label_col,
                    cols,
                    changed,
                );
            });
        }
        TaskKind::Chat => match report.chat_layout {
            Some(ChatLayout::Columns) => {
                egui::Grid::new("map").num_columns(2).spacing([16.0, 8.0]).show(ui, |ui| {
                    column_combo(
                        ui,
                        "prompt_col",
                        t("Вопрос / запрос", "Question / prompt"),
                        t("Что пишет пользователь.", "What the user writes."),
                        &mut d.prompt_col,
                        cols,
                        changed,
                    );
                    column_combo(
                        ui,
                        "response_col",
                        t("Ответ", "Answer"),
                        t("Как должна отвечать модель.", "How the model should answer."),
                        &mut d.response_col,
                        cols,
                        changed,
                    );
                });
                system_prompt(ui, d, changed);
            }
            Some(ChatLayout::PlainText) => {
                small_muted(
                    ui,
                    t(
                        "Модель будет учиться продолжать тексты в таком же стиле. Для бота «вопрос → ответ» лучше подготовить таблицу.",
                        "The model learns to continue texts in this style. For a question → answer bot, a table works better.",
                    ),
                );
            }
            _ => system_prompt(ui, d, changed),
        },
        TaskKind::Tabular => {
            egui::Grid::new("map").num_columns(2).spacing([16.0, 8.0]).show(ui, |ui| {
                column_combo(
                    ui,
                    "target_col",
                    t("Что предсказывать", "What to predict"),
                    t("Столбец с ответом. Остальные столбцы — подсказки, по которым модель делает прогноз.", "The answer column. Other columns are the clues the model uses."),
                    &mut d.target_col,
                    cols,
                    changed,
                );
                ui.horizontal(|ui| {
                    ui.label(t("Тип прогноза", "Prediction type"));
                    help(ui, t("Категория — выбор из вариантов (да/нет, класс). Число — любое значение (цена, температура).", "Category — one of several options (yes/no, class). Number — any value (price, temperature)."));
                });
                ui.horizontal(|ui| {
                    let detected = report.infer_problem(&d.target_col);
                    let auto_label = match detected {
                        ProblemKind::Regression => t("Авто (число)", "Auto (number)"),
                        _ => t("Авто (категория)", "Auto (category)"),
                    };
                    for (v, label) in [
                        (ProblemKind::Auto, auto_label),
                        (ProblemKind::Classification, t("Категория", "Category")),
                        (ProblemKind::Regression, t("Число", "Number")),
                    ] {
                        if ui.selectable_label(d.problem == v, label).clicked() && d.problem != v {
                            d.problem = v;
                            *changed = true;
                        }
                    }
                });
                ui.end_row();
            });
            ui.collapsing(
                tf!(
                    "Столбцы-подсказки ({})",
                    "Feature columns ({})",
                    cols.len().saturating_sub(1 + d.ignored_cols.len())
                ),
                |ui| {
                    small_muted(
                        ui,
                        t(
                            "Снимите галочку со столбцов, которые не должны влиять на прогноз (номера, ID, имена).",
                            "Uncheck columns that should not affect the prediction (numbers, IDs, names).",
                        ),
                    );
                    ui.horizontal_wrapped(|ui| {
                        for c in cols.iter().filter(|c| **c != d.target_col) {
                            let mut used = !d.ignored_cols.contains(c);
                            if ui.checkbox(&mut used, c).changed() {
                                if used {
                                    d.ignored_cols.retain(|x| x != c);
                                } else {
                                    d.ignored_cols.push(c.clone());
                                }
                                *changed = true;
                            }
                        }
                    });
                },
            );
        }
        TaskKind::ImageClassification => {}
    }
}

fn system_prompt(ui: &mut Ui, d: &mut crate::project::DataConfig, changed: &mut bool) {
    ui.horizontal(|ui| {
        ui.label(t("Роль ассистента (необязательно)", "Assistant role (optional)"));
        help(ui, t(
            "Короткое описание, кем является бот. Например: «Ты — вежливый помощник кофейни „Лунный кофе“». Добавляется к каждому диалогу.",
            "A short description of who the bot is, e.g. “You are a polite assistant of Moon Coffee”. Added to every conversation.",
        ));
    });
    if ui
        .add(
            egui::TextEdit::multiline(&mut d.system_prompt)
                .desired_rows(2)
                .desired_width(f32::INFINITY)
                .hint_text(t("Ты — дружелюбный помощник…", "You are a friendly assistant…")),
        )
        .lost_focus()
    {
        *changed = true;
    }
}

fn distribution(ui: &mut Ui, s: &ProjectSession, report: &DataReport, task: TaskKind) {
    let classes: Vec<(String, u64)> = match task {
        TaskKind::TextClassification => report.value_counts(&s.project.data.label_col),
        TaskKind::ImageClassification => report.image_classes.clone(),
        TaskKind::Tabular => {
            let problem = match s.project.data.problem {
                ProblemKind::Auto => report.infer_problem(&s.project.data.target_col),
                p => p,
            };
            if problem == ProblemKind::Classification {
                report.value_counts(&s.project.data.target_col)
            } else {
                Vec::new()
            }
        }
        TaskKind::Chat => Vec::new(),
    };
    if classes.len() < 2 || classes.len() > 60 {
        return;
    }
    ui.add_space(8.0);
    title(ui, t("Сколько примеров в каждой категории", "Examples per category"));
    card(ui, |ui| {
        let max = classes.iter().map(|c| c.1).max().unwrap_or(1).max(1);
        let colors = [ACCENT, INFO, theme::OK, theme::WARN, theme::GOLD, egui::Color32::from_rgb(236, 72, 153)];
        for (i, (name, n)) in classes.iter().take(20).enumerate() {
            widgets::bar(ui, name, *n as f32 / max as f32, &n.to_string(), colors[i % colors.len()], 160.0);
        }
        if classes.len() > 20 {
            small_muted(ui, tf!("…и ещё {} категорий", "…and {} more categories", classes.len() - 20));
        }
    });
}

fn thumbnails(ui: &mut Ui, report: &DataReport) {
    ui.add_space(8.0);
    title(ui, t("Примеры картинок", "Sample pictures"));
    card(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            for (class, path) in report.sample_images.iter().take(12) {
                ui.vertical(|ui| {
                    ui.add(
                        egui::Image::new(format!("file://{}", path.display()))
                            .fit_to_exact_size(egui::vec2(96.0, 96.0))
                            .maintain_aspect_ratio(true)
                            .corner_radius(8),
                    );
                    ui.add(egui::Label::new(RichText::new(class).small()).truncate());
                });
            }
        });
    });
}

fn preview(ui: &mut Ui, report: &DataReport) {
    ui.add_space(8.0);
    title(ui, t("Первые строки", "First rows"));
    card(ui, |ui| {
        // Few columns (e.g. question/answer) share the full width; many scroll sideways.
        let n = report.columns.len().max(1) as f32;
        let width = ((ui.available_width() - 12.0 * (n - 1.0)) / n).clamp(110.0, 480.0);
        let cell = |ui: &mut Ui, text: RichText| {
            ui.allocate_ui_with_layout(
                egui::vec2(width, 20.0),
                egui::Layout::left_to_right(egui::Align::Center),
                |ui| {
                    ui.set_width(width);
                    ui.add(egui::Label::new(text).truncate())
                },
            )
            .inner
        };
        egui::ScrollArea::horizontal().id_salt("preview").show(ui, |ui| {
            egui::Grid::new("preview_grid").striped(true).spacing([12.0, 4.0]).show(ui, |ui| {
                for c in &report.columns {
                    cell(ui, RichText::new(c).strong());
                }
                ui.end_row();
                for row in report.table.iter().take(8) {
                    for i in 0..report.columns.len() {
                        let v = row.get(i).map(|s| s.replace('\n', " ")).unwrap_or_default();
                        cell(ui, RichText::new(v)).on_hover_text(row.get(i).cloned().unwrap_or_default());
                    }
                    ui.end_row();
                }
            });
        });
    });
}
