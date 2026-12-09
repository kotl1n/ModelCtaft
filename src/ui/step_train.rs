//! Step 5 — run the training and watch it live.

use egui::{Color32, RichText, Ui};
use egui_plot::{Legend, Line, Plot, PlotPoints};

use crate::app::Shared;
use crate::catalog::{Fit, TaskKind};
use crate::i18n::{self, t};
use crate::project::{RunStatus, Step};
use crate::session::ProjectSession;
use crate::tf;
use crate::theme::{ACCENT, ERR, INFO, OK, WARN};
use crate::training::{Curves, FailInfo, LogKind, Outcome, TrainRun};
use crate::ui::widgets::{self, card, metric_tile, small_muted, title};

pub fn show(ui: &mut Ui, s: &mut ProjectSession, shared: &mut Shared) {
    let task = s.task();
    let ready = crate::ui::install_panel(ui, shared, task.profiles());
    if !ready && !s.is_training() {
        return;
    }

    if !s.is_training() {
        start_card(ui, s, shared);
    }
    if s.run.is_some() {
        ui.add_space(8.0);
        live(ui, s, shared);
    } else {
        past_run(ui, s);
    }
    history(ui, s);
}

fn start_card(ui: &mut Ui, s: &mut ProjectSession, shared: &mut Shared) {
    let has_runs = !s.project.runs.is_empty();
    if let (Some(hw), Some(m)) = (&shared.hardware, shared.catalog.find(&s.project.model_id))
        && m.fit(hw) == Fit::NoMemory
    {
        widgets::notice(ui, WARN, "⚠", |ui| {
            ui.label(t(
                "Выбранная модель, скорее всего, не поместится в память. Можно попробовать, но лучше выбрать модель поменьше на шаге 2.",
                "The chosen model will most likely not fit in memory. You can try, but a smaller model (step 2) is better.",
            ));
        });
    }
    card(ui, |ui| {
        ui.vertical_centered(|ui| {
            ui.add_space(6.0);
            let label = if has_runs { t("🔁 Обучить заново", "🔁 Train again") } else { t("🚀 Начать обучение", "🚀 Start training") };
            if widgets::big_primary_button(ui, label).clicked() {
                s.start_training(shared);
            }
            ui.add_space(4.0);
            small_muted(ui, t(
                "Компьютер может шуметь и греться — это нормально. Окно можно свернуть: обучение продолжится.",
                "Your computer may get loud and warm — that's normal. You can minimise the window: training continues.",
            ));
            ui.add_space(4.0);
        });
    });
}

fn live(ui: &mut Ui, s: &mut ProjectSession, shared: &mut Shared) {
    let task = s.task();
    let Some(run) = &mut s.run else { return };
    let running = run.is_running();
    let saved = !running && run.output_dir.join("modelcraft.json").exists();
    let mut fix: Option<FailInfo> = None;
    let mut go_test = false;

    card(ui, |ui| {
        ui.horizontal(|ui| {
            if running {
                ui.spinner();
                ui.label(RichText::new(&run.stage_msg).strong());
            } else {
                let (text, color) = match &run.outcome {
                    Some(Outcome::Done { stopped: false, .. }) => {
                        (t("✔ Обучение завершено", "✔ Training finished"), OK)
                    }
                    Some(Outcome::Done { stopped: true, .. }) => {
                        (t("⏹ Обучение остановлено", "⏹ Training stopped"), WARN)
                    }
                    _ => (t("✖ Обучение прервалось", "✖ Training failed"), ERR),
                };
                ui.label(RichText::new(text).strong().color(color));
            }
        });
        if let Some((file, done, total)) = &run.download
            && running
        {
            let frac = if *total > 0 { *done as f32 / *total as f32 } else { 0.0 };
            widgets::progress(
                ui,
                frac,
                tf!(
                    "Скачивание {}: {:.0} / {:.0} МБ",
                    "Downloading {}: {:.0} / {:.0} MB",
                    file,
                    *done as f64 / 1e6,
                    *total as f64 / 1e6
                ),
            );
            small_muted(
                ui,
                t(
                    "Модель скачивается один раз и потом берётся из кэша.",
                    "The model is downloaded once and then reused from the cache.",
                ),
            );
        }
        if run.total > 0 {
            let pct = run.fraction() * 100.0;
            widgets::progress(ui, run.fraction(), format!("{pct:.0}%  ·  {} / {}", run.step, run.total));
        }
        ui.horizontal_wrapped(|ui| {
            small_muted(ui, tf!("Прошло: {}", "Elapsed: {}", i18n::duration(run.started.elapsed().as_secs_f64())));
            if let Some(eta) = run.eta
                && running
                && run.total > 0
            {
                small_muted(ui, tf!("· Осталось ≈ {}", "· Remaining ≈ {}", i18n::duration(eta)));
            }
            if let Some(e) = run.epoch {
                small_muted(ui, tf!("· Эпоха {:.1}", "· Epoch {:.1}", e));
            }
        });
        if running {
            ui.horizontal(|ui| {
                if !run.stop_requested() {
                    if ui
                        .button(t("⏹ Остановить и сохранить", "⏹ Stop and save"))
                        .on_hover_text(t(
                            "Модель закончит текущий шаг, сохранится, и её можно будет проверить.",
                            "The model finishes the current step and is saved so you can test it.",
                        ))
                        .clicked()
                    {
                        run.request_stop();
                    }
                } else {
                    ui.label(RichText::new(t("Останавливаемся…", "Stopping…")).color(WARN));
                    if widgets::danger_button(ui, t("Прервать сейчас", "Abort now")).clicked() {
                        run.kill();
                    }
                }
            });
        }
    });

    tiles(ui, run, task);
    charts(ui, &run.loss_points, &run.metrics);
    if let Some((level, text)) = run.interpretation() {
        let (icon, color) = widgets::level_style(level);
        widgets::notice(ui, color, icon, |ui| {
            ui.label(text);
        });
    }
    if !run.samples.is_empty() {
        ui.add_space(6.0);
        title(ui, t("Примеры ответов модели", "Sample answers"));
        card(ui, |ui| {
            small_muted(
                ui,
                t(
                    "Вопросы из проверочной части данных — модель их не видела. Маленькие модели могут уверенно выдумывать факты: чем больше примеров и крупнее модель, тем точнее ответы.",
                    "Questions from the held-out data — the model has not seen them. Small models may confidently make things up: more examples and a bigger model give more accurate answers.",
                ),
            );
            for sample in &run.samples {
                ui.separator();
                ui.label(sample);
            }
        });
    }

    match &run.outcome {
        Some(Outcome::Done { stopped: true, .. }) if !running && !saved => {
            widgets::notice(ui, WARN, "⏹", |ui| {
                ui.label(
                    RichText::new(t(
                        "Обучение остановлено до того, как модель успела чему-то научиться.",
                        "Training was stopped before the model learned anything.",
                    ))
                    .strong(),
                );
                ui.label(t(
                    "Запустите обучение снова, когда будете готовы.",
                    "Start training again when you are ready.",
                ));
            });
        }
        Some(Outcome::Done { metrics, stopped, .. }) if !running => {
            widgets::notice(ui, OK, "🎉", |ui| {
                ui.label(
                    RichText::new(if *stopped {
                        t("Обучение остановлено, модель сохранена.", "Training stopped, the model is saved.")
                    } else {
                        t("Готово! Модель обучена и сохранена.", "Done! The model is trained and saved.")
                    })
                    .strong(),
                );
                if let Some(text) = headline(metrics) {
                    ui.label(text);
                }
                if widgets::primary_button(ui, t("Проверить модель →", "Test the model →")).clicked()
                {
                    go_test = true;
                }
            });
        }
        Some(Outcome::Failed(f)) if !running => {
            let f = f.clone();
            widgets::notice(ui, ERR, "✖", |ui| {
                ui.label(RichText::new(&f.msg).strong());
                if let Some(h) = &f.hint {
                    ui.label(h);
                }
                ui.horizontal(|ui| {
                    let fixable = matches!(f.code.as_deref(), Some("oom" | "killed" | "crash" | "missing_package"));
                    if fixable {
                        let label = if f.code.as_deref() == Some("missing_package") {
                            tf!("⬇ Установить {}", "⬇ Install {}", f.package.clone().unwrap_or_default())
                        } else {
                            t("🔧 Исправить автоматически", "🔧 Fix automatically").to_string()
                        };
                        if widgets::primary_button(ui, &label).clicked() {
                            fix = Some(f.clone());
                        }
                    }
                    if let Some(d) = &f.detail
                        && ui.button(t("📋 Копировать подробности", "📋 Copy details")).clicked()
                    {
                        ui.ctx().copy_text(format!("{}\n\n{d}", f.msg));
                    }
                });
                if let Some(d) = &f.detail {
                    ui.collapsing(t("Технические подробности", "Technical details"), |ui| {
                        egui::ScrollArea::vertical().max_height(200.0).show(ui, |ui| {
                            ui.label(RichText::new(d).monospace().small());
                        });
                    });
                }
            });
        }
        _ => {}
    }

    let lines: Vec<String> = run
        .logs
        .iter()
        .map(|(kind, l)| match kind {
            LogKind::Stage => format!("▶ {l}"),
            LogKind::Warn => format!("⚠ {l}"),
            _ => l.clone(),
        })
        .collect();
    crate::ui::log_view(ui, "train_log", &lines);
    if ui.small_button(t("📂 Папка запуска", "📂 Run folder")).clicked() {
        let _ = open::that_detached(&run.run_dir);
    }

    if let Some(f) = fix {
        s.auto_fix(&f, shared);
    }
    if go_test {
        s.go(Step::Test);
    }
}

fn headline(metrics: &std::collections::BTreeMap<String, f64>) -> Option<String> {
    if let Some(acc) = metrics.get("accuracy") {
        let base = metrics
            .get("baseline_accuracy")
            .map(|b| tf!(" (наугад было бы {:.0}%)", " (guessing would give {:.0}%)", b * 100.0))
            .unwrap_or_default();
        return Some(tf!("Точность на проверке: {:.1}%{}", "Validation accuracy: {:.1}%{}", acc * 100.0, base));
    }
    if let Some(r2) = metrics.get("r2") {
        return Some(tf!("Качество прогноза (R²): {:.2} из 1", "Prediction quality (R²): {:.2} of 1", r2));
    }
    metrics.get("val_loss").map(|l| tf!("Ошибка на проверке: {:.3}", "Validation loss: {:.3}", l))
}

fn tiles(ui: &mut Ui, run: &TrainRun, task: TaskKind) {
    ui.add_space(6.0);
    ui.horizontal_wrapped(|ui| {
        if let Some(l) = run.loss {
            metric_tile(
                ui,
                t("Ошибка (обучение)", "Loss (training)"),
                &format!("{l:.3}"),
                Some(t("чем меньше, тем лучше", "lower is better")),
                ACCENT,
            );
        }
        if let Some(v) = run.last_metric("val_loss") {
            metric_tile(
                ui,
                t("Ошибка (проверка)", "Loss (validation)"),
                &format!("{v:.3}"),
                Some(t("на новых примерах", "on unseen examples")),
                INFO,
            );
        }
        if let Some(v) = run.last_metric("val_accuracy") {
            metric_tile(
                ui,
                t("Точность", "Accuracy"),
                &format!("{:.1}%", v * 100.0),
                Some(t("доля верных ответов", "share of correct answers")),
                OK,
            );
        }
        if let Some(v) = run.last_metric("val_f1") {
            metric_tile(
                ui,
                "F1",
                &format!("{v:.2}"),
                Some(t("баланс по всем категориям", "balance across categories")),
                OK,
            );
        }
        if let Some(v) = run.last_metric("val_r2") {
            metric_tile(
                ui,
                "R²",
                &format!("{v:.2}"),
                Some(t("1.0 — идеальный прогноз", "1.0 = perfect prediction")),
                OK,
            );
        }
        if let Some(v) = run.last_metric("val_mae") {
            metric_tile(
                ui,
                t("Средняя ошибка", "Mean error"),
                &format!("{v:.3}"),
                Some(t("в единицах целевого столбца", "in target units")),
                WARN,
            );
        }
        if let Some(v) = run.last_metric("val_perplexity")
            && task == TaskKind::Chat
        {
            metric_tile(
                ui,
                t("Перплексия", "Perplexity"),
                &format!("{v:.1}"),
                Some(t(
                    "насколько модель «удивлена» ответами; меньше — лучше",
                    "how “surprised” the model is; lower is better",
                )),
                INFO,
            );
        }
    });
}

/// Curves of an earlier run (after reopening a project there is no live run to show).
fn past_run(ui: &mut Ui, s: &mut ProjectSession) {
    let wanted = s.ui.chart_run.clone().or_else(|| s.project.runs.last().map(|r| r.id.clone()));
    let Some(record) = wanted.and_then(|id| s.project.runs.iter().find(|r| r.id == id)) else { return };
    if s.ui.curves.as_ref().is_none_or(|(id, _)| id != &record.id) {
        let run_dir = record.output_dir.parent().unwrap_or(&record.output_dir);
        s.ui.curves = Some((record.id.clone(), Curves::load(run_dir)));
    }
    let Some((_, curves)) = &s.ui.curves else { return };
    if curves.loss.len() < 2 && curves.metrics.is_empty() {
        return;
    }
    ui.add_space(10.0);
    let when = record.started.format("%d.%m %H:%M");
    let latest = s.project.runs.last().is_some_and(|r| r.id == record.id);
    title(
        ui,
        &if latest {
            tf!("Последний запуск · {}", "Latest run · {}", when)
        } else {
            tf!("Запуск {}", "Run {}", when)
        },
    );
    if let Some(h) = headline(&record.metrics) {
        small_muted(ui, &h);
    }
    charts(ui, &curves.loss, &curves.metrics);
}

fn charts(ui: &mut Ui, loss: &[[f64; 2]], metrics: &std::collections::BTreeMap<String, Vec<[f64; 2]>>) {
    let has_loss = loss.len() > 1 || metrics.get("val_loss").map(|v| !v.is_empty()).unwrap_or(false);
    let score_names: Vec<&String> =
        metrics.keys().filter(|k| matches!(k.as_str(), "val_accuracy" | "val_f1" | "val_r2")).collect();
    if !has_loss && score_names.is_empty() {
        return;
    }
    ui.add_space(6.0);
    card(ui, |ui| {
        let half = if has_loss && !score_names.is_empty() && ui.available_width() > 640.0 {
            ui.available_width() / 2.0 - 8.0
        } else {
            ui.available_width()
        };
        ui.horizontal_wrapped(|ui| {
            if has_loss {
                ui.vertical(|ui| {
                    ui.set_width(half);
                    ui.label(RichText::new(t("Ошибка модели", "Model loss")).strong());
                    Plot::new("loss_plot")
                        .height(200.0)
                        .legend(Legend::default())
                        .allow_scroll(false)
                        .allow_zoom(false)
                        .x_axis_label(t("шаг", "step"))
                        .show(ui, |plot| {
                            if loss.len() > 1 {
                                plot.line(
                                    Line::new(t("обучение", "training"), PlotPoints::from(loss.to_vec()))
                                        .color(ACCENT)
                                        .width(2.0),
                                );
                            }
                            if let Some(v) = metrics.get("val_loss") {
                                plot.line(
                                    Line::new(t("проверка", "validation"), PlotPoints::from(v.clone()))
                                        .color(INFO)
                                        .width(2.0),
                                );
                            }
                        });
                });
            }
            if !score_names.is_empty() {
                ui.vertical(|ui| {
                    ui.set_width(half);
                    ui.label(RichText::new(t("Качество на проверке", "Validation quality")).strong());
                    Plot::new("score_plot")
                        .height(200.0)
                        .legend(Legend::default())
                        .allow_scroll(false)
                        .allow_zoom(false)
                        .include_y(0.0)
                        .include_y(1.0)
                        .show(ui, |plot| {
                            let colors = [OK, Color32::from_rgb(236, 72, 153), WARN];
                            for (i, name) in score_names.iter().enumerate() {
                                let label = match name.as_str() {
                                    "val_accuracy" => t("точность", "accuracy"),
                                    "val_f1" => "F1",
                                    _ => "R²",
                                };
                                let pts = metrics[*name].clone();
                                plot.line(Line::new(label, PlotPoints::from(pts)).color(colors[i % 3]).width(2.0));
                            }
                        });
                });
            }
        });
    });
}

fn history(ui: &mut Ui, s: &mut ProjectSession) {
    let runs: Vec<_> = s.project.runs.iter().rev().cloned().collect();
    if runs.is_empty() {
        return;
    }
    ui.add_space(10.0);
    title(ui, t("История запусков", "Run history"));
    card(ui, |ui| {
        egui::Grid::new("runs").striped(true).num_columns(5).spacing([14.0, 6.0]).show(ui, |ui| {
            for r in runs.iter().take(10) {
                ui.label(r.started.format("%d.%m %H:%M").to_string());
                let color = match r.status {
                    RunStatus::Done => OK,
                    RunStatus::Stopped | RunStatus::Running => WARN,
                    RunStatus::Failed => ERR,
                };
                widgets::badge(ui, r.status.label(), color);
                ui.label(if r.duration_s > 0.0 { i18n::duration(r.duration_s) } else { "—".into() });
                ui.label(
                    headline(&r.metrics)
                        .unwrap_or_else(|| r.error.clone().unwrap_or_default())
                        .chars()
                        .take(70)
                        .collect::<String>(),
                );
                ui.horizontal(|ui| {
                    if r.has_model() && ui.small_button(t("Проверить", "Test")).clicked() {
                        s.selected_run = Some(r.id.clone());
                        s.go(Step::Test);
                    }
                    if ui.small_button("📈").on_hover_text(t("Показать графики", "Show charts")).clicked()
                    {
                        s.ui.chart_run = Some(r.id.clone());
                    }
                    if ui.small_button("📂").on_hover_text(t("Открыть папку", "Open folder")).clicked() {
                        let _ = open::that_detached(r.output_dir.parent().unwrap_or(&r.output_dir));
                    }
                });
                ui.end_row();
            }
        });
    });
}
