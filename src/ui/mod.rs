//! All screens of the application.

pub mod home;
pub mod lesson;
pub mod settings_screen;
pub mod step_data;
pub mod step_model;
pub mod step_settings;
pub mod step_task;
pub mod step_test;
pub mod step_train;
pub mod widgets;
pub mod wizard;

use egui::{RichText, Ui};

use crate::app::Shared;
use crate::i18n::{self, t};
use crate::python_env::Profile;
use crate::tf;
use crate::theme::{self, ERR, OK, WARN};
use widgets::{notice, primary_button, small_muted};

/// The "Python environment" status chip in the top bar.
pub fn env_chip(ui: &mut Ui, shared: &mut Shared) {
    let (text, color) = if let Some(job) = shared.install.as_ref().filter(|j| j.is_running()) {
        (tf!("⏳ Установка {:.0}%", "⏳ Installing {:.0}%", job.progress * 100.0), WARN)
    } else if shared.env_checking() && !shared.env.checked {
        (t("⏳ Проверка среды…", "⏳ Checking…").to_string(), theme::INFO)
    } else if shared.env.python_path.is_some() {
        (t("✔ Python готов", "✔ Python ready").to_string(), OK)
    } else {
        (t("⬇ Python не установлен", "⬇ Python not installed").to_string(), theme::pal(ui).muted)
    };
    widgets::badge(ui, text, color).on_hover_ui(|ui| {
        ui.set_max_width(320.0);
        if let Some(p) = &shared.env.python_path {
            ui.label(format!("Python {} · {}", shared.env.python_version, p.display()));
            if let Some(torch) = &shared.env.torch {
                ui.label(format!("PyTorch {} · {}", torch.version, torch.device));
            }
            for profile in Profile::ALL {
                let ok = shared.env.has(profile);
                ui.label(format!("{} {}", if ok { "✔" } else { "○" }, profile.label()));
            }
        } else {
            ui.label(t(
                "Python и нужные библиотеки установятся автоматически перед первым обучением. Ничего делать вручную не нужно.",
                "Python and the required libraries are installed automatically before the first training. Nothing to do by hand.",
            ));
        }
    });
}

/// Explains what will be installed for the given task and runs the installer.
/// Returns `true` when everything is ready.
pub fn install_panel(ui: &mut Ui, shared: &mut Shared, profiles: &[Profile]) -> bool {
    let missing = shared.env.missing(profiles);
    let python_ready = shared.env.python_path.is_some();
    if python_ready && missing.is_empty() && !shared.installing() {
        return true;
    }
    widgets::card(ui, |ui| {
        if let Some(job) = shared.install.as_ref().filter(|j| j.is_running()) {
            widgets::title(ui, t("⬇ Устанавливаем компоненты", "⬇ Installing components"));
            ui.label(&job.step);
            let text = match job.download {
                Some((d, total)) if total > 0 => format!("{:.1} / {:.1} MB", d as f64 / 1e6, total as f64 / 1e6),
                _ => format!("{:.0}%", job.progress * 100.0),
            };
            widgets::progress(ui, job.progress, text);
            if let Some(line) = job.log.last() {
                small_muted(ui, line.chars().take(160).collect::<String>());
            }
            ui.horizontal(|ui| {
                if ui.button(t("Отменить", "Cancel")).clicked() {
                    job.cancel();
                }
                small_muted(
                    ui,
                    t(
                        "Можно продолжать работу — установка идёт в фоне.",
                        "You can keep working — it runs in the background.",
                    ),
                );
            });
            log_view(ui, "install_log", &job.log);
            return;
        }
        if shared.env_checking() && !shared.env.checked {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label(t("Проверяем Python-среду…", "Checking the Python environment…"));
            });
            return;
        }
        widgets::title(ui, t("Нужно докачать компоненты", "Some components need to be downloaded"));
        ui.label(t(
            "Для обучения ModelCraft использует Python-библиотеки. Программа скачает и настроит их сама — в отдельную папку, не затрагивая систему.",
            "ModelCraft uses Python libraries for training. It downloads and sets them up by itself — in a separate folder, without touching your system.",
        ));
        ui.add_space(4.0);
        let hw = shared.hardware.as_ref();
        let mut total = 0.0;
        if !python_ready && shared.settings.custom_python.trim().is_empty() {
            ui.label(tf!(
                "○ Python {} (~{})",
                "○ Python {} (~{})",
                crate::python_env::PYTHON_VERSION,
                i18n::gigabytes(0.05)
            ));
            total += 0.05;
        }
        for p in &missing {
            let gb = p.download_gb(hw);
            total += gb;
            ui.label(format!("○ {} (~{})", p.label(), i18n::gigabytes(gb)));
        }
        if let Some(hw) = hw
            && missing.contains(&Profile::Torch)
        {
            small_muted(
                ui,
                tf!("Версия PyTorch будет подобрана под: {}", "PyTorch build chosen for: {}", hw.accel.label()),
            );
        }
        let free = hw.map(|h| h.disk_free_gb).unwrap_or(f64::INFINITY);
        if free < total * 2.5 + 1.0 {
            notice(ui, WARN, "⚠", |ui| {
                ui.label(tf!(
                    "Мало места на диске: свободно {}, нужно около {}.",
                    "Low disk space: {} free, about {} needed.",
                    i18n::gigabytes(free),
                    i18n::gigabytes(total * 2.5)
                ));
            });
        }
        if let Some(Err(e)) = shared.install.as_ref().and_then(|j| j.result.as_ref()) {
            notice(ui, ERR, "✖", |ui| {
                ui.label(RichText::new(t("Установка не удалась", "Installation failed")).strong());
                ui.label(e.lines().next().unwrap_or(""));
                ui.collapsing(t("Подробности", "Details"), |ui| {
                    ui.label(RichText::new(e).monospace().small());
                });
            });
        }
        if let Some(err) = &shared.env.error {
            notice(ui, WARN, "⚠", |ui| {
                ui.label(t("Python-среда найдена, но не отвечает:", "Python environment found but not responding:"));
                ui.label(RichText::new(err).monospace().small());
            });
        }
        ui.add_space(6.0);
        ui.horizontal(|ui| {
            if primary_button(ui, &tf!("⬇ Установить (~{})", "⬇ Install (~{})", i18n::gigabytes(total))).clicked()
            {
                shared.start_install(missing.clone(), Vec::new());
            }
            if ui.button(t("↻ Проверить снова", "↻ Check again")).clicked() {
                shared.recheck_env();
            }
        });
    });
    false
}

/// A scrollable monospace log with a copy button.
pub fn log_view(ui: &mut Ui, id: &str, lines: &[String]) {
    ui.collapsing(t("Журнал", "Log"), |ui| {
        if ui.small_button(t("📋 Копировать", "📋 Copy")).clicked() {
            ui.ctx().copy_text(lines.join("\n"));
        }
        egui::ScrollArea::vertical().id_salt(id).max_height(220.0).stick_to_bottom(true).show(ui, |ui| {
            for line in lines.iter().rev().take(400).rev() {
                ui.add(egui::Label::new(RichText::new(line).monospace().small()).selectable(true));
            }
        });
    });
}

/// Opens a native file dialog. If the dialog is unavailable (e.g. no XDG
/// portal on a minimal Linux WM setup) the user is told to use drag & drop
/// or paste the path instead.
pub fn pick_path(shared: &mut Shared, folder: bool, filters: &[(&str, &[&str])]) -> Option<std::path::PathBuf> {
    let started = std::time::Instant::now();
    let mut dialog = rfd::FileDialog::new();
    for (name, exts) in filters {
        dialog = dialog.add_filter(*name, exts);
    }
    let result = if folder { dialog.pick_folder() } else { dialog.pick_file() };
    if result.is_none() && started.elapsed() < std::time::Duration::from_millis(250) {
        shared.toast(
            crate::app::ToastKind::Info,
            t(
                "Окно выбора файла недоступно в этой системе. Перетащите файл в окно программы или вставьте путь в поле.",
                "The file dialog is not available on this system. Drag the file into the window or paste its path into the field.",
            ),
        );
    }
    result
}

/// Centers content and limits its width for readability on wide screens.
pub fn content<R>(ui: &mut Ui, max_width: f32, add: impl FnOnce(&mut Ui) -> R) -> R {
    // Keep a gap on the right for the (floating) scroll bar when the window is narrow.
    const SCROLLBAR_GAP: f32 = 14.0;
    let avail = ui.available_width();
    let width = (avail - SCROLLBAR_GAP).min(max_width).max(0.0);
    let margin = ((avail - width - SCROLLBAR_GAP) / 2.0).max(0.0);
    ui.horizontal(|ui| {
        ui.add_space(margin);
        ui.vertical(|ui| {
            ui.set_width(width);
            add(ui)
        })
        .inner
    })
    .inner
}
