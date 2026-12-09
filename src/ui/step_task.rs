//! Step 1 — choose what the model should do.

use egui::{RichText, Ui};

use crate::app::Shared;
use crate::catalog::TaskKind;
use crate::i18n::t;
use crate::session::ProjectSession;
use crate::theme::pal;
use crate::ui::widgets::{self, small_muted};

pub fn show(ui: &mut Ui, s: &mut ProjectSession, shared: &mut Shared) {
    let (cols, width) = widgets::grid_columns(ui, 340.0, 2);
    let mut chosen = None;
    for row in TaskKind::ALL.chunks(cols) {
        ui.horizontal_top(|ui| {
            for task in row {
                let selected = s.project.task == Some(*task);
                let resp = widgets::choice_card(ui, ("task", *task), selected, width, |ui| {
                    ui.set_min_height(150.0);
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(task.icon()).size(30.0));
                        ui.vertical(|ui| {
                            widgets::title(ui, task.title());
                            if selected {
                                widgets::badge(ui, t("✔ выбрано", "✔ selected"), crate::theme::ACCENT);
                            }
                        });
                    });
                    ui.label(task.description());
                    ui.add_space(2.0);
                    ui.label(
                        RichText::new(format!("{} {}", t("Например:", "For example:"), task.examples()))
                            .small()
                            .color(pal(ui).muted),
                    );
                    small_muted(ui, format!("💻 {}", task.hardware_hint()));
                });
                if resp.clicked() {
                    chosen = Some(*task);
                }
            }
        });
    }
    if let Some(task) = chosen {
        let was = s.project.task;
        s.set_task(task, shared);
        if was.is_none() {
            // First choice: move on right away, beginners love momentum.
            s.go(crate::project::Step::Model);
        }
    }
}
