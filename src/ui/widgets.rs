//! Reusable building blocks: cards, badges, help tips, bars, tiles.

use egui::{
    Align, Color32, CornerRadius, Frame, Layout, Margin, Response, RichText, Sense, Stroke, Ui, UiBuilder, Vec2,
};

use crate::dataset::{Issue, Level};
use crate::theme::{self, ACCENT, ERR, INFO, OK, WARN, pal};

pub fn card_frame(ui: &Ui) -> Frame {
    let p = pal(ui);
    Frame::new()
        .fill(p.card)
        .stroke(Stroke::new(1.0, p.card_stroke))
        .corner_radius(CornerRadius::same(12))
        .inner_margin(Margin::same(16))
}

/// A plain content card that takes the full available width.
pub fn card<R>(ui: &mut Ui, add: impl FnOnce(&mut Ui) -> R) -> R {
    card_frame(ui)
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            add(ui)
        })
        .inner
}

/// A card that can be clicked as a whole (task / model / preset choices).
pub fn choice_card(
    ui: &mut Ui,
    id: impl std::hash::Hash + std::fmt::Debug,
    selected: bool,
    width: f32,
    add: impl FnOnce(&mut Ui),
) -> Response {
    let p = pal(ui);
    // Cards are placed in rows, but their content always flows top-down.
    let builder = UiBuilder::new().id_salt(id).sense(Sense::click()).layout(egui::Layout::top_down(egui::Align::Min));
    ui.scope_builder(builder, |ui| {
        let hovered = ui.response().contains_pointer();
        let (fill, stroke) = if selected {
            (p.soft_accent, Stroke::new(2.0, ACCENT))
        } else if hovered {
            (p.card_hover, Stroke::new(1.0, ACCENT))
        } else {
            (p.card, Stroke::new(1.0, p.card_stroke))
        };
        Frame::new()
            .fill(fill)
            .stroke(stroke)
            .corner_radius(CornerRadius::same(12))
            .inner_margin(Margin::same(14))
            .show(ui, |ui| {
                ui.set_width(width - 28.0);
                add(ui);
            });
    })
    .response
    .on_hover_cursor(egui::CursorIcon::PointingHand)
}

pub fn badge(ui: &mut Ui, text: impl Into<String>, color: Color32) -> Response {
    let text = text.into();
    Frame::new()
        .fill(color.gamma_multiply(0.16))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::symmetric(8, 2))
        .show(ui, |ui| ui.label(RichText::new(text).color(crate::theme::text_tone(ui, color)).small()))
        .response
}

pub fn chip(ui: &mut Ui, text: impl Into<String>) -> Response {
    let p = pal(ui);
    // Laid out as one unbreakable piece, so wrapping rows move a whole chip to the next line.
    let galley = egui::WidgetText::from(RichText::new(text.into()).small()).into_galley(
        ui,
        Some(egui::TextWrapMode::Extend),
        f32::INFINITY,
        egui::TextStyle::Body,
    );
    let pad = Vec2::new(8.0, 2.0);
    let (rect, response) = ui.allocate_exact_size(galley.size() + 2.0 * pad, Sense::hover());
    if ui.is_rect_visible(rect) {
        ui.painter().rect_filled(rect, CornerRadius::same(10), p.track);
        ui.painter().galley(rect.min + pad, galley, ui.visuals().text_color());
    }
    response
}

/// Small "?" with an explanation in plain language on hover.
pub fn help(ui: &mut Ui, text: &str) -> Response {
    let p = pal(ui);
    ui.label(RichText::new(" ? ").small().strong().color(p.muted).background_color(p.track)).on_hover_ui(|ui| {
        ui.set_max_width(340.0);
        ui.label(text);
    })
}

pub fn title(ui: &mut Ui, text: &str) {
    ui.label(RichText::new(text).text_style(theme::title_font()).strong());
}

pub fn muted(ui: &mut Ui, text: impl Into<String>) -> Response {
    let c = pal(ui).muted;
    ui.label(RichText::new(text.into()).color(c))
}

pub fn small_muted(ui: &mut Ui, text: impl Into<String>) -> Response {
    let c = pal(ui).muted;
    ui.label(RichText::new(text.into()).small().color(c))
}

/// Accent-filled primary button.
pub fn primary_button(ui: &mut Ui, text: &str) -> Response {
    ui.add(
        egui::Button::new(RichText::new(text).color(Color32::WHITE).strong())
            .fill(ACCENT)
            .corner_radius(CornerRadius::same(10))
            .min_size(Vec2::new(0.0, 34.0)),
    )
}

pub fn big_primary_button(ui: &mut Ui, text: &str) -> Response {
    ui.add(
        egui::Button::new(RichText::new(text).color(Color32::WHITE).strong().size(18.0))
            .fill(ACCENT)
            .corner_radius(CornerRadius::same(12))
            .min_size(Vec2::new(220.0, 46.0)),
    )
}

pub fn danger_button(ui: &mut Ui, text: &str) -> Response {
    ui.add(egui::Button::new(RichText::new(text).color(Color32::WHITE)).fill(ERR.gamma_multiply(0.85)))
}

pub fn level_style(level: Level) -> (&'static str, Color32) {
    match level {
        Level::Ok => ("✔", OK),
        Level::Info => ("ℹ", INFO),
        Level::Warn => ("⚠", WARN),
        Level::Error => ("✖", ERR),
    }
}

pub fn issues(ui: &mut Ui, issues: &[Issue]) {
    for issue in issues {
        let (icon, color) = level_style(issue.level);
        ui.horizontal_top(|ui| {
            ui.label(RichText::new(icon).color(color).strong());
            ui.add(egui::Label::new(&issue.msg).wrap());
        });
    }
}

/// A coloured notice box (tips, warnings, errors).
pub fn notice(ui: &mut Ui, color: Color32, icon: &str, add: impl FnOnce(&mut Ui)) {
    Frame::new()
        .fill(color.gamma_multiply(0.10))
        .stroke(Stroke::new(1.0, color.gamma_multiply(0.5)))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::same(12))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal_top(|ui| {
                ui.label(RichText::new(icon).color(crate::theme::text_tone(ui, color)).size(18.0));
                ui.vertical(|ui| add(ui));
            });
        });
}

/// Horizontal bar: `label ███████░░░ value`.
pub fn bar(ui: &mut Ui, label: &str, fraction: f32, value: &str, color: Color32, label_width: f32) {
    let p = pal(ui);
    ui.horizontal(|ui| {
        ui.allocate_ui_with_layout(Vec2::new(label_width, 20.0), Layout::right_to_left(Align::Center), |ui| {
            ui.add(egui::Label::new(label).truncate());
        });
        let width = (ui.available_width() - 70.0).max(60.0);
        let (rect, _) = ui.allocate_exact_size(Vec2::new(width, 14.0), Sense::hover());
        let painter = ui.painter();
        painter.rect_filled(rect, CornerRadius::same(7), p.track);
        let mut fill = rect;
        fill.set_width(rect.width() * fraction.clamp(0.0, 1.0));
        if fill.width() > 0.5 {
            painter.rect_filled(fill, CornerRadius::same(7), color);
        }
        ui.label(RichText::new(value).small());
    });
}

/// A big number with a caption and an optional explanation.
pub fn metric_tile(ui: &mut Ui, caption: &str, value: &str, hint: Option<&str>, color: Color32) {
    let p = pal(ui);
    Frame::new()
        .fill(p.card)
        .stroke(Stroke::new(1.0, p.card_stroke))
        .corner_radius(CornerRadius::same(12))
        .inner_margin(Margin::symmetric(14, 10))
        .show(ui, |ui| {
            ui.set_min_width(150.0);
            ui.vertical(|ui| {
                ui.label(RichText::new(caption).small().color(p.muted));
                ui.label(RichText::new(value).size(24.0).strong().color(color));
                if let Some(h) = hint {
                    ui.set_max_width(220.0);
                    ui.label(RichText::new(h).small().color(p.muted));
                }
            });
        });
}

/// Progress bar with a text inside, styled with the accent colour.
pub fn progress(ui: &mut Ui, fraction: f32, text: impl Into<String>) {
    ui.add(
        egui::ProgressBar::new(fraction.clamp(0.0, 1.0))
            .text(text.into())
            .fill(ACCENT)
            .corner_radius(CornerRadius::same(8))
            .desired_height(22.0),
    );
}

/// Lays out children in a responsive grid of `min_width`-wide columns.
pub fn grid_columns(ui: &Ui, min_width: f32, max_cols: usize) -> (usize, f32) {
    let avail = ui.available_width();
    let spacing = ui.spacing().item_spacing.x;
    let cols = (((avail + spacing) / (min_width + spacing)).floor() as usize).clamp(1, max_cols);
    let width = (avail - spacing * (cols as f32 - 1.0)) / cols as f32;
    (cols, width)
}

/// Shows a modal with a title; returns the inner value.
pub fn modal<R>(ctx: &egui::Context, id: &str, title_text: &str, add: impl FnOnce(&mut Ui) -> R) -> R {
    egui::Modal::new(egui::Id::unique(id))
        .show(ctx, |ui| {
            ui.set_max_width(460.0);
            title(ui, title_text);
            ui.add_space(6.0);
            add(ui)
        })
        .inner
}
