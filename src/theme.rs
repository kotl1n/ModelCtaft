//! Look & feel: a calm, friendly theme in dark and light variants.

use egui::{Color32, CornerRadius, FontId, Stroke, TextStyle, Theme, ThemePreference, Visuals};

use crate::settings::ThemeChoice;

pub const ACCENT: Color32 = Color32::from_rgb(99, 102, 241); // indigo-500
pub const ACCENT_DARK: Color32 = Color32::from_rgb(79, 70, 229); // indigo-600
pub const OK: Color32 = Color32::from_rgb(34, 197, 94);
pub const WARN: Color32 = Color32::from_rgb(245, 158, 11);
pub const ERR: Color32 = Color32::from_rgb(239, 68, 68);
pub const INFO: Color32 = Color32::from_rgb(56, 189, 248);
pub const GOLD: Color32 = Color32::from_rgb(250, 204, 21);

/// Colours that depend on the active theme.
#[derive(Clone, Copy)]
pub struct Palette {
    pub card: Color32,
    pub card_hover: Color32,
    pub card_stroke: Color32,
    pub muted: Color32,
    pub soft_accent: Color32,
    pub track: Color32,
}

pub fn palette(dark: bool) -> Palette {
    if dark {
        Palette {
            card: Color32::from_rgb(30, 32, 40),
            card_hover: Color32::from_rgb(38, 41, 52),
            card_stroke: Color32::from_rgb(52, 56, 70),
            muted: Color32::from_rgb(150, 156, 172),
            soft_accent: Color32::from_rgba_unmultiplied(99, 102, 241, 40),
            track: Color32::from_rgb(48, 52, 64),
        }
    } else {
        Palette {
            card: Color32::from_rgb(255, 255, 255),
            card_hover: Color32::from_rgb(246, 247, 252),
            card_stroke: Color32::from_rgb(222, 225, 236),
            muted: Color32::from_rgb(100, 106, 122),
            soft_accent: Color32::from_rgba_unmultiplied(99, 102, 241, 28),
            track: Color32::from_rgb(230, 232, 240),
        }
    }
}

pub fn pal(ui: &egui::Ui) -> Palette {
    palette(ui.visuals().dark_mode)
}

/// A status colour that stays readable as text: on the light theme the bright
/// amber / green / sky tones are darkened, otherwise they wash out on white.
pub fn text_tone(ui: &egui::Ui, color: Color32) -> Color32 {
    if ui.visuals().dark_mode { color } else { color.lerp_to_gamma(Color32::BLACK, 0.4) }
}

fn tune(mut v: Visuals) -> Visuals {
    let dark = v.dark_mode;
    v.selection.bg_fill = ACCENT;
    v.selection.stroke = Stroke::new(1.0, Color32::WHITE);
    v.hyperlink_color = if dark { Color32::from_rgb(165, 180, 252) } else { ACCENT_DARK };
    v.window_corner_radius = CornerRadius::same(12);
    v.menu_corner_radius = CornerRadius::same(8);
    if dark {
        v.panel_fill = Color32::from_rgb(20, 22, 28);
        v.window_fill = Color32::from_rgb(28, 30, 38);
        v.extreme_bg_color = Color32::from_rgb(14, 15, 20);
        v.faint_bg_color = Color32::from_rgb(26, 28, 35);
    } else {
        v.panel_fill = Color32::from_rgb(243, 244, 249);
        v.window_fill = Color32::WHITE;
        v.extreme_bg_color = Color32::WHITE;
        v.faint_bg_color = Color32::from_rgb(236, 238, 245);
    }
    for w in [
        &mut v.widgets.noninteractive,
        &mut v.widgets.inactive,
        &mut v.widgets.hovered,
        &mut v.widgets.active,
        &mut v.widgets.open,
    ] {
        w.corner_radius = CornerRadius::same(8);
    }
    v.widgets.hovered.bg_stroke = Stroke::new(1.0, ACCENT);
    v.slider_trailing_fill = true;
    v
}

/// The default UI font (Ubuntu-Light) has no arrows, block or geometric
/// shapes (→ ← ● █). Hack, which egui also bundles, has them: use it as the
/// last fallback for ordinary text.
pub fn install_fonts(ctx: &egui::Context) {
    let mut fonts = egui::FontDefinitions::default();
    if let Some(family) = fonts.families.get_mut(&egui::FontFamily::Proportional)
        && !family.iter().any(|f| f == "Hack")
    {
        family.push("Hack".to_owned());
    }
    ctx.set_fonts(fonts);
}

pub fn apply(ctx: &egui::Context, theme: ThemeChoice, scale: f32) {
    ctx.set_visuals_of(Theme::Dark, tune(Visuals::dark()));
    ctx.set_visuals_of(Theme::Light, tune(Visuals::light()));
    ctx.set_theme(match theme {
        ThemeChoice::System => ThemePreference::System,
        ThemeChoice::Dark => ThemePreference::Dark,
        ThemeChoice::Light => ThemePreference::Light,
    });
    ctx.all_styles_mut(|style| {
        use egui::FontFamily::{Monospace, Proportional};
        style.text_styles = [
            (TextStyle::Heading, FontId::new(24.0, Proportional)),
            (TextStyle::Name("title".into()), FontId::new(19.0, Proportional)),
            (TextStyle::Name("big".into()), FontId::new(30.0, Proportional)),
            (TextStyle::Body, FontId::new(15.0, Proportional)),
            (TextStyle::Monospace, FontId::new(13.0, Monospace)),
            (TextStyle::Button, FontId::new(15.0, Proportional)),
            (TextStyle::Small, FontId::new(12.5, Proportional)),
        ]
        .into();
        style.spacing.item_spacing = egui::vec2(8.0, 8.0);
        // An app, not a document: plain labels must not swallow clicks meant for
        // the clickable cards around them (text that is worth copying has a button).
        style.interaction.selectable_labels = false;
        style.spacing.button_padding = egui::vec2(12.0, 6.0);
        style.spacing.interact_size.y = 28.0;
        style.spacing.combo_width = 220.0;
        style.spacing.slider_width = 220.0;
    });
    ctx.set_zoom_factor(scale.clamp(0.6, 2.5));
}

pub fn title_font() -> TextStyle {
    TextStyle::Name("title".into())
}

pub fn big_font() -> TextStyle {
    TextStyle::Name("big".into())
}
