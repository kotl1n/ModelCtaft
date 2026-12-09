//! Application state shared by all screens and the top-level frame loop.

use std::path::PathBuf;
use std::sync::mpsc::{Receiver, channel};
use std::time::{Duration, Instant};

use egui::{Color32, RichText};

use crate::catalog::Catalog;
use crate::hardware::HardwareInfo;
use crate::i18n::{self, t};
use crate::paths::AppPaths;
use crate::project::Project;
use crate::python_env::{self, EnvStatus, InstallJob, Profile};
use crate::session::ProjectSession;
use crate::settings::{Settings, ThemeChoice};
use crate::theme;
use crate::ui;
use crate::worker::Launcher;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ToastKind {
    Info,
    Ok,
    Error,
}

pub struct Toast {
    pub kind: ToastKind,
    pub text: String,
    pub born: Instant,
}

/// State and services available to every screen.
pub struct Shared {
    pub ctx: egui::Context,
    pub paths: AppPaths,
    pub settings: Settings,
    pub catalog: Catalog,
    pub hardware: Option<HardwareInfo>,
    hw_rx: Option<Receiver<HardwareInfo>>,
    pub worker_dir: PathBuf,
    pub worker_error: Option<String>,
    pub env: EnvStatus,
    env_rx: Option<Receiver<EnvStatus>>,
    pub install: Option<InstallJob>,
    pub toasts: Vec<Toast>,
}

impl Shared {
    pub fn launcher(&self) -> Launcher {
        python_env::launcher(&self.paths, &self.settings, &self.worker_dir)
    }

    pub fn env_checking(&self) -> bool {
        self.env_rx.is_some()
    }

    /// Re-checks the Python environment in the background.
    pub fn recheck_env(&mut self) {
        if self.env_rx.is_some() {
            return;
        }
        let (tx, rx) = channel();
        let (paths, settings, dir, ctx) =
            (self.paths.clone(), self.settings.clone(), self.worker_dir.clone(), self.ctx.clone());
        std::thread::spawn(move || {
            let status = python_env::check(&paths, &settings, &dir);
            let _ = tx.send(status);
            ctx.request_repaint();
        });
        self.env_rx = Some(rx);
    }

    pub fn start_install(&mut self, profiles: Vec<Profile>, extra: Vec<String>) {
        if self.install.as_ref().map(|j| j.is_running()).unwrap_or(false) {
            return;
        }
        self.install = Some(InstallJob::start(
            self.paths.clone(),
            self.settings.clone(),
            self.hardware.clone(),
            profiles,
            extra,
            self.ctx.clone(),
        ));
    }

    pub fn installing(&self) -> bool {
        self.install.as_ref().map(|j| j.is_running()).unwrap_or(false)
    }

    pub fn save_settings(&mut self) {
        i18n::set_lang(self.settings.effective_lang());
        theme::apply(&self.ctx, self.settings.theme, self.settings.ui_scale);
        if let Err(e) = self.settings.save(&self.paths) {
            self.toast(
                ToastKind::Error,
                format!("{}: {e}", t("Не удалось сохранить настройки", "Could not save settings")),
            );
        }
    }

    pub fn toast(&mut self, kind: ToastKind, text: impl Into<String>) {
        self.toasts.push(Toast { kind, text: text.into(), born: Instant::now() });
        self.ctx.request_repaint();
    }

    pub fn remember_project(&mut self, dir: &std::path::Path) {
        self.settings.recent_projects.retain(|p| p != dir);
        self.settings.recent_projects.insert(0, dir.to_path_buf());
        self.settings.recent_projects.truncate(20);
        let _ = self.settings.save(&self.paths);
    }

    fn poll(&mut self) {
        if let Some(rx) = &self.hw_rx
            && let Ok(hw) = rx.try_recv()
        {
            self.hardware = Some(hw);
            self.hw_rx = None;
        }
        if let Some(rx) = &self.env_rx
            && let Ok(status) = rx.try_recv()
        {
            self.env = status;
            self.env_rx = None;
        }
        let mut finished = None;
        if let Some(job) = &mut self.install {
            let was_running = job.is_running();
            job.poll();
            if was_running && !job.is_running() {
                finished = job.result.clone();
            }
        }
        if let Some(result) = finished {
            match result {
                Ok(()) => self.toast(ToastKind::Ok, t("Компоненты установлены ✔", "Components installed ✔")),
                Err(e) => self.toast(
                    ToastKind::Error,
                    format!("{}: {}", t("Ошибка установки", "Install failed"), first_line(&e)),
                ),
            }
            self.recheck_env();
        }
    }
}

pub fn first_line(s: &str) -> &str {
    s.lines().next().unwrap_or(s)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Screen {
    Home,
    Project,
    Settings,
}

pub struct ModelCraftApp {
    pub shared: Shared,
    pub screen: Screen,
    /// Where "back" from Settings goes.
    pub prev_screen: Screen,
    pub session: Option<ProjectSession>,
    pub home: ui::home::HomeState,
    pub settings_ui: ui::settings_screen::SettingsState,
}

impl ModelCraftApp {
    pub fn new(cc: &eframe::CreationContext<'_>, paths: AppPaths) -> Self {
        let ctx = cc.egui_ctx.clone();
        egui_extras::install_image_loaders(&ctx);
        theme::install_fonts(&ctx);
        let settings = Settings::load(&paths);
        i18n::set_lang(settings.effective_lang());
        theme::apply(&ctx, settings.theme, settings.ui_scale);

        let (worker_dir, worker_error) = match crate::worker::install_worker(&paths.worker_dir()) {
            Ok(d) => (d, None),
            Err(e) => (paths.worker_dir(), Some(e.to_string())),
        };

        let (hw_tx, hw_rx) = channel();
        {
            let ctx = ctx.clone();
            let data_dir = paths.data_dir.clone();
            std::thread::spawn(move || {
                let _ = hw_tx.send(crate::hardware::detect(&data_dir));
                ctx.request_repaint();
            });
        }

        let mut shared = Shared {
            ctx,
            catalog: Catalog::load(&paths),
            paths,
            settings,
            hardware: None,
            hw_rx: Some(hw_rx),
            worker_dir,
            worker_error,
            env: EnvStatus::default(),
            env_rx: None,
            install: None,
            toasts: Vec::new(),
        };
        shared.recheck_env();
        let crash_log = shared.paths.crash_log();
        if crash_log.exists() {
            let seen = crash_log.with_file_name("crash-previous.log");
            let shown = if std::fs::rename(&crash_log, &seen).is_ok() { seen } else { crash_log };
            shared.toast(
                ToastKind::Error,
                crate::tf!(
                    "В прошлый раз ModelCraft неожиданно закрылась. Отчёт об ошибке: {}",
                    "ModelCraft closed unexpectedly last time. Crash report: {}",
                    shown.display()
                ),
            );
        }
        let mut app = ModelCraftApp {
            home: ui::home::HomeState::default(),
            settings_ui: ui::settings_screen::SettingsState::default(),
            shared,
            screen: Screen::Home,
            prev_screen: Screen::Home,
            session: None,
        };
        app.home.refresh(&app.shared);
        app
    }

    pub fn open_project(&mut self, project: Project) {
        if let Some(s) = &mut self.session {
            s.shutdown();
        }
        self.shared.remember_project(&project.dir);
        self.session = Some(ProjectSession::new(project, &self.shared));
        self.screen = Screen::Project;
    }

    pub fn close_project(&mut self) {
        if let Some(s) = &mut self.session {
            s.shutdown();
        }
        self.session = None;
        self.screen = Screen::Home;
        self.home.refresh(&self.shared);
    }

    fn top_bar(&mut self, ui: &mut egui::Ui) {
        let p = theme::pal(ui);
        egui::Panel::top("top_bar")
            .frame(
                egui::Frame::new()
                    .fill(p.card)
                    .inner_margin(egui::Margin::symmetric(14, 8))
                    .stroke(egui::Stroke::new(1.0, p.card_stroke)),
            )
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    let logo = ui
                        .scope_builder(egui::UiBuilder::new().id_salt("logo").sense(egui::Sense::click()), |ui| {
                            ui.horizontal(|ui| {
                                ui.add(
                                    egui::Image::new(egui::include_image!("../assets/icon-256.png"))
                                        .fit_to_exact_size(egui::vec2(24.0, 24.0)),
                                );
                                ui.label(RichText::new("ModelCraft").size(20.0).strong().color(theme::ACCENT));
                            });
                        })
                        .response;
                    if logo.on_hover_text(t("На главную", "Home")).clicked() && self.screen != Screen::Home {
                        if self.screen == Screen::Settings {
                            self.screen = self.prev_screen;
                        }
                        if self.session.as_ref().map(|s| s.is_busy()).unwrap_or(false) {
                            self.shared.toast(
                                ToastKind::Info,
                                t(
                                    "Идёт обучение — дождитесь окончания или остановите его.",
                                    "Training is running — wait or stop it first.",
                                ),
                            );
                        } else {
                            self.close_project();
                        }
                    }
                    if self.screen == Screen::Project
                        && let Some(s) = &self.session
                    {
                        ui.label(RichText::new("›").color(p.muted));
                        ui.add(egui::Label::new(RichText::new(&s.project.name).strong()).truncate());
                    }
                    if self.screen == Screen::Settings {
                        ui.label(RichText::new("›").color(p.muted));
                        ui.label(RichText::new(t("Настройки", "Settings")).strong());
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        // Theme toggle
                        let dark = ui.visuals().dark_mode;
                        if ui
                            .button(if dark { "☀" } else { "🌙" })
                            .on_hover_text(t("Светлая / тёмная тема", "Light / dark theme"))
                            .clicked()
                        {
                            self.shared.settings.theme = if dark { ThemeChoice::Light } else { ThemeChoice::Dark };
                            self.shared.save_settings();
                        }
                        // Language toggle
                        let other = match i18n::lang() {
                            i18n::Lang::Ru => i18n::Lang::En,
                            i18n::Lang::En => i18n::Lang::Ru,
                        };
                        if ui.button(other.code().to_uppercase()).on_hover_text(other.label()).clicked() {
                            self.shared.settings.lang = Some(other);
                            self.shared.save_settings();
                        }
                        let settings_btn = ui.selectable_label(
                            self.screen == Screen::Settings,
                            format!("⚙ {}", t("Настройки", "Settings")),
                        );
                        if settings_btn.clicked() {
                            if self.screen == Screen::Settings {
                                self.screen = self.prev_screen;
                            } else {
                                self.prev_screen = self.screen;
                                self.screen = Screen::Settings;
                            }
                        }
                        ui::env_chip(ui, &mut self.shared);
                    });
                });
            });
    }

    fn toasts(&mut self, ctx: &egui::Context) {
        let now = Instant::now();
        // Errors stay longer: they usually contain something to read.
        let lifetime = |kind: ToastKind| if kind == ToastKind::Error { 12.0 } else { 6.0 };
        self.shared.toasts.retain(|t| now.duration_since(t.born).as_secs_f32() < lifetime(t.kind));
        if self.shared.toasts.is_empty() {
            return;
        }
        egui::Area::new(egui::Id::unique("toasts"))
            .anchor(egui::Align2::RIGHT_BOTTOM, egui::vec2(-16.0, -64.0))
            .order(egui::Order::Foreground)
            .show(ctx, |ui| {
                ui.set_max_width(380.0);
                for toast in &self.shared.toasts {
                    let color = match toast.kind {
                        ToastKind::Info => theme::INFO,
                        ToastKind::Ok => theme::OK,
                        ToastKind::Error => theme::ERR,
                    };
                    let age = now.duration_since(toast.born).as_secs_f32();
                    let alpha = ((lifetime(toast.kind) - age) / 0.6).clamp(0.0, 1.0);
                    egui::Frame::popup(ui.style())
                        .stroke(egui::Stroke::new(1.5, color))
                        .multiply_with_opacity(alpha)
                        .show(ui, |ui| {
                            ui.set_max_width(360.0);
                            ui.label(RichText::new(&toast.text).color(if ui.visuals().dark_mode {
                                Color32::WHITE
                            } else {
                                Color32::BLACK
                            }));
                        });
                }
            });
        ctx.request_repaint_after(Duration::from_millis(250));
    }
}

impl eframe::App for ModelCraftApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.shared.poll();
        if let Some(session) = &mut self.session {
            session.poll(&mut self.shared);
        }
        // Files dropped onto the window go to the data step.
        let dropped: Vec<PathBuf> = ctx.input(|i| {
            i.raw.dropped_files.iter().map(|f| f.path().to_path_buf()).filter(|p| !p.as_os_str().is_empty()).collect()
        });
        if let (Some(path), Some(session)) = (dropped.into_iter().next(), &mut self.session) {
            session.on_dropped(path, &mut self.shared);
        }

        self.top_bar(ui);
        match self.screen {
            Screen::Home => ui::home::show(ui, self),
            Screen::Settings => ui::settings_screen::show(ui, self),
            Screen::Project => {
                if self.session.is_some() {
                    ui::wizard::show(ui, self);
                } else {
                    self.screen = Screen::Home;
                }
            }
        }
        self.toasts(&ctx);

        // Keep animating while something runs in the background.
        let busy = self.shared.installing()
            || self.shared.env_checking()
            || self.session.as_ref().map(|s| s.is_busy()).unwrap_or(false);
        if busy {
            ctx.request_repaint_after(Duration::from_millis(500));
        }
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        if let Some(s) = &mut self.session {
            s.shutdown();
        }
        if let Some(job) = &self.shared.install {
            job.cancel();
        }
    }
}
