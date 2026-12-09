//! ModelCraft — step-by-step AI model training for beginners, no coding required.
//!
//! The GUI is written in Rust (egui); training runs in an embedded Python
//! worker that ModelCraft installs and manages by itself.

// No console window on Windows in release builds.
#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod app;
mod catalog;
mod dataset;
mod demo;
mod hardware;
mod i18n;
mod lessons;
mod paths;
mod playground;
mod presets;
mod project;
mod protocol;
mod python_env;
mod session;
mod settings;
mod theme;
mod training;
mod ui;
mod worker;

use paths::AppPaths;
use settings::{RendererChoice, Settings};

const HELP: &str = "ModelCraft — train your own AI models step by step, no coding required.

USAGE:
    modelcraft [OPTIONS]

OPTIONS:
    --gl          Use the OpenGL renderer (old GPUs, VMs, remote desktops)
    --x11         Linux: ignore Wayland and use X11/XWayland
    --version     Print version
    -h, --help    Print this help

ENVIRONMENT:
    MODELCRAFT_HOME        Keep all app data and settings in this folder (portable mode)
    MODELCRAFT_RENDERER    'gl' to force OpenGL
    MODELCRAFT_WORKER_DIR  Use a development copy of the Python worker (e.g. ./python)
";

fn load_icon() -> egui::IconData {
    let bytes = include_bytes!("../assets/icon-256.png");
    match image::load_from_memory(bytes) {
        Ok(img) => {
            let rgba = img.to_rgba8();
            let (width, height) = rgba.dimensions();
            egui::IconData { rgba: rgba.into_raw(), width, height }
        }
        Err(_) => egui::IconData::default(),
    }
}

fn native_options(renderer: eframe::Renderer) -> eframe::NativeOptions {
    eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("ModelCraft")
            // app_id = Wayland app_id and X11 WM_CLASS: lets tiling WMs match the window.
            .with_app_id("modelcraft")
            .with_inner_size([1200.0, 780.0])
            .with_min_inner_size([560.0, 420.0])
            .with_icon(load_icon())
            .with_drag_and_drop(true),
        renderer,
        persist_window: true,
        ..Default::default()
    }
}

fn run(renderer: eframe::Renderer, paths: AppPaths) -> eframe::Result {
    eframe::run_native(
        "modelcraft",
        native_options(renderer),
        Box::new(move |cc| Ok(Box::new(app::ModelCraftApp::new(cc, paths)))),
    )
}

/// Release builds on Windows have no console window. When started from a
/// terminal, attach to it so `--help` and `--version` print there.
#[cfg(all(windows, not(debug_assertions)))]
fn attach_parent_console() {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn AttachConsole(process_id: u32) -> i32;
    }
    const ATTACH_PARENT_PROCESS: u32 = u32::MAX;
    // SAFETY: plain Win32 call without pointers; failure (no parent console) is harmless.
    unsafe {
        AttachConsole(ATTACH_PARENT_PROCESS);
    }
}

#[cfg(not(all(windows, not(debug_assertions))))]
fn attach_parent_console() {}

/// Saves a crash report to `<data>/crash.log` (release builds on Windows have
/// no console, so a panic would otherwise vanish without a trace). The next
/// start tells the user where the report is.
fn install_panic_hook(paths: &AppPaths) {
    let log = paths.crash_log();
    let default_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let msg = info.to_string();
        let mut report = format!(
            "ModelCraft {} crashed at {}\nOS: {} {}\n\n{msg}\n",
            env!("CARGO_PKG_VERSION"),
            chrono::Local::now().format("%Y-%m-%d %H:%M:%S"),
            std::env::consts::OS,
            std::env::consts::ARCH,
        );
        if cfg!(target_os = "linux") && msg.contains("could not be loaded") {
            let hint = "\nA system library is missing. Install the X11/Wayland keyboard libraries, e.g.\n  \
                        Debian/Ubuntu: sudo apt install libxkbcommon-x11-0 libxkbcommon0\n  \
                        Fedora: sudo dnf install libxkbcommon-x11\n  Arch: sudo pacman -S libxkbcommon-x11\n";
            report.push_str(hint);
            eprintln!("{hint}");
        }
        report.push_str(&format!("\n{}\n", std::backtrace::Backtrace::force_capture()));
        if let Some(dir) = log.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let _ = std::fs::write(&log, report);
        default_hook(info);
    }));
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "-h" || a == "--help" || a == "--version" || a == "-V") {
        attach_parent_console();
    }
    if args.iter().any(|a| a == "-h" || a == "--help") {
        print!("{HELP}");
        return;
    }
    if args.iter().any(|a| a == "--version" || a == "-V") {
        println!("ModelCraft {}", env!("CARGO_PKG_VERSION"));
        return;
    }
    if args.iter().any(|a| a == "--x11") {
        // SAFETY: called at the very start of main, before any other thread exists.
        unsafe { std::env::remove_var("WAYLAND_DISPLAY") };
    }

    let paths = AppPaths::discover();
    install_panic_hook(&paths);
    let settings = Settings::load(&paths);
    let force_gl = args.iter().any(|a| a == "--gl")
        || std::env::var("MODELCRAFT_RENDERER")
            .map(|v| v.eq_ignore_ascii_case("gl") || v.eq_ignore_ascii_case("opengl"))
            .unwrap_or(false)
        || settings.renderer == RendererChoice::OpenGl;

    let result = if force_gl {
        run(eframe::Renderer::Glow, paths)
    } else {
        // wgpu (Vulkan / Metal / DirectX 12); if no suitable GPU API exists fall back to OpenGL.
        run(eframe::Renderer::Wgpu, paths.clone()).or_else(|e| {
            eprintln!("wgpu renderer failed ({e}); falling back to OpenGL");
            run(eframe::Renderer::Glow, paths)
        })
    };
    if let Err(e) = result {
        eprintln!("ModelCraft could not open a window: {e}");
        if cfg!(target_os = "linux") {
            eprintln!("Hint: try `modelcraft --gl` or `modelcraft --x11`.");
        }
        std::process::exit(1);
    }
}
