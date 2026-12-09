//! The managed Python runtime.
//!
//! Beginners should never install Python, CUDA wheels or pip packages by hand.
//! ModelCraft downloads [`uv`](https://github.com/astral-sh/uv) (a single
//! static binary), lets it fetch a standalone CPython and creates a private
//! virtual environment inside the app data folder. Packages are installed per
//! task ("profiles"), so a user who only trains on tables downloads ~100 MB
//! instead of several GB of PyTorch.

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, channel};
use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::hardware::{Accelerator, HardwareInfo};
use crate::i18n::{self, t};
use crate::paths::{AppPaths, exe_name};
use crate::protocol::Event;
use crate::settings::Settings;
use crate::tf;
use crate::worker::{Launcher, hide_console};

pub const PYTHON_VERSION: &str = "3.12";

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Profile {
    /// numpy, pandas, scikit-learn — tables.
    Base,
    /// PyTorch + torchvision with the right GPU build.
    Torch,
    /// Hugging Face transformers.
    Transformers,
    /// LoRA fine-tuning of language models.
    Llm,
}

impl Profile {
    pub const ALL: [Profile; 4] = [Profile::Base, Profile::Torch, Profile::Transformers, Profile::Llm];

    pub fn label(self) -> &'static str {
        match self {
            Profile::Base => t("Базовые библиотеки (таблицы)", "Core libraries (tables)"),
            Profile::Torch => t("PyTorch (нейросети)", "PyTorch (neural networks)"),
            Profile::Transformers => t("Transformers (тексты)", "Transformers (text)"),
            Profile::Llm => t("Дообучение языковых моделей (LoRA)", "Language model fine-tuning (LoRA)"),
        }
    }

    /// The package whose presence marks the profile as installed.
    pub fn marker(self) -> &'static str {
        match self {
            Profile::Base => "scikit-learn",
            Profile::Torch => "torchvision",
            Profile::Transformers => "transformers",
            Profile::Llm => "peft",
        }
    }

    pub fn packages(self, hw: Option<&HardwareInfo>) -> Vec<&'static str> {
        match self {
            Profile::Base => vec!["numpy", "pandas", "scikit-learn", "joblib", "openpyxl", "pillow"],
            Profile::Torch => vec!["torch", "torchvision"],
            Profile::Transformers => vec![
                "transformers>=4.46",
                "tokenizers",
                "safetensors",
                "sentencepiece",
                "protobuf",
                "huggingface_hub",
                "accelerate",
            ],
            Profile::Llm => {
                let mut p = vec!["peft>=0.13", "accelerate"];
                // 4-bit quantisation (QLoRA) — NVIDIA GPUs on Linux/Windows.
                if hw.map(|h| h.accel == Accelerator::Cuda).unwrap_or(false) && !cfg!(target_os = "macos") {
                    p.push("bitsandbytes");
                }
                p
            }
        }
    }

    /// Approximate download size, shown before installing.
    pub fn download_gb(self, hw: Option<&HardwareInfo>) -> f64 {
        match self {
            Profile::Base => 0.12,
            Profile::Torch => match hw.map(|h| h.accel) {
                Some(Accelerator::Cuda) => 3.2,
                Some(Accelerator::Rocm) => 4.5,
                Some(Accelerator::Mps) => 0.4,
                _ => 0.3,
            },
            Profile::Transformers => 0.1,
            Profile::Llm => {
                if hw.map(|h| h.accel == Accelerator::Cuda).unwrap_or(false) {
                    0.2
                } else {
                    0.02
                }
            }
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct TorchInfo {
    pub version: String,
    pub cuda: bool,
    pub mps: bool,
    pub rocm: bool,
    pub device: String,
    pub vram_gb: f64,
}

#[derive(Clone, Debug, Default)]
pub struct EnvStatus {
    pub checked: bool,
    pub python_path: Option<PathBuf>,
    pub python_version: String,
    pub packages: BTreeMap<String, String>,
    pub torch: Option<TorchInfo>,
    pub error: Option<String>,
}

impl EnvStatus {
    pub fn has(&self, profile: Profile) -> bool {
        self.packages.contains_key(profile.marker())
    }

    pub fn missing(&self, profiles: &[Profile]) -> Vec<Profile> {
        profiles.iter().copied().filter(|p| !self.has(*p)).collect()
    }
}

pub fn python_path(paths: &AppPaths, settings: &Settings) -> PathBuf {
    if settings.custom_python.trim().is_empty() {
        paths.venv_python()
    } else {
        PathBuf::from(settings.custom_python.trim())
    }
}

/// Environment variables for every Python process we start.
pub fn worker_env(paths: &AppPaths, settings: &Settings) -> Vec<(String, String)> {
    let mut env = vec![
        ("PYTHONUNBUFFERED".into(), "1".into()),
        ("PYTHONIOENCODING".into(), "utf-8".into()),
        ("PYTHONUTF8".into(), "1".into()),
        ("TOKENIZERS_PARALLELISM".into(), "false".into()),
        ("PYTORCH_ENABLE_MPS_FALLBACK".into(), "1".into()),
        ("HF_HUB_DISABLE_TELEMETRY".into(), "1".into()),
        ("HF_HUB_DISABLE_PROGRESS_BARS".into(), "1".into()),
        ("TRANSFORMERS_NO_ADVISORY_WARNINGS".into(), "1".into()),
        ("MODELCRAFT_LANG".into(), i18n::lang().code().into()),
        ("MODELCRAFT_DATA".into(), paths.data_dir.to_string_lossy().to_string()),
        ("HF_HOME".into(), paths.models_cache_dir().join("huggingface").to_string_lossy().to_string()),
        ("TORCH_HOME".into(), paths.models_cache_dir().join("torch").to_string_lossy().to_string()),
    ];
    if !settings.hf_token.trim().is_empty() {
        env.push(("HF_TOKEN".into(), settings.hf_token.trim().into()));
    }
    if !settings.hf_endpoint.trim().is_empty() {
        env.push(("HF_ENDPOINT".into(), settings.hf_endpoint.trim().trim_end_matches('/').into()));
    }
    if settings.offline {
        env.push(("HF_HUB_OFFLINE".into(), "1".into()));
        env.push(("TRANSFORMERS_OFFLINE".into(), "1".into()));
    }
    env
}

pub fn launcher(paths: &AppPaths, settings: &Settings, worker_dir: &Path) -> Launcher {
    Launcher {
        python: python_path(paths, settings),
        worker_dir: worker_dir.to_path_buf(),
        env: worker_env(paths, settings),
    }
}

/// Asks the worker what is installed (`python -m modelcraft_worker env`).
pub fn check(paths: &AppPaths, settings: &Settings, worker_dir: &Path) -> EnvStatus {
    let python = python_path(paths, settings);
    let mut status = EnvStatus { checked: true, ..Default::default() };
    if !python.exists() && settings.custom_python.trim().is_empty() {
        return status;
    }
    let launcher = launcher(paths, settings, worker_dir);
    match crate::worker::run_to_end(&launcher, &["env"], Duration::from_secs(120)) {
        Ok((events, text)) => {
            let env = events.into_iter().find_map(|e| match e {
                Event::Env { data } => Some(data),
                _ => None,
            });
            match env {
                Some(data) => {
                    status.python_path = Some(python);
                    status.python_version = data["python"].as_str().unwrap_or("").to_string();
                    if let Some(pkgs) = data["packages"].as_object() {
                        for (k, v) in pkgs {
                            status.packages.insert(k.clone(), v.as_str().unwrap_or("").to_string());
                        }
                    }
                    if !data["torch"].is_null() {
                        status.torch = serde_json::from_value(data["torch"].clone()).ok();
                    }
                }
                None => {
                    status.error = Some(if text.trim().is_empty() {
                        t("Python не ответил", "Python did not respond").to_string()
                    } else {
                        text.lines().rev().take(6).collect::<Vec<_>>().into_iter().rev().collect::<Vec<_>>().join("\n")
                    });
                }
            }
        }
        Err(e) => status.error = Some(e.to_string()),
    }
    status
}

// ---------------------------------------------------------------------------
// Installation job
// ---------------------------------------------------------------------------

#[derive(Debug)]
pub enum InstallMsg {
    /// A new phase with overall progress 0..1.
    Step(String, f32),
    Log(String),
    Download(u64, u64),
    Done(Result<(), String>),
}

pub struct InstallJob {
    rx: Receiver<InstallMsg>,
    cancel: Arc<AtomicBool>,
    pub step: String,
    pub progress: f32,
    pub download: Option<(u64, u64)>,
    pub log: Vec<String>,
    pub result: Option<Result<(), String>>,
}

impl InstallJob {
    pub fn start(
        paths: AppPaths,
        settings: Settings,
        hw: Option<HardwareInfo>,
        profiles: Vec<Profile>,
        extra_packages: Vec<String>,
        ctx: egui::Context,
    ) -> InstallJob {
        let (tx, rx) = channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel2 = cancel.clone();
        std::thread::spawn(move || {
            let tx2 = tx.clone();
            let ctx2 = ctx.clone();
            let send = move |m: InstallMsg| {
                let _ = tx2.send(m);
                ctx2.request_repaint();
            };
            let result = install(&paths, &settings, hw.as_ref(), &profiles, &extra_packages, &cancel2, &send)
                .map_err(|e| format!("{e:#}"));
            send(InstallMsg::Done(result));
        });
        InstallJob {
            rx,
            cancel,
            step: t("Подготовка…", "Preparing…").into(),
            progress: 0.0,
            download: None,
            log: Vec::new(),
            result: None,
        }
    }

    pub fn poll(&mut self) {
        for msg in self.rx.try_iter() {
            match msg {
                InstallMsg::Step(s, p) => {
                    self.log.push(format!("▶ {s}"));
                    self.step = s;
                    self.progress = p;
                    self.download = None;
                }
                InstallMsg::Log(l) => {
                    self.log.push(l);
                    if self.log.len() > 2000 {
                        self.log.drain(..500);
                    }
                }
                InstallMsg::Download(d, total) => self.download = Some((d, total)),
                InstallMsg::Done(r) => {
                    self.progress = 1.0;
                    self.result = Some(r);
                }
            }
        }
    }

    pub fn is_running(&self) -> bool {
        self.result.is_none()
    }

    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

type SendFn<'a> = &'a dyn Fn(InstallMsg);

fn install(
    paths: &AppPaths,
    settings: &Settings,
    hw: Option<&HardwareInfo>,
    profiles: &[Profile],
    extra: &[String],
    cancel: &AtomicBool,
    send: SendFn,
) -> anyhow::Result<()> {
    std::fs::create_dir_all(paths.runtime_dir())?;
    let custom = !settings.custom_python.trim().is_empty();

    let (python, uv) = if custom {
        send(InstallMsg::Step(t("Используется ваш Python", "Using your Python").into(), 0.1));
        (PathBuf::from(settings.custom_python.trim()), None)
    } else {
        send(InstallMsg::Step(t("Загрузка установщика uv", "Downloading the uv installer").into(), 0.03));
        let uv = ensure_uv(paths, send)?;
        check_cancel(cancel)?;
        if !paths.venv_python().exists() {
            send(InstallMsg::Step(tf!("Загрузка Python {}", "Downloading Python {}", PYTHON_VERSION), 0.1));
            run_streaming(uv_cmd(&uv, paths).args(["python", "install", PYTHON_VERSION]), cancel, send)?;
            send(InstallMsg::Step(t("Создание изолированной среды", "Creating an isolated environment").into(), 0.18));
            let venv = paths.venv_dir();
            run_streaming(
                uv_cmd(&uv, paths).args(["venv", "--python", PYTHON_VERSION, "--seed"]).arg(&venv),
                cancel,
                send,
            )?;
        }
        (paths.venv_python(), Some(uv))
    };

    let mut ordered: Vec<Profile> = profiles.to_vec();
    ordered.sort();
    ordered.dedup();
    let total = ordered.len().max(1) as f32 + if extra.is_empty() { 0.0 } else { 1.0 };
    for (i, profile) in ordered.iter().enumerate() {
        check_cancel(cancel)?;
        let progress = 0.25 + 0.7 * (i as f32 / total);
        send(InstallMsg::Step(
            tf!(
                "Установка: {} (~{})",
                "Installing: {} (~{})",
                profile.label(),
                i18n::gigabytes(profile.download_gb(hw))
            ),
            progress,
        ));
        let packages = profile.packages(hw);
        let backend = if settings.torch_backend.trim().is_empty() || settings.torch_backend == "auto" {
            hw.map(|h| h.torch_backend()).unwrap_or("auto").to_string()
        } else {
            settings.torch_backend.trim().to_string()
        };
        pip_install(
            &python,
            uv.as_deref(),
            paths,
            &packages,
            (*profile == Profile::Torch).then_some(&backend),
            cancel,
            send,
        )?;
    }
    if !extra.is_empty() {
        check_cancel(cancel)?;
        send(InstallMsg::Step(tf!("Установка: {}", "Installing: {}", extra.join(", ")), 0.9));
        let pkgs: Vec<&str> = extra.iter().map(String::as_str).collect();
        pip_install(&python, uv.as_deref(), paths, &pkgs, None, cancel, send)?;
    }
    send(InstallMsg::Step(t("Проверка установки", "Verifying the installation").into(), 0.97));
    Ok(())
}

fn check_cancel(cancel: &AtomicBool) -> anyhow::Result<()> {
    if cancel.load(Ordering::Relaxed) {
        anyhow::bail!("{}", t("Установка отменена", "Installation cancelled"));
    }
    Ok(())
}

fn uv_cmd(uv: &Path, paths: &AppPaths) -> Command {
    let mut cmd = Command::new(uv);
    cmd.env("UV_PYTHON_INSTALL_DIR", paths.python_install_dir())
        .env("UV_CACHE_DIR", paths.uv_cache_dir())
        .env("UV_NO_PROGRESS", "1")
        .env("NO_COLOR", "1")
        // Never use a project/pyproject of the current directory.
        .env("UV_NO_CONFIG", "1")
        .env("UV_PYTHON_PREFERENCE", "only-managed")
        .current_dir(paths.runtime_dir());
    hide_console(&mut cmd);
    cmd
}

fn pip_install(
    python: &Path,
    uv: Option<&Path>,
    paths: &AppPaths,
    packages: &[&str],
    torch_backend: Option<&String>,
    cancel: &AtomicBool,
    send: SendFn,
) -> anyhow::Result<()> {
    let mut cmd = match uv {
        Some(uv) => {
            let mut c = uv_cmd(uv, paths);
            c.args(["pip", "install", "--python"]).arg(python);
            if let Some(backend) = torch_backend {
                c.arg("--torch-backend").arg(backend);
            }
            c
        }
        None => {
            let mut c = Command::new(python);
            c.args(["-m", "pip", "install", "--upgrade"]);
            if let Some(backend) = torch_backend
                && backend != "auto"
            {
                c.arg("--index-url").arg(format!("https://download.pytorch.org/whl/{backend}"));
            }
            hide_console(&mut c);
            c
        }
    };
    cmd.args(packages);
    run_streaming(&mut cmd, cancel, send)
}

fn run_streaming(cmd: &mut Command, cancel: &AtomicBool, send: SendFn) -> anyhow::Result<()> {
    send(InstallMsg::Log(format!("$ {}", describe(cmd))));
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped()).stdin(Stdio::null());
    let mut child = cmd.spawn()?;
    let (tx, rx) = channel::<String>();
    let mut threads = Vec::new();
    for stream in [
        Box::new(child.stdout.take().expect("stdout")) as Box<dyn Read + Send>,
        Box::new(child.stderr.take().expect("stderr")) as Box<dyn Read + Send>,
    ] {
        let tx = tx.clone();
        threads.push(std::thread::spawn(move || {
            for line in BufReader::new(stream).lines().map_while(Result::ok) {
                let _ = tx.send(line);
            }
        }));
    }
    drop(tx);
    let mut tail: Vec<String> = Vec::new();
    loop {
        match rx.recv_timeout(Duration::from_millis(200)) {
            Ok(line) => {
                tail.push(line.clone());
                if tail.len() > 15 {
                    tail.remove(0);
                }
                send(InstallMsg::Log(line));
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
        }
        if cancel.load(Ordering::Relaxed) {
            let _ = child.kill();
            anyhow::bail!("{}", t("Установка отменена", "Installation cancelled"));
        }
    }
    let status = child.wait()?;
    if !status.success() {
        anyhow::bail!(
            "{}\n{}",
            tf!("Команда завершилась с ошибкой ({})", "Command failed ({})", status),
            tail.join("\n")
        );
    }
    Ok(())
}

fn describe(cmd: &Command) -> String {
    let mut s = Path::new(cmd.get_program()).file_name().unwrap_or_default().to_string_lossy().to_string();
    for a in cmd.get_args() {
        s.push(' ');
        s.push_str(&a.to_string_lossy());
    }
    s
}

// ---------------------------------------------------------------------------
// uv bootstrap
// ---------------------------------------------------------------------------

fn uv_asset() -> Option<&'static str> {
    Some(match (std::env::consts::OS, std::env::consts::ARCH) {
        ("windows", "x86_64") => "uv-x86_64-pc-windows-msvc.zip",
        ("windows", "aarch64") => "uv-aarch64-pc-windows-msvc.zip",
        ("macos", "x86_64") => "uv-x86_64-apple-darwin.tar.gz",
        ("macos", "aarch64") => "uv-aarch64-apple-darwin.tar.gz",
        ("linux", "x86_64") => "uv-x86_64-unknown-linux-musl.tar.gz",
        ("linux", "aarch64") => "uv-aarch64-unknown-linux-musl.tar.gz",
        _ => return None,
    })
}

pub fn managed_uv(paths: &AppPaths) -> PathBuf {
    paths.uv_bin_dir().join(exe_name("uv"))
}

fn ensure_uv(paths: &AppPaths, send: SendFn) -> anyhow::Result<PathBuf> {
    let target = managed_uv(paths);
    if target.exists() {
        return Ok(target);
    }
    let Some(asset) = uv_asset() else {
        return find_in_path("uv").ok_or_else(|| {
            anyhow::anyhow!(
                "{}",
                t(
                    "Для этой платформы нет готового uv. Установите uv вручную: https://docs.astral.sh/uv/",
                    "No prebuilt uv for this platform. Install uv manually: https://docs.astral.sh/uv/"
                )
            )
        });
    };
    let url = format!("https://github.com/astral-sh/uv/releases/latest/download/{asset}");
    send(InstallMsg::Log(format!("GET {url}")));
    let archive = paths.runtime_dir().join(asset);
    let downloaded = download(&url, &archive, send).or_else(|e| {
        send(InstallMsg::Log(format!("{e:#} — {}", t("пробуем curl", "trying curl"))));
        download_with_curl(&url, &archive)
    });
    if let Err(e) = downloaded {
        // Last resort: an uv the user already has.
        if let Some(uv) = find_in_path("uv") {
            send(InstallMsg::Log(format!("using uv from PATH: {}", uv.display())));
            return Ok(uv);
        }
        return Err(e.context(t(
            "Не удалось скачать uv. Проверьте подключение к интернету.",
            "Could not download uv. Check your internet connection.",
        )));
    }
    std::fs::create_dir_all(paths.uv_bin_dir())?;
    extract_uv(&archive, &target)?;
    let _ = std::fs::remove_file(&archive);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&target, std::fs::Permissions::from_mode(0o755))?;
    }
    Ok(target)
}

fn download(url: &str, dest: &Path, send: SendFn) -> anyhow::Result<()> {
    use ureq::tls::{RootCerts, TlsConfig};
    let agent = ureq::Agent::config_builder()
        .tls_config(TlsConfig::builder().root_certs(RootCerts::PlatformVerifier).build())
        .timeout_connect(Some(Duration::from_secs(20)))
        .build()
        .new_agent();
    let response = agent.get(url).call()?;
    let total = response
        .headers()
        .get("content-length")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(0);
    let mut reader = response.into_body().into_reader();
    let mut file = std::fs::File::create(dest)?;
    let mut buf = vec![0u8; 256 * 1024];
    let mut done = 0u64;
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        std::io::Write::write_all(&mut file, &buf[..n])?;
        done += n as u64;
        send(InstallMsg::Download(done, total));
    }
    if done == 0 {
        anyhow::bail!("empty download");
    }
    Ok(())
}

fn download_with_curl(url: &str, dest: &Path) -> anyhow::Result<()> {
    let mut cmd = Command::new(if cfg!(windows) { "curl.exe" } else { "curl" });
    cmd.args(["-fsSL", "--retry", "3", "-o"]).arg(dest).arg(url);
    hide_console(&mut cmd);
    let status = cmd.status()?;
    if !status.success() {
        anyhow::bail!("curl failed: {status}");
    }
    Ok(())
}

fn extract_uv(archive: &Path, target: &Path) -> anyhow::Result<()> {
    let wanted = exe_name("uv");
    let name = archive.to_string_lossy();
    if name.ends_with(".zip") {
        let mut zip = zip::ZipArchive::new(std::fs::File::open(archive)?)?;
        for i in 0..zip.len() {
            let mut entry = zip.by_index(i)?;
            let entry_name = entry.name()?.rsplit(['/', '\\']).next().unwrap_or("").to_string();
            if entry_name == wanted {
                let mut out = std::fs::File::create(target)?;
                std::io::copy(&mut entry, &mut out)?;
                return Ok(());
            }
        }
    } else {
        let gz = flate2::read::GzDecoder::new(std::fs::File::open(archive)?);
        let mut tar = tar::Archive::new(gz);
        for entry in tar.entries()? {
            let mut entry = entry?;
            let path = entry.path()?.to_path_buf();
            if path.file_name().map(|n| n.to_string_lossy() == wanted).unwrap_or(false) {
                let mut out = std::fs::File::create(target)?;
                std::io::copy(&mut entry, &mut out)?;
                return Ok(());
            }
        }
    }
    anyhow::bail!("uv binary not found in {}", archive.display())
}

pub fn find_in_path(name: &str) -> Option<PathBuf> {
    let exe = exe_name(name);
    std::env::var_os("PATH").and_then(|paths| std::env::split_paths(&paths).map(|p| p.join(&exe)).find(|p| p.is_file()))
}

/// Removes the whole managed runtime (Python + packages) to free disk space.
pub fn remove_runtime(paths: &AppPaths) -> anyhow::Result<()> {
    let dir = paths.runtime_dir();
    if dir.exists() {
        std::fs::remove_dir_all(dir)?;
    }
    Ok(())
}
