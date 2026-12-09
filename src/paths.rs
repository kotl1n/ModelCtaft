//! Platform-specific locations.
//!
//! | OS      | App data (runtime, venv, worker)                       | Projects (default)            |
//! |---------|--------------------------------------------------------|-------------------------------|
//! | Linux   | `~/.local/share/modelcraft`                            | `~/Documents/ModelCraft`       |
//! | Windows | `%APPDATA%\ModelCraft\ModelCraft\data`                 | `Documents\ModelCraft`         |
//! | macOS   | `~/Library/Application Support/org.ModelCraft.ModelCraft` | `~/Documents/ModelCraft`     |

use std::path::{Path, PathBuf};

use directories::{ProjectDirs, UserDirs};

#[derive(Clone, Debug)]
pub struct AppPaths {
    pub data_dir: PathBuf,
    pub config_dir: PathBuf,
}

impl AppPaths {
    pub fn discover() -> Self {
        if let Ok(custom) = std::env::var("MODELCRAFT_HOME") {
            let base = PathBuf::from(custom);
            return Self { data_dir: base.join("data"), config_dir: base.join("config") };
        }
        match ProjectDirs::from("org", "ModelCraft", "ModelCraft") {
            Some(dirs) => Self { data_dir: dirs.data_dir().to_path_buf(), config_dir: dirs.config_dir().to_path_buf() },
            None => {
                let base = std::env::current_dir().unwrap_or_default().join(".modelcraft");
                Self { data_dir: base.join("data"), config_dir: base.join("config") }
            }
        }
    }

    pub fn settings_file(&self) -> PathBuf {
        self.config_dir.join("settings.json")
    }

    /// Everything the managed Python runtime needs lives here; deleting it frees all space.
    pub fn runtime_dir(&self) -> PathBuf {
        self.data_dir.join("runtime")
    }

    pub fn uv_bin_dir(&self) -> PathBuf {
        self.runtime_dir().join("bin")
    }

    pub fn python_install_dir(&self) -> PathBuf {
        self.runtime_dir().join("python")
    }

    pub fn venv_dir(&self) -> PathBuf {
        self.runtime_dir().join("venv")
    }

    /// Written by the panic hook when the program crashes; shown on the next start.
    pub fn crash_log(&self) -> PathBuf {
        self.data_dir.join("crash.log")
    }

    /// Downloaded pretrained models (Hugging Face and torchvision caches).
    /// Kept inside the data folder so portable mode and cleanup cover them.
    pub fn models_cache_dir(&self) -> PathBuf {
        self.data_dir.join("models-cache")
    }

    pub fn uv_cache_dir(&self) -> PathBuf {
        self.runtime_dir().join("uv-cache")
    }

    /// The embedded Python worker package is extracted here.
    pub fn worker_dir(&self) -> PathBuf {
        self.data_dir.join("worker")
    }

    pub fn catalog_override(&self) -> PathBuf {
        self.config_dir.join("catalog.json")
    }

    pub fn default_projects_dir() -> PathBuf {
        UserDirs::new()
            .and_then(|u| u.document_dir().map(Path::to_path_buf).or_else(|| Some(u.home_dir().to_path_buf())))
            .unwrap_or_else(|| PathBuf::from("."))
            .join("ModelCraft")
    }

    /// Python executable inside the managed virtual environment.
    pub fn venv_python(&self) -> PathBuf {
        venv_python(&self.venv_dir())
    }
}

pub fn venv_python(venv: &Path) -> PathBuf {
    if cfg!(windows) { venv.join("Scripts").join("python.exe") } else { venv.join("bin").join("python") }
}

pub fn exe_name(name: &str) -> String {
    if cfg!(windows) { format!("{name}.exe") } else { name.to_string() }
}

/// Turns a project name into a safe folder name.
pub fn slugify(name: &str) -> String {
    let mut out = String::new();
    for ch in name.trim().chars() {
        if ch.is_alphanumeric() {
            out.extend(ch.to_lowercase());
        } else if !out.ends_with('-') && !out.is_empty() {
            out.push('-');
        }
    }
    while out.ends_with('-') {
        out.pop();
    }
    if out.is_empty() { "project".into() } else { out.chars().take(48).collect() }
}

/// Size of a directory tree in bytes (best-effort).
pub fn dir_size(path: &Path) -> u64 {
    let mut total = 0;
    let mut stack = vec![path.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else { continue };
        for entry in entries.flatten() {
            let Ok(meta) = entry.metadata() else { continue };
            if meta.is_dir() {
                stack.push(entry.path());
            } else {
                total += meta.len();
            }
        }
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slug() {
        assert_eq!(slugify("Мой проект #1"), "мой-проект-1");
        assert_eq!(slugify("  "), "project");
        assert_eq!(slugify("Cats vs Dogs!"), "cats-vs-dogs");
    }
}
