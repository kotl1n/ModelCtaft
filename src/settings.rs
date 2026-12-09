//! User settings, stored as JSON in the config directory.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::i18n::Lang;
use crate::paths::AppPaths;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum ThemeChoice {
    #[default]
    System,
    Dark,
    Light,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum RendererChoice {
    /// wgpu (Vulkan / Metal / DirectX 12), falls back to OpenGL automatically.
    #[default]
    Auto,
    /// Force OpenGL — useful for old GPUs, VMs and some remote desktops.
    OpenGl,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    /// `None` — follow the system language.
    pub lang: Option<Lang>,
    pub theme: ThemeChoice,
    pub ui_scale: f32,
    pub projects_dir: PathBuf,
    /// Empty — managed Python (recommended). Otherwise a path to the user's own interpreter.
    pub custom_python: String,
    /// `auto`, `cpu`, `cu126`, `cu128`, `rocm6.4`, … (passed to `uv --torch-backend`).
    pub torch_backend: String,
    /// Hugging Face token for gated models (stored locally only).
    pub hf_token: String,
    /// Optional Hugging Face mirror, e.g. `https://hf-mirror.com`.
    pub hf_endpoint: String,
    /// Do not touch the network when training (models must already be downloaded).
    pub offline: bool,
    pub renderer: RendererChoice,
    pub recent_projects: Vec<PathBuf>,
    /// Was the welcome tour shown?
    pub onboarding_done: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            lang: None,
            theme: ThemeChoice::System,
            ui_scale: 1.0,
            projects_dir: AppPaths::default_projects_dir(),
            custom_python: String::new(),
            torch_backend: "auto".into(),
            hf_token: String::new(),
            hf_endpoint: String::new(),
            offline: false,
            renderer: RendererChoice::Auto,
            recent_projects: Vec::new(),
            onboarding_done: false,
        }
    }
}

impl Settings {
    pub fn load(paths: &AppPaths) -> Self {
        std::fs::read_to_string(paths.settings_file())
            .ok()
            .and_then(|s| serde_json::from_str::<Settings>(&s).ok())
            .map(|mut s| {
                s.ui_scale = s.ui_scale.clamp(0.6, 2.5);
                if s.torch_backend.trim().is_empty() {
                    s.torch_backend = "auto".into();
                }
                s
            })
            .unwrap_or_default()
    }

    pub fn save(&self, paths: &AppPaths) -> anyhow::Result<()> {
        std::fs::create_dir_all(&paths.config_dir)?;
        let tmp = paths.settings_file().with_extension("json.tmp");
        std::fs::write(&tmp, serde_json::to_string_pretty(self)?)?;
        std::fs::rename(tmp, paths.settings_file())?;
        Ok(())
    }

    pub fn effective_lang(&self) -> Lang {
        self.lang.unwrap_or_else(Lang::from_system)
    }
}
