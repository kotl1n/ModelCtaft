//! A project = one model the user is training. Stored as
//! `<projects_dir>/<slug>/project.json` plus `runs/<run-id>/…` with each
//! training run's config, event log and resulting model.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use chrono::{DateTime, Local};
use serde::{Deserialize, Serialize};

use crate::catalog::TaskKind;
use crate::i18n::t;
use crate::paths::slugify;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, Default)]
pub enum Step {
    #[default]
    Task,
    Model,
    Data,
    Settings,
    Train,
    Test,
}

impl Step {
    pub const ALL: [Step; 6] = [Step::Task, Step::Model, Step::Data, Step::Settings, Step::Train, Step::Test];

    pub fn index(self) -> usize {
        Step::ALL.iter().position(|s| *s == self).unwrap_or(0)
    }

    pub fn from_index(i: usize) -> Step {
        Step::ALL[i.min(Step::ALL.len() - 1)]
    }

    pub fn title(self) -> &'static str {
        match self {
            Step::Task => t("Задача", "Task"),
            Step::Model => t("Модель", "Model"),
            Step::Data => t("Данные", "Data"),
            Step::Settings => t("Настройка", "Settings"),
            Step::Train => t("Обучение", "Training"),
            Step::Test => t("Проверка и экспорт", "Test & export"),
        }
    }

    pub fn subtitle(self) -> &'static str {
        match self {
            Step::Task => t("Что должна уметь ваша модель?", "What should your model do?"),
            Step::Model => t(
                "Выберите основу — уже обученную модель, которую мы доучим",
                "Pick a base — a pre-trained model we will fine-tune",
            ),
            Step::Data => {
                t("Покажите примеры, на которых модель будет учиться", "Show the examples the model will learn from")
            }
            Step::Settings => t(
                "Выберите режим обучения — или оставьте рекомендуемый",
                "Choose a training mode — or keep the recommended one",
            ),
            Step::Train => t("Запустите обучение и наблюдайте за прогрессом", "Start training and watch the progress"),
            Step::Test => {
                t("Попробуйте модель в деле и сохраните результат", "Try the model, check it and save the result")
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum Preset {
    Quick,
    #[default]
    Balanced,
    Max,
}

impl Preset {
    pub const ALL: [Preset; 3] = [Preset::Quick, Preset::Balanced, Preset::Max];

    pub fn title(self) -> &'static str {
        match self {
            Preset::Quick => t("⚡ Быстрая проверка", "⚡ Quick test"),
            Preset::Balanced => t("⚖ Сбалансированно", "⚖ Balanced"),
            Preset::Max => t("🏆 Максимальное качество", "🏆 Best quality"),
        }
    }

    pub fn description(self) -> &'static str {
        match self {
            Preset::Quick => t(
                "Короткое обучение, чтобы убедиться, что всё работает. Качество будет скромным.",
                "A short run to make sure everything works. Quality will be modest.",
            ),
            Preset::Balanced => {
                t("Рекомендуем. Хорошее качество за разумное время.", "Recommended. Good quality in reasonable time.")
            }
            Preset::Max => t(
                "Дольше учится и внимательнее к деталям. Для финальной версии модели.",
                "Trains longer and more carefully. For the final version of your model.",
            ),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum DevicePref {
    #[default]
    Auto,
    Cpu,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum ProblemKind {
    #[default]
    Auto,
    Classification,
    Regression,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DataConfig {
    pub path: String,
    /// Excel sheet name (empty = first sheet).
    pub sheet: String,
    // Text classification
    pub text_col: String,
    pub label_col: String,
    // Chat
    pub prompt_col: String,
    pub response_col: String,
    pub system_prompt: String,
    // Tabular
    pub target_col: String,
    pub problem: ProblemKind,
    pub ignored_cols: Vec<String>,
    /// Share of the data held out to check the model (0.05–0.4).
    pub val_split: f32,
}

impl Default for DataConfig {
    fn default() -> Self {
        Self {
            path: String::new(),
            sheet: String::new(),
            text_col: String::new(),
            label_col: String::new(),
            prompt_col: String::new(),
            response_col: String::new(),
            system_prompt: String::new(),
            target_col: String::new(),
            problem: ProblemKind::Auto,
            ignored_cols: Vec::new(),
            val_split: 0.15,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TrainConfig {
    pub preset: Preset,
    pub epochs: u32,
    pub learning_rate: f64,
    pub batch_size: u32,
    pub grad_accum: u32,
    pub max_length: u32,
    pub lora_r: u32,
    pub lora_alpha: u32,
    pub use_4bit: bool,
    pub image_size: u32,
    pub augment: bool,
    pub freeze_backbone: bool,
    pub n_estimators: u32,
    pub max_depth: u32,
    pub device: DevicePref,
    pub seed: u64,
    /// Did the user touch advanced settings? (Then presets don't overwrite silently.)
    pub customized: bool,
}

impl Default for TrainConfig {
    fn default() -> Self {
        crate::presets::config_for(TaskKind::Tabular, Preset::Balanced, None, None)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum RunStatus {
    Running,
    Done,
    Stopped,
    Failed,
}

impl RunStatus {
    pub fn label(self) -> &'static str {
        match self {
            RunStatus::Running => t("идёт", "running"),
            RunStatus::Done => t("готово", "done"),
            RunStatus::Stopped => t("остановлено", "stopped"),
            RunStatus::Failed => t("ошибка", "failed"),
        }
    }

    pub fn has_model(self) -> bool {
        matches!(self, RunStatus::Done | RunStatus::Stopped)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RunRecord {
    pub id: String,
    pub started: DateTime<Local>,
    pub duration_s: f64,
    pub status: RunStatus,
    pub model_id: String,
    pub output_dir: PathBuf,
    #[serde(default)]
    pub metrics: BTreeMap<String, f64>,
    #[serde(default)]
    pub error: Option<String>,
    /// Training mode the run used (older projects don't have it).
    #[serde(default)]
    pub preset: Option<Preset>,
}

impl RunRecord {
    /// The run left a usable model (a stop before the first step leaves none).
    pub fn has_model(&self) -> bool {
        self.status.has_model() && self.output_dir.join("modelcraft.json").exists()
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Project {
    pub format: u32,
    pub name: String,
    pub created: DateTime<Local>,
    pub modified: DateTime<Local>,
    pub task: Option<TaskKind>,
    pub model_id: String,
    pub custom_model: bool,
    pub data: DataConfig,
    pub train: TrainConfig,
    pub step: Step,
    pub runs: Vec<RunRecord>,
    /// Set when the project is a lab lesson.
    pub lesson: Option<crate::lessons::LessonProgress>,
    #[serde(skip)]
    pub dir: PathBuf,
}

impl Default for Project {
    fn default() -> Self {
        let now = Local::now();
        Self {
            format: 1,
            name: String::new(),
            created: now,
            modified: now,
            task: None,
            model_id: String::new(),
            custom_model: false,
            data: DataConfig::default(),
            train: TrainConfig::default(),
            step: Step::Task,
            runs: Vec::new(),
            lesson: None,
            dir: PathBuf::new(),
        }
    }
}

const PROJECT_FILE: &str = "project.json";

impl Project {
    pub fn create(projects_dir: &Path, name: &str) -> anyhow::Result<Project> {
        let base = slugify(name);
        let mut dir = projects_dir.join(&base);
        let mut n = 2;
        while dir.exists() {
            dir = projects_dir.join(format!("{base}-{n}"));
            n += 1;
        }
        std::fs::create_dir_all(&dir)?;
        let project = Project { name: name.trim().to_string(), dir, ..Default::default() };
        project.save()?;
        Ok(project)
    }

    pub fn load(dir: &Path) -> anyhow::Result<Project> {
        let text = std::fs::read_to_string(dir.join(PROJECT_FILE))?;
        let mut project: Project = serde_json::from_str(&text)?;
        project.dir = dir.to_path_buf();
        // A run that was "running" when the app closed did not finish.
        for run in &mut project.runs {
            if run.status == RunStatus::Running {
                run.status = if run.output_dir.join("modelcraft.json").exists() {
                    RunStatus::Stopped
                } else {
                    RunStatus::Failed
                };
            }
        }
        Ok(project)
    }

    pub fn save(&self) -> anyhow::Result<()> {
        std::fs::create_dir_all(&self.dir)?;
        let tmp = self.dir.join("project.json.tmp");
        std::fs::write(&tmp, serde_json::to_string_pretty(self)?)?;
        std::fs::rename(&tmp, self.dir.join(PROJECT_FILE))?;
        Ok(())
    }

    pub fn touch_and_save(&mut self) {
        self.modified = Local::now();
        if let Err(e) = self.save() {
            eprintln!("failed to save project: {e:#}");
        }
    }

    pub fn runs_dir(&self) -> PathBuf {
        self.dir.join("runs")
    }

    pub fn data_dir(&self) -> PathBuf {
        self.dir.join("data")
    }

    pub fn latest_model_run(&self) -> Option<&RunRecord> {
        self.runs.iter().rev().find(|r| r.has_model())
    }

    /// All projects in a folder, newest first.
    pub fn list(projects_dir: &Path) -> Vec<Project> {
        let mut out = Vec::new();
        if let Ok(entries) = std::fs::read_dir(projects_dir) {
            for entry in entries.flatten() {
                if entry.path().join(PROJECT_FILE).exists()
                    && let Ok(p) = Project::load(&entry.path())
                {
                    out.push(p);
                }
            }
        }
        out.sort_by_key(|p| std::cmp::Reverse(p.modified));
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn create_save_load_roundtrip() {
        let tmp = std::env::temp_dir().join(format!("mc-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let mut p = Project::create(&tmp, "Тест проект").unwrap();
        p.task = Some(TaskKind::Chat);
        p.model_id = "Qwen/Qwen2.5-0.5B-Instruct".into();
        p.save().unwrap();
        let p2 = Project::create(&tmp, "Тест проект").unwrap();
        assert_ne!(p.dir, p2.dir);
        let loaded = Project::load(&p.dir).unwrap();
        assert_eq!(loaded.task, Some(TaskKind::Chat));
        assert_eq!(Project::list(&tmp).len(), 2);
        std::fs::remove_dir_all(&tmp).unwrap();
    }
}
