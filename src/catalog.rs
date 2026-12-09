//! Task types and the curated model catalog.
//!
//! The catalog is a JSON file embedded in the binary (`assets/catalog.json`).
//! Users and maintainers can override it with `<config>/catalog.json` to add
//! models without rebuilding the app.

use serde::{Deserialize, Serialize};

use crate::hardware::{Accelerator, HardwareInfo};
use crate::i18n::{L, t};
use crate::paths::AppPaths;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskKind {
    /// Teach a language model to answer in your style / about your domain (LoRA fine-tuning).
    Chat,
    /// Sort texts into categories (spam, sentiment, topics…).
    TextClassification,
    /// Recognise what is in a picture.
    ImageClassification,
    /// Predict a value from a table (Excel/CSV).
    Tabular,
}

impl TaskKind {
    pub const ALL: [TaskKind; 4] =
        [TaskKind::Chat, TaskKind::TextClassification, TaskKind::ImageClassification, TaskKind::Tabular];

    pub fn icon(self) -> &'static str {
        match self {
            TaskKind::Chat => "💬",
            TaskKind::TextClassification => "🏷",
            TaskKind::ImageClassification => "🖼",
            TaskKind::Tabular => "📊",
        }
    }

    pub fn title(self) -> &'static str {
        match self {
            TaskKind::Chat => t("Чат-бот / ассистент", "Chat bot / assistant"),
            TaskKind::TextClassification => t("Сортировка текстов", "Text classification"),
            TaskKind::ImageClassification => t("Распознавание картинок", "Image recognition"),
            TaskKind::Tabular => t("Прогноз по таблице", "Table prediction"),
        }
    }

    pub fn description(self) -> &'static str {
        match self {
            TaskKind::Chat => t(
                "Научите языковую модель отвечать на вопросы о вашем деле, говорить в нужном стиле или выполнять инструкции.",
                "Teach a language model to answer questions about your domain, talk in your style or follow instructions.",
            ),
            TaskKind::TextClassification => t(
                "Модель будет относить тексты к категориям, которые вы задали примерами.",
                "The model learns to put texts into the categories you show it with examples.",
            ),
            TaskKind::ImageClassification => t(
                "Покажите модели картинки, разложенные по папкам, — и она научится отличать их сама.",
                "Show the model pictures sorted into folders — it learns to tell them apart.",
            ),
            TaskKind::Tabular => t(
                "Загрузите таблицу Excel или CSV и выберите столбец, который нужно предсказывать.",
                "Load an Excel or CSV table and pick the column the model should predict.",
            ),
        }
    }

    pub fn examples(self) -> &'static str {
        match self {
            TaskKind::Chat => t(
                "бот поддержки магазина · помощник по внутренним правилам · ответы в стиле бренда",
                "shop support bot · internal policy helper · on-brand replies",
            ),
            TaskKind::TextClassification => t(
                "спам / не спам · тональность отзывов · тема обращения в поддержку",
                "spam / not spam · review sentiment · support ticket topic",
            ),
            TaskKind::ImageClassification => t(
                "кошки и собаки · брак на производстве · виды растений",
                "cats vs dogs · defects on a production line · plant species",
            ),
            TaskKind::Tabular => t(
                "уйдёт ли клиент · цена квартиры · сдаст ли студент экзамен",
                "will a customer churn · apartment price · will a student pass",
            ),
        }
    }

    pub fn hardware_hint(self) -> &'static str {
        match self {
            TaskKind::Chat => t(
                "Желательна видеокарта; маленькие модели работают и на процессоре",
                "GPU recommended; small models run on CPU",
            ),
            TaskKind::TextClassification => t("Работает на любом ПК", "Runs on any PC"),
            TaskKind::ImageClassification => {
                t("Работает на любом ПК, с видеокартой быстрее", "Runs on any PC, faster with a GPU")
            }
            TaskKind::Tabular => t("Работает на любом ПК за секунды", "Runs on any PC in seconds"),
        }
    }

    /// Python dependency groups required for this task.
    pub fn profiles(self) -> &'static [crate::python_env::Profile] {
        use crate::python_env::Profile::*;
        match self {
            TaskKind::Tabular => &[Base],
            TaskKind::ImageClassification => &[Base, Torch],
            TaskKind::TextClassification => &[Base, Torch, Transformers],
            TaskKind::Chat => &[Base, Torch, Transformers, Llm],
        }
    }

    pub fn api_name(self) -> &'static str {
        match self {
            TaskKind::Chat => "chat",
            TaskKind::TextClassification => "text_classification",
            TaskKind::ImageClassification => "image_classification",
            TaskKind::Tabular => "tabular",
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModelInfo {
    pub task: TaskKind,
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub params: String,
    #[serde(default)]
    pub download_gb: f64,
    #[serde(default)]
    pub languages: Vec<String>,
    /// Memory needed for (LoRA) training on a GPU in 16-bit.
    #[serde(default)]
    pub gpu_gb: f64,
    /// Memory needed with 4-bit quantisation (NVIDIA only).
    #[serde(default)]
    pub gpu_4bit_gb: Option<f64>,
    /// RAM needed to train on the CPU.
    #[serde(default)]
    pub ram_gb: f64,
    /// Is CPU training realistic (minutes–an hour, not days)?
    #[serde(default)]
    pub cpu_friendly: bool,
    #[serde(default)]
    pub recommended: bool,
    #[serde(default)]
    pub license: String,
    #[serde(default)]
    pub desc: L,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Fit {
    /// Fits the GPU comfortably.
    Great,
    /// Fits the GPU thanks to 4-bit compression.
    Compressed,
    /// Will train on the CPU at an acceptable speed.
    CpuOk,
    /// Possible on the CPU, but slow.
    Slow,
    /// Not enough memory.
    NoMemory,
}

impl Fit {
    pub fn label(self) -> &'static str {
        match self {
            Fit::Great => t("✔ Подходит вашему ПК", "✔ Fits your PC"),
            Fit::Compressed => t("✔ Подходит (со сжатием 4-bit)", "✔ Fits (with 4-bit compression)"),
            Fit::CpuOk => t("✔ Пойдёт на процессоре", "✔ Runs on your CPU"),
            Fit::Slow => t("⚠ Будет долго без видеокарты", "⚠ Slow without a GPU"),
            Fit::NoMemory => t("✖ Не хватит памяти", "✖ Not enough memory"),
        }
    }

    pub fn is_ok(self) -> bool {
        self <= Fit::CpuOk
    }
}

impl ModelInfo {
    pub fn fit(&self, hw: &HardwareInfo) -> Fit {
        if self.task == TaskKind::Tabular {
            return if hw.ram_gb + 0.5 >= self.ram_gb { Fit::CpuOk } else { Fit::Slow };
        }
        if hw.accel.is_gpu() {
            if hw.train_mem_gb + 0.25 >= self.gpu_gb {
                return Fit::Great;
            }
            if hw.accel == Accelerator::Cuda
                && let Some(q) = self.gpu_4bit_gb
                && hw.train_mem_gb + 0.25 >= q
            {
                return Fit::Compressed;
            }
        }
        if hw.ram_gb + 0.5 < self.ram_gb {
            return Fit::NoMemory;
        }
        if self.cpu_friendly { Fit::CpuOk } else { Fit::Slow }
    }

    pub fn needs_4bit(&self, hw: &HardwareInfo) -> bool {
        self.fit(hw) == Fit::Compressed
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Catalog {
    pub version: u32,
    pub models: Vec<ModelInfo>,
}

impl Catalog {
    /// The catalog embedded in the program.
    pub fn builtin() -> Self {
        serde_json::from_str(include_str!("../assets/catalog.json")).expect("embedded catalog.json is valid")
    }

    pub fn load(paths: &AppPaths) -> Self {
        let builtin = Catalog::builtin();
        match std::fs::read_to_string(paths.catalog_override()) {
            Ok(text) => match serde_json::from_str::<Catalog>(&text) {
                Ok(custom) if !custom.models.is_empty() => custom,
                _ => builtin,
            },
            Err(_) => builtin,
        }
    }

    pub fn for_task(&self, task: TaskKind) -> impl Iterator<Item = &ModelInfo> {
        self.models.iter().filter(move |m| m.task == task)
    }

    pub fn find(&self, id: &str) -> Option<&ModelInfo> {
        self.models.iter().find(|m| m.id == id)
    }

    /// Best default for a task on this hardware: recommended & fitting, preferring
    /// the strongest model that still fits.
    pub fn suggest(&self, task: TaskKind, hw: Option<&HardwareInfo>) -> Option<&ModelInfo> {
        let mut models: Vec<&ModelInfo> = self.for_task(task).collect();
        let Some(hw) = hw else {
            return models.into_iter().find(|m| m.recommended);
        };
        models.retain(|m| m.fit(hw).is_ok());
        // Prefer recommended ones, then the most demanding that still fits.
        models.sort_by(|a, b| {
            b.recommended.cmp(&a.recommended).then(b.gpu_gb.partial_cmp(&a.gpu_gb).unwrap_or(std::cmp::Ordering::Equal))
        });
        if !hw.accel.is_gpu() {
            // On CPU prefer the lightest recommended model.
            models.sort_by(|a, b| {
                b.recommended
                    .cmp(&a.recommended)
                    .then(a.ram_gb.partial_cmp(&b.ram_gb).unwrap_or(std::cmp::Ordering::Equal))
            });
        }
        models.first().copied().or_else(|| self.for_task(task).next())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hardware::Gpu;

    fn hw(accel: Accelerator, mem: f64, ram: f64) -> HardwareInfo {
        HardwareInfo {
            os: String::new(),
            arch: String::new(),
            cpu: String::new(),
            cores: 8,
            ram_gb: ram,
            gpus: vec![Gpu { name: "x".into(), vendor: "NVIDIA".into(), vram_gb: mem }],
            accel,
            train_mem_gb: mem,
            disk_free_gb: 100.0,
            display_server: None,
        }
    }

    #[test]
    fn embedded_catalog_is_valid() {
        let c: Catalog = serde_json::from_str(include_str!("../assets/catalog.json")).unwrap();
        for task in TaskKind::ALL {
            assert!(c.for_task(task).count() >= 3, "{task:?}");
            assert!(c.for_task(task).any(|m| m.recommended));
        }
    }

    #[test]
    fn fit_logic() {
        let c: Catalog = serde_json::from_str(include_str!("../assets/catalog.json")).unwrap();
        let big = c.find("Qwen/Qwen2.5-7B-Instruct").unwrap();
        assert_eq!(big.fit(&hw(Accelerator::Cuda, 24.0, 32.0)), Fit::Great);
        assert_eq!(big.fit(&hw(Accelerator::Cuda, 12.0, 32.0)), Fit::Compressed);
        assert_eq!(big.fit(&hw(Accelerator::Cpu, 0.0, 16.0)), Fit::NoMemory);
        let small = c.find("Qwen/Qwen2.5-0.5B-Instruct").unwrap();
        assert_eq!(small.fit(&hw(Accelerator::Cpu, 0.0, 16.0)), Fit::CpuOk);
        let s = c.suggest(TaskKind::Chat, Some(&hw(Accelerator::Cpu, 0.0, 16.0))).unwrap();
        assert!(s.cpu_friendly);
        let s = c.suggest(TaskKind::Chat, Some(&hw(Accelerator::Cuda, 8.0, 32.0))).unwrap();
        assert_eq!(s.id, "Qwen/Qwen2.5-1.5B-Instruct");
    }
}
