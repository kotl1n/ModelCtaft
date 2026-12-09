//! Training presets ("Quick / Balanced / Best") and rough time estimates.
//!
//! Beginners never have to understand learning rates: they pick a preset and
//! the numbers below are filled in. Advanced users may tweak them afterwards.

use crate::catalog::{ModelInfo, TaskKind};
use crate::hardware::{Accelerator, HardwareInfo};
use crate::project::{DevicePref, Preset, TrainConfig};

pub fn config_for(task: TaskKind, preset: Preset, model: Option<&ModelInfo>, hw: Option<&HardwareInfo>) -> TrainConfig {
    let gpu = hw.map(|h| h.accel.is_gpu()).unwrap_or(false);
    let mut c = TrainConfig {
        preset,
        epochs: 3,
        learning_rate: 1e-4,
        batch_size: 8,
        grad_accum: 1,
        max_length: 256,
        lora_r: 16,
        lora_alpha: 32,
        use_4bit: false,
        image_size: 224,
        augment: true,
        freeze_backbone: false,
        n_estimators: 300,
        max_depth: 0,
        device: DevicePref::Auto,
        seed: 42,
        customized: false,
    };
    match task {
        TaskKind::Chat => {
            let (epochs, lr, accum, len_gpu, len_cpu, r) = match preset {
                Preset::Quick => (1, 2e-4, 1, 512, 256, 8),
                Preset::Balanced => (3, 2e-4, 2, 1024, 384, 16),
                Preset::Max => (5, 1e-4, 4, 2048, 512, 32),
            };
            c.epochs = epochs;
            c.learning_rate = lr;
            c.batch_size = if gpu { 4 } else { 2 };
            c.grad_accum = accum;
            c.max_length = if gpu { len_gpu } else { len_cpu };
            c.lora_r = r;
            c.lora_alpha = r * 2;
            c.use_4bit = match (model, hw) {
                (Some(m), Some(h)) => m.needs_4bit(h),
                _ => false,
            };
            // Bigger models on smaller GPUs: shorter sequences, smaller batches.
            if let (Some(m), Some(h)) = (model, hw)
                && h.accel.is_gpu()
                && h.train_mem_gb < m.gpu_gb * 1.3
            {
                c.batch_size = 2;
                c.grad_accum *= 2;
                c.max_length = c.max_length.min(1024);
            }
        }
        TaskKind::TextClassification => {
            let (epochs, lr, len) = match preset {
                Preset::Quick => (1, 5e-5, 128),
                Preset::Balanced => (3, 3e-5, 256),
                Preset::Max => (6, 2e-5, 512),
            };
            c.epochs = epochs;
            c.learning_rate = lr;
            c.max_length = len;
            c.batch_size = if gpu { 16 } else { 8 };
        }
        TaskKind::ImageClassification => {
            let (epochs, size, augment) = match preset {
                Preset::Quick => (3, 160, false),
                Preset::Balanced => (8, 224, true),
                Preset::Max => (20, 224, true),
            };
            c.epochs = epochs;
            c.image_size = size;
            c.augment = augment;
            // Without a GPU only the "head" is trained: 10–20x faster, still accurate.
            c.freeze_backbone = preset == Preset::Quick || !gpu;
            c.learning_rate = if c.freeze_backbone { 1e-3 } else { 3e-4 };
            c.batch_size = if gpu { 32 } else { 16 };
        }
        TaskKind::Tabular => {
            let (n, lr) = match preset {
                Preset::Quick => (100, 0.15),
                Preset::Balanced => (300, 0.08),
                Preset::Max => (1000, 0.04),
            };
            c.n_estimators = n;
            c.learning_rate = lr;
            c.epochs = 1;
        }
    }
    c
}

/// Parses "0.5B", "135M", "29M" into billions of parameters.
pub fn params_billions(s: &str) -> f64 {
    let s = s.trim().to_uppercase();
    let (num, mult) = if let Some(n) = s.strip_suffix('B') {
        (n, 1.0)
    } else if let Some(n) = s.strip_suffix('M') {
        (n, 1e-3)
    } else {
        (s.as_str(), 1e-9)
    };
    num.trim().parse::<f64>().map(|v| v * mult).unwrap_or(0.1)
}

/// Rough training time range in seconds: (optimistic, pessimistic).
pub fn estimate_seconds(
    task: TaskKind,
    cfg: &TrainConfig,
    model: Option<&ModelInfo>,
    hw: Option<&HardwareInfo>,
    examples: u64,
) -> Option<(f64, f64)> {
    let hw = hw?;
    let examples = examples.max(1) as f64;
    let train_examples = examples * 0.85;
    let accel = if cfg.device == DevicePref::Cpu { Accelerator::Cpu } else { hw.accel };
    let gpu_speedup = match accel {
        Accelerator::Cuda => 25.0,
        Accelerator::Rocm => 15.0,
        Accelerator::Mps => 6.0,
        Accelerator::Cpu => 1.0,
    };
    let cores = (hw.cores as f64).clamp(2.0, 32.0) / 8.0;
    let params_b = model.map(|m| params_billions(&m.params)).unwrap_or(0.1);
    let epochs = cfg.epochs.max(1) as f64;

    let secs = match task {
        TaskKind::Tabular => {
            let per_row = 2e-5 * (cfg.n_estimators as f64 / 100.0);
            5.0 + train_examples * per_row / cores
        }
        TaskKind::ImageClassification => {
            let size = (cfg.image_size as f64 / 224.0).powi(2);
            let per_img_cpu = 0.004 + params_b * 1000.0 * 0.006;
            let factor = if cfg.freeze_backbone { 0.35 } else { 1.0 };
            20.0 + train_examples * epochs * per_img_cpu * size * factor / cores / gpu_speedup
        }
        TaskKind::TextClassification => {
            let per_sample_cpu = 0.002 + params_b * 1000.0 * 0.0009 * (cfg.max_length as f64 / 128.0);
            30.0 + train_examples * epochs * per_sample_cpu / cores / gpu_speedup
        }
        TaskKind::Chat => {
            let tokens = train_examples * epochs * (cfg.max_length as f64 * 0.35).min(300.0);
            // Tokens per second for LoRA training of a 1B model on 8 CPU cores
            // (measured: Qwen2.5-0.5B, 4 cores, ~40 tokens/s including validation passes).
            let cpu_tps = 60.0 / params_b.max(0.05) * cores;
            let tps = cpu_tps * gpu_speedup * if cfg.use_4bit { 0.7 } else { 1.0 };
            // + model loading, validation passes and sample answers at the end.
            90.0 + tokens / tps * 1.15
        }
    };
    Some((secs * 0.6, secs * 1.8))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_params() {
        assert!((params_billions("0.5B") - 0.5).abs() < 1e-9);
        assert!((params_billions("135M") - 0.135).abs() < 1e-9);
    }

    #[test]
    fn presets_scale_up() {
        let q = config_for(TaskKind::ImageClassification, Preset::Quick, None, None);
        let m = config_for(TaskKind::ImageClassification, Preset::Max, None, None);
        assert!(m.epochs > q.epochs);
        let q = config_for(TaskKind::Tabular, Preset::Quick, None, None);
        let m = config_for(TaskKind::Tabular, Preset::Max, None, None);
        assert!(m.n_estimators > q.n_estimators);
    }
}
