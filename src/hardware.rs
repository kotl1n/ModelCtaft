//! Hardware detection: what the user's computer can realistically train.
//!
//! Detection is done natively (no Python needed) so the wizard can recommend
//! models and pick the right PyTorch build *before* anything is installed.

use std::process::Command;

use serde::{Deserialize, Serialize};

use crate::i18n::t;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Accelerator {
    /// NVIDIA GPU with CUDA.
    Cuda,
    /// AMD GPU with ROCm (Linux only).
    Rocm,
    /// Apple Silicon GPU (Metal Performance Shaders).
    Mps,
    Cpu,
}

impl Accelerator {
    pub fn label(self) -> &'static str {
        match self {
            Accelerator::Cuda => "NVIDIA CUDA",
            Accelerator::Rocm => "AMD ROCm",
            Accelerator::Mps => "Apple Metal (MPS)",
            Accelerator::Cpu => t("Только процессор", "CPU only"),
        }
    }

    pub fn is_gpu(self) -> bool {
        self != Accelerator::Cpu
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Gpu {
    pub name: String,
    pub vendor: String,
    pub vram_gb: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HardwareInfo {
    pub os: String,
    pub arch: String,
    pub cpu: String,
    pub cores: usize,
    pub ram_gb: f64,
    pub gpus: Vec<Gpu>,
    pub accel: Accelerator,
    /// Memory available for training on the accelerator (VRAM, or a share of
    /// unified memory on Apple Silicon, or RAM for CPU).
    pub train_mem_gb: f64,
    pub disk_free_gb: f64,
    pub display_server: Option<String>,
}

impl HardwareInfo {
    pub fn summary(&self) -> String {
        let gpu = self
            .gpus
            .first()
            .map(|g| crate::tf!("{} ({:.0} ГБ)", "{} ({:.0} GB)", g.name, g.vram_gb))
            .unwrap_or_else(|| t("нет видеокарты", "no GPU").to_string());
        crate::tf!("{} · {:.0} ГБ ОЗУ · {}", "{} · {:.0} GB RAM · {}", self.cpu_short(), self.ram_gb, gpu)
    }

    pub fn cpu_short(&self) -> String {
        let cpu = self.cpu.replace("(R)", "").replace("(TM)", "").replace("CPU", "");
        let cpu = cpu.split('@').next().unwrap_or("").split_whitespace().collect::<Vec<_>>().join(" ");
        if cpu.is_empty() { format!("{} cores", self.cores) } else { cpu }
    }

    /// The `--torch-backend` value for uv when the user left it on "auto".
    pub fn torch_backend(&self) -> &'static str {
        match self.accel {
            // uv detects the CUDA driver version itself and picks a matching wheel.
            Accelerator::Cuda => "auto",
            Accelerator::Rocm => "rocm6.4",
            Accelerator::Mps => "auto",
            Accelerator::Cpu => "cpu",
        }
    }
}

pub fn detect(data_dir: &std::path::Path) -> HardwareInfo {
    use sysinfo::{CpuRefreshKind, Disks, MemoryRefreshKind, RefreshKind, System};

    let os = System::long_os_version().unwrap_or_else(|_| std::env::consts::OS.to_string());
    let arch = std::env::consts::ARCH.to_string();

    let (cpu, ram_gb) = match System::new_with_specifics(
        RefreshKind::nothing().with_memory(MemoryRefreshKind::everything()).with_cpu(CpuRefreshKind::everything()),
    ) {
        Ok(sys) => {
            let cpu = sys.cpus().first().map(|c| c.brand().trim().to_string()).unwrap_or_default();
            (cpu, sys.total_memory() as f64 / 1024f64.powi(3))
        }
        Err(_) => (String::new(), 0.0),
    };
    let cores = System::physical_core_count()
        .ok()
        .or_else(|| std::thread::available_parallelism().ok().map(|n| n.get()))
        .unwrap_or(1);

    let disk_free_gb = Disks::new_with_refreshed_list()
        .ok()
        .and_then(|disks| {
            // The data dir may not exist yet: match its closest mount point.
            let target = data_dir.to_path_buf();
            disks
                .iter()
                .filter(|d| target.starts_with(d.mount_point()))
                .max_by_key(|d| d.mount_point().as_os_str().len())
                .map(|d| d.available_space() as f64 / 1024f64.powi(3))
        })
        .unwrap_or(0.0);

    let mut gpus = nvidia_gpus();
    let mut accel = if gpus.is_empty() { Accelerator::Cpu } else { Accelerator::Cuda };

    if gpus.is_empty() {
        if cfg!(target_os = "macos") && arch == "aarch64" {
            gpus.push(Gpu {
                name: if cpu.is_empty() { "Apple Silicon".into() } else { format!("{cpu} GPU") },
                vendor: "Apple".into(),
                vram_gb: ram_gb,
            });
            accel = Accelerator::Mps;
        } else {
            gpus = other_gpus();
            if cfg!(target_os = "linux") && gpus.iter().any(|g| g.vendor == "AMD" && g.vram_gb >= 4.0) {
                accel = Accelerator::Rocm;
            }
        }
    }

    let train_mem_gb = match accel {
        Accelerator::Cuda | Accelerator::Rocm => gpus.iter().map(|g| g.vram_gb).fold(0.0, f64::max),
        // Unified memory: the OS and apps need their share.
        Accelerator::Mps => ram_gb * 0.65,
        Accelerator::Cpu => ram_gb * 0.7,
    };

    let display_server = if cfg!(target_os = "linux") {
        Some(if std::env::var_os("WAYLAND_DISPLAY").is_some() {
            format!("Wayland ({})", std::env::var("XDG_CURRENT_DESKTOP").unwrap_or_else(|_| "compositor".into()))
        } else {
            format!("X11 ({})", std::env::var("XDG_CURRENT_DESKTOP").unwrap_or_else(|_| "WM".into()))
        })
    } else {
        None
    };

    HardwareInfo { os, arch, cpu, cores, ram_gb, gpus, accel, train_mem_gb, disk_free_gb, display_server }
}

fn hidden_command(program: &str) -> Command {
    #[allow(unused_mut)]
    let mut cmd = Command::new(program);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    cmd
}

fn nvidia_gpus() -> Vec<Gpu> {
    let output =
        hidden_command("nvidia-smi").args(["--query-gpu=name,memory.total", "--format=csv,noheader,nounits"]).output();
    let Ok(output) = output else { return Vec::new() };
    if !output.status.success() {
        return Vec::new();
    }
    parse_nvidia_smi(&String::from_utf8_lossy(&output.stdout))
}

fn parse_nvidia_smi(text: &str) -> Vec<Gpu> {
    text.lines()
        .filter_map(|line| {
            let (name, mem) = line.rsplit_once(',')?;
            let mib: f64 = mem.trim().parse().ok()?;
            Some(Gpu { name: name.trim().to_string(), vendor: "NVIDIA".into(), vram_gb: mib / 1024.0 })
        })
        .collect()
}

fn other_gpus() -> Vec<Gpu> {
    let mut result = Vec::new();
    #[cfg(target_os = "linux")]
    {
        // amdgpu exposes VRAM size in sysfs — no ROCm tools required.
        if let Ok(entries) = std::fs::read_dir("/sys/class/drm") {
            for entry in entries.flatten() {
                let name = entry.file_name().to_string_lossy().to_string();
                if !name.starts_with("card") || name.contains('-') {
                    continue;
                }
                let dev = entry.path().join("device");
                let vendor = std::fs::read_to_string(dev.join("vendor")).unwrap_or_default();
                if vendor.trim() != "0x1002" {
                    continue;
                }
                let vram = std::fs::read_to_string(dev.join("mem_info_vram_total"))
                    .ok()
                    .and_then(|s| s.trim().parse::<f64>().ok())
                    .unwrap_or(0.0)
                    / 1024f64.powi(3);
                result.push(Gpu { name: "AMD Radeon".into(), vendor: "AMD".into(), vram_gb: vram });
            }
        }
    }
    if result.is_empty()
        && let Ok(gpus) = sysinfo::Gpus::new_with_refreshed_list()
    {
        for gpu in &gpus {
            let vendor = gpu.vendor().unwrap_or("").to_string();
            let name = gpu.model().unwrap_or("GPU").to_string();
            let vram_gb = gpu.total_memory().unwrap_or(0) as f64 / 1024f64.powi(3);
            let vendor = if vendor.to_lowercase().contains("amd") || vendor.contains("1002") {
                "AMD".to_string()
            } else if vendor.to_lowercase().contains("intel") {
                "Intel".to_string()
            } else {
                vendor
            };
            result.push(Gpu { name, vendor, vram_gb });
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_nvidia_smi() {
        let gpus = parse_nvidia_smi("NVIDIA GeForce RTX 4070, 12282\nTesla T4, 15360\n");
        assert_eq!(gpus.len(), 2);
        assert_eq!(gpus[0].name, "NVIDIA GeForce RTX 4070");
        assert!((gpus[0].vram_gb - 11.99).abs() < 0.01);
    }
}
