//! Graphics cards in this PC and the inference backend to use for them.
//!
//! OpenVINO drives Intel hardware only (NPU, integrated and Arc GPUs, CPU). For an NVIDIA or AMD
//! card rustAI uses llama.cpp instead: CUDA on NVIDIA, ROCm (HIP) on AMD cards that ROCm supports
//! on Windows, and Vulkan on other AMD cards (or when the CUDA/ROCm build can't see the card).

use std::fmt;
use std::sync::OnceLock;

use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Vendor {
    Nvidia,
    Amd,
    Intel,
    Other,
}

#[derive(Clone, Debug, Serialize)]
pub struct Gpu {
    pub name: String,
    pub vendor: Vendor,
    /// Dedicated memory in bytes (for integrated GPUs, the shared-memory budget Windows reports).
    pub vram_bytes: u64,
    pub integrated: bool,
}

impl Gpu {
    pub fn describe(&self) -> String {
        format!(
            "{} ({:.0} GB{})",
            self.name,
            self.vram_bytes as f64 / 1e9,
            if self.integrated { ", integrated" } else { "" }
        )
    }
}

/// How models run on this machine.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum Backend {
    /// OpenVINO on the NPU, iGPU and CPU (Intel machines).
    #[default]
    Openvino,
    /// llama.cpp with CUDA (NVIDIA).
    Cuda,
    /// llama.cpp with ROCm/HIP (AMD cards supported by ROCm on Windows).
    Rocm,
    /// llama.cpp with Vulkan (other AMD cards, or any GPU with a Vulkan driver).
    Vulkan,
}

impl Backend {
    pub fn as_str(self) -> &'static str {
        match self {
            Backend::Openvino => "openvino",
            Backend::Cuda => "cuda",
            Backend::Rocm => "rocm",
            Backend::Vulkan => "vulkan",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_lowercase().as_str() {
            "openvino" | "ov" => Some(Backend::Openvino),
            "cuda" | "nvidia" => Some(Backend::Cuda),
            "rocm" | "hip" | "amd" => Some(Backend::Rocm),
            "vulkan" | "vk" => Some(Backend::Vulkan),
            _ => None,
        }
    }

    /// Whether models run through llama.cpp (GGUF) rather than OpenVINO.
    pub fn is_llama(self) -> bool {
        self != Backend::Openvino
    }
}

impl fmt::Display for Backend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// The GPUs in this PC, detected once per process.
pub fn detect() -> &'static [Gpu] {
    static GPUS: OnceLock<Vec<Gpu>> = OnceLock::new();
    GPUS.get_or_init(|| {
        let mut gpus = os_gpus();
        // nvidia-smi knows NVIDIA memory exactly (the registry value can be missing).
        for (name, vram) in nvidia_smi_gpus() {
            match gpus.iter_mut().find(|g| g.vendor == Vendor::Nvidia) {
                Some(g) if g.vram_bytes == 0 => g.vram_bytes = vram,
                Some(_) => {}
                None => gpus.push(Gpu {
                    name,
                    vendor: Vendor::Nvidia,
                    vram_bytes: vram,
                    integrated: false,
                }),
            }
        }
        tracing::debug!(?gpus, "GPUs detected");
        gpus
    })
}

/// The discrete NVIDIA/AMD GPU with the most memory, if any.
pub fn best_discrete(gpus: &[Gpu]) -> Option<&Gpu> {
    gpus.iter()
        .filter(|g| !g.integrated && matches!(g.vendor, Vendor::Nvidia | Vendor::Amd))
        .max_by_key(|g| g.vram_bytes)
}

/// The backend for `gpus` when `[gpu] backend = "auto"`: CUDA for NVIDIA, ROCm for AMD cards ROCm
/// supports on Windows, Vulkan for other AMD cards, OpenVINO otherwise.
pub fn auto_backend(gpus: &[Gpu]) -> Backend {
    match best_discrete(gpus) {
        Some(g) if g.vendor == Vendor::Nvidia => {
            if cuda_driver_version().is_some_and(|v| v < 12.0) {
                Backend::Vulkan // driver too old for the CUDA 12 build
            } else {
                Backend::Cuda
            }
        }
        Some(g) if rocm_supported(&g.name) => Backend::Rocm,
        Some(_) => Backend::Vulkan,
        None => Backend::Openvino,
    }
}

/// AMD cards with ROCm (HIP) support on Windows: Radeon RX 6800 and up (RDNA2 gfx1030), the
/// RX 7000 (RDNA3) and RX 9000 (RDNA4) series, matching Radeon PRO cards, and Strix Halo APUs.
pub fn rocm_supported(name: &str) -> bool {
    let re = regex::Regex::new(
        r"(?i)rx\s*(6800|6900|6950|7[6-9]\d\d|9\d\d\d)|pro\s*w(6800|7\d\d\d|9\d\d\d)|radeon\s*(8050s|8060s)",
    )
    .expect("valid regex");
    re.is_match(name)
}

fn vendor_of(name: &str, provider: &str) -> Vendor {
    let s = format!("{name} {provider}").to_lowercase();
    if s.contains("nvidia") {
        Vendor::Nvidia
    } else if s.contains("amd") || s.contains("radeon") || s.contains("advanced micro devices") {
        Vendor::Amd
    } else if s.contains("intel") {
        Vendor::Intel
    } else {
        Vendor::Other
    }
}

/// Integrated GPUs share system memory: Intel graphics other than Arc, and AMD APUs (whose
/// names carry no model number, e.g. "AMD Radeon(TM) Graphics" or "Radeon 780M").
fn is_integrated(name: &str, vendor: Vendor) -> bool {
    let l = name.to_lowercase();
    match vendor {
        Vendor::Intel => !l.contains("arc(tm) a") && !l.contains("arc a") && !l.contains("arc(tm) b") && !l.contains("arc b"),
        Vendor::Amd => {
            let discrete = regex::Regex::new(r"(?i)\brx\s*\d|pro\s*w\d|radeon\s*vii|instinct|radeon\s*pro\s*\d")
                .expect("valid regex");
            !discrete.is_match(name)
        }
        Vendor::Nvidia => false,
        Vendor::Other => true,
    }
}

/// Display adapters from the OS. Windows: the display-class registry keys (name, provider and
/// the 64-bit memory size, which WMI caps at 4 GB).
fn os_gpus() -> Vec<Gpu> {
    if !cfg!(windows) {
        return Vec::new();
    }
    let script = r#"$k='HKLM:\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}'; Get-ChildItem $k -ErrorAction SilentlyContinue | ForEach-Object { $p = Get-ItemProperty $_.PSPath -ErrorAction SilentlyContinue; if ($p.DriverDesc) { "{0}`t{1}`t{2}" -f $p.DriverDesc, $p.'HardwareInformation.qwMemorySize', $p.ProviderName } }"#;
    let Ok(out) = std::process::Command::new("powershell")
        .args(["-NoProfile", "-NonInteractive", "-Command", script])
        .output()
    else {
        return Vec::new();
    };
    parse_os_gpus(&String::from_utf8_lossy(&out.stdout))
}

fn parse_os_gpus(text: &str) -> Vec<Gpu> {
    let mut gpus: Vec<Gpu> = Vec::new();
    for line in text.lines() {
        let mut parts = line.split('\t');
        let name = parts.next().unwrap_or("").trim().to_string();
        if name.is_empty() || name.to_lowercase().contains("basic display") || name.to_lowercase().contains("remote") {
            continue;
        }
        let vram = parts.next().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0);
        let provider = parts.next().unwrap_or("").trim();
        let vendor = vendor_of(&name, provider);
        if gpus.iter().any(|g| g.name == name) {
            continue;
        }
        gpus.push(Gpu {
            integrated: is_integrated(&name, vendor),
            name,
            vendor,
            vram_bytes: vram,
        });
    }
    gpus
}

/// (name, memory bytes) for each NVIDIA GPU, from nvidia-smi (empty if it isn't installed).
fn nvidia_smi_gpus() -> Vec<(String, u64)> {
    let Ok(out) = std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=name,memory.total", "--format=csv,noheader,nounits"])
        .output()
    else {
        return Vec::new();
    };
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter_map(|l| {
            let (name, mib) = l.rsplit_once(',')?;
            Some((name.trim().to_string(), mib.trim().parse::<u64>().ok()? * 1024 * 1024))
        })
        .collect()
}

/// The newest CUDA version the installed NVIDIA driver supports, from nvidia-smi's header, if
/// nvidia-smi is available.
pub fn cuda_driver_version() -> Option<f32> {
    static V: OnceLock<Option<f32>> = OnceLock::new();
    *V.get_or_init(|| {
        let out = std::process::Command::new("nvidia-smi").output().ok()?;
        parse_cuda_version(&String::from_utf8_lossy(&out.stdout))
    })
}

/// "CUDA Version: 12.4" (older drivers) or "CUDA UMD Version: 13.5" (621.x and newer).
fn parse_cuda_version(text: &str) -> Option<f32> {
    let re = regex::Regex::new(r"CUDA (?:UMD )?Version:\s*(\d+(?:\.\d+)?)").ok()?;
    re.captures(text)?[1].parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_registry_lines() {
        let text = "Intel(R) Graphics\t19327352832\tIntel Corporation\n\
                    NVIDIA GeForce RTX 4070 Laptop GPU\t8585740288\tNVIDIA\n\
                    Microsoft Basic Display Adapter\t\tMicrosoft\n";
        let g = parse_os_gpus(text);
        assert_eq!(g.len(), 2);
        assert!(g[0].integrated && g[0].vendor == Vendor::Intel);
        assert!(!g[1].integrated && g[1].vendor == Vendor::Nvidia);
        assert_eq!(best_discrete(&g).unwrap().vram_bytes, 8585740288);
    }

    #[test]
    fn cuda_version_from_nvidia_smi() {
        let new = "| NVIDIA-SMI 621.47                 KMD Version: 621.47        CUDA UMD Version: 13.5     |";
        let old = "| NVIDIA-SMI 552.22                 Driver Version: 552.22         CUDA Version: 12.4     |";
        assert_eq!(parse_cuda_version(new), Some(13.5));
        assert_eq!(parse_cuda_version(old), Some(12.4));
        assert_eq!(parse_cuda_version("no GPU"), None);
    }

    #[test]
    fn amd_integrated_vs_discrete() {
        assert!(is_integrated("AMD Radeon(TM) Graphics", Vendor::Amd));
        assert!(is_integrated("AMD Radeon 780M Graphics", Vendor::Amd));
        assert!(!is_integrated("AMD Radeon RX 7900 XTX", Vendor::Amd));
        assert!(!is_integrated("Intel(R) Arc(TM) A770 Graphics", Vendor::Intel));
        assert!(is_integrated("Intel(R) Iris(R) Xe Graphics", Vendor::Intel));
    }

    #[test]
    fn rocm_list() {
        assert!(rocm_supported("AMD Radeon RX 7900 XTX"));
        assert!(rocm_supported("AMD Radeon RX 6800 XT"));
        assert!(rocm_supported("AMD Radeon RX 9070 XT"));
        assert!(rocm_supported("AMD Radeon PRO W7800"));
        assert!(!rocm_supported("AMD Radeon RX 6600"));
        assert!(!rocm_supported("AMD Radeon RX 580"));
    }

    #[test]
    fn backend_choice() {
        let amd_old = vec![Gpu {
            name: "AMD Radeon RX 6600".into(),
            vendor: Vendor::Amd,
            vram_bytes: 8 << 30,
            integrated: false,
        }];
        assert_eq!(auto_backend(&amd_old), Backend::Vulkan);
        let amd_new = vec![Gpu {
            name: "AMD Radeon RX 7800 XT".into(),
            ..amd_old[0].clone()
        }];
        assert_eq!(auto_backend(&amd_new), Backend::Rocm);
        let intel = vec![Gpu {
            name: "Intel(R) Graphics".into(),
            vendor: Vendor::Intel,
            vram_bytes: 16 << 30,
            integrated: true,
        }];
        assert_eq!(auto_backend(&intel), Backend::Openvino);
    }
}
