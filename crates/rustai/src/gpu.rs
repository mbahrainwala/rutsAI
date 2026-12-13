//! Graphics cards in this PC and the inference backend to use for them.
//!
//! OpenVINO drives Intel hardware only (NPU, integrated and Arc GPUs, CPU). For an NVIDIA or AMD
//! card rustAI uses llama.cpp instead: CUDA on NVIDIA, ROCm (HIP) on AMD cards that ROCm supports
//! on Windows, and Vulkan on other AMD cards (or when the CUDA/ROCm build can't see the card).

use std::fmt;
use std::sync::OnceLock;

use serde::{Deserialize, Serialize};

pub use agent::hw::{Gpu, Vendor, best_discrete, detect};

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
    fn cuda_version_from_nvidia_smi() {
        let new = "| NVIDIA-SMI 621.47                 KMD Version: 621.47        CUDA UMD Version: 13.5     |";
        let old = "| NVIDIA-SMI 552.22                 Driver Version: 552.22         CUDA Version: 12.4     |";
        assert_eq!(parse_cuda_version(new), Some(13.5));
        assert_eq!(parse_cuda_version(old), Some(12.4));
        assert_eq!(parse_cuda_version("no GPU"), None);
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
