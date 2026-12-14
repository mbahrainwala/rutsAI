//! Where a model runs. All three share the same system DRAM (unified memory): the NPU and the
//! integrated GPU are on the SoC, so nothing is copied across PCIe. A discrete GPU never runs a main
//! model; only a small speculative-decoding draft may use an Intel discrete GPU (see `dgpu`).

use std::fmt;

use serde::{Deserialize, Serialize};

#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, clap::ValueEnum,
)]
#[serde(rename_all = "lowercase")]
pub enum Device {
    /// Intel NPU (default for dense text models).
    #[default]
    Npu,
    /// CPU cores (MoE, hybrid/SSM and vision models; any size that fits in RAM).
    Cpu,
    /// The integrated Intel GPU (OpenVINO; never a discrete GPU).
    Igpu,
    /// A discrete NVIDIA or AMD GPU, through llama.cpp (CUDA, ROCm or Vulkan; GGUF models only).
    Dgpu,
}

impl Device {
    pub fn as_str(self) -> &'static str {
        match self {
            Device::Npu => "npu",
            Device::Cpu => "cpu",
            Device::Igpu => "igpu",
            Device::Dgpu => "dgpu",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_lowercase().as_str() {
            "npu" => Some(Device::Npu),
            "cpu" => Some(Device::Cpu),
            "igpu" | "gpu" => Some(Device::Igpu),
            "dgpu" | "nvidia" | "cuda" | "amd" | "rocm" => Some(Device::Dgpu),
            _ => None,
        }
    }
}

impl fmt::Display for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ModelKind {
    /// Text-only LLM (`LLMPipeline`).
    #[default]
    Llm,
    /// Vision-language model (`VLMPipeline`); accepts images, works text-only too.
    Vlm,
}

/// OpenVINO device names available on this machine for each rustAI device.
#[derive(Clone, Debug, Default)]
pub struct DeviceMap {
    pub npu: bool,
    /// OpenVINO name of the integrated GPU, e.g. "GPU.0".
    pub igpu: Option<String>,
    /// Discrete GPUs OpenVINO can see; never used for main models.
    pub excluded: Vec<String>,
    /// OpenVINO name of an Intel discrete GPU (e.g. Arc), usable for draft models only.
    pub dgpu: Option<String>,
    /// Peak FP16 throughput (GOPS) OpenVINO reports per device ("npu", "igpu", "dgpu"), used to
    /// guess which device runs a draft faster when nothing has been measured.
    pub gops: std::collections::BTreeMap<String, f64>,
}

impl DeviceMap {
    /// The OpenVINO device string for `d`, or an error explaining why it is unavailable.
    pub fn resolve(&self, d: Device) -> anyhow::Result<String> {
        match d {
            Device::Cpu => Ok("CPU".into()),
            Device::Npu if self.npu => Ok("NPU".into()),
            Device::Npu => {
                anyhow::bail!("this machine's NPU is not visible to OpenVINO (run `rustai doctor`)")
            }
            Device::Igpu => self
                .igpu
                .clone()
                .ok_or_else(|| anyhow::anyhow!("no integrated Intel GPU is visible to OpenVINO")),
            Device::Dgpu => anyhow::bail!(
                "discrete GPUs run GGUF models through llama.cpp, not OpenVINO models; \
                 pull the model again with `--device dgpu` to get its GGUF version"
            ),
        }
    }
}

/// FP16 GOPS from OpenVINO's `DEVICE_GOPS` property, e.g. "{f16:4096,f32:2048,i8:8192}"
/// (falls back to half the INT8 figure).
pub fn parse_gops(v: &str) -> Option<f64> {
    let get = |key: &str| {
        v.trim_matches(|c| c == '{' || c == '}')
            .split(',')
            .filter_map(|kv| kv.split_once(':'))
            .find(|(k, _)| k.trim() == key)
            .and_then(|(_, n)| n.trim().parse::<f64>().ok())
            .filter(|n| *n > 0.0)
    };
    get("f16").or_else(|| get("i8").map(|n| n / 2.0))
}

#[cfg(test)]
mod tests {
    #[test]
    fn gops() {
        assert_eq!(
            super::parse_gops("{f16:4096,f32:2048,i8:8192,u8:8192}"),
            Some(4096.0)
        );
        assert_eq!(
            super::parse_gops("{bf16:0,f16:5734.4,f32:0,i8:11468.8}"),
            Some(5734.4)
        );
        assert_eq!(super::parse_gops("{i8:100}"), Some(50.0));
        assert_eq!(super::parse_gops(""), None);
    }
}
