//! Where a model runs. All three share the same system DRAM (unified memory): the NPU and the
//! integrated GPU are on the SoC, so nothing is copied across PCIe. A discrete GPU is never used.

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
    /// The integrated Intel GPU (never a discrete GPU).
    Igpu,
}

impl Device {
    pub fn as_str(self) -> &'static str {
        match self {
            Device::Npu => "npu",
            Device::Cpu => "cpu",
            Device::Igpu => "igpu",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_lowercase().as_str() {
            "npu" => Some(Device::Npu),
            "cpu" => Some(Device::Cpu),
            "igpu" | "gpu" => Some(Device::Igpu),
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
    /// Discrete GPUs OpenVINO can see; listed only to show they are excluded.
    pub excluded: Vec<String>,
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
        }
    }
}
