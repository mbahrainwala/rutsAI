//! Model names without a publisher, such as `Qwen3` or `Qwen3.8-27B`: find the family's official
//! sizes on Hugging Face and pick the version that suits this machine. That's GGUF on an
//! NVIDIA/AMD GPU when it fits there, otherwise OpenVINO's pre-converted INT4 for the CPU.

use anyhow::{Result, bail};
use serde_json::Value;

use super::{gguf_gpu_bytes, hub, total_ram};
use crate::device::Device;

/// One size of a model family, and how it would run here.
#[derive(Clone, Debug, PartialEq)]
pub struct Choice {
    /// The official repo, e.g. `Qwen/Qwen3-8B`.
    pub repo: String,
    pub params_b: f64,
    /// What to pull: the official repo (for GGUF on the GPU) or an OpenVINO export.
    pub pull: String,
    /// The device to pull for.
    pub device: Device,
    /// Rough download size.
    pub est_bytes: u64,
    /// Runs split between the GPU and RAM (an MoE model too big for the GPU, at ~3 bits).
    pub split: bool,
}

impl Choice {
    pub fn describe(&self) -> String {
        format!(
            "{:<32} {:>6.1}B  ~{:>5.1} GB  {}",
            self.repo,
            self.params_b,
            self.est_bytes as f64 / 1e9,
            match self.device {
                Device::Dgpu if self.split => "GPU+RAM (GGUF, llama.cpp; MoE, ~3-bit)".to_string(),
                Device::Dgpu => "GPU (GGUF, llama.cpp)".to_string(),
                _ if self.pull != self.repo => format!("CPU ({})", self.pull),
                _ => "CPU (converted to OpenVINO INT4 here)".to_string(),
            }
        )
    }
}

use agent::recommend::{
    GGUF_OFFLOAD_BYTES_PER_PARAM, GGUF_Q4_BYTES_PER_PARAM, fits_ram, is_gguf_only, is_moe_name,
    offload_budget, ov_int4_bytes_per_param,
};

/// Whether `arg` names a model rather than a `publisher/repo`.
pub fn is_bare_name(arg: &str) -> bool {
    let a = arg.trim().trim_start_matches("https://huggingface.co/");
    !a.is_empty() && !a.contains('/')
}

/// The sizes of the family `name` (or the one size, if `name` includes it) that can run on this
/// machine, smallest first, and the index of the recommended one: the biggest that fits the GPU,
/// else the biggest that fits in RAM. `device` restricts the choice to one device.
pub fn choices(
    name: &str,
    gpu: Option<&crate::llama::Resolved>,
    device: Option<Device>,
) -> Result<(Vec<Choice>, usize)> {
    let name = name.trim();
    // Find the official publisher among all results, then list all of its sizes (a search over
    // every publisher can bury some sizes under fine-tunes).
    let mut found = official_sizes(name, &hub::search_models_detailed(name, None));
    if let Some(owner) = found
        .first()
        .and_then(|(r, _)| r.split('/').next())
        .map(str::to_string)
    {
        let all = official_sizes(name, &hub::search_models_detailed(name, Some(&owner)));
        if !all.is_empty() {
            found = all;
        }
    }
    if found.is_empty() {
        bail!(
            "no model named '{name}' found on Hugging Face (try a full repo id such as Qwen/Qwen3-8B, \
             or a family name such as Qwen3)"
        );
    }
    let gpu_bytes = gpu.map(|g| g.device.total_bytes).unwrap_or(0);
    let ram = total_ram();
    let mut out: Vec<Choice> = Vec::new();
    // The smallest size at ~3 bits, for the message when nothing fits.
    let smallest_low = found
        .iter()
        .map(|(_, b)| b * 1e9 * GGUF_OFFLOAD_BYTES_PER_PARAM)
        .fold(f64::INFINITY, f64::min);
    for (repo, b) in found {
        let gguf = (b * 1e9 * GGUF_Q4_BYTES_PER_PARAM) as u64;
        let moe = is_moe_name(&repo);
        let ov = (b * 1e9 * ov_int4_bytes_per_param(moe)) as u64;
        let on_gpu = gpu.is_some() && gguf_gpu_bytes(gguf) <= gpu_bytes;
        let gguf_only = is_gguf_only(&repo);
        // An MoE model too big for the GPU still runs well split between GPU and RAM at a
        // ~3-bit quant; for GGUF-only families that is the only way.
        let low = (b * 1e9 * GGUF_OFFLOAD_BYTES_PER_PARAM) as u64;
        let split = gpu.is_some() && moe && gguf_only && low <= offload_budget(ram, gpu_bytes);
        let choice = if (on_gpu || split) && device.is_none_or(|d| d == Device::Dgpu) {
            Choice {
                repo: repo.clone(),
                params_b: b,
                pull: repo,
                device: Device::Dgpu,
                est_bytes: if on_gpu { gguf } else { low },
                split: !on_gpu,
            }
        } else if !gguf_only && device.is_none_or(|d| d != Device::Dgpu) && fits_ram(ov, ram, moe) {
            // CPU: OpenVINO's own INT4 export when there is one (no local conversion needed).
            let pull = hub::openvino_alternatives(&repo)
                .into_iter()
                .find(|r| !r.contains("-cw-"))
                .unwrap_or_else(|| repo.clone());
            Choice {
                repo,
                params_b: b,
                pull,
                device: device.unwrap_or(Device::Cpu),
                est_bytes: ov,
                split: false,
            }
        } else {
            continue;
        };
        out.push(choice);
    }
    if out.is_empty() && is_gguf_only(name) && gpu.is_none() {
        bail!(
            "'{name}' only runs on llama.cpp (OpenVINO can't convert it), which needs an NVIDIA or \
             AMD GPU here (or set [gpu] backend = \"vulkan\" in config.toml). Without one, try \
             `rustai pull Qwen3.8-27B` for the CPU"
        );
    }
    if out.is_empty()
        && is_gguf_only(name)
        && let Some(g) = gpu
    {
        let need = smallest_low;
        bail!(
            "'{name}' needs ~{:.0} GB of GPU memory and RAM together even at ~3 bits; this machine \
             can give it ~{:.0} GB ({:.1} GB on {} + 65% of {:.0} GB RAM)",
            need / 1e9,
            offload_budget(ram, gpu_bytes) as f64 / 1e9,
            g.device.total_bytes as f64 / 1e9,
            g.device.name,
            ram as f64 / 1e9
        );
    }
    if out.is_empty() {
        bail!(
            "'{name}' has no size that fits this machine ({:.0} GB RAM{})",
            ram as f64 / 1e9,
            gpu.map(|g| format!(
                ", {:.1} GB on {}",
                g.device.total_bytes as f64 / 1e9,
                g.device.name
            ))
            .unwrap_or_default()
        );
    }
    let best = recommend(&out);
    Ok((out, best))
}

/// The biggest choice that runs on the GPU, else the biggest overall.
fn recommend(choices: &[Choice]) -> usize {
    let biggest = |dgpu: bool| {
        choices
            .iter()
            .enumerate()
            .filter(|(_, c)| !dgpu || c.device == Device::Dgpu)
            .max_by(|a, b| a.1.params_b.total_cmp(&b.1.params_b))
            .map(|(i, _)| i)
    };
    biggest(true).or_else(|| biggest(false)).unwrap_or(0)
}

/// The official sizes of `name` among search results: repos named `<name>-<size>B` (optionally
/// `-A<active>B` for MoE, and `-Instruct`/`-Thinking`/`-it` variants), from the publisher with
/// the most downloads, one per size (the most downloaded), smallest first. If `name` already
/// includes a size, that size alone. Quantized re-uploads, fine-tunes and other families
/// (`Qwen3` doesn't match `Qwen3.5` or `Qwen3-Coder`) are left out.
fn official_sizes(name: &str, list: &[Value]) -> Vec<(String, f64)> {
    let exact_size = super::draft::params_from_name(name).is_some();
    let pattern = if exact_size {
        format!(
            r"(?i)^{}(?:-(?:Instruct|Thinking|Chat|it)(?:-\d{{4}})?)?$",
            regex::escape(name)
        )
    } else {
        format!(
            r"(?i)^{}-\d+(?:\.\d+)?B(?:-A\d+(?:\.\d+)?B)?(?:-(?:Instruct|Thinking|Chat|it)(?:-\d{{4}})?)?$",
            regex::escape(name)
        )
    };
    let Ok(re) = regex::Regex::new(&pattern) else {
        return Vec::new();
    };
    let usable = ["text-generation", "image-text-to-text"];
    let matches: Vec<(&str, &str, u64, Option<f64>)> = list
        .iter()
        .filter_map(|m| {
            let id = m["id"].as_str()?;
            let (owner, repo) = id.split_once('/')?;
            let tag = m["pipeline_tag"].as_str().unwrap_or("text-generation");
            (re.is_match(repo) && usable.contains(&tag)).then(|| {
                let params = m["safetensors"]["total"].as_f64().map(|p| p / 1e9);
                (id, owner, m["downloads"].as_u64().unwrap_or(0), params)
            })
        })
        .collect();
    // The official publisher: the one whose matching repos are downloaded most.
    let mut by_owner: std::collections::HashMap<&str, u64> = Default::default();
    for (_, owner, dl, _) in &matches {
        *by_owner.entry(owner).or_default() += dl;
    }
    let Some(owner) = by_owner
        .into_iter()
        .max_by_key(|(_, dl)| *dl)
        .map(|(o, _)| o)
    else {
        return Vec::new();
    };
    // One repo per size: the most downloaded.
    let mut best: Vec<(String, f64, u64)> = Vec::new();
    for (id, o, dl, params) in matches {
        if o != owner {
            continue;
        }
        let Some(b) = params.or_else(|| super::draft::params_from_name(id).map(|p| p / 1e9)) else {
            continue;
        };
        let size_key = super::draft::params_from_name(id)
            .map(|p| p / 1e9)
            .unwrap_or(b);
        match best.iter_mut().find(|(r, _, _)| {
            super::draft::params_from_name(r)
                .map(|p| p / 1e9)
                .unwrap_or(-1.0)
                == size_key
        }) {
            Some(slot) if slot.2 >= dl => {}
            Some(slot) => *slot = (id.to_string(), b, dl),
            None => best.push((id.to_string(), b, dl)),
        }
    }
    best.sort_by(|a, b| a.1.total_cmp(&b.1));
    best.into_iter().map(|(r, b, _)| (r, b)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn m(id: &str, params_b: f64, downloads: u64, tag: &str) -> Value {
        json!({"id": id, "downloads": downloads, "pipeline_tag": tag,
               "safetensors": {"total": params_b * 1e9}})
    }

    fn listing() -> Vec<Value> {
        vec![
            m("Qwen/Qwen3.8-27B", 27.8, 4_163_194, "image-text-to-text"),
            m(
                "Qwen/Qwen3.8-Flash-Next",
                180.0,
                543_515,
                "image-text-to-text",
            ),
            m("Qwen/Qwen3.5-9B", 9.7, 4_567_556, "image-text-to-text"),
            m(
                "Qwen/Qwen3-4B-Instruct-2507",
                4.0,
                17_011_756,
                "text-generation",
            ),
            m("Qwen/Qwen3-4B", 4.0, 3_121_558, "text-generation"),
            m("Qwen/Qwen3-8B", 8.2, 5_310_738, "text-generation"),
            m("Qwen/Qwen3-14B", 14.8, 12_921_260, "text-generation"),
            m("Qwen/Qwen3-30B-A3B", 30.5, 1_000_000, "text-generation"),
            m(
                "Qwen/Qwen3-Coder-30B-A3B-Instruct",
                30.5,
                1_778_585,
                "text-generation",
            ),
            m(
                "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
                1.9,
                1_231_189,
                "text-to-speech",
            ),
            m(
                "Qwen/Qwen3-VL-8B-Instruct",
                8.8,
                3_327_790,
                "image-text-to-text",
            ),
            m("unsloth/Qwen3-8B", 8.2, 900_000, "text-generation"),
            m("Qwen/Qwen3-8B-AWQ", 8.2, 800_000, "text-generation"),
        ]
    }

    #[test]
    fn family_sizes() {
        let q3 = official_sizes("Qwen3", &listing());
        let repos: Vec<&str> = q3.iter().map(|(r, _)| r.as_str()).collect();
        // One per size, the most downloaded; no Qwen3.5/3.8, Coder, VL, TTS, quants or re-uploads.
        assert_eq!(
            repos,
            [
                "Qwen/Qwen3-4B-Instruct-2507",
                "Qwen/Qwen3-8B",
                "Qwen/Qwen3-14B",
                "Qwen/Qwen3-30B-A3B"
            ]
        );
        let q38 = official_sizes("qwen3.8", &listing());
        assert_eq!(q38, [("Qwen/Qwen3.8-27B".to_string(), 27.8)]);
        // A name with a size picks that size.
        assert_eq!(
            official_sizes("Qwen3-14B", &listing())[0].0,
            "Qwen/Qwen3-14B"
        );
        assert!(official_sizes("Llama9", &listing()).is_empty());
    }

    #[test]
    fn qwen4_has_one_official_size() {
        let list = vec![
            m("Qwen/Qwen4-35B-A3B", 56.8, 455_790, "image-text-to-text"),
            m(
                "Qwen/Qwen4-35B-A3B-FP8",
                56.8,
                456_751,
                "image-text-to-text",
            ),
            m(
                "unsloth/Qwen4-35B-A3B-GGUF",
                56.8,
                90_000,
                "image-text-to-text",
            ),
        ];
        assert_eq!(
            official_sizes("Qwen4", &list),
            [("Qwen/Qwen4-35B-A3B".to_string(), 56.8)]
        );
    }

    #[test]
    fn recommends_biggest_on_gpu_else_biggest() {
        let c = |b: f64, device| Choice {
            repo: format!("x/{b}"),
            params_b: b,
            pull: String::new(),
            device,
            est_bytes: 0,
            split: false,
        };
        let mixed = [
            c(4.0, Device::Dgpu),
            c(8.2, Device::Dgpu),
            c(14.8, Device::Cpu),
        ];
        assert_eq!(recommend(&mixed), 1);
        assert_eq!(recommend(&[c(27.8, Device::Cpu)]), 0);
    }

    /// Live lookup on Hugging Face: `cargo test -p rustai --release live_lookup -- --ignored --nocapture`.
    #[test]
    #[ignore = "network"]
    fn live_lookup() {
        let gpu = crate::llama::Resolved {
            backend: crate::gpu::Backend::Cuda,
            exe: std::path::PathBuf::new(),
            device: crate::llama::LlamaDevice {
                id: "CUDA0".into(),
                name: "RTX 5060 Laptop GPU (8 GB)".into(),
                total_bytes: 8123 << 20,
                free_bytes: 7043 << 20,
            },
        };
        for name in ["Qwen3", "Qwen3.8", "Qwen3.8-27B", "Qwen3.5"] {
            let (c, best) = choices(name, Some(&gpu), None).unwrap();
            println!("== {name}");
            for (i, ch) in c.iter().enumerate() {
                println!(
                    "  {}{}. {}",
                    if i == best { "*" } else { " " },
                    i + 1,
                    ch.describe()
                );
            }
        }
    }

    #[test]
    fn bare_names() {
        assert!(is_bare_name("Qwen3.8"));
        assert!(is_bare_name("Qwen3-8B"));
        assert!(!is_bare_name("Qwen/Qwen3-8B"));
        assert!(!is_bare_name("https://huggingface.co/Qwen/Qwen3-8B"));
    }
}
