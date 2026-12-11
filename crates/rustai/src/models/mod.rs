//! Model management: support check, Hugging Face download, OpenVINO conversion, local registry.

pub mod convert;
pub mod hub;
pub mod registry;
pub mod support;

pub use registry::{ModelEntry, Registry};

use anyhow::{Result, bail};

use crate::device::{Device, ModelKind};
use crate::paths::Paths;

/// Where pull progress goes: the terminal (with progress bars and live converter output) or a
/// callback (percent lines and captured converter output, e.g. streamed to a remote client).
#[derive(Clone, Copy)]
pub struct Progress<'a> {
    pub log: &'a (dyn Fn(&str) + Sync),
    pub interactive: bool,
}

impl Progress<'_> {
    pub fn say(&self, msg: &str) {
        (self.log)(msg)
    }
}

pub struct PullOptions {
    /// Pull even if the architecture is not on the tested list, the device is not recommended
    /// for it, or it looks too big for this machine's memory.
    pub force: bool,
    pub trust_remote_code: bool,
    /// Keep the original HF checkpoint after conversion.
    pub keep_source: bool,
    /// Where it will run; `None` picks NPU for dense text models, CPU otherwise.
    pub device: Option<Device>,
}

/// Total physical memory in bytes.
pub fn total_ram() -> u64 {
    let mut sys = sysinfo::System::new();
    sys.refresh_memory();
    sys.total_memory()
}

/// Practical ceiling for the NPU (NPU 3720: ~8B parameters at INT4).
const NPU_MAX_BYTES: u64 = 6_000_000_000;

/// Decide whether `device` can hold a model of `est` bytes. Errors are overridable with `force`
/// (returned as warnings instead).
pub fn check_fit(
    a: &support::Assessment,
    device: Device,
    est: u64,
    ram: u64,
    force: bool,
) -> Result<Vec<String>> {
    let gb = |b: u64| b as f64 / 1e9;
    let mut warnings = Vec::new();
    let mut problem = |msg: String| -> Result<()> {
        if force {
            warnings.push(format!("{msg} — continuing because of --force"));
            Ok(())
        } else {
            bail!("{msg}. Use --force to try anyway.")
        }
    };
    if device == Device::Npu {
        if let support::Verdict::OffNpu(why) = &a.verdict {
            problem(format!(
                "{} can't run on the NPU: {why} (use --device cpu or --device igpu)",
                a.describe()
            ))?;
        }
        if est > NPU_MAX_BYTES {
            problem(format!(
                "~{:.1} GB at INT4 is beyond what the NPU handles well (~{:.0} GB, about 8B parameters); use --device cpu",
                gb(est),
                gb(NPU_MAX_BYTES)
            ))?;
        }
    }
    if ram > 0 {
        // The model must sit in RAM next to the OS and its KV cache.
        let limit = match device {
            // The iGPU can address roughly half of system memory.
            Device::Igpu => ram / 2,
            _ => ram * 85 / 100,
        };
        if est > limit {
            problem(format!(
                "this model needs ~{:.1} GB of memory but {} on this machine can use ~{:.1} GB (of {:.1} GB RAM)",
                gb(est),
                device.as_str().to_uppercase(),
                gb(limit),
                gb(ram)
            ))?;
        } else if est > ram / 2 {
            warnings.push(format!(
                "this model uses ~{:.1} GB of your {:.1} GB RAM; close other apps before loading it",
                gb(est),
                gb(ram)
            ));
        }
    }
    Ok(warnings)
}

/// Download (and if needed convert) `repo`, register it, and return its entry.
pub fn pull(paths: &Paths, repo: &str, opts: &PullOptions, p: Progress) -> Result<ModelEntry> {
    let repo = repo
        .trim()
        .trim_start_matches("https://huggingface.co/")
        .trim_end_matches('/');
    if repo.split('/').count() != 2 {
        bail!("expected a Hugging Face repo id like `Qwen/Qwen2.5-7B-Instruct`");
    }
    p.say(&format!("Looking up {repo}…"));
    let info = hub::repo_info(repo)?;
    let config = if info.has("config.json") {
        hub::fetch_json(repo, "config.json")?
    } else {
        serde_json::json!({})
    };
    let a = support::assess(&config);

    match &a.verdict {
        support::Verdict::Npu => p.say(&format!(
            "✓ {}: dense text model, runs on the NPU",
            a.describe()
        )),
        support::Verdict::OffNpu(why) => p.say(&format!(
            "✓ {}: runs on the CPU or iGPU ({why})",
            a.describe()
        )),
        support::Verdict::No(why) if !opts.force => bail!("{repo} cannot run in rustAI: {why}"),
        support::Verdict::Unknown(why) if !opts.force => {
            bail!("{repo}: {why}. Re-run with --force to try anyway.")
        }
        support::Verdict::No(why) | support::Verdict::Unknown(why) => {
            p.say(&format!("! {why} — continuing because of --force"))
        }
    }
    let device = opts.device.unwrap_or_else(|| a.default_device());

    let preconverted = info.is_openvino();
    let est = if preconverted {
        info.bytes(|f| f.ends_with(".bin"))
    } else {
        let st = info.bytes(|f| !f.contains('/') && f.ends_with(".safetensors"));
        let src = if st > 0 {
            st
        } else {
            info.bytes(|f| !f.contains('/') && f.ends_with(".bin"))
        };
        support::estimate_int4_bytes(&config, src)
    };
    p.say(&format!(
        "  Device: {} · estimated size at INT4: ~{:.1} GB",
        device.as_str().to_uppercase(),
        est as f64 / 1e9
    ));
    if !preconverted {
        // optimum-cli loads the whole original checkpoint into RAM to convert it.
        let src = info
            .bytes(|f| !f.contains('/') && (f.ends_with(".safetensors") || f.ends_with(".bin")));
        let ram = total_ram();
        if ram > 0 && src > ram * 9 / 10 {
            let alts = hub::openvino_alternatives(repo);
            let hint = match alts.first() {
                Some(alt) => format!(
                    " A pre-converted INT4 version exists — pull that instead:\n  rustai pull {alt}   (or: rai pull {alt})"
                ),
                None => {
                    " Look for a pre-converted OpenVINO INT4 version on huggingface.co/OpenVINO."
                        .into()
                }
            };
            let msg = format!(
                "converting {repo} needs ~{:.0} GB of RAM to load the original {:.0} GB checkpoint, but this machine has {:.0} GB.{hint}",
                src as f64 / 1e9,
                src as f64 / 1e9,
                ram as f64 / 1e9
            );
            if opts.force {
                p.say(&format!(
                    "! {msg}\n  Continuing because of --force (expect heavy swapping or failure)."
                ));
            } else {
                bail!(msg);
            }
        }
    }
    for w in check_fit(&a, device, est, total_ram(), opts.force)? {
        p.say(&format!("! {w}"));
    }

    let id = registry::id_for_repo(repo);
    let out = paths.models().join(&id);
    if preconverted {
        p.say("Repo is already in OpenVINO format; downloading directly.");
        hub::download_files(repo, &hub::select_openvino_files(&info), &out, p)?;
        if device == Device::Npu {
            warn_if_not_npu_layout(&out, p);
        }
    } else {
        let files = hub::select_source_files(&info, opts.trust_remote_code);
        if !files
            .iter()
            .any(|f| f.ends_with(".safetensors") || f.ends_with(".bin"))
        {
            bail!("{repo} has no Transformers weights (safetensors/bin) to convert");
        }
        let src = paths.sources().join(&id);
        p.say(&format!("Downloading {} source files…", files.len()));
        hub::download_files(repo, &files, &src, p)?;
        if out.exists() {
            std::fs::remove_dir_all(&out)?;
        }
        convert::convert(paths, &src, &out, a.kind, device, opts.trust_remote_code, p)?;
        if !opts.keep_source {
            let _ = std::fs::remove_dir_all(&src);
        }
    }

    let kind = if out.join("openvino_language_model.xml").exists() {
        ModelKind::Vlm
    } else {
        a.kind
    };
    let entry = ModelEntry {
        id: id.clone(),
        repo: repo.to_string(),
        size_bytes: registry::dir_size(&out),
        path: out,
        model_type: a.model_type.clone(),
        preconverted,
        device,
        kind,
        moe: a.moe,
        added: chrono::Utc::now().to_rfc3339(),
    };
    let mut reg = Registry::load(paths)?;
    reg.upsert(entry.clone());
    reg.save(paths)?;
    Ok(entry)
}

/// Move an installed model to another device. Warns (via the returned notes) when the model was
/// quantized for a different device; refuses devices it cannot run on unless `force`.
pub fn set_device(
    paths: &Paths,
    id: &str,
    device: Device,
    force: bool,
) -> Result<(ModelEntry, Vec<String>)> {
    let mut reg = Registry::load(paths)?;
    let Some(mut m) = reg.get(id).cloned() else {
        bail!("model '{id}' is not installed")
    };
    let cfg: serde_json::Value = std::fs::read_to_string(m.path.join("config.json"))
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or_default();
    let a = support::assess(&cfg);
    let mut notes = check_fit(&a, device, m.size_bytes, total_ram(), force)?;
    if device == Device::Npu && !is_npu_layout(&m.path) {
        notes.push(
            "this model was not quantized symmetric channel-wise; it may compile slowly or fail on the NPU \
             (re-pull with --device npu to convert it for the NPU)"
                .into(),
        );
    }
    m.device = device;
    reg.upsert(m.clone());
    reg.save(paths)?;
    Ok((m, notes))
}

/// Delete a model's files and registry entry.
pub fn remove(paths: &Paths, id: &str) -> Result<ModelEntry> {
    let mut reg = Registry::load(paths)?;
    let Some(m) = reg.remove(id) else {
        bail!("model '{id}' is not installed")
    };
    if m.path.starts_with(paths.models()) && m.path.exists() {
        std::fs::remove_dir_all(&m.path).map_err(|e| {
            anyhow::anyhow!(
                "deleting {}: {e} (is the model still loaded by a running server?)",
                m.path.display()
            )
        })?;
    }
    reg.save(paths)?;
    Ok(m)
}

/// (bits, group_size) of the main weights, from the hint optimum leaves in openvino_config.json.
fn quant_layout(dir: &std::path::Path) -> Option<(Option<i64>, Option<i64>)> {
    let text = std::fs::read_to_string(dir.join("openvino_config.json")).ok()?;
    let v: serde_json::Value = serde_json::from_str(&text).ok()?;
    let q = &v["quantization_config"];
    // VLM exports nest per-submodel configs.
    let q = if q["quantization_configs"]["lm_model"].is_object() {
        &q["quantization_configs"]["lm_model"]
    } else {
        q
    };
    Some((q["bits"].as_i64(), q["group_size"].as_i64()))
}

/// The NPU works best with symmetric channel-wise INT4.
fn is_npu_layout(dir: &std::path::Path) -> bool {
    match quant_layout(dir) {
        Some((bits, group)) => bits == Some(4) && group.is_none_or(|g| g == -1),
        None => true, // unknown: don't nag
    }
}

/// Group-quantized or FP16 IR may fail to compile or run slowly on the NPU.
fn warn_if_not_npu_layout(dir: &std::path::Path, p: Progress) {
    if !is_npu_layout(dir) {
        let (bits, group) = quant_layout(dir).unwrap_or_default();
        p.say(&format!(
            "! This export is not INT4 channel-wise (bits={bits:?}, group_size={group:?}). \
             It may compile slowly or fail on the NPU; prefer `*-int4-cw-ov` repos or convert from the original weights."
        ));
    }
}

/// Whether the model's chat template accepts a `system` message (Gemma's does not).
pub fn supports_system_role(model_dir: &std::path::Path) -> bool {
    let mut tpl = String::new();
    for f in ["chat_template.jinja", "tokenizer_config.json"] {
        if let Ok(t) = std::fs::read_to_string(model_dir.join(f)) {
            tpl.push_str(&t);
        }
    }
    !tpl.contains("System role not supported")
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const GB: u64 = 1_000_000_000;

    #[test]
    fn fit_rules() {
        let dense = support::assess(&json!({"model_type": "qwen2"}));
        let vlm = support::assess(&json!({"model_type": "qwen3_5", "vision_config": {}}));
        let ram = 31 * GB;
        // Small dense model on the NPU: fine.
        assert!(
            check_fit(&dense, Device::Npu, 2 * GB, ram, false)
                .unwrap()
                .is_empty()
        );
        // Too big for the NPU.
        assert!(check_fit(&dense, Device::Npu, 15 * GB, ram, false).is_err());
        // VLM on the NPU: refused, allowed with force (as a warning).
        assert!(check_fit(&vlm, Device::Npu, 2 * GB, ram, false).is_err());
        assert_eq!(
            check_fit(&vlm, Device::Npu, 2 * GB, ram, true)
                .unwrap()
                .len(),
            1
        );
        // 16 GB VLM: OK on CPU with a memory warning, too big for the iGPU.
        assert_eq!(
            check_fit(&vlm, Device::Cpu, 16 * GB, ram, false)
                .unwrap()
                .len(),
            1
        );
        assert!(check_fit(&vlm, Device::Igpu, 16 * GB, ram, false).is_err());
        // 40 GB does not fit in 31 GB.
        assert!(check_fit(&vlm, Device::Cpu, 40 * GB, ram, false).is_err());
    }
}
