//! Model management: support check, Hugging Face download, OpenVINO conversion, local registry.

pub mod context;
pub mod convert;
pub mod draft;
pub mod gguf;
pub mod hub;
pub mod names;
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

#[derive(Clone)]
pub struct PullOptions {
    /// Pull even if the architecture is not on the tested list, the device is not recommended
    /// for it, or it looks too big for this machine's memory.
    pub force: bool,
    pub trust_remote_code: bool,
    /// Keep the original HF checkpoint after conversion.
    pub keep_source: bool,
    /// Where it will run; `None` picks NPU for dense text models, CPU otherwise.
    pub device: Option<Device>,
    /// Find and pull a speculative-decoding draft for large models (`None`: don't).
    pub speculative: Option<crate::config::SpeculativeConfig>,
    /// The llama.cpp GPU backend, when this machine has one (NVIDIA/AMD). Models that fit in
    /// its memory are pulled as GGUF and run there; others fall back to OpenVINO.
    pub gpu: Option<crate::llama::Resolved>,
    /// GGUF quantization to pull (e.g. `UD-IQ3_XXS`), instead of rustAI's choice.
    pub quant: Option<String>,
}

/// Memory a GGUF model needs on the GPU: weights plus room for the KV cache and buffers.
pub fn gguf_gpu_bytes(weights: u64) -> u64 {
    agent::recommend::gguf_gpu_bytes(weights)
}

/// Total physical memory in bytes.
pub fn total_ram() -> u64 {
    agent::hw::total_ram()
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
    if names::is_bare_name(repo) {
        // A model name such as `Qwen3` or `Qwen3.8-27B`: the version that suits this machine.
        p.say(&format!("Looking up the sizes of {repo}…"));
        let (choices, best) = names::choices(repo, opts.gpu.as_ref(), opts.device)?;
        let pick = &choices[best];
        p.say(&format!("✓ {}", pick.describe()));
        let opts = PullOptions {
            device: Some(pick.device),
            ..opts.clone()
        };
        return pull(paths, &pick.pull, &opts, p);
    }
    if repo.split('/').count() != 2 {
        bail!("expected a Hugging Face repo id like `Qwen/Qwen2.5-7B-Instruct`");
    }
    if let Some(entry) = try_pull_gguf(paths, repo, opts, p)? {
        return Ok(entry);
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
        draft: None,
        draft_searched: false,
        // New weights: earlier speed measurements no longer apply.
        draft_bench: Default::default(),
        format: registry::ModelFormat::Openvino,
        gguf: None,
        mmproj: None,
    };
    finish_pull(paths, entry, opts, p)
}

/// Register a pulled model (keeping a draft chosen earlier) and give it a draft if it is big.
fn finish_pull(
    paths: &Paths,
    entry: ModelEntry,
    opts: &PullOptions,
    p: Progress,
) -> Result<ModelEntry> {
    let mut reg = Registry::load(paths)?;
    // Re-pulling keeps a draft chosen earlier.
    let entry = match reg.get(&entry.id) {
        Some(old) => ModelEntry {
            draft: old.draft.clone(),
            draft_searched: old.draft_searched,
            ..entry
        },
        None => entry,
    };
    reg.upsert(entry.clone());
    reg.save(paths)?;
    drop(reg);

    if let Some(sc) = &opts.speculative {
        match draft::ensure_draft(paths, &entry.id, sc, opts.gpu.as_ref(), p) {
            Ok(_) => {}
            Err(e) => p.say(&format!(
                "! Could not set up a speculative decoding draft: {e:#} (the model works without one; retry with `rustai draft {}`)",
                entry.id
            )),
        }
        if let Some(updated) = Registry::load(paths)?.get(&entry.id) {
            return Ok(updated.clone());
        }
    }
    Ok(entry)
}

/// Pull a GGUF version of `repo` for the llama.cpp backend when that applies: the machine has
/// an NVIDIA/AMD GPU and the model fits in its memory (or `--device dgpu` asks for it), or
/// `repo` is itself a GGUF repo. `Ok(None)` means "use the OpenVINO path".
fn try_pull_gguf(
    paths: &Paths,
    repo: &str,
    opts: &PullOptions,
    p: Progress,
) -> Result<Option<ModelEntry>> {
    let explicit = opts.device == Some(Device::Dgpu);
    let is_gguf_repo = repo.to_lowercase().ends_with("-gguf");
    if !explicit && !is_gguf_repo && (opts.gpu.is_none() || opts.device.is_some()) {
        return Ok(None);
    }
    if is_gguf_repo && matches!(opts.device, Some(Device::Npu | Device::Igpu)) {
        bail!(
            "{repo} is a GGUF model: it runs on llama.cpp (--device dgpu or cpu), not on the NPU or iGPU"
        );
    }
    let Some(gpu) = &opts.gpu else {
        if explicit || is_gguf_repo {
            bail!(
                "{repo}: GGUF models run on llama.cpp, which needs an NVIDIA or AMD GPU here \
                 (or set [gpu] backend = \"vulkan\" in config.toml)"
            );
        }
        return Ok(None);
    };
    p.say(&format!(
        "Looking for a GGUF version of {repo} for {} ({})…",
        gpu.device.name, gpu.backend
    ));
    let Some((grepo, info, files)) = gguf::find_repo(repo, false, opts.quant.as_deref(), None)?
    else {
        if let Some(q) = &opts.quant {
            let have = hub::repo_info(repo)
                .map(|i| gguf::quants(&i).join(", "))
                .unwrap_or_default();
            bail!(
                "no {q} GGUF of {repo} found on Hugging Face{}",
                if have.is_empty() {
                    String::new()
                } else {
                    format!(" (it has: {have})")
                }
            );
        }
        if explicit || is_gguf_repo {
            bail!("no GGUF version of {repo} found on Hugging Face");
        }
        p.say("  No GGUF version found; using OpenVINO instead.");
        return Ok(None);
    };
    let gb = |b: u64| b as f64 / 1e9;
    // A mixture-of-experts model too big for the GPU runs well split between GPU and RAM, at
    // the best quant that fits both (e.g. UD-IQ3_XXS of Qwen4-35B-A3B on 8.5 GB + 34 GB).
    let budget = agent::recommend::offload_budget(total_ram(), gpu.device.total_bytes);
    let moe = agent::recommend::is_moe_name(&grepo);
    let mut files = files;
    if opts.quant.is_none()
        && moe
        && opts.device != Some(Device::Cpu)
        && gguf_gpu_bytes(files.bytes) > gpu.device.total_bytes
        && files.bytes > budget
        && let Some(smaller) = gguf::pick_files(&info, false, None, Some(budget))
    {
        p.say(&format!(
            "  {} ({:.1} GB) is more than this GPU and RAM hold; using {} ({:.1} GB) instead",
            files.quant,
            gb(files.bytes),
            smaller.quant,
            gb(smaller.bytes)
        ));
        files = smaller;
    }
    let split = moe && files.bytes <= budget && (explicit || is_gguf_repo);
    let need = gguf_gpu_bytes(files.bytes);
    let fits = need <= gpu.device.total_bytes;
    let device = match opts.device {
        Some(Device::Cpu) => Device::Cpu,
        _ if fits => Device::Dgpu,
        _ if split => {
            p.say(&format!(
                "  ~{:.1} GB is more than the {:.1} GB on {}: it's a mixture-of-experts model, so \
                 llama.cpp runs it split between the GPU and RAM",
                gb(need),
                gb(gpu.device.total_bytes),
                gpu.device.name
            ));
            Device::Dgpu
        }
        _ if explicit && opts.force => {
            p.say(&format!(
                "! ~{:.1} GB doesn't fit in {:.1} GB of GPU memory; llama.cpp will keep part of it on the CPU (--force)",
                gb(need),
                gb(gpu.device.total_bytes)
            ));
            Device::Dgpu
        }
        _ if explicit => bail!(
            "{grepo} ({}) needs ~{:.1} GB but {} has {:.1} GB. Use --force to run it partly on the CPU, \
             or leave out --device to use OpenVINO on the CPU/iGPU",
            files.quant,
            gb(need),
            gpu.device.name,
            gb(gpu.device.total_bytes)
        ),
        // Weights that don't fit in RAM either would be paged from disk for every token.
        _ if is_gguf_repo && files.bytes > budget && !opts.force => bail!(
            "{grepo} ({}, {:.1} GB) is more than this machine holds: ~{:.1} GB of GPU memory and \
             RAM together. Pick a smaller quant with --quant (`rustai pull {grepo} --quant IQ2_M`, \
             for example) or use --force to try anyway",
            files.quant,
            gb(files.bytes),
            gb(budget)
        ),
        _ if is_gguf_repo => Device::Cpu,
        _ => {
            p.say(&format!(
                "  {grepo} ({}) needs ~{:.1} GB, more than the {:.1} GB on {}: using OpenVINO on the CPU/iGPU instead.",
                files.quant,
                gb(need),
                gb(gpu.device.total_bytes),
                gpu.device.name
            ));
            return Ok(None);
        }
    };
    p.say(&format!(
        "✓ {grepo} · {} · {:.1} GB · runs on {} ({})",
        files.quant,
        gb(files.bytes),
        if device == Device::Dgpu {
            gpu.device.name.as_str()
        } else {
            "the CPU"
        },
        gpu.backend
    ));
    if !grepo.eq_ignore_ascii_case(repo) && !agent::recommend::is_gguf_only(repo) {
        p.say(&format!(
            "  (the GGUF version, instead of {repo}; add --device cpu or --device igpu to pull {repo} for OpenVINO)"
        ));
    }
    let entry = pull_gguf(paths, &grepo, &files, device, p)?;
    finish_pull(paths, entry, opts, p).map(Some)
}

/// Download a GGUF model's files and register it.
fn pull_gguf(
    paths: &Paths,
    repo: &str,
    files: &gguf::GgufFiles,
    device: Device,
    p: Progress,
) -> Result<ModelEntry> {
    let id = registry::id_for_repo(repo);
    let out = paths.models().join(&id);
    let mut list = files.weights.clone();
    list.extend(files.mmproj.clone());
    hub::download_files(repo, &list, &out, p)?;
    let meta = gguf::read_meta(&out.join(&files.weights[0]))?;
    gguf::write_sidecars(&out, &meta)?;
    Ok(ModelEntry {
        id,
        repo: repo.to_string(),
        size_bytes: registry::dir_size(&out),
        path: out,
        model_type: meta.architecture,
        preconverted: true,
        device,
        kind: if files.mmproj.is_some() {
            ModelKind::Vlm
        } else {
            ModelKind::Llm
        },
        moe: false,
        added: chrono::Utc::now().to_rfc3339(),
        format: registry::ModelFormat::Gguf,
        gguf: Some(files.weights[0].clone()),
        mmproj: files.mmproj.clone(),
        ..Default::default()
    })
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
    let gguf = m.format == registry::ModelFormat::Gguf;
    match (gguf, device) {
        (false, Device::Dgpu) => bail!(
            "'{id}' is an OpenVINO model; discrete GPUs run GGUF models through llama.cpp. \
             Pull it again with `--device dgpu` to get its GGUF version"
        ),
        (true, Device::Npu | Device::Igpu) => bail!(
            "'{id}' is a GGUF model: it runs on llama.cpp (dgpu or cpu), not on the NPU or iGPU"
        ),
        (true, _) => {
            m.device = device;
            reg.upsert(m.clone());
            reg.save(paths)?;
            return Ok((m, Vec::new()));
        }
        _ => {}
    }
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
/// Falls back to the `rt_info` NNCF writes into the IR (`<group_size value="128" />`), since
/// many pre-converted repos ship no openvino_config.json.
fn quant_layout(dir: &std::path::Path) -> Option<(Option<i64>, Option<i64>)> {
    let Ok(text) = std::fs::read_to_string(dir.join("openvino_config.json")) else {
        return quant_layout_from_ir(dir);
    };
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

fn quant_layout_from_ir(dir: &std::path::Path) -> Option<(Option<i64>, Option<i64>)> {
    let xml = ["openvino_model.xml", "openvino_language_model.xml"]
        .iter()
        .find_map(|f| std::fs::read_to_string(dir.join(f)).ok())?;
    let value = |tag: &str| -> Option<String> {
        let start = xml.rfind(&format!("<{tag} value=\""))? + tag.len() + 9;
        let end = xml[start..].find('"')? + start;
        Some(xml[start..end].to_string())
    };
    let mode = value("mode")?;
    let bits = if mode.starts_with("int4") {
        Some(4)
    } else if mode.starts_with("int8") {
        Some(8)
    } else {
        None
    };
    Some((bits, value("group_size").and_then(|g| g.parse().ok())))
}

/// The NPU works best with symmetric channel-wise INT4.
pub fn is_npu_layout(dir: &std::path::Path) -> bool {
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
