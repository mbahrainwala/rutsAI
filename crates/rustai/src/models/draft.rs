//! Speculative decoding drafts: a small model of the same family (same tokenizer/vocabulary)
//! proposes several tokens per step and the large model verifies them in one pass.
//!
//! For models of `speculative.min_params_b` (default 9B) or more, a draft is found and pulled
//! automatically: when the model is pulled, and at startup for models installed without one.

use anyhow::{Result, bail};
use serde_json::Value;

use super::{Progress, PullOptions, Registry, gguf, hub, registry, support};
use crate::config::SpeculativeConfig;
use crate::device::ModelKind;
use crate::paths::Paths;

/// Largest model accepted as a draft (billions of parameters).
const MAX_DRAFT_B: f64 = 2.0;

/// Known-good drafts per architecture, best first. Every candidate (these and searched ones) is
/// still checked against the main model's `model_type` and `vocab_size` before use.
const CURATED: &[(&str, &[&str])] = &[
    (
        "qwen3",
        &["OpenVINO/Qwen3-0.6B-int4-ov", "OpenVINO/Qwen3-1.7B-int4-ov"],
    ),
    (
        "qwen2",
        &[
            "OpenVINO/Qwen2.5-0.5B-Instruct-int4-ov",
            "OpenVINO/Qwen2.5-1.5B-Instruct-int4-ov",
        ],
    ),
    ("llama", &["OpenVINO/Llama-3.2-1B-Instruct-int4-ov"]),
    ("phi3", &["OpenVINO/Phi-3-mini-4k-instruct-int4-ov"]),
];

/// Known-good GGUF drafts per GGUF architecture, best first (checked like the ones above).
const CURATED_GGUF: &[(&str, &[&str])] = &[
    ("qwen3", &["Qwen/Qwen3-0.6B-GGUF", "Qwen/Qwen3-1.7B-GGUF"]),
    // Qwen3.5 GGUFs all ship a vision projector, which drafts leave out.
    (
        "qwen35",
        &["unsloth/Qwen3.5-0.8B-GGUF", "unsloth/Qwen3.5-2B-GGUF"],
    ),
    (
        "qwen2",
        &[
            "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
            "Qwen/Qwen2.5-1.5B-Instruct-GGUF",
        ],
    ),
    ("llama", &["unsloth/Llama-3.2-1B-Instruct-GGUF"]),
    ("gemma3", &["unsloth/gemma-3-1b-it-GGUF"]),
];

/// The text part of a (possibly multimodal) config.
fn text_cfg(cfg: &Value) -> &Value {
    if cfg["text_config"].is_object() {
        &cfg["text_config"]
    } else {
        cfg
    }
}

fn num(c: &Value, k: &str) -> Option<f64> {
    c[k].as_f64()
}

/// Parameter count estimated from the architecture in config.json (embeddings, attention with
/// grouped KV heads, gated MLP or experts). `None` if the config lacks the needed fields.
pub fn estimate_params(cfg: &Value) -> Option<f64> {
    let c = text_cfg(cfg);
    let h = num(c, "hidden_size")?;
    let layers = num(c, "num_hidden_layers")?;
    let vocab = num(c, "vocab_size").or_else(|| num(cfg, "vocab_size"))?;
    let heads = num(c, "num_attention_heads").unwrap_or(h / 128.0).max(1.0);
    let kv = num(c, "num_key_value_heads").unwrap_or(heads);
    let hd = num(c, "head_dim").unwrap_or(h / heads);
    let attn = 2.0 * h * heads * hd + 2.0 * h * kv * hd;
    let experts = num(c, "num_experts")
        .or_else(|| num(c, "num_local_experts"))
        .or_else(|| num(c, "n_routed_experts"));
    let mlp = match experts {
        Some(e) => {
            let inter = num(c, "moe_intermediate_size")
                .or_else(|| num(c, "intermediate_size"))
                .unwrap_or(4.0 * h);
            3.0 * h * inter * e
        }
        None => 3.0 * h * num(c, "intermediate_size").unwrap_or(4.0 * h),
    };
    let tied = c["tie_word_embeddings"]
        .as_bool()
        .or_else(|| cfg["tie_word_embeddings"].as_bool())
        .unwrap_or(false);
    let emb = vocab * h * if tied { 1.0 } else { 2.0 };
    Some(layers * (attn + mlp) + emb)
}

/// Size from a repo or model name such as `Qwen3-14B-int4-ov` (`14e9`), or `0.6B` → `6e8`.
pub fn params_from_name(name: &str) -> Option<f64> {
    let name = name.rsplit('/').next().unwrap_or(name);
    let re = regex::Regex::new(r"(?i)(?:^|[-_.])(\d+(?:\.\d+)?)b(?:$|[-_.])").ok()?;
    re.captures(name)?
        .get(1)?
        .as_str()
        .parse::<f64>()
        .ok()
        .map(|b| b * 1e9)
}

/// Best estimate of a model's size: the published size in its name (`Qwen3.5-9B`) first, since
/// the architecture estimate misses parts of hybrid and multimodal models; then the architecture.
pub fn model_params(cfg: &Value, name: &str) -> Option<f64> {
    params_from_name(name).or_else(|| estimate_params(cfg))
}

fn same_tokenizer(main: &Value, draft: &Value) -> bool {
    let vocab = |c: &Value| num(text_cfg(c), "vocab_size").or_else(|| num(c, "vocab_size"));
    let family = |c: &Value| {
        let t = support::assess(c).model_type;
        // qwen2 and qwen2.5 share "qwen2"; strip "_text"/"_moe" style suffixes.
        t.split('_').next().unwrap_or("").to_string()
    };
    vocab(main).is_some() && vocab(main) == vocab(draft) && family(main) == family(draft)
}

/// The name prefix before the size, e.g. `Qwen3` from `OpenVINO/Qwen3-14B-int4-ov`.
fn family_prefix(repo: &str) -> Option<String> {
    let name = repo.rsplit('/').next().unwrap_or(repo);
    let re = regex::Regex::new(r"(?i)^(.*?)[-_.]\d+(?:\.\d+)?b(?:$|[-_.])").ok()?;
    Some(re.captures(name)?.get(1)?.as_str().to_string()).filter(|s| !s.is_empty())
}

/// Find a draft repo for `main_repo` (config `main_cfg`): curated list, then a search of
/// OpenVINO's pre-converted INT4/INT8 exports of the same family. Returns `None` if nothing fits.
pub fn find_draft(main_repo: &str, main_cfg: &Value, p: Progress) -> Option<String> {
    let model_type = support::assess(main_cfg).model_type;
    let main_b = model_params(main_cfg, main_repo).unwrap_or(f64::MAX);
    let mut candidates: Vec<String> = CURATED
        .iter()
        .filter(|(t, _)| *t == model_type || model_type.starts_with(&format!("{t}_")))
        .flat_map(|(_, repos)| repos.iter().map(|r| r.to_string()))
        .collect();
    if let Some(prefix) = family_prefix(main_repo) {
        let mut found: Vec<(f64, String)> = hub::search_openvino(&prefix)
            .into_iter()
            .filter(|id| {
                let l = id.to_lowercase();
                (l.contains("int4") || l.contains("int8"))
                    && !["embed", "rerank", "-vl", "vision", "pruned", "awq", "fp16"]
                        .iter()
                        .any(|bad| l.contains(bad))
            })
            .filter_map(|id| params_from_name(&id).map(|b| (b, id)))
            .filter(|(b, _)| *b <= MAX_DRAFT_B * 1e9)
            .collect();
        found.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.len().cmp(&b.1.len())));
        candidates.extend(found.into_iter().map(|(_, id)| id));
    }
    candidates.dedup();
    for repo in candidates {
        if repo.eq_ignore_ascii_case(main_repo) {
            continue;
        }
        let Ok(cfg) = hub::fetch_json(&repo, "config.json") else {
            continue;
        };
        let b = model_params(&cfg, &repo).unwrap_or(f64::MAX);
        if b > MAX_DRAFT_B * 1e9 || b * 4.0 > main_b {
            continue;
        }
        if same_tokenizer(main_cfg, &cfg) {
            return Some(repo);
        }
        p.say(&format!(
            "  {repo}: different tokenizer, not usable as a draft"
        ));
    }
    None
}

/// Whether the export ships a multi-token-prediction head (Qwen3.5/3.6 and similar), which
/// OpenVINO uses as a built-in draft: no separate model needed.
pub fn has_mtp(dir: &std::path::Path) -> bool {
    dir.join("openvino_mtp_model.xml").exists()
}

/// Whether a draft model slows the GGUF model in `dir` down instead of speeding it up: true for
/// recurrent and hybrid models, whose state llama.cpp must roll back on every rejected draft
/// token. Measured on an RTX 5060 Laptop GPU with Qwen3.5-9B Q4_K_M: 55 tok/s alone, 31–35 tok/s
/// with a Qwen3.5-0.8B draft, even at 100% acceptance.
pub fn gguf_draft_slower(dir: &std::path::Path) -> bool {
    gguf::is_recurrent(dir)
}

/// Why the GGUF model `id` runs without a draft, for messages.
pub fn gguf_draft_skip_note(id: &str) -> String {
    format!(
        "{id} is a hybrid (recurrent) model: a draft makes llama.cpp slower on it, so it runs without speculative decoding"
    )
}

/// Whether `entry` is a GGUF model that runs on the discrete GPU. Such models get no draft: on
/// an RTX 5060 Laptop GPU, Qwen3-4B ran at 98 tok/s alone and at 50 (draft on the GPU), 32 (CPU)
/// or 16 (iGPU) with a Qwen3-0.6B draft. A draft only helps a GGUF model that runs on the CPU,
/// from the dGPU.
pub fn gguf_on_gpu(entry: &registry::ModelEntry) -> bool {
    entry.format == registry::ModelFormat::Gguf && entry.device == crate::device::Device::Dgpu
}

/// Why the GGUF model `id`, which runs on the dGPU, has no draft, for messages.
pub fn gguf_on_gpu_note(id: &str) -> String {
    format!(
        "{id} runs on the GPU, which is faster without a draft, so it runs without speculative decoding"
    )
}

/// Whether `cfg` is the sidecar config of a GGUF model (written by `gguf::write_sidecars`).
fn is_gguf(cfg: &Value) -> bool {
    cfg["gguf"].as_bool() == Some(true)
}

/// Whether a model (kind, config, name, folder) should get a draft under `sc`. Text models get
/// a separate draft; OpenVINO vision-language models only their own MTP head (OpenVINO pairs
/// any other draft that has an MTP head with the main model's, which fails). GGUF models of
/// either kind get a separate GGUF draft (llama-server starts without it if it can't pair them),
/// except recurrent/hybrid ones (see [`gguf_draft_slower`]).
pub fn wants_draft(
    sc: &SpeculativeConfig,
    kind: ModelKind,
    cfg: &Value,
    name: &str,
    dir: Option<&std::path::Path>,
) -> bool {
    let mtp = dir.is_some_and(has_mtp);
    sc.enabled
        && (kind == ModelKind::Llm || mtp || is_gguf(cfg))
        && !(is_gguf(cfg) && dir.is_some_and(gguf_draft_slower))
        && model_params(cfg, name).is_some_and(|b| b >= sc.min_params_b as f64 * 1e9)
}

fn local_config(entry: &registry::ModelEntry) -> Value {
    std::fs::read_to_string(entry.path.join("config.json"))
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or_default()
}

/// Give `id` a draft if it is big enough and has none: find one, pull it, record it.
/// Returns the draft's id. Records the search either way so it isn't repeated.
pub fn ensure_draft(
    paths: &Paths,
    id: &str,
    sc: &SpeculativeConfig,
    gpu: Option<&crate::llama::Resolved>,
    p: Progress,
) -> Result<Option<String>> {
    let reg = Registry::load(paths)?;
    let Some(entry) = reg.get(id).cloned() else {
        bail!("model '{id}' is not installed")
    };
    if usable_draft(&reg, &entry) {
        return Ok(entry.draft.clone());
    }
    let cfg = local_config(&entry);
    if !wants_draft(sc, entry.kind, &cfg, &entry.repo, Some(&entry.path)) {
        let big =
            model_params(&cfg, &entry.repo).is_some_and(|b| b >= sc.min_params_b as f64 * 1e9);
        if sc.enabled && big && is_gguf(&cfg) && gguf_draft_slower(&entry.path) {
            p.say(&format!("  {}.", gguf_draft_skip_note(&entry.id)));
        } else if sc.enabled && entry.kind == ModelKind::Vlm && !is_gguf(&cfg) {
            p.say("  Speculative decoding is available for vision-language models only through a built-in MTP head, which this export lacks.");
        }
        return Ok(None);
    }
    if gguf_on_gpu(&entry) {
        p.say(&format!("  {}.", gguf_on_gpu_note(&entry.id)));
        return Ok(None);
    }
    let b = model_params(&cfg, &entry.repo).unwrap_or(0.0) / 1e9;
    if has_mtp(&entry.path) {
        p.say(&format!(
            "✓ Speculative decoding: {} (~{b:.1}B) will use its built-in multi-token-prediction (MTP) head as the draft; nothing to download",
            entry.id
        ));
        set_draft(paths, &entry.id, Some(entry.id.clone()))?;
        return Ok(Some(entry.id.clone()));
    }
    p.say(&format!(
        "{} has ~{b:.1}B parameters (≥ {}B): looking for a speculative decoding draft model…",
        entry.id, sc.min_params_b
    ));
    if entry.format == registry::ModelFormat::Gguf {
        let draft = find_gguf_draft(paths, &entry, &cfg, gpu, p)?;
        if draft.is_none() {
            p.say("  No compatible GGUF draft found; the model runs without speculative decoding.");
        }
        set_draft(paths, &entry.id, draft.clone())?;
        return Ok(draft);
    }
    let draft = match find_draft(&entry.repo, &cfg, p) {
        Some(repo) => {
            p.say(&format!("  Draft model: {repo}"));
            let d = match reg.get(&registry::id_for_repo(&repo)) {
                Some(existing) => existing.clone(),
                None => super::pull(
                    paths,
                    &repo,
                    &PullOptions {
                        force: false,
                        trust_remote_code: false,
                        keep_source: false,
                        device: None,
                        speculative: None,
                        gpu: None,
                        quant: None,
                    },
                    p,
                )?,
            };
            p.say(&format!(
                "✓ Speculative decoding: {} will use draft '{}'",
                entry.id, d.id
            ));
            Some(d.id)
        }
        None => {
            p.say(
                "  No compatible draft model found; the model runs without speculative decoding.",
            );
            None
        }
    };
    set_draft(paths, &entry.id, draft.clone())?;
    Ok(draft)
}

/// Find, pull and check a GGUF draft for the GGUF model `entry`: curated drafts of its
/// architecture, then GGUF repos of the same family found by name. Each pulled candidate's
/// architecture and vocabulary are compared with the main model's; mismatches are removed.
fn find_gguf_draft(
    paths: &Paths,
    entry: &registry::ModelEntry,
    main_cfg: &Value,
    gpu: Option<&crate::llama::Resolved>,
    p: Progress,
) -> Result<Option<String>> {
    let arch = entry.model_type.as_str();
    let main_b = model_params(main_cfg, &entry.repo).unwrap_or(f64::MAX);
    let mut candidates: Vec<String> = CURATED_GGUF
        .iter()
        .filter(|(a, _)| *a == arch)
        .flat_map(|(_, repos)| repos.iter().map(|r| r.to_string()))
        .collect();
    if let Some(prefix) = family_prefix(&entry.repo) {
        let mut found: Vec<(f64, String)> = hub::search_models(&format!("{prefix} GGUF"))
            .into_iter()
            .map(|(id, _)| id)
            .filter(|id| {
                let l = id.to_lowercase();
                l.ends_with("-gguf")
                    && gguf::base_name(id)
                        .to_lowercase()
                        .starts_with(&prefix.to_lowercase())
                    && !["embed", "rerank", "-vl", "vision", "coder"]
                        .iter()
                        .any(|bad| l.contains(bad))
            })
            .filter_map(|id| params_from_name(&id).map(|b| (b, id)))
            .filter(|(b, _)| *b <= MAX_DRAFT_B * 1e9 && b * 4.0 <= main_b)
            .collect();
        found.sort_by(|a, b| a.0.total_cmp(&b.0));
        candidates.extend(found.into_iter().map(|(_, id)| id));
    }
    candidates.dedup_by(|a, b| gguf::base_name(a).eq_ignore_ascii_case(&gguf::base_name(b)));
    for repo in candidates.into_iter().take(4) {
        if params_from_name(&repo).is_some_and(|b| b > MAX_DRAFT_B * 1e9 || b * 4.0 > main_b) {
            continue;
        }
        let reg = Registry::load(paths)?;
        let d = match reg.get(&registry::id_for_repo(&repo)) {
            Some(existing) if existing.format == registry::ModelFormat::Gguf => existing.clone(),
            _ => {
                drop(reg);
                let Some((grepo, _, mut files)) = gguf::find_repo(&repo, true, None, None)? else {
                    continue;
                };
                // A draft only proposes text tokens: skip the vision projector of
                // multimodal families (every Qwen3.5 size ships one).
                files.mmproj = None;
                p.say(&format!(
                    "  Draft candidate: {grepo} ({}, {:.1} GB)",
                    files.quant,
                    files.bytes as f64 / 1e9
                ));
                let d = super::pull_gguf(paths, &grepo, &files, entry.device, p)?;
                let opts = PullOptions {
                    force: false,
                    trust_remote_code: false,
                    keep_source: false,
                    device: Some(entry.device),
                    speculative: None,
                    gpu: gpu.cloned(),
                    quant: None,
                };
                super::finish_pull(paths, d, &opts, p)?
            }
        };
        if same_tokenizer(main_cfg, &local_config(&d)) {
            p.say(&format!(
                "✓ Speculative decoding: {} will use draft '{}'",
                entry.id, d.id
            ));
            return Ok(Some(d.id));
        }
        p.say(&format!(
            "  {}: different tokenizer, not usable as a draft; removing it",
            d.id
        ));
        let mut reg = Registry::load(paths)?;
        reg.models.retain(|m| m.id != d.id);
        reg.save(paths)?;
        let _ = std::fs::remove_dir_all(&d.path);
    }
    Ok(None)
}

/// Record (or clear) the draft for `id`.
pub fn set_draft(paths: &Paths, id: &str, draft: Option<String>) -> Result<registry::ModelEntry> {
    let mut reg = Registry::load(paths)?;
    let Some(mut m) = reg.get(id).cloned() else {
        bail!("model '{id}' is not installed")
    };
    if let Some(d) = &draft
        && reg.get(d).is_none()
    {
        bail!("draft model '{d}' is not installed (pull it first)");
    }
    m.draft = draft;
    m.draft_searched = true;
    reg.upsert(m.clone());
    reg.save(paths)?;
    Ok(m)
}

/// Whether `entry` has a draft that is installed and can pair with it: a GGUF model runs on
/// llama-server, which only takes a GGUF draft.
fn usable_draft(reg: &Registry, entry: &registry::ModelEntry) -> bool {
    let Some(d) = entry.draft.as_deref().and_then(|d| reg.get(d)) else {
        return false;
    };
    entry.format != registry::ModelFormat::Gguf
        || (d.format == registry::ModelFormat::Gguf && d.gguf.is_some())
}

/// Installed models that should have a draft but have none they can use: never searched for
/// one, or (GGUF models) a recorded draft that is gone or isn't GGUF.
pub fn missing_drafts(paths: &Paths, sc: &SpeculativeConfig) -> Vec<String> {
    let Ok(reg) = Registry::load(paths) else {
        return Vec::new();
    };
    reg.models
        .iter()
        .filter(|m| match &m.draft {
            None => !m.draft_searched,
            Some(_) => !usable_draft(&reg, m),
        })
        .filter(|m| !gguf_on_gpu(m))
        .filter(|m| wants_draft(sc, m.kind, &local_config(m), &m.repo, Some(&m.path)))
        .map(|m| m.id.clone())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn qwen3_14b_estimate() {
        let cfg = json!({"model_type": "qwen3", "hidden_size": 5120, "num_hidden_layers": 40,
            "intermediate_size": 17408, "num_attention_heads": 40, "num_key_value_heads": 8,
            "head_dim": 128, "vocab_size": 151936, "tie_word_embeddings": false});
        let b = estimate_params(&cfg).unwrap() / 1e9;
        assert!((14.0..15.5).contains(&b), "{b}");
    }

    #[test]
    fn qwen3_06b_estimate() {
        let cfg = json!({"model_type": "qwen3", "hidden_size": 1024, "num_hidden_layers": 28,
            "intermediate_size": 3072, "num_attention_heads": 16, "num_key_value_heads": 8,
            "head_dim": 128, "vocab_size": 151936, "tie_word_embeddings": true});
        let b = estimate_params(&cfg).unwrap() / 1e9;
        assert!((0.5..0.8).contains(&b), "{b}");
    }

    #[test]
    fn hybrid_size_from_name() {
        // The architecture estimate undercounts Qwen3.5 (linear attention + vision tower).
        let cfg = json!({"text_config": {"hidden_size": 4096, "num_hidden_layers": 32,
            "intermediate_size": 12288, "num_attention_heads": 16, "num_key_value_heads": 4,
            "head_dim": 256, "vocab_size": 248320}});
        assert!(estimate_params(&cfg).unwrap() < 9e9);
        assert_eq!(model_params(&cfg, "OpenVINO/Qwen3.5-9B-int4-ov"), Some(9e9));
    }

    #[test]
    fn names() {
        assert_eq!(params_from_name("OpenVINO/Qwen3-14B-int4-ov"), Some(14e9));
        assert_eq!(params_from_name("Qwen3-0.6B"), Some(0.6e9));
        assert_eq!(params_from_name("Qwen3.5-9B"), Some(9e9));
        assert_eq!(params_from_name("phi-4"), None);
        assert_eq!(
            family_prefix("OpenVINO/Qwen3-14B-int4-ov").as_deref(),
            Some("Qwen3")
        );
        assert_eq!(
            family_prefix("Qwen/Qwen2.5-7B-Instruct").as_deref(),
            Some("Qwen2.5")
        );
    }

    #[test]
    fn threshold() {
        let sc = SpeculativeConfig::default();
        let big = json!({"hidden_size": 5120, "num_hidden_layers": 40, "intermediate_size": 17408,
            "num_attention_heads": 40, "num_key_value_heads": 8, "vocab_size": 151936});
        assert!(wants_draft(&sc, ModelKind::Llm, &big, "x", None));
        assert!(!wants_draft(&sc, ModelKind::Vlm, &big, "x", None));
        assert!(!wants_draft(
            &sc,
            ModelKind::Llm,
            &json!({}),
            "Qwen3-8B",
            None
        ));
        assert!(wants_draft(
            &sc,
            ModelKind::Llm,
            &json!({}),
            "Qwen3-9B",
            None
        ));
        // GGUF vision models (llama.cpp) take a separate draft; OpenVINO ones don't.
        let gguf = json!({"model_type": "qwen35", "vocab_size": 248320, "gguf": true});
        assert!(wants_draft(
            &sc,
            ModelKind::Vlm,
            &gguf,
            "unsloth/Qwen3.5-9B-GGUF",
            None
        ));
        assert!(!wants_draft(
            &sc,
            ModelKind::Vlm,
            &json!({}),
            "Qwen/Qwen3.5-9B",
            None
        ));
    }

    #[test]
    fn tokenizer_match() {
        let a = json!({"model_type": "qwen3", "vocab_size": 151936});
        let b = json!({"model_type": "qwen3", "vocab_size": 151936});
        let c = json!({"model_type": "llama", "vocab_size": 128256});
        assert!(same_tokenizer(&a, &b));
        assert!(!same_tokenizer(&a, &c));
    }
}
