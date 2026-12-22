//! GGUF models for the llama.cpp backend: finding a GGUF version of a model on Hugging Face,
//! choosing the quantization, and reading a downloaded file's metadata.

use std::io::{BufReader, Read, Seek};
use std::path::Path;

use anyhow::{Context, Result, bail};

use super::hub::{self, RepoInfo};

/// Publishers of GGUF conversions, most trusted first (after the model's own organization).
const PUBLISHERS: &[&str] = &["unsloth", "bartowski", "lmstudio-community", "ggml-org"];

/// Quantizations in order of preference for main models (good quality at ~4.5 bits/weight) and
/// for small drafts (higher precision keeps their predictions close to the main model's).
const MAIN_QUANTS: &[&str] = &[
    "Q4_K_M",
    "UD-Q4_K_M",
    "UD-Q4_K_XL",
    "Q4_K_XL",
    "Q4_K_S",
    "IQ4_XS",
    "IQ4_NL",
    "Q4_0",
    "Q5_K_M",
    "Q6_K",
    "Q8_0",
    "F16",
    "BF16",
];
const DRAFT_QUANTS: &[&str] = &[
    "Q8_0",
    "Q6_K",
    "Q5_K_M",
    "Q4_K_M",
    "UD-Q4_K_XL",
    "Q4_K_S",
    "Q4_0",
    "F16",
    "BF16",
];

/// The model name without organization, GGUF or OpenVINO suffixes:
/// `OpenVINO/Qwen3-14B-int4-ov` → `Qwen3-14B`, `unsloth/Qwen3-14B-GGUF` → `Qwen3-14B`.
pub fn base_name(repo: &str) -> String {
    let mut name = repo.rsplit('/').next().unwrap_or(repo).to_string();
    let lower = name.to_lowercase();
    for suffix in [
        "-gguf",
        "-int4-cw-ov",
        "-int4-ov",
        "-int8-ov",
        "-fp16-ov",
        "-ov",
    ] {
        if lower.ends_with(suffix) {
            name.truncate(name.len() - suffix.len());
            break;
        }
    }
    name
}

/// Files to download for a GGUF model: the weights (several files when split into shards) and
/// an optional vision projector.
#[derive(Clone, Debug, PartialEq)]
pub struct GgufFiles {
    pub quant: String,
    /// Shards in order; llama.cpp is given the first.
    pub weights: Vec<String>,
    pub mmproj: Option<String>,
    pub bytes: u64,
}

/// The quantization tag in a GGUF file name, e.g. `Q4_K_M` in `Qwen3-14B-Q4_K_M.gguf`.
fn quant_of(file: &str) -> Option<String> {
    let name = file.rsplit('/').next().unwrap_or(file);
    let re = regex::Regex::new(
        r"(?i)[-_.]((?:UD-)?(?:IQ\d_[A-Z]+|Q\d_K_(?:XL|[SML])|Q\d_K|Q\d_\d|BF16|F16|F32))(?:[-_.]|$)",
    )
    .expect("valid regex");
    re.captures(name).map(|c| c[1].to_uppercase())
}

/// A speculative-decoding head shipped beside the model, not the model itself: unsloth's Qwen4
/// repos put `mtp-*.gguf` and `dflash-*-Q4_K_M.gguf` under `MTP/`, and the latter's quant tag
/// would otherwise win over the real `UD-Q4_K_M` shards.
fn is_draft_head(file: &str) -> bool {
    let l = file.to_lowercase();
    let name = l.rsplit('/').next().unwrap_or(&l);
    l.starts_with("mtp/") || name.starts_with("mtp-") || name.starts_with("dflash-")
}

/// Pick the best quantization in `info` (`draft`: prefer higher precision).
/// The files of quantization `quant` among `weights`: its shards in order, or one file when
/// the same quant appears more than once (e.g. in a subfolder and at the top).
fn files_of<'a>(weights: &[&'a hub::Sibling], quant: &str) -> Vec<&'a hub::Sibling> {
    let mut files: Vec<&hub::Sibling> = weights
        .iter()
        .copied()
        .filter(|s| quant_of(&s.rfilename).as_deref() == Some(quant))
        .collect();
    files.sort_by(|a, b| a.rfilename.cmp(&b.rfilename));
    let shard = regex::Regex::new(r"-\d{5}-of-\d{5}\.gguf$").expect("valid regex");
    if files.len() > 1 && !shard.is_match(&files[0].rfilename) {
        files.truncate(1);
    }
    files
}

/// Quantizations at about 4–5 bits/weight and below that `pick_files` prefers, in order, when
/// a size budget applies; past them, the biggest quant that fits wins.
const BUDGET_PREFERRED: usize = 8;

/// Pick the best quantization in `info` (`draft`: prefer higher precision). `want` asks for
/// one; otherwise `max_bytes` limits the weights' size: the usual preference among quants that
/// fit, or, when none of the ~4-bit ones does, the biggest that fits (e.g. UD-IQ3_XXS for a
/// model meant to run partly in RAM).
pub fn pick_files(
    info: &RepoInfo,
    draft: bool,
    want: Option<&str>,
    max_bytes: Option<u64>,
) -> Option<GgufFiles> {
    let ggufs: Vec<&hub::Sibling> = info
        .siblings
        .iter()
        .filter(|s| s.rfilename.to_lowercase().ends_with(".gguf"))
        .collect();
    let (projectors, weights): (Vec<&hub::Sibling>, Vec<&hub::Sibling>) = ggufs
        .into_iter()
        .filter(|s| !is_draft_head(&s.rfilename))
        .partition(|s| s.rfilename.to_lowercase().contains("mmproj"));
    let quant: String = match want {
        // An exact tag first; `IQ3_XXS` also finds `UD-IQ3_XXS`.
        Some(w) => {
            let w = w.to_uppercase();
            let have: Vec<String> = weights
                .iter()
                .filter_map(|s| quant_of(&s.rfilename))
                .collect();
            have.iter()
                .find(|q| **q == w)
                .or_else(|| {
                    have.iter()
                        .find(|q| q.strip_prefix("UD-") == Some(w.as_str()))
                })?
                .clone()
        }
        None => {
            let bytes =
                |q: &str| -> u64 { files_of(&weights, q).iter().filter_map(|s| s.size).sum() };
            let present = |q: &str| {
                weights
                    .iter()
                    .any(|s| quant_of(&s.rfilename).as_deref() == Some(q))
            };
            let order = if draft { DRAFT_QUANTS } else { MAIN_QUANTS };
            match max_bytes {
                None => order.iter().find(|q| present(q))?.to_string(),
                Some(max) => {
                    let preferred = order
                        .iter()
                        .take(if draft { order.len() } else { BUDGET_PREFERRED })
                        .find(|q| present(q) && bytes(q) <= max);
                    match preferred {
                        Some(q) => q.to_string(),
                        None => {
                            let mut all: Vec<String> = weights
                                .iter()
                                .filter_map(|s| quant_of(&s.rfilename))
                                .collect();
                            all.sort();
                            all.dedup();
                            all.into_iter()
                                .filter(|q| bytes(q) <= max)
                                .max_by_key(|q| bytes(q))?
                        }
                    }
                }
            }
        }
    };
    let files = files_of(&weights, &quant);
    let mmproj = projectors
        .iter()
        .min_by_key(|s| {
            let l = s.rfilename.to_lowercase();
            if l.contains("f16") && !l.contains("bf16") {
                0
            } else if l.contains("q8") {
                1
            } else {
                2
            }
        })
        .map(|s| s.rfilename.clone());
    Some(GgufFiles {
        quant,
        bytes: files.iter().filter_map(|s| s.size).sum(),
        weights: files.iter().map(|s| s.rfilename.clone()).collect(),
        mmproj,
    })
}

/// The quantizations of the model weights in `info`, e.g. `["Q4_K_M", "UD-IQ3_XXS"]`.
pub fn quants(info: &RepoInfo) -> Vec<String> {
    let mut q: Vec<String> = info
        .siblings
        .iter()
        .filter(|s| {
            let l = s.rfilename.to_lowercase();
            l.ends_with(".gguf") && !l.contains("mmproj") && !is_draft_head(&s.rfilename)
        })
        .filter_map(|s| quant_of(&s.rfilename))
        .collect();
    q.sort();
    q.dedup();
    q
}

/// A GGUF version of `repo`: the repo itself if it holds GGUF files, else a `<name>-GGUF` repo
/// from the model's own organization or a well-known publisher. Returns the repo, its listing
/// and the chosen files. `quant` asks for one quantization instead of the usual preference;
/// `max_bytes` limits the size (see [`pick_files`]).
pub fn find_repo(
    repo: &str,
    draft: bool,
    quant: Option<&str>,
    max_bytes: Option<u64>,
) -> Result<Option<(String, RepoInfo, GgufFiles)>> {
    if let Ok(info) = hub::repo_info(repo)
        && let Some(files) = pick_files(&info, draft, quant, max_bytes)
    {
        return Ok(Some((repo.to_string(), info, files)));
    }
    let base = base_name(repo);
    let org = repo.split('/').next().unwrap_or("");
    let mut candidates: Vec<String> = Vec::new();
    if !org.eq_ignore_ascii_case("openvino") && !org.is_empty() {
        candidates.push(format!("{org}/{base}-GGUF"));
    }
    // Search for "<base>-GGUF" and keep exact name matches, by publisher then popularity.
    let want = format!("{}-gguf", base.to_lowercase());
    let mut found: Vec<(usize, u64, String)> = hub::search_models(&format!("{base}-GGUF"))
        .into_iter()
        .filter_map(|(id, downloads)| {
            let (owner, name) = id.split_once('/')?;
            let (owner, n) = (owner.to_string(), name.to_lowercase());
            // bartowski names repos "<Org>_<Model>-GGUF".
            let matches = n == want || n.ends_with(&format!("_{want}"));
            matches.then(|| {
                let rank = if owner.eq_ignore_ascii_case(org) {
                    0
                } else {
                    PUBLISHERS
                        .iter()
                        .position(|p| p.eq_ignore_ascii_case(&owner))
                        .map_or(PUBLISHERS.len() + 1, |i| i + 1)
                };
                (rank, downloads, id)
            })
        })
        .collect();
    found.sort_by(|a, b| a.0.cmp(&b.0).then(b.1.cmp(&a.1)));
    candidates.extend(found.into_iter().map(|(_, _, id)| id));
    candidates.dedup_by(|a, b| a.eq_ignore_ascii_case(b));
    for c in candidates {
        let Ok(info) = hub::repo_info(&c) else {
            continue;
        };
        if let Some(files) = pick_files(&info, draft, quant, max_bytes) {
            return Ok(Some((c, info, files)));
        }
    }
    Ok(None)
}

/// What rustAI needs from a GGUF file's metadata.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GgufMeta {
    /// `general.architecture`, e.g. "qwen3", "llama".
    pub architecture: String,
    pub name: String,
    pub vocab_size: usize,
    pub block_count: u64,
    pub context_length: u64,
    /// Attention shape, for sizing the KV cache (0 = not recorded).
    pub head_count: u64,
    pub head_count_kv: u64,
    pub embedding_length: u64,
    pub key_length: u64,
    pub value_length: u64,
    /// Hybrid models: every n-th layer has full attention (the rest keep a fixed-size state).
    pub full_attention_interval: u64,
    pub chat_template: Option<String>,
    /// Recurrent or hybrid model (Mamba/SSM, RWKV, Qwen3.5's linear attention…): it has
    /// `<arch>.ssm.*`, `.wkv.*` or `.shortconv.*` keys.
    pub recurrent: bool,
}

/// Integer `<arch>.*` keys rustAI reads.
const ARCH_INT_KEYS: [&str; 8] = [
    ".block_count",
    ".context_length",
    ".embedding_length",
    ".attention.head_count",
    ".attention.head_count_kv",
    ".attention.key_length",
    ".attention.value_length",
    ".full_attention_interval",
];

fn is_recurrent_key(key: &str) -> bool {
    [".ssm.", ".wkv.", ".shortconv."]
        .iter()
        .any(|k| key.contains(k))
}

/// Whether the GGUF model in `dir` is recurrent or hybrid (see [`GgufMeta::recurrent`]). Read from
/// its `config.json` sidecar, or from the weights' header for models pulled before rustAI
/// recorded it there.
pub fn is_recurrent(dir: &Path) -> bool {
    let cfg: Option<serde_json::Value> = std::fs::read_to_string(dir.join("config.json"))
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok());
    if let Some(r) = cfg.as_ref().and_then(|c| c["recurrent"].as_bool()) {
        return r;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    let mut weights: Vec<std::path::PathBuf> = entries
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            let n = p
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("")
                .to_lowercase();
            n.ends_with(".gguf") && !n.contains("mmproj")
        })
        .collect();
    weights.sort();
    weights
        .first()
        .and_then(|w| read_meta(w).ok())
        .is_some_and(|m| m.recurrent)
}

/// Read the metadata header of a GGUF file (tensor data isn't touched).
pub fn read_meta(path: &Path) -> Result<GgufMeta> {
    let f = std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    read_meta_from(BufReader::with_capacity(1 << 20, f))
}

fn read_meta_from<R: Read + Seek>(mut r: R) -> Result<GgufMeta> {
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    if &magic != b"GGUF" {
        bail!("not a GGUF file");
    }
    let version = read_u32(&mut r)?;
    if version < 2 {
        bail!("GGUF version {version} is too old");
    }
    let _tensors = read_u64(&mut r)?;
    let kv_count = read_u64(&mut r)?;
    let mut meta = GgufMeta::default();
    let mut arch_keys: Vec<(String, u64)> = Vec::new();
    for _ in 0..kv_count {
        let key = read_string(&mut r)?;
        let ty = read_u32(&mut r)?;
        match (key.as_str(), ty) {
            ("general.architecture", 8) => meta.architecture = read_string(&mut r)?,
            ("general.name", 8) => meta.name = read_string(&mut r)?,
            ("tokenizer.chat_template", 8) => meta.chat_template = Some(read_string(&mut r)?),
            ("tokenizer.ggml.tokens", 9) => {
                let elem = read_u32(&mut r)?;
                let n = read_u64(&mut r)?;
                meta.vocab_size = n as usize;
                for _ in 0..n {
                    skip_value(&mut r, elem)?;
                }
            }
            (k, 4 | 5 | 10 | 11) if ARCH_INT_KEYS.iter().any(|s| k.ends_with(s)) => {
                let v = read_int(&mut r, ty)?;
                arch_keys.push((k.to_string(), v));
            }
            (k, _) if is_recurrent_key(k) => {
                meta.recurrent = true;
                skip_value(&mut r, ty)?
            }
            _ => skip_value(&mut r, ty)?,
        }
    }
    for (k, v) in arch_keys {
        let Some(name) = k
            .strip_prefix(meta.architecture.as_str())
            .and_then(|r| r.strip_prefix('.'))
        else {
            continue;
        };
        match name {
            "block_count" => meta.block_count = v,
            "context_length" => meta.context_length = v,
            "embedding_length" => meta.embedding_length = v,
            "attention.head_count" => meta.head_count = v,
            "attention.head_count_kv" => meta.head_count_kv = v,
            "attention.key_length" => meta.key_length = v,
            "attention.value_length" => meta.value_length = v,
            "full_attention_interval" => meta.full_attention_interval = v,
            _ => {}
        }
    }
    Ok(meta)
}

fn read_u32<R: Read>(r: &mut R) -> Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_int<R: Read>(r: &mut R, ty: u32) -> Result<u64> {
    Ok(match ty {
        4 | 5 => read_u32(r)? as u64,
        _ => read_u64(r)?,
    })
}

fn read_string<R: Read>(r: &mut R) -> Result<String> {
    let n = read_u64(r)?;
    if n > 64 << 20 {
        bail!("GGUF string too long ({n} bytes)");
    }
    let mut b = vec![0u8; n as usize];
    r.read_exact(&mut b)?;
    Ok(String::from_utf8_lossy(&b).into_owned())
}

fn skip_value<R: Read + Seek>(r: &mut R, ty: u32) -> Result<()> {
    let fixed = match ty {
        0 | 1 | 7 => 1,
        2 | 3 => 2,
        4..=6 => 4,
        10..=12 => 8,
        8 => {
            let n = read_u64(r)?;
            r.seek_relative(n as i64)?;
            return Ok(());
        }
        9 => {
            let elem = read_u32(r)?;
            let n = read_u64(r)?;
            for _ in 0..n {
                skip_value(r, elem)?;
            }
            return Ok(());
        }
        other => bail!("unknown GGUF value type {other}"),
    };
    r.seek_relative(fixed)?;
    Ok(())
}

/// Write the files the rest of rustAI reads from a model folder: a minimal `config.json`
/// (architecture and vocabulary, for draft matching) and `chat_template.jinja`.
pub fn write_sidecars(dir: &Path, meta: &GgufMeta) -> Result<()> {
    let cfg = serde_json::json!({
        "model_type": meta.architecture,
        "vocab_size": meta.vocab_size,
        "num_hidden_layers": meta.block_count,
        "max_position_embeddings": meta.context_length,
        "gguf": true,
        "recurrent": meta.recurrent,
    });
    std::fs::write(dir.join("config.json"), serde_json::to_string_pretty(&cfg)?)?;
    if let Some(t) = &meta.chat_template {
        std::fs::write(dir.join("chat_template.jinja"), t)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn info(files: &[(&str, u64)]) -> RepoInfo {
        RepoInfo {
            siblings: files
                .iter()
                .map(|(f, s)| hub::Sibling {
                    rfilename: f.to_string(),
                    size: Some(*s),
                })
                .collect(),
        }
    }

    #[test]
    fn skips_mtp_heads() {
        let i = info(&[
            ("MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf", 2),
            ("MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf", 1),
            ("UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf", 23),
            ("UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf", 12),
            ("mmproj-F16.gguf", 1),
        ]);
        let f = pick_files(&i, false, None, None).unwrap();
        assert_eq!(f.quant, "UD-Q4_K_M");
        assert_eq!(f.weights.len(), 2);
        assert_eq!(f.bytes, 35);
        assert_eq!(f.mmproj.as_deref(), Some("mmproj-F16.gguf"));
        let q = pick_files(&i, false, Some("iq3_xxs"), None);
        assert!(q.is_none());
        let q = pick_files(&i, false, Some("q4_k_m"), None).unwrap();
        assert_eq!(q.quant, "UD-Q4_K_M");
        assert_eq!(quants(&i), ["UD-Q4_K_M"]);
    }

    #[test]
    fn budget_picks_biggest_quant_that_fits() {
        let i = info(&[
            ("UD-Q4_K_M/M-UD-Q4_K_M-00001-of-00002.gguf", 24),
            ("UD-Q4_K_M/M-UD-Q4_K_M-00002-of-00002.gguf", 11),
            ("UD-IQ3_XXS/M-UD-IQ3_XXS-00001-of-00002.gguf", 20),
            ("UD-IQ3_XXS/M-UD-IQ3_XXS-00002-of-00002.gguf", 9),
            ("UD-IQ2_M/M-UD-IQ2_M-00001-of-00002.gguf", 18),
            ("UD-IQ2_M/M-UD-IQ2_M-00002-of-00002.gguf", 9),
            ("Q8_0/M-Q8_0-00001-of-00002.gguf", 40),
            ("Q8_0/M-Q8_0-00002-of-00002.gguf", 20),
        ]);
        let pick = |max| pick_files(&i, false, None, Some(max)).map(|f| f.quant);
        assert_eq!(pick(100).as_deref(), Some("UD-Q4_K_M"));
        assert_eq!(pick(30).as_deref(), Some("UD-IQ3_XXS"));
        assert_eq!(pick(28).as_deref(), Some("UD-IQ2_M"));
        assert_eq!(pick(10), None);
        assert_eq!(
            pick_files(&i, false, None, None).unwrap().quant,
            "UD-Q4_K_M"
        );
    }

    #[test]
    fn names() {
        assert_eq!(base_name("OpenVINO/Qwen3-14B-int4-ov"), "Qwen3-14B");
        assert_eq!(base_name("unsloth/Qwen3-14B-GGUF"), "Qwen3-14B");
        assert_eq!(base_name("Qwen/Qwen3-14B"), "Qwen3-14B");
        assert_eq!(quant_of("Qwen3-14B-Q4_K_M.gguf").as_deref(), Some("Q4_K_M"));
        assert_eq!(
            quant_of("Qwen3.5-9B-UD-Q4_K_XL.gguf").as_deref(),
            Some("UD-Q4_K_XL")
        );
        assert_eq!(
            quant_of("Qwen3.8-27B-UD-Q4_K_M.gguf").as_deref(),
            Some("UD-Q4_K_M")
        );
        assert_eq!(
            quant_of("x-IQ4_XS-00001-of-00002.gguf").as_deref(),
            Some("IQ4_XS")
        );
        assert_eq!(quant_of("Qwen3-0.6B-Q8_0.gguf").as_deref(), Some("Q8_0"));
    }

    #[test]
    fn picks_quant_shards_and_projector() {
        let i = info(&[
            ("Qwen3-14B-Q8_0.gguf", 15),
            ("Qwen3-14B-Q4_K_M.gguf", 9),
            ("mmproj-F16.gguf", 1),
            ("mmproj-BF16.gguf", 1),
        ]);
        let f = pick_files(&i, false, None, None).unwrap();
        assert_eq!(f.weights, ["Qwen3-14B-Q4_K_M.gguf"]);
        assert_eq!(f.mmproj.as_deref(), Some("mmproj-F16.gguf"));
        assert_eq!(
            pick_files(&i, true, None, None).unwrap().weights,
            ["Qwen3-14B-Q8_0.gguf"]
        );

        let s = info(&[
            ("Q4_K_M/Big-Q4_K_M-00002-of-00002.gguf", 5),
            ("Q4_K_M/Big-Q4_K_M-00001-of-00002.gguf", 5),
        ]);
        let f = pick_files(&s, false, None, None).unwrap();
        assert_eq!(f.weights[0], "Q4_K_M/Big-Q4_K_M-00001-of-00002.gguf");
        assert_eq!(f.bytes, 10);
        assert!(pick_files(&info(&[("README.md", 1)]), false, None, None).is_none());
    }

    #[test]
    fn reads_metadata() {
        fn s(v: &mut Vec<u8>, t: &str) {
            v.extend((t.len() as u64).to_le_bytes());
            v.extend(t.as_bytes());
        }
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        b.extend(5u64.to_le_bytes());
        s(&mut b, "general.architecture");
        b.extend(8u32.to_le_bytes());
        s(&mut b, "qwen3");
        s(&mut b, "qwen3.block_count");
        b.extend(4u32.to_le_bytes());
        b.extend(28u32.to_le_bytes());
        s(&mut b, "general.some_float");
        b.extend(6u32.to_le_bytes());
        b.extend(1.5f32.to_le_bytes());
        s(&mut b, "tokenizer.ggml.tokens");
        b.extend(9u32.to_le_bytes());
        b.extend(8u32.to_le_bytes());
        b.extend(3u64.to_le_bytes());
        for t in ["a", "bb", "<|im_end|>"] {
            s(&mut b, t);
        }
        s(&mut b, "tokenizer.chat_template");
        b.extend(8u32.to_le_bytes());
        s(&mut b, "{{ messages }}");
        let m = read_meta_from(std::io::Cursor::new(b)).unwrap();
        assert_eq!(m.architecture, "qwen3");
        assert_eq!(m.block_count, 28);
        assert_eq!(m.vocab_size, 3);
        assert_eq!(m.chat_template.as_deref(), Some("{{ messages }}"));
        assert!(!m.recurrent);
    }

    #[test]
    fn recurrent_keys() {
        assert!(is_recurrent_key("qwen35.ssm.conv_kernel"));
        assert!(is_recurrent_key("rwkv7.wkv.head_size"));
        assert!(!is_recurrent_key("qwen3.attention.head_count"));
    }
}
