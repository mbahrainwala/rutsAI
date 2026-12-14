//! Minimal Hugging Face Hub client: repo file listing and resolve-URL downloads.
//! Sends `HF_TOKEN` (if set) only to huggingface.co, for gated repos.

use std::path::Path;

use anyhow::{Context, Result, bail};
use serde::Deserialize;

const HUB: &str = "https://huggingface.co";

#[derive(Debug, Deserialize)]
pub struct RepoInfo {
    #[serde(default)]
    pub siblings: Vec<Sibling>,
}

#[derive(Debug, Deserialize)]
pub struct Sibling {
    pub rfilename: String,
    /// File size in bytes (present because we request `?blobs=true`).
    #[serde(default)]
    pub size: Option<u64>,
}

impl RepoInfo {
    pub fn files(&self) -> impl Iterator<Item = &str> {
        self.siblings.iter().map(|s| s.rfilename.as_str())
    }
    pub fn has(&self, name: &str) -> bool {
        self.files().any(|f| f == name)
    }
    /// Already exported to OpenVINO IR (text: openvino_model.xml; VLM: openvino_language_model.xml)
    /// with tokenizer/detokenizer models.
    pub fn is_openvino(&self) -> bool {
        (self.has("openvino_model.xml") || self.has("openvino_language_model.xml"))
            && self.has("openvino_tokenizer.xml")
            && self.has("openvino_detokenizer.xml")
    }

    /// Total bytes of files matching `pred`.
    pub fn bytes(&self, pred: impl Fn(&str) -> bool) -> u64 {
        self.siblings
            .iter()
            .filter(|s| pred(&s.rfilename))
            .filter_map(|s| s.size)
            .sum()
    }
}

fn token() -> Option<String> {
    std::env::var("HF_TOKEN").ok().filter(|t| !t.is_empty())
}

pub fn repo_info(repo: &str) -> Result<RepoInfo> {
    let client = reqwest::blocking::Client::builder()
        .user_agent(concat!("rustai/", env!("CARGO_PKG_VERSION")))
        .build()?;
    let mut req = client.get(format!("{HUB}/api/models/{repo}?blobs=true"));
    if let Some(t) = token() {
        req = req.bearer_auth(t);
    }
    let resp = req.send()?;
    match resp.status().as_u16() {
        401 | 403 if token().is_some() => {
            bail!(
                "{repo} was not found, or HF_TOKEN has no access to it (accept the model's license on huggingface.co)"
            )
        }
        401 | 403 => bail!(
            "{repo} was not found, or it is gated/private: check the name, or accept its license on huggingface.co and set HF_TOKEN"
        ),
        404 => bail!("{repo} was not found on Hugging Face"),
        _ => {}
    }
    resp.error_for_status()?
        .json()
        .with_context(|| format!("parsing repo info for {repo}"))
}

/// Pre-converted OpenVINO INT4 exports of `repo` (e.g. `OpenVINO/Qwen3.8-27B-int4-ov`), best first:
/// channel-wise (`-cw-`) exports suit the NPU, plain `-int4-ov` the CPU/iGPU.
pub fn openvino_alternatives(repo: &str) -> Vec<String> {
    let name = repo.rsplit('/').next().unwrap_or(repo);
    let Ok(client) = reqwest::blocking::Client::builder()
        .user_agent(concat!("rustai/", env!("CARGO_PKG_VERSION")))
        .build()
    else {
        return Vec::new();
    };
    let url = format!("{HUB}/api/models?author=OpenVINO&search={name}&limit=50");
    let Ok(list) = client
        .get(url)
        .send()
        .and_then(|r| r.json::<Vec<serde_json::Value>>())
    else {
        return Vec::new();
    };
    let prefix = format!("openvino/{}-", name.to_lowercase());
    let mut ids: Vec<String> = list
        .iter()
        .filter_map(|m| m["id"].as_str())
        .filter(|id| id.to_lowercase().starts_with(&prefix) && id.to_lowercase().contains("int4"))
        .map(str::to_string)
        .collect();
    ids.sort_by_key(|id| !id.contains("-cw-"));
    ids
}

/// Repos matching `query` (any publisher), most downloaded first, with their download counts.
pub fn search_models(query: &str) -> Vec<(String, u64)> {
    let Ok(client) = reqwest::blocking::Client::builder()
        .user_agent(concat!("rustai/", env!("CARGO_PKG_VERSION")))
        .build()
    else {
        return Vec::new();
    };
    let Ok(list) = client
        .get(format!("{HUB}/api/models"))
        .query(&[("search", query), ("sort", "downloads"), ("limit", "50")])
        .send()
        .and_then(|r| r.json::<Vec<serde_json::Value>>())
    else {
        return Vec::new();
    };
    list.iter()
        .filter_map(|m| {
            Some((
                m["id"].as_str()?.to_string(),
                m["downloads"].as_u64().unwrap_or(0),
            ))
        })
        .collect()
}

/// Repos matching `query`, most downloaded first, with their parameter count
/// (`safetensors.total`), pipeline tag and downloads. `author` limits the search to one publisher.
pub fn search_models_detailed(query: &str, author: Option<&str>) -> Vec<serde_json::Value> {
    let Ok(client) = reqwest::blocking::Client::builder()
        .user_agent(concat!("rustai/", env!("CARGO_PKG_VERSION")))
        .build()
    else {
        return Vec::new();
    };
    let mut q: Vec<(&str, &str)> = vec![
        ("search", query),
        ("sort", "downloads"),
        ("limit", "200"),
        ("expand[]", "safetensors"),
        ("expand[]", "pipeline_tag"),
        ("expand[]", "downloads"),
    ];
    if let Some(a) = author {
        q.push(("author", a));
    }
    client
        .get(format!("{HUB}/api/models"))
        .query(&q)
        .send()
        .and_then(|r| r.json::<Vec<serde_json::Value>>())
        .unwrap_or_default()
}

/// Ids of OpenVINO's pre-converted repos whose name starts with `prefix` (e.g. `Qwen3-`).
pub fn search_openvino(prefix: &str) -> Vec<String> {
    let Ok(client) = reqwest::blocking::Client::builder()
        .user_agent(concat!("rustai/", env!("CARGO_PKG_VERSION")))
        .build()
    else {
        return Vec::new();
    };
    let url = format!("{HUB}/api/models?author=OpenVINO&search={prefix}&limit=100");
    let Ok(list) = client
        .get(url)
        .send()
        .and_then(|r| r.json::<Vec<serde_json::Value>>())
    else {
        return Vec::new();
    };
    let want = format!("openvino/{}-", prefix.to_lowercase());
    list.iter()
        .filter_map(|m| m["id"].as_str())
        .filter(|id| id.to_lowercase().starts_with(&want))
        .map(str::to_string)
        .collect()
}

pub fn fetch_json(repo: &str, file: &str) -> Result<serde_json::Value> {
    let client = reqwest::blocking::Client::new();
    let mut req = client.get(file_url(repo, file));
    if let Some(t) = token() {
        req = req.bearer_auth(t);
    }
    Ok(req.send()?.error_for_status()?.json()?)
}

fn file_url(repo: &str, file: &str) -> String {
    format!("{HUB}/{repo}/resolve/main/{file}")
}

/// Download `files` of `repo` into `dest`, skipping ones already present.
pub fn download_files(repo: &str, files: &[String], dest: &Path, p: super::Progress) -> Result<()> {
    let tok = token();
    for (i, f) in files.iter().enumerate() {
        let out = dest.join(f);
        if out.exists() {
            continue;
        }
        p.say(&format!("  [{}/{}] {f}", i + 1, files.len()));
        crate::runtime::download(&file_url(repo, f), &out, tok.as_deref(), Some(p))
            .with_context(|| format!("downloading {f}"))?;
    }
    Ok(())
}

/// Files needed to convert a Transformers checkpoint (weights in safetensors when available).
pub fn select_source_files(info: &RepoInfo, trust_remote_code: bool) -> Vec<String> {
    let has_safetensors = info.files().any(|f| f.ends_with(".safetensors"));
    info.files()
        .filter(|f| !f.contains('/')) // skip original/, onnx/, gguf/ … subfolders
        .filter(|f| {
            let f = f.to_lowercase();
            f.ends_with(".json")
                || f.ends_with(".safetensors")
                || (f.ends_with(".bin") && !has_safetensors && !f.contains("training_args"))
                || f.ends_with(".model")
                || f.ends_with(".tiktoken")
                || f.ends_with(".txt") && (f.contains("merges") || f.contains("vocab"))
                || f.ends_with(".jinja")
                || (trust_remote_code && f.ends_with(".py"))
        })
        .map(str::to_string)
        .collect()
}

/// Files of a pre-converted OpenVINO repo (everything except docs/images).
pub fn select_openvino_files(info: &RepoInfo) -> Vec<String> {
    info.files()
        .filter(|f| {
            let f = f.to_lowercase();
            !(f.ends_with(".md")
                || f.ends_with(".png")
                || f.ends_with(".jpg")
                || f == ".gitattributes")
        })
        .map(str::to_string)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn info(files: &[&str]) -> RepoInfo {
        RepoInfo {
            siblings: files
                .iter()
                .map(|f| Sibling {
                    rfilename: f.to_string(),
                    size: Some(10),
                })
                .collect(),
        }
    }

    #[test]
    fn prefers_safetensors() {
        let i = info(&[
            "config.json",
            "model.safetensors",
            "pytorch_model.bin",
            "tokenizer.json",
            "original/consolidated.pth",
            "README.md",
            "modeling_x.py",
        ]);
        assert_eq!(
            select_source_files(&i, false),
            vec!["config.json", "model.safetensors", "tokenizer.json"]
        );
        assert!(select_source_files(&i, true).contains(&"modeling_x.py".to_string()));
    }

    #[test]
    fn detects_openvino() {
        let i = info(&[
            "openvino_model.xml",
            "openvino_model.bin",
            "openvino_tokenizer.xml",
            "openvino_detokenizer.xml",
        ]);
        assert!(i.is_openvino());
        assert!(!info(&["openvino_model.xml"]).is_openvino());
        assert!(
            info(&[
                "openvino_language_model.xml",
                "openvino_tokenizer.xml",
                "openvino_detokenizer.xml"
            ])
            .is_openvino()
        );
        assert_eq!(i.bytes(|f| f.ends_with(".bin")), 10);
    }
}
