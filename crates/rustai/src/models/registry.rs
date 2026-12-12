//! `models.json`: the models rustAI has pulled.

use std::path::PathBuf;

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};

use crate::device::{Device, ModelKind};
use crate::paths::Paths;

/// How a model is stored, which decides the engine that runs it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ModelFormat {
    /// OpenVINO IR (NPU, iGPU, CPU).
    #[default]
    Openvino,
    /// GGUF, run by llama.cpp (NVIDIA/AMD GPUs, or the CPU).
    Gguf,
}

impl ModelFormat {
    fn is_openvino(&self) -> bool {
        *self == ModelFormat::Openvino
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ModelEntry {
    pub id: String,
    pub repo: String,
    pub path: PathBuf,
    pub model_type: String,
    /// True if the repo was already in OpenVINO IR format.
    pub preconverted: bool,
    /// Where the model runs (entries from before per-model devices default to the NPU).
    #[serde(default)]
    pub device: Device,
    #[serde(default)]
    pub kind: ModelKind,
    #[serde(default)]
    pub moe: bool,
    pub size_bytes: u64,
    pub added: String,
    /// Installed model used as the speculative-decoding draft for this one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft: Option<String>,
    /// A draft was looked for (found or not), so startup doesn't search again.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub draft_searched: bool,
    /// Measured generation speed (tokens/s) of this model as a draft, per device label
    /// ("dgpu", "igpu", "npu", "cpu"), from `rustai draft --bench`.
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub draft_bench: std::collections::BTreeMap<String, f32>,
    #[serde(default, skip_serializing_if = "ModelFormat::is_openvino")]
    pub format: ModelFormat,
    /// GGUF models: the weights file (the first shard if split), relative to `path`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gguf: Option<String>,
    /// GGUF vision models: the projector file, relative to `path`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mmproj: Option<String>,
}

#[derive(Debug, Default, Serialize, Deserialize)]
pub struct Registry {
    pub models: Vec<ModelEntry>,
}

impl Registry {
    pub fn load(paths: &Paths) -> Result<Self> {
        let p = paths.registry();
        if !p.exists() {
            return Ok(Self::default());
        }
        let mut reg: Self = serde_json::from_str(&std::fs::read_to_string(p)?)?;
        // Models moved with RUSTAI_MODELS: find them in the current models folder.
        for m in &mut reg.models {
            if !m.path.exists() {
                let moved = paths.models().join(&m.id);
                if moved.exists() {
                    m.path = moved;
                }
            }
        }
        Ok(reg)
    }

    pub fn save(&self, paths: &Paths) -> Result<()> {
        std::fs::write(paths.registry(), serde_json::to_string_pretty(self)?)?;
        Ok(())
    }

    pub fn get(&self, id: &str) -> Option<&ModelEntry> {
        let id = id.to_lowercase();
        self.models
            .iter()
            .find(|m| m.id == id || m.repo.to_lowercase() == id)
    }

    pub fn upsert(&mut self, entry: ModelEntry) {
        self.models.retain(|m| m.id != entry.id);
        self.models.push(entry);
        self.models.sort_by(|a, b| a.id.cmp(&b.id));
    }

    pub fn remove(&mut self, id: &str) -> Option<ModelEntry> {
        let idx = self.models.iter().position(|m| m.id == id.to_lowercase())?;
        Some(self.models.remove(idx))
    }

    /// Resolve the model to use: explicit id, else the configured default, else the only one.
    pub fn resolve(&self, requested: Option<&str>, default: Option<&str>) -> Result<&ModelEntry> {
        if let Some(id) = requested.or(default) {
            return match self.get(id) {
                Some(m) => Ok(m),
                None => bail!(
                    "model '{id}' is not installed (see `rustai list`, or `rustai pull <hf-repo>`)"
                ),
            };
        }
        match self.models.as_slice() {
            [] => bail!(
                "no models installed yet; try `rustai pull OpenVINO/Qwen2.5-1.5B-Instruct-int4-cw-ov`"
            ),
            [only] => Ok(only),
            _ => bail!(
                "several models installed; pass --model or set one with `rustai default <id>`"
            ),
        }
    }
}

/// Local id for a repo: its name part, lowercased (e.g. `Qwen/Qwen2.5-7B-Instruct` -> `qwen2.5-7b-instruct`).
pub fn id_for_repo(repo: &str) -> String {
    repo.rsplit('/').next().unwrap_or(repo).to_lowercase()
}

pub fn dir_size(path: &std::path::Path) -> u64 {
    let mut total = 0;
    if let Ok(rd) = std::fs::read_dir(path) {
        for e in rd.flatten() {
            let p = e.path();
            total += if p.is_dir() {
                dir_size(&p)
            } else {
                e.metadata().map(|m| m.len()).unwrap_or(0)
            };
        }
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids() {
        assert_eq!(
            id_for_repo("Qwen/Qwen2.5-7B-Instruct"),
            "qwen2.5-7b-instruct"
        );
        assert_eq!(id_for_repo("plain"), "plain");
    }
}
