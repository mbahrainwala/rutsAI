//! User configuration (`config.toml`). Missing file or fields fall back to defaults.

use serde::{Deserialize, Serialize};

use crate::paths::Paths;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    /// Model id from the registry used when none is given.
    pub default_model: Option<String>,
    /// Persona used for new conversations.
    pub default_persona: String,
    pub npu: NpuConfig,
    /// Models running on the CPU or integrated GPU.
    pub cpu_igpu: CpuIgpuConfig,
    pub generation: GenerationDefaults,
    pub server: ServerConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct NpuConfig {
    /// Longest prompt (in tokens) the statically-shaped NPU graph accepts.
    pub max_prompt_len: u32,
    /// Tokens reserved for the answer on top of the prompt.
    pub min_response_len: u32,
    /// "BEST_PERF" or "FAST_COMPILE".
    pub generate_hint: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct CpuIgpuConfig {
    /// Prompt budget (tokens) for conversation history; these devices have no static window,
    /// but the KV cache grows with it.
    pub max_prompt_len: u32,
}

impl Default for CpuIgpuConfig {
    fn default() -> Self {
        Self { max_prompt_len: 8192 }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct GenerationDefaults {
    pub max_new_tokens: u32,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub repetition_penalty: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    /// When set, every /v1 and /api request must send `Authorization: Bearer <key>`.
    /// Overridden by the RUSTAI_API_KEY environment variable. Create one with `rustai api-key`.
    pub api_key: Option<String>,
}

impl ServerConfig {
    pub fn effective_api_key(&self) -> Option<String> {
        std::env::var("RUSTAI_API_KEY").ok().or_else(|| self.api_key.clone()).filter(|k| !k.trim().is_empty())
    }
}

impl Default for Config {
    fn default() -> Self {
        Self {
            default_model: None,
            default_persona: "assistant".into(),
            npu: NpuConfig::default(),
            cpu_igpu: CpuIgpuConfig::default(),
            generation: GenerationDefaults::default(),
            server: ServerConfig::default(),
        }
    }
}

impl Default for NpuConfig {
    fn default() -> Self {
        Self { max_prompt_len: 4096, min_response_len: 512, generate_hint: "BEST_PERF".into() }
    }
}

impl Default for GenerationDefaults {
    fn default() -> Self {
        Self { max_new_tokens: 1024, temperature: 0.7, top_p: 0.9, top_k: 40, repetition_penalty: 1.05 }
    }
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self { host: "127.0.0.1".into(), port: 11500, api_key: None }
    }
}

impl Config {
    pub fn load(paths: &Paths) -> anyhow::Result<Self> {
        let p = paths.config();
        if !p.exists() {
            let cfg = Self::default();
            cfg.save(paths)?;
            return Ok(cfg);
        }
        let text = std::fs::read_to_string(&p)?;
        toml::from_str(&text).map_err(|e| anyhow::anyhow!("{}: {e}", p.display()))
    }

    pub fn save(&self, paths: &Paths) -> anyhow::Result<()> {
        std::fs::write(paths.config(), toml::to_string_pretty(self)?)?;
        Ok(())
    }
}
