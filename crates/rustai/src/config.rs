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
    /// Built-in tools the model can call.
    pub tools: ToolsConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ToolsConfig {
    /// Let models call the built-in tools (math, web, files, …).
    pub enabled: bool,
    /// Tool definitions sent with each message. Each costs ~60–150 prompt tokens, which the
    /// model must process before answering; `find_tools` lets it fetch others on demand.
    pub max_tools: usize,
    /// Most generate → tool → generate rounds per answer.
    pub max_rounds: usize,
    /// Tool output longer than this (characters) is truncated before the model sees it.
    pub max_result_chars: usize,
    /// Allow tools that use the internet (web search, fetch, Wikipedia, stocks, HTTP).
    pub network: bool,
    /// Allow web tools to reach localhost and private network addresses (192.168.x.x, …).
    pub allow_private_network: bool,
    /// Folders file tools may read. Unset = your Documents, Downloads and Desktop.
    pub read_dirs: Option<Vec<String>>,
    /// Folder file-creating tools write to. Unset = Documents\rustAI.
    pub write_dir: Option<String>,
    /// Let requests from other machines (rai, API clients on the network) use this machine's
    /// files. Requests from this machine always can (within `read_dirs`/`write_dir`).
    pub remote_file_access: bool,
    /// Use built-in tools for OpenAI-API requests that don't define their own `tools`.
    pub openai_api: bool,
}

impl Default for ToolsConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            max_tools: 6,
            max_rounds: 8,
            max_result_chars: 6000,
            network: true,
            allow_private_network: false,
            read_dirs: None,
            write_dir: None,
            remote_file_access: false,
            openai_api: true,
        }
    }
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
    /// CPU threads for inference. 0 = all logical cores but two, leaving two free for other work.
    pub cpu_threads: u32,
}

impl Default for CpuIgpuConfig {
    fn default() -> Self {
        Self {
            max_prompt_len: 8192,
            cpu_threads: 0,
        }
    }
}

impl CpuIgpuConfig {
    /// Threads CPU models run on: the configured count, or all logical cores minus two.
    pub fn cpu_threads(&self) -> u32 {
        let cores = std::thread::available_parallelism()
            .map(|n| n.get() as u32)
            .unwrap_or(4);
        match self.cpu_threads {
            0 => cores.saturating_sub(2).max(1),
            n => n.min(cores),
        }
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
        std::env::var("RUSTAI_API_KEY")
            .ok()
            .or_else(|| self.api_key.clone())
            .filter(|k| !k.trim().is_empty())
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
            tools: ToolsConfig::default(),
        }
    }
}

impl Default for NpuConfig {
    fn default() -> Self {
        Self {
            max_prompt_len: 4096,
            min_response_len: 512,
            generate_hint: "BEST_PERF".into(),
        }
    }
}

impl Default for GenerationDefaults {
    fn default() -> Self {
        Self {
            max_new_tokens: 1024,
            temperature: 0.7,
            top_p: 0.9,
            top_k: 40,
            repetition_penalty: 1.05,
        }
    }
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".into(),
            port: 11500,
            api_key: None,
        }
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
