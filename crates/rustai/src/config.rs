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
    /// Speculative decoding with a small draft model for large models.
    pub speculative: SpeculativeConfig,
    /// Inference backend: OpenVINO (Intel) or llama.cpp (NVIDIA/AMD GPUs).
    pub gpu: GpuConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct GpuConfig {
    /// "auto" (CUDA on NVIDIA, ROCm or Vulkan on AMD, OpenVINO otherwise), or one of
    /// "openvino", "cuda", "rocm", "vulkan".
    pub backend: String,
    /// Use this llama-server instead of the one rustAI downloads.
    pub llama_server: Option<String>,
    /// Conversation-history budget (tokens) for GGUF models on a discrete GPU. 0 = automatic:
    /// as long as the model was trained for and the GPU's memory holds.
    pub ctx_size: u32,
    /// Largest automatic window for a GGUF model that is only partly on the GPU. llama.cpp keeps
    /// much of the cache on the GPU, where a bigger window pushes weights off it and slows
    /// generation. 0 = no cap. Ignored when `ctx_size` is set.
    pub offload_ctx_max: u32,
    /// How llama.cpp stores the context (KV cache) of GGUF models: "q8_0" (default) takes half
    /// the memory of "f16" with almost no loss, so the automatic window is about twice as long;
    /// "q4_0" a quarter, with some loss; "f16" full precision.
    pub kv_cache_type: String,
}

impl Default for GpuConfig {
    fn default() -> Self {
        Self {
            backend: "auto".into(),
            llama_server: None,
            ctx_size: 0,
            offload_ctx_max: crate::models::context::PARTIAL_OFFLOAD_MAX_WINDOW as u32,
            kv_cache_type: "q8_0".into(),
        }
    }
}

impl GpuConfig {
    /// The KV cache type to ask llama.cpp for (`None`: its default, f16), and the bytes it
    /// takes per value as a fraction of f16's (numerator, denominator).
    pub fn kv_cache(&self) -> (Option<&'static str>, u64, u64) {
        match self.kv_cache_type.trim().to_lowercase().as_str() {
            "q8_0" | "q8" | "" => (Some("q8_0"), 17, 32),
            "q4_0" | "q4" => (Some("q4_0"), 9, 32),
            "q5_0" | "q5" => (Some("q5_0"), 11, 32),
            _ => (None, 1, 1),
        }
    }
}

impl GpuConfig {
    /// The configured backend, with "auto" resolved for this PC's GPUs.
    pub fn wanted_backend(&self) -> crate::gpu::Backend {
        crate::gpu::Backend::parse(&self.backend)
            .unwrap_or_else(|| crate::gpu::auto_backend(crate::gpu::detect()))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SpeculativeConfig {
    /// Use a draft model for models with at least `min_params_b` billion parameters, fetching
    /// one automatically when such a model is pulled (or found installed without one).
    pub enabled: bool,
    /// Size threshold in billions of parameters.
    pub min_params_b: f32,
    /// Candidate tokens the draft proposes per step.
    pub num_assistant_tokens: usize,
    /// Devices to try for the draft model, in order: "dgpu" (a discrete GPU; OpenVINO drives
    /// Intel Arc, not NVIDIA/AMD), "igpu", "npu", "cpu". The NPU is moved ahead of the iGPU
    /// when it is faster for the draft (measured with `rustai draft --bench`, else by peak
    /// compute). "rtx"/"nvidia"/"amd" are accepted as aliases of "dgpu".
    pub draft_devices: Vec<String>,
}

pub const DEFAULT_DRAFT_DEVICES: [&str; 4] = ["dgpu", "igpu", "npu", "cpu"];

impl SpeculativeConfig {
    /// `draft_devices` normalized: aliases mapped to "dgpu", duplicates dropped, and the
    /// earlier default order (`rtx, npu, igpu, cpu`) upgraded to the current one.
    pub fn draft_device_order(&self) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        for d in &self.draft_devices {
            let d = match d.trim().to_lowercase().as_str() {
                "rtx" | "nvidia" | "cuda" | "amd" | "discrete" => "dgpu".to_string(),
                "gpu" => "igpu".to_string(),
                other => other.to_string(),
            };
            if !out.contains(&d) {
                out.push(d);
            }
        }
        if out == ["dgpu", "npu", "igpu", "cpu"] {
            out = DEFAULT_DRAFT_DEVICES.map(String::from).to_vec();
        }
        out
    }
}

impl Default for SpeculativeConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            min_params_b: 9.0,
            num_assistant_tokens: 5,
            draft_devices: DEFAULT_DRAFT_DEVICES.map(String::from).to_vec(),
        }
    }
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
    /// Under the default `assistant` persona, pick a built-in agent (accountant, stock-analyst,
    /// …) from each request's words: its instructions and tools are then used for that answer.
    pub auto_agent: bool,
    /// Allow tools that use the internet (web search, fetch, Wikipedia, stocks, HTTP).
    pub network: bool,
    /// Allow web tools to reach localhost and private network addresses (192.168.x.x, …).
    pub allow_private_network: bool,
    /// Folders file tools may read. Unset = your Documents, Downloads and Desktop.
    pub read_dirs: Option<Vec<String>>,
    /// Also let file tools read the folder rustAI was started in (the project you run it from)
    /// and its subfolders. Skipped when that folder is a drive root, your home folder itself or
    /// the Windows folder (e.g. the service's System32), which would expose too much.
    pub read_cwd: bool,
    /// Folder file-creating tools write to. Unset = Documents\rustAI.
    pub write_dir: Option<String>,
    /// Let requests from other machines (rai, API clients on the network) use this machine's
    /// files. Requests from this machine always can (within `read_dirs`/`write_dir`).
    pub remote_file_access: bool,
    /// Use built-in tools for OpenAI-API requests that don't define their own `tools`.
    pub openai_api: bool,
    /// Let the model run build tools, compilers, interpreters and tests (`run_command`) in the
    /// project folder. Only for requests from this machine (or with `remote_file_access`).
    pub run_commands: bool,
    /// Programs `run_command` may start. Unset = common build tools and interpreters (java,
    /// javac, mvn, gradle, python, pytest, node, npm, cargo, go, gcc, make, dotnet, …).
    pub commands: Option<Vec<String>>,
    /// `run_command` stops a program after this many seconds (the model may ask for up to 1800).
    pub command_timeout_secs: u64,
}

impl Default for ToolsConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            max_tools: 6,
            max_rounds: 100,
            max_result_chars: 16_000,
            auto_agent: true,
            network: true,
            allow_private_network: false,
            read_dirs: None,
            read_cwd: true,
            write_dir: None,
            remote_file_access: false,
            openai_api: true,
            run_commands: true,
            commands: None,
            command_timeout_secs: 300,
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

/// Defaults: automatic window, automatic thread count.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct CpuIgpuConfig {
    /// Prompt budget (tokens) for conversation history; these devices have no static window,
    /// but the KV cache grows with it. 0 = automatic: as long as the model was trained for and
    /// the RAM left after loading its weights holds.
    pub max_prompt_len: u32,
    /// CPU threads for inference. 0 = all logical cores but two, leaving two free for other work.
    pub cpu_threads: u32,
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
    /// When a conversation outgrows the prompt window, summarize its oldest turns with the
    /// model instead of dropping them.
    pub auto_compact: bool,
    /// Reasoning (`<think>`) longer than this many tokens is stopped and the model asked for a
    /// direct answer; 0 = no limit. Repeating output is stopped either way.
    pub max_think_tokens: u32,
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
            speculative: SpeculativeConfig::default(),
            gpu: GpuConfig::default(),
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
            auto_compact: true,
            max_think_tokens: 2048,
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

/// Context defaults of earlier versions (see [`Config::migrate`]).
const OLD_GPU_CTX_DEFAULT: u32 = 16384;
const OLD_CPU_PROMPT_DEFAULT: u32 = 8192;

impl Config {
    pub fn load(paths: &Paths) -> anyhow::Result<Self> {
        let p = paths.config();
        if !p.exists() {
            let cfg = Self::default();
            cfg.save(paths)?;
            return Ok(cfg);
        }
        let text = std::fs::read_to_string(&p)?;
        let mut cfg: Self =
            toml::from_str(&text).map_err(|e| anyhow::anyhow!("{}: {e}", p.display()))?;
        if cfg.migrate() {
            cfg.save(paths)?;
        }
        Ok(cfg)
    }

    /// Earlier versions wrote fixed context windows into every config.toml; those defaults
    /// become automatic sizing. Returns whether anything changed.
    fn migrate(&mut self) -> bool {
        let mut changed = false;
        if self.gpu.ctx_size == OLD_GPU_CTX_DEFAULT {
            self.gpu.ctx_size = 0;
            changed = true;
        }
        if self.cpu_igpu.max_prompt_len == OLD_CPU_PROMPT_DEFAULT {
            self.cpu_igpu.max_prompt_len = 0;
            changed = true;
        }
        changed
    }

    pub fn save(&self, paths: &Paths) -> anyhow::Result<()> {
        std::fs::write(paths.config(), toml::to_string_pretty(self)?)?;
        Ok(())
    }
}
