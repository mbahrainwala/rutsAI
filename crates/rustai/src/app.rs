//! Shared application state: config, model registry, conversation store and the NPU engine.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};

use anyhow::{Result, bail};

use crate::chat::agents::{self, Pick};
use crate::chat::compact::{self, Compactor};
use crate::chat::session;
use crate::chat::store::{Conversation, Store};
use crate::config::Config;
use crate::device::{Device, DeviceMap};
use crate::engine::worker::{Request, Target};
use crate::engine::{
    ChatMessage, DraftDevice, DraftTarget, Engine, EngineOptions, GenParams, GenStats, Image,
};
use crate::models::{self, ModelEntry, Registry};
use crate::paths::Paths;
use crate::tools::agent::{self, CompactJob, ToolMode, Turn};
use crate::tools::{Policy, Scope, Toolkit};

#[derive(Clone)]
pub struct App {
    pub paths: Paths,
    pub config: Arc<Config>,
    pub store: Store,
    pub engine: Engine,
    /// Default model; changeable at runtime (persisted to config.toml).
    default_model: Arc<RwLock<Option<String>>>,
    /// Model pulls are long and disk/CPU heavy: one at a time.
    pub pull_lock: Arc<tokio::sync::Mutex<()>>,
    /// NPU name and driver, for `/api/status`.
    pub npu_info: String,
    /// rustAI device -> OpenVINO device name on this machine.
    pub devices: DeviceMap,
    /// Built-in tools (policy, HTTP client).
    pub tools: Arc<Toolkit>,
    /// Summaries of old conversation turns (automatic context compaction).
    pub compactor: Arc<Compactor>,
    /// The OpenVINO API and pipeline options, for one-off work outside the engine thread
    /// (benchmarking draft models).
    api: Arc<openvino_genai_sys::Api>,
    opts: EngineOptions,
    /// Automatic context windows already worked out, by model (see [`App::context_window`]).
    windows: Arc<std::sync::Mutex<std::collections::HashMap<String, WindowLimits>>>,
    /// Context windows chosen per model id (from `--ctx`, the load menu or an API request).
    chosen: Arc<std::sync::Mutex<std::collections::HashMap<String, usize>>>,
    /// The window `--ctx` asked for, applied to each model as it is first used.
    requested_ctx: Arc<std::sync::Mutex<Option<usize>>>,
}

pub use ::agent::ctx::{context_options, fmt_ctx, parse_ctx, resolve_ctx};

/// How large `model`'s context window can be on this machine, and what it gets by default.
#[derive(Clone, Copy, Debug)]
pub struct WindowLimits {
    /// The largest window the model was trained for and this machine's memory holds.
    pub max: usize,
    /// The window it gets when nobody chooses: `max`, except where config caps it.
    pub default: usize,
}

/// Added to every persona's system prompt.
pub const PERSONA_RULES: &str = "If the request is unclear or ambiguous, you are missing information \
you need, or you are stuck, ask the user a short clarifying question instead of guessing. \
Think only as much as the question needs: answer simple or obvious questions directly, without \
long reasoning, and never repeat the same reasoning or text.";

/// Prompt-window headroom kept free below MAX_PROMPT_LEN for estimation error.
const PROMPT_SAFETY_MARGIN: usize = 64;

impl App {
    pub fn start(paths: Paths, config: Config) -> Result<Self> {
        let api = crate::runtime::load_api(&paths)?;
        let devices = crate::runtime::device_map(&api)?;
        if !devices.npu {
            eprintln!(
                "warning: OpenVINO does not see the NPU; only CPU/iGPU models will load. \
                 Install/update the Intel NPU driver and run `rustai doctor`."
            );
        }
        let opts = EngineOptions {
            npu_max_prompt_len: config.npu.max_prompt_len,
            npu_min_response_len: config.npu.min_response_len,
            npu_generate_hint: config.npu.generate_hint.clone(),
            cache_dir: paths.npu_cache(),
            cpu_threads: config.cpu_igpu.cpu_threads(),
            spec: load_spec_shim(),
            num_assistant_tokens: config.speculative.num_assistant_tokens,
        };
        std::fs::create_dir_all(&opts.cache_dir)?;
        let npu_info = crate::runtime::npu_description(&api);
        let store = Store::open(&paths.db())?;
        let api = Arc::new(api);
        let engine = Engine::start(api.clone(), opts.clone());
        let tools = Arc::new(Toolkit::new(
            Policy::from_config(&config.tools, &paths.home),
            paths.home.clone(),
        ));
        Ok(Self {
            tools,
            compactor: Arc::new(Compactor::new()),
            paths,
            default_model: Arc::new(RwLock::new(config.default_model.clone())),
            config: Arc::new(config),
            store,
            engine,
            pull_lock: Arc::new(tokio::sync::Mutex::new(())),
            npu_info,
            devices,
            api,
            opts,
            windows: Default::default(),
            chosen: Default::default(),
            requested_ctx: Default::default(),
        })
    }

    /// The draft model to pair with `model` for speculative decoding, with the configured
    /// devices resolved in order (unusable ones carry the reason, so the engine can report it).
    pub fn draft_target(&self, model: &ModelEntry) -> Option<DraftTarget> {
        let sc = &self.config.speculative;
        if !sc.enabled {
            return None;
        }
        let reg = Registry::load(&self.paths).ok()?;
        let draft = reg.get(model.draft.as_deref()?)?.clone();
        // A model drafting for itself uses its multi-token-prediction head.
        let mtp = draft.id == model.id && models::draft::has_mtp(&model.path);
        if model.kind != crate::device::ModelKind::Llm && !mtp {
            return None;
        }
        let mut devices: Vec<DraftDevice> = sc
            .draft_device_order()
            .into_iter()
            .map(|label| DraftDevice {
                resolved: if mtp {
                    self.resolve_mtp_device(&label, model)
                } else {
                    self.resolve_draft_device(&label, &draft)
                },
                label,
            })
            .collect();
        // The NPU goes ahead of the iGPU when it runs this draft faster (only matters when
        // both can run it).
        let mut order_note = None;
        let usable = |l: &str| {
            devices
                .iter()
                .position(|d| d.label == l && d.resolved.is_ok())
        };
        if let (Some(i), Some(n)) = (usable("igpu"), usable("npu"))
            && let Some((npu_first, why)) = npu_faster_than_igpu(&draft, &self.devices)
            && npu_first == (n > i)
        {
            devices.swap(i, n);
            order_note = Some(if npu_first {
                format!("NPU tried before iGPU: {why}")
            } else {
                format!("iGPU tried before NPU: {why}")
            });
        }
        Some(DraftTarget {
            model_id: draft.id,
            model_dir: draft.path,
            devices,
            mtp,
            order_note,
        })
    }

    /// The llama.cpp backend on this machine (installing llama-server if needed), or `None` when
    /// models run on OpenVINO. `p` reports downloads and fallbacks.
    pub fn llama(&self, p: models::Progress) -> Option<crate::llama::Resolved> {
        crate::llama::plan(&self.paths, &self.config.gpu, p)
    }

    /// How to start a GGUF model on llama-server: its GPU (or the CPU), context, and draft.
    fn llama_job(&self, model: &ModelEntry) -> Result<crate::engine::worker::LlamaJob> {
        use crate::llama::server::{LlamaDraft, LlamaTarget};
        let log = |s: &str| tracing::info!("{s}");
        let quiet = models::Progress {
            log: &log,
            interactive: false,
        };
        let Some(r) = self.llama(quiet) else {
            bail!(
                "'{}' is a GGUF model, which runs on llama.cpp, but no NVIDIA/AMD GPU backend works here \
                 (set [gpu] backend = \"vulkan\" in config.toml to run GGUF models with Vulkan)",
                model.id
            );
        };
        let Some(file) = &model.gguf else {
            bail!("'{}' has no GGUF weights recorded; pull it again", model.id);
        };
        let gpu = (model.device == Device::Dgpu).then(|| r.device.id.clone());
        let fit = gguf_gpu_fit(model, r.device.total_bytes);
        let all_layers = gpu.is_some() && fit.all_layers;
        let mmproj_on_gpu = all_layers && fit.mmproj_on_gpu;
        let mut notes = Vec::new();
        let mut draft = None;
        let mut draft_label = None;
        let sc = &self.config.speculative;
        let reg = Registry::load(&self.paths)?;
        if let Some(d) = model
            .draft
            .as_deref()
            .filter(|_| sc.enabled)
            .and_then(|d| reg.get(d))
        {
            if models::draft::gguf_draft_slower(&model.path) {
                notes.push(models::draft::gguf_draft_skip_note(&model.id));
            } else if d.format != models::registry::ModelFormat::Gguf || d.gguf.is_none() {
                notes.push(format!(
                    "Draft {} is not a GGUF model, so it can't pair with {} (run `rustai draft {}`)",
                    d.id, model.id, model.id
                ));
            } else if gpu.is_some() {
                // A model on the dGPU already generates fast; a draft only slows it down.
                notes.push(models::draft::gguf_on_gpu_note(&model.id));
            } else {
                // The main model runs on the CPU: the draft helps only on a discrete GPU.
                let gb = |b: u64| b as f64 / 1e9;
                // The draft's weights, its KV cache and compute buffers.
                let draft_need = d.size_bytes + d.size_bytes / 10 + 700_000_000;
                // Free memory when rustAI first saw the GPU (before it loaded anything), so
                // what Windows and other apps hold counts against the draft.
                let free = r.device.free_bytes;
                let why_not = if !crate::llama::is_discrete(&r.device) {
                    Some(format!("{} is not a discrete GPU", r.device.name))
                } else if draft_need > free {
                    Some(format!(
                        "not enough free memory on {} (~{:.1} GB needed, {:.1} GB free)",
                        r.device.name,
                        gb(draft_need),
                        gb(free)
                    ))
                } else {
                    None
                };
                match why_not {
                    Some(why) => notes.push(format!(
                        "No draft for {}: a draft only helps a CPU model from a discrete GPU, and {why}",
                        model.id
                    )),
                    None => {
                        draft_label = Some(format!("draft {} on {}", d.id, r.device.name));
                        draft = Some(LlamaDraft {
                            model: d.path.join(d.gguf.as_deref().unwrap_or_default()),
                            gpu: Some(r.device.id.clone()),
                            max_tokens: sc.num_assistant_tokens.max(1),
                        });
                    }
                }
            }
        }
        let ctx = self.context_window(model) as u32;
        Ok(crate::engine::worker::LlamaJob {
            target: LlamaTarget {
                exe: r.exe.clone(),
                model: model.path.join(file),
                mmproj: model.mmproj.as_ref().map(|m| model.path.join(m)),
                gpu,
                all_layers,
                mmproj_on_gpu,
                ctx,
                kv_cache: self.config.gpu.kv_cache().0,
                threads: self.config.cpu_igpu.cpu_threads(),
                draft,
                log: self
                    .paths
                    .home
                    .join("logs")
                    .join(format!("llama-{}.log", model.id)),
            },
            notes,
            draft_label,
        })
    }

    /// Measure `draft_id`'s generation speed on every device it could run on as a draft (dGPU,
    /// iGPU, NPU, CPU) and save the results, which then decide whether the NPU or the iGPU is
    /// tried first. `say` reports progress.
    pub fn bench_draft(&self, draft_id: &str, say: &dyn Fn(&str)) -> Result<Vec<(String, f32)>> {
        let mut reg = Registry::load(&self.paths)?;
        let draft = reg.resolve(Some(draft_id), None)?.clone();
        let mut results = Vec::new();
        for label in ["dgpu", "igpu", "npu", "cpu"] {
            let (dev, ov) = match self.resolve_draft_device(label, &draft) {
                Ok(v) => v,
                Err(why) => {
                    say(&format!("  {:<5} skipped ({why})", label.to_uppercase()));
                    continue;
                }
            };
            say(&format!(
                "  {:<5} measuring {} on {ov}… (the first run on a device compiles the model)",
                label.to_uppercase(),
                draft.id
            ));
            match crate::engine::bench_tokens_per_sec(
                &self.api,
                &draft.path,
                dev,
                &ov,
                &self.opts,
                64,
            ) {
                Ok(tps) => {
                    say(&format!("  {:<5} {tps:.1} tok/s", label.to_uppercase()));
                    results.push((label.to_string(), tps));
                }
                Err(e) => {
                    // Recorded as 0 tok/s, so a device that can't run it is ordered last.
                    say(&format!("  {:<5} failed: {e:#}", label.to_uppercase()));
                    results.push((label.to_string(), 0.0));
                }
            }
        }
        if let Some(m) = reg.models.iter_mut().find(|m| m.id == draft.id) {
            m.draft_bench = results.iter().cloned().collect();
        }
        reg.save(&self.paths)?;
        Ok(results)
    }

    /// Devices for a built-in MTP head. OpenVINO runs it on the CPU or GPU only, and it must
    /// share the main model's device options, so it can only run where the main model runs.
    fn resolve_mtp_device(
        &self,
        label: &str,
        model: &ModelEntry,
    ) -> std::result::Result<(Device, String), String> {
        let wanted = match label.to_lowercase().as_str() {
            "dgpu" => {
                return Err(match self.resolve_dgpu() {
                    Ok(_) => "the MTP head runs on the main model's device, and main models never use a discrete GPU".into(),
                    Err(why) => why,
                });
            }
            "npu" => return Err("OpenVINO runs MTP heads on the CPU or GPU only".into()),
            "igpu" | "gpu" => Device::Igpu,
            "cpu" => Device::Cpu,
            other => {
                return Err(format!(
                    "unknown device '{other}' in speculative.draft_devices"
                ));
            }
        };
        if wanted != model.device {
            return Err(format!(
                "the MTP head runs on the main model's device ({})",
                model.device.as_str().to_uppercase()
            ));
        }
        let ov = self.devices.resolve(wanted).map_err(|e| e.to_string())?;
        Ok((wanted, ov))
    }

    fn resolve_draft_device(
        &self,
        label: &str,
        draft: &ModelEntry,
    ) -> std::result::Result<(Device, String), String> {
        match label.to_lowercase().as_str() {
            "dgpu" => self.resolve_dgpu(),
            "npu" => {
                if !self.devices.npu {
                    Err("no NPU visible to OpenVINO".into())
                } else if !models::is_npu_layout(&draft.path) {
                    Err(format!(
                        "{} is not INT4 channel-wise, which the NPU needs for drafts",
                        draft.id
                    ))
                } else {
                    Ok((Device::Npu, "NPU".into()))
                }
            }
            "igpu" | "gpu" => self
                .devices
                .igpu
                .clone()
                .map(|g| (Device::Igpu, g))
                .ok_or_else(|| "no integrated Intel GPU visible to OpenVINO".into()),
            "cpu" => Ok((Device::Cpu, "CPU".into())),
            other => Err(format!(
                "unknown device '{other}' in speculative.draft_devices"
            )),
        }
    }

    /// A discrete GPU for a draft: an Intel one OpenVINO can drive, or why there is none.
    fn resolve_dgpu(&self) -> std::result::Result<(Device, String), String> {
        if let Some(g) = &self.devices.dgpu {
            // GPU properties are the same for integrated and discrete Intel GPUs.
            return Ok((Device::Igpu, g.clone()));
        }
        match crate::runtime::other_gpus() {
            [] => Err("no discrete GPU found".into()),
            gpus => Err(format!(
                "{} found, but OpenVINO can only drive Intel GPUs (no NVIDIA/AMD backend)",
                gpus.join(", ")
            )),
        }
    }

    /// Find and pull drafts for large models that were installed without one (in the
    /// background, so startup isn't delayed).
    pub fn fetch_missing_drafts(&self) {
        let missing = models::draft::missing_drafts(&self.paths, &self.config.speculative);
        if missing.is_empty() {
            return;
        }
        let paths = self.paths.clone();
        let sc = self.config.speculative.clone();
        let gpu_cfg = self.config.gpu.clone();
        let lock = self.pull_lock.clone();
        std::thread::spawn(move || {
            let _guard = lock.blocking_lock();
            let log = |s: &str| tracing::info!("{s}");
            let p = models::Progress {
                log: &log,
                interactive: false,
            };
            let gpu = crate::llama::plan(&paths, &gpu_cfg, p);
            for id in missing {
                if let Err(e) = models::draft::ensure_draft(&paths, &id, &sc, gpu.as_ref(), p) {
                    tracing::warn!(model = %id, "draft setup failed: {e:#}");
                }
            }
        });
    }

    pub fn default_model_id(&self) -> Option<String> {
        self.default_model
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Change the default model and persist it.
    pub fn set_default_model(&self, id: Option<String>) -> Result<()> {
        let mut cfg = Config::load(&self.paths)?;
        cfg.default_model = id.clone();
        cfg.save(&self.paths)?;
        *self
            .default_model
            .write()
            .unwrap_or_else(|e| e.into_inner()) = id;
        Ok(())
    }

    /// Unload (if resident) and delete a model.
    pub fn remove_model(&self, id: &str) -> Result<ModelEntry> {
        let entry = self.model(Some(id))?;
        self.engine.unload(Some(&entry.id));
        let removed = models::remove(&self.paths, &entry.id)?;
        if self.default_model_id().as_deref() == Some(&removed.id) {
            self.set_default_model(None)?;
        }
        Ok(removed)
    }

    pub fn registry(&self) -> Result<Registry> {
        Registry::load(&self.paths)
    }

    pub fn model(&self, requested: Option<&str>) -> Result<ModelEntry> {
        Ok(self
            .registry()?
            .resolve(requested, self.default_model_id().as_deref())?
            .clone())
    }

    pub fn default_params(&self) -> GenParams {
        GenParams::from(&self.config.generation)
    }

    /// History budget for `model`: its context window less the reply and a safety margin.
    pub fn max_prompt_tokens(&self, model: &ModelEntry) -> usize {
        let reply = match model.device {
            // The NPU's prompt and reply limits are separate settings.
            Device::Npu => 0,
            _ => self.config.generation.max_new_tokens as usize,
        };
        self.context_window(model)
            .saturating_sub(reply)
            .saturating_sub(PROMPT_SAFETY_MARGIN)
            .max(1024)
    }

    /// Tokens `model` can hold in all (prompt and reply; the prompt alone on the NPU): the size
    /// chosen for it (`--ctx`, the load menu, an API request), else the config setting, else as
    /// many as the model was trained for and this machine's memory holds; see
    /// [`models::context`].
    pub fn context_window(&self, model: &ModelEntry) -> usize {
        if model.device == Device::Npu {
            return self.config.npu.max_prompt_len as usize;
        }
        if let Some(&w) = self.chosen.lock().unwrap().get(&model.id) {
            return w;
        }
        let requested = *self.requested_ctx.lock().unwrap();
        if let Some(r) = requested {
            let (w, note) = self.choose_context(model, r);
            if let Some(n) = note {
                eprintln!("{}: {n}", model.id);
            }
            return w;
        }
        self.window_limits(model).default
    }

    /// The largest and the default context window of `model` on this machine (cached).
    pub fn window_limits(&self, model: &ModelEntry) -> WindowLimits {
        let reply = self.config.generation.max_new_tokens as usize;
        let key = format!(
            "{}|{}|{}",
            model.id,
            model.device.as_str(),
            model.size_bytes
        );
        if let Some(l) = self.windows.lock().unwrap().get(&key) {
            return *l;
        }
        let mut l = self.auto_window(model);
        // A configured value is the history budget; the reply comes on top.
        let set = match model.device {
            Device::Npu => self.config.npu.max_prompt_len as usize,
            Device::Cpu | Device::Igpu => self.config.cpu_igpu.max_prompt_len as usize,
            Device::Dgpu => self.config.gpu.ctx_size as usize,
        };
        if set > 0 {
            l.default = set + reply;
        }
        tracing::info!(model = %model.id, max = l.max, default = l.default, "context window");
        self.windows.lock().unwrap().insert(key, l);
        l
    }

    /// The context sizes (8K–512K) `model` can use on this machine; empty on the NPU, whose
    /// prompt window is compiled in (`npu.max_prompt_len`).
    pub fn context_options(&self, model: &ModelEntry) -> Vec<usize> {
        if model.device == Device::Npu {
            return Vec::new();
        }
        context_options(self.window_limits(model).max)
    }

    /// Use a `requested` context window for `model` from now on: that size if this machine
    /// supports it, else the next lower one (the note says which). A loaded llama.cpp model
    /// restarts with the new size on its next request.
    pub fn choose_context(&self, model: &ModelEntry, requested: usize) -> (usize, Option<String>) {
        if model.device == Device::Npu {
            let w = self.config.npu.max_prompt_len as usize;
            return (
                w,
                Some(format!(
                    "the NPU's prompt window is fixed at {} (npu.max_prompt_len in config.toml)",
                    fmt_ctx(w)
                )),
            );
        }
        let (w, note) = resolve_ctx(requested, &self.context_options(model));
        self.chosen.lock().unwrap().insert(model.id.clone(), w);
        (w, note)
    }

    /// The window `--ctx` asked for, for every model this process loads.
    pub fn set_requested_ctx(&self, requested: Option<usize>) {
        *self.requested_ctx.lock().unwrap() = requested;
    }

    fn auto_window(&self, model: &ModelEntry) -> WindowLimits {
        use models::context;
        let mut shape = context::shape(model);
        let gguf = model.format == models::registry::ModelFormat::Gguf;
        if gguf {
            // llama.cpp stores the cache quantized (see `gpu.kv_cache_type`).
            let (_, num, den) = self.config.gpu.kv_cache();
            shape.kv_bytes_per_token = (shape.kv_bytes_per_token * num / den).max(1);
        }
        // A draft model loads next to the main one.
        let draft_bytes = model
            .draft
            .as_deref()
            .filter(|_| self.config.speculative.enabled)
            .and_then(|d| self.registry().ok()?.get(d).map(|d| d.size_bytes))
            .filter(|_| model.draft.as_deref() != Some(model.id.as_str()))
            .map_or(0, |b| b + b / 5);
        let ram = || context::ram_for_kv(models::total_ram(), model.size_bytes + draft_bytes);
        let memory = if gguf && model.device == Device::Dgpu {
            let log = |s: &str| tracing::info!("{s}");
            let quiet = models::Progress {
                log: &log,
                interactive: false,
            };
            match self.llama(quiet) {
                // All layers on the GPU: so is the KV cache, next to the weights (and the vision
                // projector, when it goes there too). Otherwise llama.cpp splits the layers,
                // and their cache, between GPU and CPU: size it by system RAM.
                Some(r) => match gguf_gpu_fit(model, r.device.total_bytes) {
                    f if f.all_layers => {
                        context::vram_for_kv(r.device.total_bytes, r.device.free_bytes, f.on_gpu)
                    }
                    // Only the weights llama.cpp leaves on the CPU take system RAM; counting
                    // all of them left a 30 GB model on a 34 GB machine at the 8K floor. The
                    // window is capped: llama.cpp puts much of the cache on the GPU, where a
                    // bigger one pushes weights off it (Qwen4-35B-A3B on an RTX 5060: 34 tok/s
                    // at 64K, 20 tok/s at 313K).
                    _ => {
                        let on_gpu =
                            context::vram_for_kv(r.device.total_bytes, r.device.free_bytes, 0);
                        let mem = context::ram_for_kv(
                            models::total_ram(),
                            model.size_bytes.saturating_sub(on_gpu) + draft_bytes,
                        );
                        let max = context::fit(shape, mem);
                        let default = match self.config.gpu.offload_ctx_max as usize {
                            0 => max,
                            cap => max.min(cap.max(1024)),
                        };
                        return WindowLimits { max, default };
                    }
                },
                None => ram(),
            }
        } else {
            ram()
        };
        let max = context::fit(shape, memory);
        WindowLimits { max, default: max }
    }

    /// Built-in tools for a request with `scope`'s permissions (or off, if disabled in config),
    /// with the agent `persona` calls for: its own, one picked from each request under the
    /// default `assistant` persona (unless `tools.auto_agent` is off), or none.
    pub fn builtin_tools(&self, scope: Scope, persona: Option<&str>) -> ToolMode {
        if !self.tools.policy.enabled {
            return ToolMode::Off;
        }
        let pick = match persona.map(agents::pick_for) {
            Some(Pick::Auto) if !self.config.tools.auto_agent => Pick::Plain,
            Some(p) => p,
            None => Pick::Plain,
        };
        ToolMode::Builtin(scope, pick)
    }

    /// Fit `history` into the model's prompt window and start the reply on its device, running
    /// tool calls as the model makes them (see [`crate::tools::agent`]).
    /// `images` go with the latest user message (vision-language models only).
    pub fn generate(
        &self,
        model: &ModelEntry,
        system: Option<&str>,
        history: &[ChatMessage],
        images: Vec<Image>,
        params: GenParams,
        tools: ToolMode,
    ) -> Result<(Request, usize)> {
        if !images.is_empty() && model.kind != crate::device::ModelKind::Vlm {
            bail!(
                "model '{}' is text-only; pick a vision-language model to send images",
                model.id
            );
        }
        let budget = self.max_prompt_tokens(model);
        // The agent: the one chosen, or one matching the latest requests.
        let (agent, notice) = match &tools {
            ToolMode::Builtin(_, Pick::Fixed(a)) => (Some(*a), None),
            ToolMode::Builtin(_, Pick::Auto) => {
                let users = history
                    .iter()
                    .filter(|m| m.role == "user")
                    .map(|m| m.content.as_str());
                match agents::route_conversation(users) {
                    Some(a) => (Some(a), Some(format!("using the {} agent", a.name))),
                    None => (None, None),
                }
            }
            _ => (None, None),
        };
        // A routed agent brings its own system prompt (the stored one, which the user may have
        // edited) in place of the general assistant's.
        let routed_prompt = match (&notice, agent) {
            (Some(_), Some(a)) => self.persona_prompt(a.name)?,
            _ => None,
        };
        let system = routed_prompt.as_deref().or(system);
        let kit = agent.map(|a| a.tools).unwrap_or(&[]);
        // Room for tool definitions (sent with every round) and the first tool results.
        let reserve = match &tools {
            ToolMode::Off => 0,
            // +4: find_tools and the read/edit/write file tools that come along with coding work.
            ToolMode::Builtin(..) => (self.tools.policy.max_tools + 4 + kit.len()) * 130 + 400,
            ToolMode::Client(v) => v.to_string().len() / 3 + 100,
        };
        let system = match &tools {
            ToolMode::Builtin(..) => Some(with_tool_hint(system)),
            _ => system.map(str::to_string),
        };
        let hist_budget = budget.saturating_sub(reserve).max(budget / 3);
        let system_role = models::supports_system_role(&model.path);
        let (mut messages, mut dropped) =
            session::build_prompt(system.as_deref(), history, hist_budget, system_role)?;
        // Too long: summarize the oldest turns instead of dropping them.
        let mut compact_job = None;
        if dropped > 0 && self.config.generation.auto_compact {
            let sys_text = system.clone().or_else(|| {
                history
                    .iter()
                    .find(|m| m.role == "system")
                    .map(|m| m.content.clone())
            });
            let sys_cost = sys_text
                .as_ref()
                .map(|s| session::estimate_tokens(&ChatMessage::new("system", s.as_str())))
                .unwrap_or(0);
            let turns: Vec<ChatMessage> = history
                .iter()
                .filter(|m| m.role != "system")
                .cloned()
                .collect();
            if let Some(plan) = self
                .compactor
                .plan(&turns, hist_budget.saturating_sub(sys_cost))
            {
                let mut tail: Vec<ChatMessage> = sys_text
                    .iter()
                    .map(|s| ChatMessage::new("system", s.as_str()))
                    .collect();
                tail.extend_from_slice(&turns[plan.split..]);
                let (m, d) = session::build_prompt(
                    sys_text.as_deref(),
                    &tail,
                    hist_budget.saturating_sub(compact::SUMMARY_TOKENS + 50),
                    system_role,
                )?;
                messages = m;
                dropped = d;
                compact_job = Some(CompactJob {
                    older: turns[..plan.split].to_vec(),
                    plan,
                    compactor: self.compactor.clone(),
                    budget,
                });
            }
        }
        let gguf = model.format == models::registry::ModelFormat::Gguf;
        let llama = if gguf {
            Some(self.llama_job(model)?)
        } else {
            None
        };
        let target = Target {
            model_id: model.id.clone(),
            model_dir: model.path.clone(),
            kind: model.kind,
            device: model.device,
            ov_device: match &llama {
                Some(j) => j.target.gpu.clone().unwrap_or_else(|| "CPU".into()),
                None => self.devices.resolve(model.device)?,
            },
            draft: if gguf { None } else { self.draft_target(model) },
            llama,
        };
        // Leave at least a quarter of the reply for the answer itself.
        let think_budget = match self.config.generation.max_think_tokens as usize {
            0 => 0,
            n => n.min(params.max_new_tokens as usize * 3 / 4).max(64),
        };
        let turn = Turn {
            target,
            messages,
            images,
            params,
            mode: tools,
            prompt_budget: budget,
            compact: compact_job,
            think_budget,
            kit,
            notice,
        };
        Ok((agent::start(&self.engine, &self.tools, turn), dropped))
    }

    /// Move a model to another device (unloading it first if it is resident).
    pub fn set_model_device(
        &self,
        id: &str,
        device: Device,
        force: bool,
    ) -> Result<(ModelEntry, Vec<String>)> {
        self.devices.resolve(device)?;
        let entry = self.model(Some(id))?;
        self.engine.unload(Some(&entry.id));
        models::set_device(&self.paths, &entry.id, device, force)
    }

    /// A persona's system prompt with the rules every persona follows (see [`PERSONA_RULES`]).
    /// `None` if there is no such persona.
    pub fn persona_prompt(&self, name: &str) -> Result<Option<String>> {
        Ok(self.store.persona(name)?.map(|p| {
            let base = p.system_prompt.trim();
            if base.is_empty() {
                PERSONA_RULES.to_string()
            } else {
                format!("{base}\n\n{PERSONA_RULES}")
            }
        }))
    }

    /// Store `user_text` (unless regenerating) and start the assistant's reply for a conversation.
    /// `scope` says which of this machine's files the request's tools may use (None: no tools).
    pub fn conversation_turn(
        &self,
        conv: &Conversation,
        user_text: Option<&str>,
        scope: Option<Scope>,
    ) -> Result<(Request, usize)> {
        if let Some(text) = user_text {
            self.store
                .add_message(&conv.id, &ChatMessage::new("user", text), None)?;
        } else {
            self.store.pop_assistant(&conv.id)?;
        }
        let model = self.model(Some(&conv.model))?;
        let system = self.persona_prompt(&conv.persona)?;
        let history: Vec<ChatMessage> = self
            .store
            .messages(&conv.id)?
            .into_iter()
            .map(|m| ChatMessage::new(&m.role, m.content))
            .collect();
        self.generate(
            &model,
            system.as_deref(),
            &history,
            Vec::new(),
            self.default_params(),
            scope
                .map(|s| self.builtin_tools(s, Some(&conv.persona)))
                .unwrap_or(ToolMode::Off),
        )
    }

    /// Persist the assistant reply and give the conversation a title after its first exchange.
    pub fn finish_turn(
        &self,
        conv: &Conversation,
        reply: &str,
        stats: Option<&GenStats>,
    ) -> Result<()> {
        if reply.trim().is_empty() {
            return Ok(());
        }
        self.store.add_message(
            &conv.id,
            &ChatMessage::new("assistant", reply),
            stats.map(|s| s.tokens_per_sec),
        )?;
        if conv.title == "New conversation"
            && let Some(first) = self
                .store
                .messages(&conv.id)?
                .into_iter()
                .find(|m| m.role == "user")
        {
            self.store.update_conversation(
                &conv.id,
                Some(&session::title_from(&first.content)),
                None,
                None,
            )?;
        }
        Ok(())
    }
}

/// How a GGUF model's files are placed on a GPU of `total` bytes.
struct GpuFit {
    /// Every layer fits on the GPU.
    all_layers: bool,
    /// The vision projector fits there too, with room to spare.
    mmproj_on_gpu: bool,
    /// Bytes of model files on the GPU.
    on_gpu: u64,
}

fn gguf_gpu_fit(model: &ModelEntry, total: u64) -> GpuFit {
    // The folder's size counts the vision projector, which may stay on the CPU.
    let mmproj = model
        .mmproj
        .as_ref()
        .and_then(|m| std::fs::metadata(model.path.join(m)).ok())
        .map_or(0, |m| m.len());
    let weights = model.size_bytes.saturating_sub(mmproj);
    let need = models::gguf_gpu_bytes(weights);
    let all_layers = need <= total;
    // On an 8 GB card the projector pushed the model into shared memory (55 → 40 tok/s).
    let mmproj_on_gpu = all_layers && need + mmproj + mmproj / 10 + 1_000_000_000 <= total;
    GpuFit {
        all_layers,
        mmproj_on_gpu,
        on_gpu: weights + if mmproj_on_gpu { mmproj } else { 0 },
    }
}

/// The persona's system prompt plus today's date and a nudge to use tools (models don't know
/// the date, and guess arithmetic unless told not to).
fn with_tool_hint(system: Option<&str>) -> String {
    let today = chrono::Local::now().format("%A, %B %-d, %Y");
    let hint = format!(
        "Today is {today}. You have tools. Never do arithmetic in your head: call `calculate` (or \
         the matching tool) for every calculation, and use tools for lookups, files, conversions and \
         facts that may have changed. Then answer briefly in plain language using the tool results."
    );
    match system.map(str::trim).filter(|s| !s.is_empty()) {
        Some(s) => format!("{s}\n\n{hint}"),
        None => hint,
    }
}

/// Sets the request's cancel flag when dropped (client went away).
pub struct CancelOnDrop(pub Arc<AtomicBool>);
impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

/// Load the speculative decoding shim next to the executable, if it was built.
fn load_spec_shim() -> Option<Arc<openvino_genai_sys::SpecApi>> {
    let path = openvino_genai_sys::SpecApi::default_path()?;
    match openvino_genai_sys::SpecApi::load(&path) {
        Ok(s) => Some(Arc::new(s)),
        Err(e) => {
            tracing::info!("speculative decoding unavailable: {e}");
            None
        }
    }
}

/// Whether the NPU should run `draft` ahead of the iGPU, and why: measured speeds when
/// `rustai draft --bench` has recorded both, otherwise the devices' peak FP16 compute.
/// `None` when there's nothing to compare.
fn npu_faster_than_igpu(draft: &ModelEntry, devices: &DeviceMap) -> Option<(bool, String)> {
    let b = &draft.draft_bench;
    if let (Some(n), Some(i)) = (b.get("npu"), b.get("igpu")) {
        return Some((
            n > i,
            format!("measured {n:.1} vs {i:.1} tok/s for {}", draft.id),
        ));
    }
    let (n, i) = (devices.gops.get("npu")?, devices.gops.get("igpu")?);
    Some((
        n > i,
        format!(
            "peak FP16 compute {:.1} vs {:.1} TFLOPS (not measured yet; run `rustai draft <model> --bench`)",
            n / 1000.0,
            i / 1000.0
        ),
    ))
}

#[cfg(test)]
mod draft_order_tests {
    use super::*;
    use crate::config::SpeculativeConfig;

    #[test]
    fn device_order_defaults_aliases_and_upgrade() {
        let mut sc = SpeculativeConfig::default();
        assert_eq!(sc.draft_device_order(), ["dgpu", "igpu", "npu", "cpu"]);
        // The earlier default order is upgraded; aliases map to dgpu.
        sc.draft_devices = ["rtx", "npu", "igpu", "cpu"].map(String::from).to_vec();
        assert_eq!(sc.draft_device_order(), ["dgpu", "igpu", "npu", "cpu"]);
        sc.draft_devices = ["NVIDIA", "cpu", "amd", "gpu"].map(String::from).to_vec();
        assert_eq!(sc.draft_device_order(), ["dgpu", "cpu", "igpu"]);
    }

    #[test]
    fn npu_vs_igpu_measured_beats_peak_compute() {
        let mut devices = DeviceMap::default();
        devices.gops.insert("npu".into(), 5734.4);
        devices.gops.insert("igpu".into(), 4096.0);
        let mut draft = ModelEntry {
            id: "d".into(),
            ..Default::default()
        };
        // Not measured: peak compute decides.
        let (npu_first, why) = npu_faster_than_igpu(&draft, &devices).unwrap();
        assert!(npu_first && why.contains("peak"));
        // Measured: the measurement wins.
        draft.draft_bench.insert("npu".into(), 20.0);
        draft.draft_bench.insert("igpu".into(), 30.0);
        let (npu_first, why) = npu_faster_than_igpu(&draft, &devices).unwrap();
        assert!(!npu_first && why.contains("measured"));
        // Nothing to compare.
        assert!(npu_faster_than_igpu(&ModelEntry::default(), &DeviceMap::default()).is_none());
    }
}
