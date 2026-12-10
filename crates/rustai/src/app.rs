//! Shared application state: config, model registry, conversation store and the NPU engine.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};

use anyhow::{Result, bail};

use crate::chat::session;
use crate::chat::store::{Conversation, Store};
use crate::config::Config;
use crate::device::{Device, DeviceMap};
use crate::engine::worker::{Request, Target};
use crate::engine::{ChatMessage, Engine, EngineOptions, GenParams, GenStats, Image};
use crate::models::{self, ModelEntry, Registry};
use crate::paths::Paths;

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
}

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
        };
        std::fs::create_dir_all(&opts.cache_dir)?;
        let npu_info = crate::runtime::npu_description(&api);
        let store = Store::open(&paths.db())?;
        let engine = Engine::start(Arc::new(api), opts);
        Ok(Self {
            paths,
            default_model: Arc::new(RwLock::new(config.default_model.clone())),
            config: Arc::new(config),
            store,
            engine,
            pull_lock: Arc::new(tokio::sync::Mutex::new(())),
            npu_info,
            devices,
        })
    }

    pub fn default_model_id(&self) -> Option<String> {
        self.default_model.read().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Change the default model and persist it.
    pub fn set_default_model(&self, id: Option<String>) -> Result<()> {
        let mut cfg = Config::load(&self.paths)?;
        cfg.default_model = id.clone();
        cfg.save(&self.paths)?;
        *self.default_model.write().unwrap_or_else(|e| e.into_inner()) = id;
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
        Ok(self.registry()?.resolve(requested, self.default_model_id().as_deref())?.clone())
    }

    pub fn default_params(&self) -> GenParams {
        GenParams::from(&self.config.generation)
    }

    /// History budget for a model on `device`.
    pub fn max_prompt_tokens(&self, device: Device) -> usize {
        let window = match device {
            Device::Npu => self.config.npu.max_prompt_len,
            Device::Cpu | Device::Igpu => self.config.cpu_igpu.max_prompt_len,
        };
        (window as usize).saturating_sub(PROMPT_SAFETY_MARGIN)
    }

    /// Fit `history` into the model's prompt window and queue generation on its device.
    /// `images` go with the latest user message (vision-language models only).
    pub fn generate(
        &self,
        model: &ModelEntry,
        system: Option<&str>,
        history: &[ChatMessage],
        images: Vec<Image>,
        params: GenParams,
    ) -> Result<(Request, usize)> {
        if !images.is_empty() && model.kind != crate::device::ModelKind::Vlm {
            bail!("model '{}' is text-only; pick a vision-language model to send images", model.id);
        }
        let (messages, dropped) = session::build_prompt(
            system,
            history,
            self.max_prompt_tokens(model.device),
            models::supports_system_role(&model.path),
        )?;
        let target = Target {
            model_id: model.id.clone(),
            model_dir: model.path.clone(),
            kind: model.kind,
            device: model.device,
            ov_device: self.devices.resolve(model.device)?,
        };
        Ok((self.engine.submit(target, messages, images, params), dropped))
    }

    /// Move a model to another device (unloading it first if it is resident).
    pub fn set_model_device(&self, id: &str, device: Device, force: bool) -> Result<(ModelEntry, Vec<String>)> {
        self.devices.resolve(device)?;
        let entry = self.model(Some(id))?;
        self.engine.unload(Some(&entry.id));
        models::set_device(&self.paths, &entry.id, device, force)
    }

    /// Store `user_text` (unless regenerating) and start the assistant's reply for a conversation.
    pub fn conversation_turn(&self, conv: &Conversation, user_text: Option<&str>) -> Result<(Request, usize)> {
        if let Some(text) = user_text {
            self.store.add_message(&conv.id, &ChatMessage::new("user", text), None)?;
        } else {
            self.store.pop_assistant(&conv.id)?;
        }
        let model = self.model(Some(&conv.model))?;
        let system = self.store.persona(&conv.persona)?.map(|p| p.system_prompt);
        let history: Vec<ChatMessage> =
            self.store.messages(&conv.id)?.into_iter().map(|m| ChatMessage::new(&m.role, m.content)).collect();
        self.generate(&model, system.as_deref(), &history, Vec::new(), self.default_params())
    }

    /// Persist the assistant reply and give the conversation a title after its first exchange.
    pub fn finish_turn(&self, conv: &Conversation, reply: &str, stats: Option<&GenStats>) -> Result<()> {
        if reply.trim().is_empty() {
            return Ok(());
        }
        self.store.add_message(&conv.id, &ChatMessage::new("assistant", reply), stats.map(|s| s.tokens_per_sec))?;
        if conv.title == "New conversation"
            && let Some(first) = self.store.messages(&conv.id)?.into_iter().find(|m| m.role == "user")
        {
            self.store.update_conversation(&conv.id, Some(&session::title_from(&first.content)), None, None)?;
        }
        Ok(())
    }
}

/// Sets the request's cancel flag when dropped (client went away).
pub struct CancelOnDrop(pub Arc<AtomicBool>);
impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}
