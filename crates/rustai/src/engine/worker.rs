//! One thread owns the NPU pipeline. Every frontend (CLI, API, web UI) talks to it through a
//! queue, so requests are serialized and the model is compiled/loaded at most once.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::Result;
use openvino_genai_sys::Api;
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};

use super::{
    ChatMessage, Device, DraftTarget, EngineOptions, GenParams, GenStats, Image, ModelKind,
    Pipeline, ToolCall,
};

#[derive(Debug)]
pub enum Event {
    /// Progress note, e.g. "compiling model for NPU".
    Status(String),
    Token(String),
    /// The model called a built-in tool (the agent loop runs it).
    ToolCall(ToolCall),
    /// A built-in tool finished; `output` is what the model sees.
    ToolResult {
        id: String,
        name: String,
        ok: bool,
        output: String,
    },
    /// The model called tools defined by an API client: the client runs them.
    ClientToolCalls(Vec<ToolCall>),
    Done(GenStats),
    Error(String),
}

enum Job {
    Generate(Box<GenJob>),
    /// Free the pipeline if `model_id` (or any model, if None) is loaded; reply when done.
    Unload(Option<String>, mpsc::Sender<()>),
}

/// What to load: a model directory compiled for one device.
#[derive(Debug, Clone)]
pub struct Target {
    pub model_id: String,
    pub model_dir: PathBuf,
    pub kind: ModelKind,
    pub device: Device,
    /// OpenVINO device string, e.g. "NPU", "CPU", "GPU.0".
    pub ov_device: String,
    /// Draft model for speculative decoding (large text models).
    pub draft: Option<DraftTarget>,
    /// GGUF models: run by llama.cpp instead of OpenVINO.
    pub llama: Option<LlamaJob>,
}

/// A GGUF model to start on llama-server, with status notes to show first (draft placement).
#[derive(Debug, Clone)]
pub struct LlamaJob {
    pub target: crate::llama::server::LlamaTarget,
    pub notes: Vec<String>,
    /// Shown when the server is up with a draft, e.g. "draft qwen3-0.6b-gguf on CUDA0".
    pub draft_label: Option<String>,
}

struct GenJob {
    target: Target,
    messages: Vec<ChatMessage>,
    images: Vec<Image>,
    tools: Option<Arc<serde_json::Value>>,
    params: GenParams,
    cancel: Arc<AtomicBool>,
    events: UnboundedSender<Event>,
}

/// Handle to the engine thread. Cheap to clone.
#[derive(Clone)]
pub struct Engine {
    tx: mpsc::Sender<Job>,
    loaded: Arc<Mutex<Option<(String, Device)>>>,
}

/// A running request: drain `events`; set `cancel` (or drop the receiver) to stop it.
pub struct Request {
    pub events: UnboundedReceiver<Event>,
    pub cancel: Arc<AtomicBool>,
}

impl Engine {
    pub fn start(api: Arc<Api>, opts: EngineOptions) -> Self {
        let (tx, rx) = mpsc::channel::<Job>();
        let loaded = Arc::new(Mutex::new(None));
        let slot = loaded.clone();
        std::thread::Builder::new()
            .name("npu-engine".into())
            .spawn(move || run(&api, &opts, rx, &slot))
            .expect("spawn engine thread");
        Self { tx, loaded }
    }

    /// The model currently loaded, and the device it runs on.
    pub fn loaded(&self) -> Option<(String, Device)> {
        self.loaded
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub fn loaded_model(&self) -> Option<String> {
        self.loaded().map(|(id, _)| id)
    }

    /// Unload `model_id` (or whatever is loaded) and wait until its files are released.
    /// Queued behind any running generation.
    pub fn unload(&self, model_id: Option<&str>) {
        let (tx, rx) = mpsc::channel();
        if self
            .tx
            .send(Job::Unload(model_id.map(str::to_string), tx))
            .is_ok()
        {
            let _ = rx.recv();
        }
    }

    /// Queue a generation. `cancel` is shared, so a caller can stop several requests with one flag.
    pub fn submit(
        &self,
        target: Target,
        messages: Vec<ChatMessage>,
        images: Vec<Image>,
        tools: Option<Arc<serde_json::Value>>,
        params: GenParams,
        cancel: Arc<AtomicBool>,
    ) -> Request {
        let (etx, erx) = unbounded_channel();
        let job = GenJob {
            target,
            messages,
            images,
            tools,
            params,
            cancel: cancel.clone(),
            events: etx,
        };
        if let Err(mpsc::SendError(Job::Generate(job))) = self.tx.send(Job::Generate(Box::new(job)))
        {
            let _ = job
                .events
                .send(Event::Error("engine thread has stopped".into()));
        }
        Request {
            events: erx,
            cancel,
        }
    }
}

fn run(
    api: &Api,
    opts: &EngineOptions,
    rx: mpsc::Receiver<Job>,
    slot: &Mutex<Option<(String, Device)>>,
) {
    let mut loaded: Option<((String, Device), Pipeline)> = None;
    // llama.cpp's context size is fixed when its server starts: a new one means a restart.
    let mut loaded_ctx: Option<u32> = None;
    let mut opens_think = false;
    let set_slot =
        |v: Option<(String, Device)>| *slot.lock().unwrap_or_else(|e| e.into_inner()) = v;
    for job in rx {
        let job = match job {
            Job::Generate(j) => *j,
            Job::Unload(id, done) => {
                if id.is_none()
                    || loaded
                        .as_ref()
                        .map(|((l, _), _)| Some(l) == id.as_ref())
                        .unwrap_or(false)
                {
                    loaded = None;
                    set_slot(None);
                }
                let _ = done.send(());
                continue;
            }
        };
        if job.cancel.load(Ordering::Relaxed) || job.events.is_closed() {
            continue;
        }
        let t = &job.target;
        let key = (t.model_id.clone(), t.device);
        let ctx = t.llama.as_ref().map(|j| j.target.ctx);
        if loaded.as_ref().map(|(k, _)| k != &key).unwrap_or(true) || ctx != loaded_ctx {
            loaded_ctx = ctx;
            loaded = None; // free the previous model before loading the next one
            set_slot(None);
            let note = match t.device {
                Device::Npu => "first load compiles the model and can take a few minutes",
                Device::Igpu => "first load compiles GPU kernels and can take a while",
                Device::Cpu => "large models take a while to read into memory",
                Device::Dgpu => "the model is read into GPU memory",
            };
            let _ = job.events.send(Event::Status(format!(
                "Loading {} on {} ({})… ({note})",
                t.model_id,
                t.device.as_str().to_uppercase(),
                t.ov_device
            )));
            let started = Instant::now();
            let say = |s: String| {
                let _ = job.events.send(Event::Status(s));
            };
            let created = match &t.llama {
                Some(job) => load_llama(api, t, job, &say),
                None => match load_speculative(api, opts, t, &say) {
                    Some(p) => Ok(p),
                    None => {
                        Pipeline::create(api, &t.model_dir, t.kind, t.device, &t.ov_device, opts)
                    }
                },
            };
            match created {
                Ok(p) => {
                    let secs = started.elapsed().as_secs_f32();
                    tracing::info!(model = %t.model_id, device = %t.device, secs, "model loaded");
                    let _ = job
                        .events
                        .send(Event::Status(format!("Model ready ({secs:.1}s)")));
                    opens_think = template_opens_think(&t.model_dir);
                    loaded = Some((key.clone(), p));
                    set_slot(Some(key));
                }
                Err(e) => {
                    let _ = job.events.send(Event::Error(format!("{e:#}")));
                    continue;
                }
            }
        }
        let (_, pipe) = loaded.as_mut().expect("model loaded");
        // Templates that open the reasoning block in the prompt make the model's output start
        // inside it; restore the opening tag so the reply is a well-formed <think>…</think>.
        // With thinking switched off the template closes that block itself.
        let mut open_tag = opens_think && !job.params.no_think;
        let res: Result<GenStats> = pipe.generate(
            &job.messages,
            &job.images,
            job.tools.as_deref(),
            &job.params,
            &mut |chunk| {
                let text = if std::mem::take(&mut open_tag) {
                    format!("<think>\n{}", chunk.trim_start_matches("<think>"))
                } else {
                    chunk.to_string()
                };
                !job.cancel.load(Ordering::Relaxed) && job.events.send(Event::Token(text)).is_ok()
            },
        );
        let _ = job.events.send(match res {
            Ok(stats) => Event::Done(stats),
            Err(e) => Event::Error(format!("{e:#}")),
        });
    }
}

/// Whether the model's chat template ends its generation prompt with an opened `<think>` block
/// (Qwen3.5 and later), so the model's output begins mid-reasoning without the opening tag.
/// Templates that only write `<think>\n\n</think>` to switch thinking off don't count.
pub fn template_opens_think(model_dir: &std::path::Path) -> bool {
    let template = std::fs::read_to_string(model_dir.join("chat_template.jinja"))
        .ok()
        .or_else(|| {
            let cfg = std::fs::read_to_string(model_dir.join("tokenizer_config.json")).ok()?;
            let v: serde_json::Value = serde_json::from_str(&cfg).ok()?;
            v["chat_template"].as_str().map(str::to_string)
        });
    opens_think(template.as_deref().unwrap_or(""))
}

fn opens_think(template: &str) -> bool {
    let Some(at) = template.rfind("add_generation_prompt") else {
        return false;
    };
    let prompt = &template[at..];
    prompt.contains(r"'<think>\n'") || prompt.contains(r#""<think>\n""#)
}

/// Start llama-server for a GGUF model, with its draft if it has one; if the server won't start
/// with the draft, start it without.
fn load_llama<'a>(
    api: &'a Api,
    t: &Target,
    job: &LlamaJob,
    say: &dyn Fn(String),
) -> Result<Pipeline<'a>> {
    use crate::llama::server::LlamaServer;
    for n in &job.notes {
        say(n.clone());
    }
    if let Some(label) = &job.draft_label {
        say(format!("Speculative decoding: trying {label}…"));
        match LlamaServer::start(&job.target) {
            Ok(s) => {
                say(format!("Speculative decoding on: {} → {label}", t.model_id));
                return Ok(Pipeline::from_llama(api, s));
            }
            Err(e) => {
                tracing::warn!("llama-server with draft failed: {e:#}");
                say(format!("Draft failed ({e:#}); loading without it"));
            }
        }
    }
    let mut plain = job.target.clone();
    plain.draft = None;
    Ok(Pipeline::from_llama(api, LlamaServer::start(&plain)?))
}

/// Load `t` with its draft model, trying the draft devices in order (the first that compiles
/// wins). `None` means: no draft, no shim, or every device failed — load normally instead.
fn load_speculative<'a>(
    api: &'a Api,
    opts: &EngineOptions,
    t: &Target,
    say: &dyn Fn(String),
) -> Option<Pipeline<'a>> {
    let draft = t.draft.as_ref()?;
    let Some(spec) = &opts.spec else {
        say(format!(
            "Speculative decoding unavailable (rustai_spec.dll was not built); running {} without draft {}",
            t.model_id, draft.model_id
        ));
        return None;
    };
    if let Some(note) = &draft.order_note {
        say(note.clone());
    }
    for d in &draft.devices {
        let (dev, ov) = match &d.resolved {
            Ok(v) => v,
            Err(why) => {
                tracing::info!(device = %d.label, why, "draft device skipped");
                say(format!(
                    "Draft on {}: skipped ({why})",
                    d.label.to_uppercase()
                ));
                continue;
            }
        };
        let what = if draft.mtp {
            "its built-in MTP head".to_string()
        } else {
            format!("draft {}", draft.model_id)
        };
        say(format!(
            "Speculative decoding: trying {what} on {} ({ov})…",
            d.label.to_uppercase()
        ));
        let t0 = Instant::now();
        match Pipeline::create_spec(
            api,
            spec,
            &t.model_dir,
            t.kind,
            t.device,
            &t.ov_device,
            &draft.model_dir,
            *dev,
            ov,
            // MTP on hybrid (linear-attention) models can only sample without prefix caching.
            draft.mtp,
            opts,
        ) {
            Ok(p) => {
                tracing::info!(draft = %draft.model_id, device = %d.label, secs = t0.elapsed().as_secs_f32(), "speculative pipeline ready");
                say(format!(
                    "Speculative decoding on: {} → {what} on {}",
                    t.model_id,
                    d.label.to_uppercase()
                ));
                return Some(p);
            }
            Err(e) => {
                tracing::warn!(device = %d.label, "draft load failed: {e:#}");
                say(format!("Draft on {} failed: {e:#}", d.label.to_uppercase()));
            }
        }
    }
    say(format!(
        "No device could run draft {}; running {} without speculative decoding",
        draft.model_id, t.model_id
    ));
    None
}

#[cfg(test)]
mod think_tests {
    #[test]
    fn detects_opened_think() {
        let qwen35 = r"{%- if add_generation_prompt %}{{- '<|im_start|>assistant\n' }}{%- if enable_thinking is defined and enable_thinking is false %}{{- '<think>\n\n</think>\n\n' }}{%- else %}{{- '<think>\n' }}{%- endif %}{%- endif %}";
        let qwen3 = r"{%- if add_generation_prompt %}{{- '<|im_start|>assistant\n' }}{%- if enable_thinking is defined and enable_thinking is false %}{{- '<think>\n\n</think>\n\n' }}{%- endif %}{%- endif %}";
        assert!(super::opens_think(qwen35));
        assert!(!super::opens_think(qwen3));
        assert!(!super::opens_think(""));
    }
}
