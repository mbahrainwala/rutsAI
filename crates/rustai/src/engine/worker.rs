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
    ChatMessage, Device, EngineOptions, GenParams, GenStats, Image, ModelKind, Pipeline, ToolCall,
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
    Generate(GenJob),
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
        if let Err(mpsc::SendError(Job::Generate(job))) = self.tx.send(Job::Generate(job)) {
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
    let set_slot =
        |v: Option<(String, Device)>| *slot.lock().unwrap_or_else(|e| e.into_inner()) = v;
    for job in rx {
        let job = match job {
            Job::Generate(j) => j,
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
        if loaded.as_ref().map(|(k, _)| k != &key).unwrap_or(true) {
            loaded = None; // free the previous model before loading the next one
            set_slot(None);
            let note = match t.device {
                Device::Npu => "first load compiles the model and can take a few minutes",
                Device::Igpu => "first load compiles GPU kernels and can take a while",
                Device::Cpu => "large models take a while to read into memory",
            };
            let _ = job.events.send(Event::Status(format!(
                "Loading {} on {} ({})… ({note})",
                t.model_id,
                t.device.as_str().to_uppercase(),
                t.ov_device
            )));
            let started = Instant::now();
            match Pipeline::create(api, &t.model_dir, t.kind, t.device, &t.ov_device, opts) {
                Ok(p) => {
                    let secs = started.elapsed().as_secs_f32();
                    tracing::info!(model = %t.model_id, device = %t.device, secs, "model loaded");
                    let _ = job
                        .events
                        .send(Event::Status(format!("Model ready ({secs:.1}s)")));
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
        let res: Result<GenStats> = pipe.generate(
            &job.messages,
            &job.images,
            job.tools.as_deref(),
            &job.params,
            &mut |chunk| {
                !job.cancel.load(Ordering::Relaxed)
                    && job.events.send(Event::Token(chunk.to_string())).is_ok()
            },
        );
        let _ = job.events.send(match res {
            Ok(stats) => Event::Done(stats),
            Err(e) => Event::Error(format!("{e:#}")),
        });
    }
}
