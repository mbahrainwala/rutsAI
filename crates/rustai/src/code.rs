//! `rustai code`: the coding agent (crates/agent) on the local engine. The model's tool calls
//! come back as client tool calls and run here, in the workspace.

use std::sync::Arc;

use agent::{Backend, Msg, Turn};
use anyhow::{Result, bail};
use serde_json::Value;

use crate::app::App;
use crate::engine::{ChatMessage, Event, ToolCall};
use crate::models::ModelEntry;
use crate::tools::agent::ToolMode;

pub struct LocalBackend {
    pub app: App,
    pub model: ModelEntry,
    /// Sampling temperature for agent turns (lower = steadier tool use).
    pub temperature: f32,
}

fn to_engine(m: &Msg) -> ChatMessage {
    ChatMessage {
        role: m.role.clone(),
        content: m.content.clone(),
        tool_calls: m
            .tool_calls
            .iter()
            .map(|c| ToolCall::new(c.id.clone(), c.name.clone(), c.arguments.clone()))
            .collect(),
        tool_call_id: m.tool_call_id.clone(),
        name: m.name.clone(),
    }
}

impl Backend for LocalBackend {
    fn complete(
        &mut self,
        messages: &[Msg],
        tools: &Value,
        max_tokens: u32,
        on_text: &mut dyn FnMut(&str),
    ) -> Result<Turn> {
        let (system, rest) = match messages.split_first() {
            Some((s, rest)) if s.role == "system" => (Some(s.content.as_str()), rest),
            _ => (None, messages),
        };
        let history: Vec<ChatMessage> = rest.iter().map(to_engine).collect();
        let mut params = self.app.default_params();
        params.max_new_tokens = max_tokens;
        params.temperature = self.temperature;
        let mode = match tools.as_array() {
            Some(a) if !a.is_empty() => ToolMode::Client(Arc::new(tools.clone())),
            _ => ToolMode::Off,
        };
        let (req, dropped) =
            self.app
                .generate(&self.model, system, &history, Vec::new(), params, mode)?;
        if dropped > 0 {
            eprintln!("\x1b[2m({dropped} older messages left out to fit the prompt window)\x1b[0m");
        }
        crate::set_current_cancel(Some(req.cancel.clone()));
        let mut events = req.events;
        let mut turn = Turn::default();
        let mut result = Err(anyhow::anyhow!("generation ended unexpectedly"));
        while let Some(ev) = events.blocking_recv() {
            if agent::interrupted() {
                req.cancel.store(true, std::sync::atomic::Ordering::Relaxed);
            }
            match ev {
                Event::Status(s) => eprintln!("\x1b[2m{s}\x1b[0m"),
                Event::Token(t) => {
                    turn.text.push_str(&t);
                    on_text(&t);
                }
                Event::ClientToolCalls(calls) => {
                    turn.calls = calls
                        .into_iter()
                        .map(|c| agent::Call {
                            id: c.id,
                            name: c.function.name,
                            arguments: c.function.arguments,
                        })
                        .collect();
                }
                // Built-in tools are not offered in this mode.
                Event::ToolCall(_) | Event::ToolResult { .. } => {}
                Event::Done(s) => {
                    turn.finish = s.finish_reason.clone();
                    turn.prompt_tokens = s.input_tokens;
                    turn.output_tokens = s.output_tokens;
                    turn.tokens_per_sec = s.tokens_per_sec;
                    result = Ok(());
                    break;
                }
                Event::Error(e) => {
                    result = Err(anyhow::anyhow!(e));
                    break;
                }
            }
        }
        crate::set_current_cancel(None);
        if agent::interrupted() {
            turn.finish = "cancelled".into();
        }
        result.map(|_| turn)
    }

    fn context_tokens(&self) -> usize {
        self.app.max_prompt_tokens(&self.model)
    }

    fn model_name(&self) -> String {
        format!(
            "{} ({}{})",
            self.model.id,
            self.model.device.as_str().to_uppercase(),
            if self.model.draft.is_some() {
                ", speculative"
            } else {
                ""
            }
        )
    }
}

/// Entry point for `rustai code`.
pub fn run(
    app: App,
    model: Option<String>,
    dir: Option<std::path::PathBuf>,
    task: Option<String>,
    yes: bool,
    max_steps: usize,
    ctx: Option<usize>,
) -> Result<()> {
    let model = app.model(model.as_deref())?;
    crate::ctxpick::pick(&app, &model, ctx, task.is_none())?;
    if model.kind == crate::device::ModelKind::Vlm {
        eprintln!(
            "\x1b[33mnote:\x1b[0m {} is a vision-language model; tool calling may be weaker than with a text model.",
            model.id
        );
    }
    let workspace = match dir {
        Some(d) => d,
        None => std::env::current_dir()?,
    };
    let workspace = std::fs::canonicalize(&workspace)
        .map(|p| strip_verbatim(&p))
        .unwrap_or(workspace);
    if !workspace.is_dir() {
        bail!("{} is not a folder", workspace.display());
    }
    let mut opts = agent::Options::new(workspace);
    opts.max_steps = max_steps;
    // Leave room in small (NPU) windows for the conversation itself.
    let window = app.max_prompt_tokens(&model);
    opts.max_tokens = if window <= 4096 { 1536 } else { 4096 };
    let backend = LocalBackend {
        app,
        model,
        temperature: 0.3,
    };
    let mut agent = agent::Agent::new(backend, opts);
    let mut ui = agent::term::TerminalUi::new(false);
    ui.set_auto(yes);
    match task {
        Some(t) => agent::term::run_once(&mut agent, &mut ui, &t),
        None => agent::term::repl(&mut agent, &mut ui),
    }
}

/// `\\?\C:\x` → `C:\x` (canonicalize on Windows returns verbatim paths, which shells dislike).
pub fn strip_verbatim(p: &std::path::Path) -> std::path::PathBuf {
    let s = p.to_string_lossy();
    match s.strip_prefix(r"\\?\") {
        Some(rest) if !rest.starts_with("UNC") => std::path::PathBuf::from(rest),
        _ => p.to_path_buf(),
    }
}
