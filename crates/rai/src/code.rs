//! `rai code`: the coding agent (crates/agent) against a rustAI server. Generation happens on
//! the server through the OpenAI endpoint with the agent's tools as client-defined functions;
//! the tools themselves run here, in the local workspace.

use agent::{Backend, Call, Msg, Turn};
use anyhow::{Result, bail};
use serde_json::{Value, json};

use crate::client::{Client, Sse};

pub struct RemoteBackend<'a> {
    pub client: &'a Client,
    /// Model id on the server (None = server default).
    pub model: Option<String>,
    pub label: String,
    pub context: usize,
    pub temperature: f32,
}

fn to_openai(m: &Msg) -> Value {
    let mut v = json!({"role": m.role, "content": m.content});
    if !m.tool_calls.is_empty() {
        v["tool_calls"] = m
            .tool_calls
            .iter()
            .map(|c| {
                json!({"id": c.id, "type": "function",
                       "function": {"name": c.name, "arguments": c.arguments.to_string()}})
            })
            .collect();
    }
    if let Some(id) = &m.tool_call_id {
        v["tool_call_id"] = json!(id);
    }
    if let Some(n) = &m.name {
        v["name"] = json!(n);
    }
    v
}

impl Backend for RemoteBackend<'_> {
    fn complete(
        &mut self,
        messages: &[Msg],
        tools: &Value,
        max_tokens: u32,
        on_text: &mut dyn FnMut(&str),
    ) -> Result<Turn> {
        let mut body = json!({
            "messages": messages.iter().map(to_openai).collect::<Vec<_>>(),
            "stream": true,
            "max_tokens": max_tokens,
            "temperature": self.temperature,
        });
        if let Some(m) = &self.model {
            body["model"] = json!(m);
        }
        match tools.as_array() {
            Some(a) if !a.is_empty() => body["tools"] = tools.clone(),
            // No tools this turn: make sure the server doesn't add its own built-in ones.
            _ => body["tool_choice"] = json!("none"),
        }
        let mut turn = Turn::default();
        // Tool calls may arrive split across chunks: accumulate by index.
        let mut partial: Vec<(String, String, String)> = Vec::new();
        let mut error = None;
        self.client
            .stream("/v1/chat/completions", &body, &agent::INTERRUPT, |ev| {
                let data = match ev {
                    Sse::Comment(c) => {
                        // Model loading and similar progress notes.
                        if !c.starts_with("tool_") {
                            eprintln!("\x1b[2m{c}\x1b[0m");
                        }
                        return Ok(true);
                    }
                    Sse::Data(d) => d,
                };
                if data.trim() == "[DONE]" {
                    return Ok(false);
                }
                let v: Value = serde_json::from_str(&data)?;
                if let Some(e) = v.get("error") {
                    error = Some(e["message"].as_str().unwrap_or("server error").to_string());
                    return Ok(false);
                }
                let choice = &v["choices"][0];
                let delta = &choice["delta"];
                if let Some(t) = delta["content"].as_str()
                    && !t.is_empty()
                {
                    turn.text.push_str(t);
                    on_text(t);
                }
                for tc in delta["tool_calls"].as_array().into_iter().flatten() {
                    let i = tc["index"].as_u64().unwrap_or(partial.len() as u64) as usize;
                    while partial.len() <= i {
                        partial.push(Default::default());
                    }
                    let p = &mut partial[i];
                    if let Some(id) = tc["id"].as_str() {
                        p.0 = id.to_string();
                    }
                    if let Some(n) = tc["function"]["name"].as_str() {
                        p.1.push_str(n);
                    }
                    match &tc["function"]["arguments"] {
                        Value::String(s) => p.2.push_str(s),
                        Value::Null => {}
                        other => p.2.push_str(&other.to_string()),
                    }
                }
                if let Some(f) = choice["finish_reason"].as_str() {
                    turn.finish = f.to_string();
                }
                if let Some(u) = v.get("usage") {
                    turn.prompt_tokens = u["prompt_tokens"].as_u64().unwrap_or(0) as usize;
                    turn.output_tokens = u["completion_tokens"].as_u64().unwrap_or(0) as usize;
                }
                Ok(true)
            })?;
        if let Some(e) = error {
            bail!(e);
        }
        turn.calls = partial
            .into_iter()
            .filter(|p| !p.1.is_empty())
            .map(|(id, name, args)| Call {
                id,
                name,
                arguments: serde_json::from_str(&args).unwrap_or(json!({})),
            })
            .collect();
        if agent::interrupted() {
            turn.finish = "cancelled".into();
        }
        Ok(turn)
    }

    fn context_tokens(&self) -> usize {
        self.context
    }

    fn model_name(&self) -> String {
        format!(
            "{} on {}",
            self.model.as_deref().unwrap_or("(server default)"),
            self.label
        )
    }
}

/// The prompt window the server gives `model` (from /api/status and /api/models).
fn server_context(c: &Client, model: Option<&str>) -> (Option<String>, usize) {
    let status = c.get("/api/status").unwrap_or_default();
    let npu = status["max_prompt_len"].as_u64().unwrap_or(4096) as usize;
    let other = status["cpu_igpu_max_prompt_len"].as_u64().unwrap_or(8192) as usize;
    let models = c.get("/api/models").unwrap_or_default();
    let list = models.as_array().cloned().unwrap_or_default();
    let entry = list.iter().find(|m| match model {
        Some(id) => m["id"].as_str() == Some(id) || m["repo"].as_str() == Some(id),
        None => m["default"].as_bool() == Some(true),
    });
    let id = entry.and_then(|m| m["id"].as_str()).map(str::to_string);
    // Newer servers report each model's own (automatically sized) window.
    let window = match entry.and_then(|m| m["max_prompt_tokens"].as_u64()) {
        Some(n) => n as usize + 64,
        None => match entry.and_then(|m| m["device"].as_str()) {
            Some("npu") => npu,
            _ if other == 0 => 8192,
            _ => other,
        },
    };
    (id.or(model.map(str::to_string)), window.saturating_sub(64))
}

pub struct CodeOpts {
    pub model: Option<String>,
    pub dir: Option<std::path::PathBuf>,
    pub task: Option<String>,
    pub yes: bool,
    pub max_steps: usize,
    /// Context window to ask the server for (`--ctx`).
    pub ctx: Option<usize>,
}

pub fn run(c: &Client, label: &str, o: CodeOpts) -> Result<()> {
    crate::ctxsel::pick(c, o.model.as_deref(), o.ctx, o.task.is_none())?;
    let workspace = match o.dir {
        Some(d) => d,
        None => std::env::current_dir()?,
    };
    let workspace = std::fs::canonicalize(&workspace)
        .map(|p| {
            let s = p.to_string_lossy().to_string();
            std::path::PathBuf::from(s.strip_prefix(r"\\?\").unwrap_or(&s))
        })
        .unwrap_or(workspace);
    if !workspace.is_dir() {
        bail!("{} is not a folder", workspace.display());
    }
    let (model, context) = server_context(c, o.model.as_deref());
    let mut opts = agent::Options::new(workspace);
    opts.max_steps = o.max_steps;
    opts.max_tokens = if context <= 4096 { 1536 } else { 4096 };
    let backend = RemoteBackend {
        client: c,
        model,
        label: label.to_string(),
        context,
        temperature: 0.3,
    };
    let mut agent = agent::Agent::new(backend, opts);
    let mut ui = agent::term::TerminalUi::new(false);
    ui.set_auto(o.yes);
    match o.task {
        Some(t) => agent::term::run_once(&mut agent, &mut ui, &t),
        None => agent::term::repl(&mut agent, &mut ui),
    }
}
