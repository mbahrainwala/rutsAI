//! OpenAI-compatible endpoints: `GET /v1/models`, `POST /v1/chat/completions` (streaming and not).

use std::convert::Infallible;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::{ConnectInfo, State};
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures::stream::{self, Stream};
use serde::Deserialize;
use serde_json::{Value, json};

use super::ApiError;
use crate::app::{App, CancelOnDrop};
use crate::engine::{ChatMessage, Event, GenStats, ToolCall};
use crate::tools::agent::ToolMode;

pub fn routes() -> Router<App> {
    Router::new()
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat_completions))
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

async fn models(State(app): State<App>) -> Result<Json<Value>, ApiError> {
    let reg = app.registry()?;
    let data: Vec<Value> = reg
        .models
        .iter()
        .map(|m| {
            json!({"id": m.id, "object": "model", "created": 0, "owned_by": "rustai", "root": m.repo,
                   "device": m.device, "kind": m.kind})
        })
        .collect();
    Ok(Json(json!({"object": "list", "data": data})))
}

#[derive(Debug, Deserialize)]
pub struct ChatRequest {
    pub model: Option<String>,
    pub messages: Vec<InMessage>,
    #[serde(default)]
    pub stream: bool,
    pub max_tokens: Option<u32>,
    pub max_completion_tokens: Option<u32>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<u32>,
    pub stop: Option<Stop>,
    pub seed: Option<u64>,
    pub frequency_penalty: Option<f32>,
    /// "none" answers without the model's reasoning step (faster on thinking models).
    pub reasoning_effort: Option<String>,
    /// Client-defined functions: the model's calls are returned as `tool_calls`.
    pub tools: Option<Vec<Value>>,
    /// "none" disables tools (including rustAI's built-in ones).
    pub tool_choice: Option<Value>,
}

#[derive(Debug, Deserialize)]
pub struct InMessage {
    pub role: String,
    #[serde(default)]
    pub content: Content,
    #[serde(default)]
    pub tool_calls: Vec<Value>,
    pub tool_call_id: Option<String>,
    pub name: Option<String>,
}

/// `content` may be a string or an array of parts (text, image_url, file).
#[derive(Debug, Deserialize, Default)]
#[serde(untagged)]
pub enum Content {
    Text(String),
    Parts(Vec<Value>),
    #[default]
    Null,
}

/// An uploaded file, saved to a temporary folder for the duration of the request.
struct Upload {
    dir: PathBuf,
    files: Vec<PathBuf>,
}

impl Drop for Upload {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// Save `file` parts (`{"type": "file", "file": {"filename", "file_data": "data:…;base64,…"}}`)
/// so tools such as pdf_to_text can read them.
fn save_uploads(content: &Content) -> anyhow::Result<Option<Upload>> {
    use base64::Engine as _;
    let Content::Parts(parts) = content else {
        return Ok(None);
    };
    let files: Vec<&Value> = parts
        .iter()
        .filter(|p| p.get("type").and_then(Value::as_str) == Some("file"))
        .collect();
    if files.is_empty() {
        return Ok(None);
    }
    let dir = std::env::temp_dir()
        .join("rustai-uploads")
        .join(uuid::Uuid::new_v4().simple().to_string());
    std::fs::create_dir_all(&dir)?;
    let mut up = Upload {
        dir,
        files: Vec::new(),
    };
    for (i, f) in files.iter().enumerate() {
        let f = &f["file"];
        let data = f["file_data"].as_str().ok_or_else(|| {
            anyhow::anyhow!("file parts need inline file_data (file ids are not supported)")
        })?;
        let b64 = data
            .split_once(";base64,")
            .map(|(_, b)| b)
            .ok_or_else(|| anyhow::anyhow!("file_data must be a base64 data: URL"))?;
        let bytes = base64::engine::general_purpose::STANDARD.decode(b64.trim())?;
        let name: String = f["filename"]
            .as_str()
            .unwrap_or("upload.bin")
            .rsplit(['/', '\\'])
            .next()
            .unwrap_or("upload.bin")
            .chars()
            .map(|c| {
                if c.is_alphanumeric() || ".-_ ()".contains(c) {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        let name = if name.trim_matches('.').is_empty() {
            format!("upload{i}.bin")
        } else {
            name
        };
        let path = up.dir.join(name);
        std::fs::write(&path, bytes)?;
        up.files.push(path);
    }
    Ok(Some(up))
}

/// An OpenAI `tool_calls` entry (arguments as a JSON string) → our ToolCall (arguments object).
fn tool_call_in(v: &Value) -> Option<ToolCall> {
    let f = &v["function"];
    let name = f["name"].as_str()?;
    let args = match &f["arguments"] {
        Value::String(s) => serde_json::from_str(s).unwrap_or(json!({})),
        Value::Null => json!({}),
        other => other.clone(),
    };
    Some(ToolCall::new(
        v["id"].as_str().unwrap_or("call_0"),
        name,
        args,
    ))
}

/// Our ToolCall → OpenAI `tool_calls` entry.
fn tool_call_out(c: &ToolCall, index: usize) -> Value {
    json!({"index": index, "id": c.id, "type": "function",
           "function": {"name": c.function.name, "arguments": c.function.arguments.to_string()}})
}

impl Content {
    /// `image_url` parts (data: URLs only), decoded.
    fn images(&self) -> anyhow::Result<Vec<crate::engine::Image>> {
        let Content::Parts(parts) = self else {
            return Ok(Vec::new());
        };
        parts
            .iter()
            .filter(|p| p.get("type").and_then(|t| t.as_str()) == Some("image_url"))
            .map(|p| {
                let url = p["image_url"]["url"]
                    .as_str()
                    .or_else(|| p["image_url"].as_str())
                    .unwrap_or("");
                crate::images::from_data_url(url)
            })
            .collect()
    }

    fn text(&self) -> String {
        match self {
            Content::Text(s) => s.clone(),
            Content::Parts(p) => p
                .iter()
                .filter_map(|v| v.get("text").and_then(|t| t.as_str()))
                .collect::<Vec<_>>()
                .join("\n"),
            Content::Null => String::new(),
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum Stop {
    One(String),
    Many(Vec<String>),
}

async fn chat_completions(
    State(app): State<App>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    Json(req): Json<ChatRequest>,
) -> Result<Response, ApiError> {
    if req.messages.is_empty() {
        return Err(ApiError::bad_request("messages must not be empty"));
    }
    let model = app
        .model(req.model.as_deref().filter(|m| !m.is_empty()))
        .map_err(|e| ApiError::not_found(e.to_string()))?;
    let mut params = app.default_params();
    if let Some(n) = req.max_completion_tokens.or(req.max_tokens) {
        params.max_new_tokens = n.max(1);
    }
    if let Some(t) = req.temperature {
        params.temperature = t;
    }
    if let Some(p) = req.top_p {
        params.top_p = p;
    }
    if let Some(k) = req.top_k {
        params.top_k = k;
    }
    if let Some(f) = req.frequency_penalty {
        params.repetition_penalty = 1.0 + f.max(0.0) / 2.0;
    }
    params.seed = req.seed;
    if req.reasoning_effort.as_deref() == Some("none") {
        params.no_think = true;
    }
    params.stop = match req.stop {
        Some(Stop::One(s)) => vec![s],
        Some(Stop::Many(v)) => v,
        None => vec![],
    };
    let mut history: Vec<ChatMessage> = req
        .messages
        .iter()
        .filter(|m| {
            matches!(
                m.role.as_str(),
                "system" | "developer" | "user" | "assistant" | "tool"
            )
        })
        .map(|m| ChatMessage {
            role: if m.role == "developer" {
                "system".into()
            } else {
                m.role.clone()
            },
            content: m.content.text(),
            tool_calls: m.tool_calls.iter().filter_map(tool_call_in).collect(),
            tool_call_id: m.tool_call_id.clone(),
            name: m.name.clone(),
        })
        .collect();
    // Images and files are taken from the latest user message.
    let last_user = req.messages.iter().rev().find(|m| m.role == "user");
    let images = match last_user {
        Some(m) => m
            .content
            .images()
            .map_err(|e| ApiError::bad_request(format!("{e:#}")))?,
        None => Vec::new(),
    };
    let upload = match last_user {
        Some(m) => save_uploads(&m.content).map_err(|e| ApiError::bad_request(format!("{e:#}")))?,
        None => None,
    };
    let tools_off = req.tool_choice.as_ref().and_then(Value::as_str) == Some("none");
    let mode = match &req.tools {
        _ if tools_off => ToolMode::Off,
        Some(t) if !t.is_empty() => ToolMode::Client(Arc::new(Value::Array(t.clone()))),
        _ if app.config.tools.openai_api => {
            let mut scope = super::scope_for(&app, peer);
            if let Some(up) = &upload {
                scope.extra_read.push(up.dir.clone());
            }
            app.builtin_tools(scope, None)
        }
        _ => ToolMode::Off,
    };
    if let Some(up) = &upload {
        let note = up
            .files
            .iter()
            .map(|f| format!("[Attached file: {}]", f.display()))
            .collect::<Vec<_>>()
            .join("\n");
        if let Some(m) = history.iter_mut().rev().find(|m| m.role == "user") {
            m.content = format!("{}\n\n{note}", m.content);
        }
    }
    let (request, _dropped) = app
        .generate(&model, None, &history, images, params, mode)
        .map_err(|e| ApiError::bad_request(format!("{e:#}")))?;

    let id = format!("chatcmpl-{}", uuid::Uuid::new_v4().simple());
    let created = unix_now();
    if req.stream {
        Ok(Sse::new(sse_stream(request, id, created, model.id, upload))
            .keep_alive(KeepAlive::default())
            .into_response())
    } else {
        let _guard = CancelOnDrop(request.cancel.clone());
        let _upload = upload;
        let mut events = request.events;
        let mut text = String::new();
        let mut stats = GenStats::default();
        let mut calls = Vec::new();
        while let Some(ev) = events.recv().await {
            match ev {
                Event::Token(t) => text.push_str(&t),
                Event::Done(s) => {
                    stats = s;
                    break;
                }
                Event::ClientToolCalls(c) => calls = c,
                Event::Error(e) => return Err(anyhow::anyhow!(e).into()),
                Event::Status(_) | Event::ToolCall(_) | Event::ToolResult { .. } => {}
            }
        }
        let mut message = json!({"role": "assistant", "content": text});
        if !calls.is_empty() {
            message["tool_calls"] = Value::Array(
                calls
                    .iter()
                    .enumerate()
                    .map(|(i, c)| tool_call_out(c, i))
                    .collect(),
            );
            if text.trim().is_empty() {
                message["content"] = Value::Null;
            }
        }
        Ok(Json(json!({
            "id": id, "object": "chat.completion", "created": created, "model": model.id,
            "choices": [{"index": 0, "message": message, "finish_reason": finish(&stats)}],
            "usage": usage(&stats),
        }))
        .into_response())
    }
}

fn finish(s: &GenStats) -> &'static str {
    match s.finish_reason.as_str() {
        "length" => "length",
        "tool_calls" => "tool_calls",
        _ => "stop",
    }
}

fn usage(s: &GenStats) -> Value {
    json!({"prompt_tokens": s.input_tokens, "completion_tokens": s.output_tokens,
           "total_tokens": s.input_tokens + s.output_tokens})
}

pub fn chunk(
    id: &str,
    created: u64,
    model: &str,
    delta: Value,
    finish_reason: Option<&str>,
) -> Value {
    json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model,
           "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}]})
}

fn sse_stream(
    request: crate::engine::worker::Request,
    id: String,
    created: u64,
    model: String,
    upload: Option<Upload>,
) -> impl Stream<Item = Result<SseEvent, Infallible>> {
    struct St {
        events: tokio::sync::mpsc::UnboundedReceiver<Event>,
        _guard: CancelOnDrop,
        _upload: Option<Upload>,
        id: String,
        created: u64,
        model: String,
        started: bool,
        finished: bool,
    }
    let st = St {
        events: request.events,
        _guard: CancelOnDrop(request.cancel),
        _upload: upload,
        id,
        created,
        model,
        started: false,
        finished: false,
    };
    stream::unfold(st, |mut st| async move {
        if st.finished {
            return None;
        }
        if !st.started {
            st.started = true;
            let c = chunk(
                &st.id,
                st.created,
                &st.model,
                json!({"role": "assistant", "content": ""}),
                None,
            );
            return Some((Ok(SseEvent::default().data(c.to_string())), st));
        }
        {
            let Some(ev) = st.events.recv().await else {
                st.finished = true;
                return Some((Ok(SseEvent::default().data("[DONE]")), st));
            };
            let out = match ev {
                Event::Status(s) => SseEvent::default().comment(s),
                // Built-in tool activity, as SSE comments (ignored by OpenAI clients, shown by rai).
                Event::ToolCall(c) => SseEvent::default().comment(format!(
                    "tool_call {}",
                    json!({"name": c.function.name, "arguments": c.function.arguments})
                )),
                Event::ToolResult {
                    name, ok, output, ..
                } => {
                    let first: String = output
                        .lines()
                        .find(|l| !l.trim().is_empty())
                        .unwrap_or("")
                        .chars()
                        .take(200)
                        .collect();
                    SseEvent::default().comment(format!(
                        "tool_result {}",
                        json!({"name": name, "ok": ok, "summary": first})
                    ))
                }
                Event::ClientToolCalls(calls) => {
                    let tc: Vec<Value> = calls
                        .iter()
                        .enumerate()
                        .map(|(i, c)| tool_call_out(c, i))
                        .collect();
                    SseEvent::default().data(
                        chunk(
                            &st.id,
                            st.created,
                            &st.model,
                            json!({"tool_calls": tc}),
                            None,
                        )
                        .to_string(),
                    )
                }
                Event::Token(t) => SseEvent::default().data(
                    chunk(&st.id, st.created, &st.model, json!({"content": t}), None).to_string(),
                ),
                Event::Done(stats) => {
                    let mut c = chunk(
                        &st.id,
                        st.created,
                        &st.model,
                        json!({}),
                        Some(finish(&stats)),
                    );
                    c["usage"] = usage(&stats);
                    // Close the channel so the next poll emits [DONE].
                    st.events.close();
                    SseEvent::default().data(c.to_string())
                }
                Event::Error(e) => {
                    st.events.close();
                    SseEvent::default()
                        .data(json!({"error": {"message": e, "type": "rustai_error"}}).to_string())
                }
            };
            Some((Ok(out), st))
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunk_shape() {
        let c = chunk("x", 1, "m", json!({"content": "hi"}), None);
        assert_eq!(c["object"], "chat.completion.chunk");
        assert_eq!(c["choices"][0]["delta"]["content"], "hi");
        assert!(c["choices"][0]["finish_reason"].is_null());
    }

    #[test]
    fn parses_request_variants() {
        let r: ChatRequest = serde_json::from_value(json!({
            "model": "m", "stream": true, "stop": "END",
            "messages": [{"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}]
        }))
        .unwrap();
        assert_eq!(r.messages[0].content.text(), "a\nb");
        assert!(matches!(r.stop, Some(Stop::One(_))));
    }
}
