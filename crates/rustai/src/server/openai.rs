//! OpenAI-compatible endpoints: `GET /v1/models`, `POST /v1/chat/completions` (streaming and not).

use std::convert::Infallible;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::State;
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures::stream::{self, Stream};
use serde::Deserialize;
use serde_json::{Value, json};

use super::ApiError;
use crate::app::{App, CancelOnDrop};
use crate::engine::{ChatMessage, Event, GenStats};

pub fn routes() -> Router<App> {
    Router::new()
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat_completions))
}

fn unix_now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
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
}

#[derive(Debug, Deserialize)]
pub struct InMessage {
    pub role: String,
    pub content: Content,
}

/// `content` may be a string or an array of parts (only text parts are used).
#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum Content {
    Text(String),
    Parts(Vec<Value>),
    Null(()),
}

impl Content {
    /// `image_url` parts (data: URLs only), decoded.
    fn images(&self) -> anyhow::Result<Vec<crate::engine::Image>> {
        let Content::Parts(parts) = self else { return Ok(Vec::new()) };
        parts
            .iter()
            .filter(|p| p.get("type").and_then(|t| t.as_str()) == Some("image_url"))
            .map(|p| {
                let url = p["image_url"]["url"].as_str().or_else(|| p["image_url"].as_str()).unwrap_or("");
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
            Content::Null(_) => String::new(),
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum Stop {
    One(String),
    Many(Vec<String>),
}

async fn chat_completions(State(app): State<App>, Json(req): Json<ChatRequest>) -> Result<Response, ApiError> {
    if req.messages.is_empty() {
        return Err(ApiError::bad_request("messages must not be empty"));
    }
    let model = app.model(req.model.as_deref().filter(|m| !m.is_empty())).map_err(|e| ApiError::not_found(e.to_string()))?;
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
    params.stop = match req.stop {
        Some(Stop::One(s)) => vec![s],
        Some(Stop::Many(v)) => v,
        None => vec![],
    };
    let history: Vec<ChatMessage> = req
        .messages
        .iter()
        .filter(|m| matches!(m.role.as_str(), "system" | "developer" | "user" | "assistant"))
        .map(|m| ChatMessage::new(if m.role == "developer" { "system" } else { &m.role }, m.content.text()))
        .collect();
    // Images are taken from the latest user message.
    let images = match req.messages.iter().rev().find(|m| m.role == "user") {
        Some(m) => m.content.images().map_err(|e| ApiError::bad_request(format!("{e:#}")))?,
        None => Vec::new(),
    };
    let (request, _dropped) =
        app.generate(&model, None, &history, images, params).map_err(|e| ApiError::bad_request(format!("{e:#}")))?;

    let id = format!("chatcmpl-{}", uuid::Uuid::new_v4().simple());
    let created = unix_now();
    if req.stream {
        Ok(Sse::new(sse_stream(request, id, created, model.id)).keep_alive(KeepAlive::default()).into_response())
    } else {
        let _guard = CancelOnDrop(request.cancel.clone());
        let mut events = request.events;
        let mut text = String::new();
        let mut stats = GenStats::default();
        while let Some(ev) = events.recv().await {
            match ev {
                Event::Token(t) => text.push_str(&t),
                Event::Done(s) => {
                    stats = s;
                    break;
                }
                Event::Error(e) => return Err(anyhow::anyhow!(e).into()),
                Event::Status(_) => {}
            }
        }
        Ok(Json(json!({
            "id": id, "object": "chat.completion", "created": created, "model": model.id,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": finish(&stats)}],
            "usage": usage(&stats),
        }))
        .into_response())
    }
}

fn finish(s: &GenStats) -> &'static str {
    if s.finish_reason == "length" { "length" } else { "stop" }
}

fn usage(s: &GenStats) -> Value {
    json!({"prompt_tokens": s.input_tokens, "completion_tokens": s.output_tokens,
           "total_tokens": s.input_tokens + s.output_tokens})
}

pub fn chunk(id: &str, created: u64, model: &str, delta: Value, finish_reason: Option<&str>) -> Value {
    json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model,
           "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}]})
}

fn sse_stream(
    request: crate::engine::worker::Request,
    id: String,
    created: u64,
    model: String,
) -> impl Stream<Item = Result<SseEvent, Infallible>> {
    struct St {
        events: tokio::sync::mpsc::UnboundedReceiver<Event>,
        _guard: CancelOnDrop,
        id: String,
        created: u64,
        model: String,
        started: bool,
        finished: bool,
    }
    let st = St {
        events: request.events,
        _guard: CancelOnDrop(request.cancel),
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
            let c = chunk(&st.id, st.created, &st.model, json!({"role": "assistant", "content": ""}), None);
            return Some((Ok(SseEvent::default().data(c.to_string())), st));
        }
        {
            let Some(ev) = st.events.recv().await else {
                st.finished = true;
                return Some((Ok(SseEvent::default().data("[DONE]")), st));
            };
            let out = match ev {
                Event::Status(s) => SseEvent::default().comment(s),
                Event::Token(t) => {
                    SseEvent::default().data(chunk(&st.id, st.created, &st.model, json!({"content": t}), None).to_string())
                }
                Event::Done(stats) => {
                    let mut c = chunk(&st.id, st.created, &st.model, json!({}), Some(finish(&stats)));
                    c["usage"] = usage(&stats);
                    // Close the channel so the next poll emits [DONE].
                    st.events.close();
                    SseEvent::default().data(c.to_string())
                }
                Event::Error(e) => {
                    st.events.close();
                    SseEvent::default().data(json!({"error": {"message": e, "type": "rustai_error"}}).to_string())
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
