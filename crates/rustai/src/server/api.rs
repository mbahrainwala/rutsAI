//! REST + SSE API used by the bundled web UI.

use std::convert::Infallible;
use std::net::SocketAddr;

use axum::extract::{ConnectInfo, Path, State};
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::routing::{get, post, put};
use axum::{Json, Router};
use futures::Stream;
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

use super::ApiError;
use crate::app::{App, CancelOnDrop};
use crate::engine::Event;

pub fn routes() -> Router<App> {
    Router::new()
        .route("/api/state", get(state))
        .route("/api/conversations", get(list).post(create))
        .route(
            "/api/conversations/{id}",
            get(fetch).patch(update).delete(remove),
        )
        .route("/api/conversations/{id}/messages", post(send))
        .route("/api/personas", get(personas))
        .route(
            "/api/personas/{name}",
            put(put_persona).delete(delete_persona),
        )
}

async fn state(State(app): State<App>) -> Result<Json<Value>, ApiError> {
    let reg = app.registry()?;
    let default_model = app
        .model(None)
        .ok()
        .map(|m| m.id)
        .or(app.default_model_id());
    Ok(Json(json!({
        "models": reg.models,
        "default_model": default_model,
        "default_persona": app.config.default_persona,
        "personas": app.store.personas()?,
        "max_prompt_len": app.config.npu.max_prompt_len,
        "devices": devices_json(&app),
    })))
}

/// Which devices exist here, for clients to show.
pub fn devices_json(app: &App) -> Value {
    json!({
        "npu": app.devices.npu,
        "igpu": app.devices.igpu,
        "cpu": true,
        "excluded": app.devices.excluded,
        "backend": app.config.gpu.wanted_backend(),
        "gpus": crate::gpu::detect(),
    })
}

async fn list(State(app): State<App>) -> Result<Json<Value>, ApiError> {
    Ok(Json(json!(app.store.conversations(200)?)))
}

#[derive(Deserialize)]
struct CreateBody {
    model: Option<String>,
    persona: Option<String>,
}

async fn create(
    State(app): State<App>,
    Json(b): Json<CreateBody>,
) -> Result<Json<Value>, ApiError> {
    let model = app
        .model(b.model.as_deref())
        .map_err(|e| ApiError::bad_request(e.to_string()))?;
    let persona = b
        .persona
        .unwrap_or_else(|| app.config.default_persona.clone());
    if app.store.persona(&persona)?.is_none() {
        return Err(ApiError::bad_request(format!(
            "unknown persona '{persona}'"
        )));
    }
    Ok(Json(json!(
        app.store.create_conversation(&model.id, &persona)?
    )))
}

async fn fetch(State(app): State<App>, Path(id): Path<String>) -> Result<Json<Value>, ApiError> {
    let conv = app
        .store
        .conversation(&id)?
        .ok_or_else(|| ApiError::not_found("conversation not found"))?;
    let messages = app.store.messages(&conv.id)?;
    Ok(Json(json!({"conversation": conv, "messages": messages})))
}

#[derive(Deserialize)]
struct UpdateBody {
    title: Option<String>,
    model: Option<String>,
    persona: Option<String>,
}

async fn update(
    State(app): State<App>,
    Path(id): Path<String>,
    Json(b): Json<UpdateBody>,
) -> Result<Json<Value>, ApiError> {
    if let Some(m) = &b.model {
        app.model(Some(m))
            .map_err(|e| ApiError::bad_request(e.to_string()))?;
    }
    if let Some(p) = &b.persona
        && app.store.persona(p)?.is_none()
    {
        return Err(ApiError::bad_request(format!("unknown persona '{p}'")));
    }
    app.store.update_conversation(
        &id,
        b.title.as_deref(),
        b.model.as_deref(),
        b.persona.as_deref(),
    )?;
    Ok(Json(json!(app.store.conversation(&id)?)))
}

async fn remove(State(app): State<App>, Path(id): Path<String>) -> Result<Json<Value>, ApiError> {
    Ok(Json(
        json!({"deleted": app.store.delete_conversation(&id)?}),
    ))
}

#[derive(Deserialize)]
struct SendBody {
    /// New user message; omit with `regenerate: true` to redo the last reply.
    content: Option<String>,
    #[serde(default)]
    regenerate: bool,
    /// Let the model call built-in tools (default true).
    #[serde(default)]
    tools: Option<bool>,
}

/// Streams `{"type": "status"|"token"|"done"|"error", ...}` events. The reply is persisted by a
/// background task, so it is saved (partially, if the tab closes mid-answer) regardless of the client.
async fn send(
    State(app): State<App>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    Path(id): Path<String>,
    Json(b): Json<SendBody>,
) -> Result<Sse<impl Stream<Item = Result<SseEvent, Infallible>>>, ApiError> {
    let conv = app
        .store
        .conversation(&id)?
        .ok_or_else(|| ApiError::not_found("conversation not found"))?;
    let user_text = match (b.content.as_deref().map(str::trim), b.regenerate) {
        (Some(t), false) if !t.is_empty() => Some(t.to_string()),
        (_, true) => None,
        _ => return Err(ApiError::bad_request("content is required")),
    };
    let (request, dropped) = app
        .conversation_turn(
            &conv,
            user_text.as_deref(),
            b.tools
                .unwrap_or(true)
                .then(|| super::scope_for(&app, peer)),
        )
        .map_err(|e| ApiError::bad_request(format!("{e:#}")))?;

    let (tx, rx) = mpsc::channel::<SseEvent>(64);
    tokio::spawn(async move {
        let guard = CancelOnDrop(request.cancel.clone());
        let mut events = request.events;
        let mut reply = String::new();
        let mut client_gone = false;
        if dropped > 0 {
            let _ = tx.send(ev(json!({"type": "status", "text": format!("{dropped} older messages left out to fit the NPU prompt window")}))).await;
        }
        let mut stats = None;
        while let Some(e) = events.recv().await {
            let out = match e {
                Event::Status(s) => json!({"type": "status", "text": s}),
                Event::Token(t) => {
                    reply.push_str(&t);
                    json!({"type": "token", "text": t})
                }
                Event::Done(s) => {
                    let v = json!({"type": "done", "stats": s});
                    stats = Some(s);
                    v
                }
                Event::ToolCall(c) => {
                    json!({"type": "tool_call", "id": c.id, "name": c.function.name, "arguments": c.function.arguments})
                }
                Event::ToolResult {
                    id,
                    name,
                    ok,
                    output,
                } => {
                    json!({"type": "tool_result", "id": id, "name": name, "ok": ok, "output": crate::tools::truncate(&output, 16_000)})
                }
                Event::ClientToolCalls(_) => continue,
                Event::Error(e) => json!({"type": "error", "text": e}),
            };
            if !client_gone && tx.send(ev(out)).await.is_err() {
                client_gone = true;
                guard.0.store(true, std::sync::atomic::Ordering::Relaxed);
            }
        }
        if let Err(e) = app.finish_turn(&conv, &reply, stats.as_ref()) {
            tracing::error!("saving reply: {e:#}");
        }
    });
    Ok(Sse::new(ReceiverStream::new(rx).map_ok()).keep_alive(KeepAlive::default()))
}

fn ev(v: Value) -> SseEvent {
    SseEvent::default().data(v.to_string())
}

type ToOk = fn(SseEvent) -> Result<SseEvent, Infallible>;

trait MapOk: Stream<Item = SseEvent> + Sized {
    fn map_ok(self) -> futures::stream::Map<Self, ToOk> {
        futures::StreamExt::map(self, Ok as ToOk)
    }
}
impl<S: Stream<Item = SseEvent>> MapOk for S {}

async fn personas(State(app): State<App>) -> Result<Json<Value>, ApiError> {
    Ok(Json(json!(app.store.personas()?)))
}

#[derive(Deserialize)]
struct PersonaBody {
    system_prompt: String,
}

async fn put_persona(
    State(app): State<App>,
    Path(name): Path<String>,
    Json(b): Json<PersonaBody>,
) -> Result<Json<Value>, ApiError> {
    let name = name.trim().to_lowercase();
    if name.is_empty() {
        return Err(ApiError::bad_request("persona name is required"));
    }
    app.store.set_persona(&name, &b.system_prompt)?;
    Ok(Json(
        json!({"name": name, "system_prompt": b.system_prompt}),
    ))
}

async fn delete_persona(
    State(app): State<App>,
    Path(name): Path<String>,
) -> Result<Json<Value>, ApiError> {
    Ok(Json(json!({"deleted": app.store.delete_persona(&name)?})))
}
