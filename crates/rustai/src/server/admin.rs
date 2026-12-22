//! Server status and remote model management (used by the `rai` client).

use std::convert::Infallible;

use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::routing::{delete, get, post, put};
use axum::{Json, Router};
use futures::Stream;
use serde::Deserialize;
use serde_json::{Value, json};
use tokio_stream::StreamExt;
use tokio_stream::wrappers::UnboundedReceiverStream;

use super::ApiError;
use crate::app::App;
use crate::device::Device;
use crate::models::{self, Progress, PullOptions};

pub fn routes() -> Router<App> {
    Router::new()
        .route("/api/status", get(status))
        .route("/api/models", get(list_models))
        .route("/api/models/pull", post(pull))
        .route("/api/models/default", put(set_default))
        .route("/api/models/{id}", delete(remove))
        .route("/api/models/{id}/device", put(set_device))
        .route(
            "/api/models/{id}/context",
            get(get_context).put(set_context),
        )
}

async fn status(State(app): State<App>) -> Result<Json<Value>, ApiError> {
    let runtime = crate::runtime::installed_version(&app.paths).unwrap_or_default();
    Ok(Json(json!({
        "name": "rustai",
        "version": env!("CARGO_PKG_VERSION"),
        "runtime": runtime,
        "npu": app.npu_info,
        "devices": super::api::devices_json(&app),
        "loaded_model": app.engine.loaded_model(),
        "loaded_device": app.engine.loaded().map(|(_, d)| d),
        "ram_bytes": crate::models::total_ram(),
        "default_model": app.default_model_id(),
        "models": app.registry()?.models.len(),
        "max_prompt_len": app.config.npu.max_prompt_len,
        "cpu_igpu_max_prompt_len": app.config.cpu_igpu.max_prompt_len,
        "converter": app.paths.venv_optimum_cli().exists(),
    })))
}

async fn list_models(State(app): State<App>) -> Result<Json<Value>, ApiError> {
    let default = app.default_model_id();
    let loaded = app.engine.loaded_model();
    let models: Vec<Value> = app
        .registry()?
        .models
        .into_iter()
        .map(|m| {
            let context = app.context_window(&m);
            let prompt_tokens = app.max_prompt_tokens(&m);
            json!({
                "context": context, "max_prompt_tokens": prompt_tokens,
                "id": m.id, "repo": m.repo, "model_type": m.model_type, "size_bytes": m.size_bytes,
                "preconverted": m.preconverted, "added": m.added,
                "device": m.device, "kind": m.kind, "moe": m.moe,
                "default": default.as_deref() == Some(&m.id), "loaded": loaded.as_deref() == Some(&m.id),
            })
        })
        .collect();
    Ok(Json(json!(models)))
}

#[derive(Deserialize)]
struct PullBody {
    repo: String,
    #[serde(default)]
    force: bool,
    #[serde(default)]
    trust_remote_code: bool,
    #[serde(default)]
    keep_source: bool,
    #[serde(default)]
    default: bool,
    /// "npu", "cpu" or "igpu"; omitted = automatic.
    device: Option<String>,
}

/// Streams `{"type":"log","text"}` lines, then `{"type":"done","model":{…}}` or `{"type":"error","text"}`.
/// The pull keeps running if the client disconnects.
async fn pull(
    State(app): State<App>,
    Json(b): Json<PullBody>,
) -> Result<Sse<impl Stream<Item = Result<SseEvent, Infallible>>>, ApiError> {
    let device = match b.device.as_deref().filter(|d| !d.is_empty()) {
        Some(d) => Some(Device::parse(d).ok_or_else(|| {
            ApiError::bad_request(format!("unknown device '{d}' (npu, cpu, igpu)"))
        })?),
        None => None,
    };
    if let Some(d) = device {
        app.devices
            .resolve(d)
            .map_err(|e| ApiError::bad_request(e.to_string()))?;
    }
    let guard = app.pull_lock.clone().try_lock_owned().map_err(|_| {
        ApiError(
            StatusCode::CONFLICT,
            "another model pull is already running on this server".into(),
        )
    })?;
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<Value>();
    tokio::task::spawn_blocking(move || {
        let _guard = guard;
        let log_tx = tx.clone();
        let log = move |s: &str| {
            let _ = log_tx.send(json!({"type": "log", "text": s}));
        };
        let progress = models::Progress {
            log: &log,
            interactive: false,
        };
        let opts = PullOptions {
            force: b.force,
            trust_remote_code: b.trust_remote_code,
            keep_source: b.keep_source,
            device,
            speculative: Some(app.config.speculative.clone()),
            gpu: app.llama(progress),
            quant: None,
        };
        let result = models::pull(
            &app.paths,
            &b.repo,
            &opts,
            Progress {
                log: &log,
                interactive: false,
            },
        )
        .and_then(|entry| {
            if b.default || app.default_model_id().is_none() {
                app.set_default_model(Some(entry.id.clone()))?;
            }
            Ok(entry)
        });
        let _ = tx.send(match result {
            Ok(entry) => json!({"type": "done", "model": entry}),
            Err(e) => json!({"type": "error", "text": format!("{e:#}")}),
        });
    });
    let stream =
        UnboundedReceiverStream::new(rx).map(|v| Ok(SseEvent::default().data(v.to_string())));
    Ok(Sse::new(stream).keep_alive(KeepAlive::default()))
}

#[derive(Deserialize)]
struct DeviceBody {
    device: String,
    #[serde(default)]
    force: bool,
}

async fn set_device(
    State(app): State<App>,
    Path(id): Path<String>,
    Json(b): Json<DeviceBody>,
) -> Result<Json<Value>, ApiError> {
    let device = Device::parse(&b.device).ok_or_else(|| {
        ApiError::bad_request(format!("unknown device '{}' (npu, cpu, igpu)", b.device))
    })?;
    app.model(Some(&id))
        .map_err(|e| ApiError::not_found(e.to_string()))?;
    let res = tokio::task::spawn_blocking(move || app.set_model_device(&id, device, b.force))
        .await
        .map_err(|e| anyhow::anyhow!(e))?;
    let (m, notes) = res.map_err(|e| ApiError::bad_request(format!("{e:#}")))?;
    Ok(Json(
        json!({"id": m.id, "device": m.device, "notes": notes}),
    ))
}

/// The context sizes `id` can use on this server's hardware, and the one it uses now.
async fn get_context(
    State(app): State<App>,
    Path(id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    let m = app
        .model(Some(&id))
        .map_err(|e| ApiError::not_found(e.to_string()))?;
    let res = tokio::task::spawn_blocking(move || {
        let limits = app.window_limits(&m);
        json!({
            "id": m.id,
            "options": app.context_options(&m),
            "current": app.context_window(&m),
            "default": limits.default,
            "max": limits.max,
        })
    })
    .await
    .map_err(|e| anyhow::anyhow!(e))?;
    Ok(Json(res))
}

#[derive(Deserialize)]
struct ContextBody {
    /// Tokens, or a size such as "64k".
    size: Value,
}

/// Use a context size for `id`: the one asked for, or the next lower one this server's hardware
/// supports (`note` says so). A loaded model restarts with it on its next request.
async fn set_context(
    State(app): State<App>,
    Path(id): Path<String>,
    Json(b): Json<ContextBody>,
) -> Result<Json<Value>, ApiError> {
    let requested = match &b.size {
        Value::Number(n) => n.as_u64().map(|n| n as usize).filter(|n| *n > 0),
        Value::String(s) => crate::app::parse_ctx(s).ok(),
        _ => None,
    }
    .ok_or_else(|| ApiError::bad_request("size must be a token count or a size such as \"64k\""))?;
    let m = app
        .model(Some(&id))
        .map_err(|e| ApiError::not_found(e.to_string()))?;
    let (w, note) = tokio::task::spawn_blocking(move || app.choose_context(&m, requested))
        .await
        .map_err(|e| anyhow::anyhow!(e))?;
    Ok(Json(json!({"id": id, "context_window": w, "note": note})))
}

#[derive(Deserialize)]
struct DefaultBody {
    id: String,
}

async fn set_default(
    State(app): State<App>,
    Json(b): Json<DefaultBody>,
) -> Result<Json<Value>, ApiError> {
    let m = app
        .model(Some(&b.id))
        .map_err(|e| ApiError::not_found(e.to_string()))?;
    app.set_default_model(Some(m.id.clone()))?;
    Ok(Json(json!({"default_model": m.id})))
}

async fn remove(State(app): State<App>, Path(id): Path<String>) -> Result<Json<Value>, ApiError> {
    app.model(Some(&id))
        .map_err(|e| ApiError::not_found(e.to_string()))?;
    // Unloading waits for any running generation; keep that off the async executor.
    let removed = tokio::task::spawn_blocking(move || app.remove_model(&id))
        .await
        .map_err(|e| anyhow::anyhow!(e))??;
    Ok(Json(json!({"deleted": removed.id})))
}
