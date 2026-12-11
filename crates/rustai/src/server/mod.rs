//! HTTP server: OpenAI-compatible API, the web UI's REST/SSE API, and embedded static assets.

mod admin;
mod api;
mod openai;
mod ui;

use std::net::SocketAddr;

use anyhow::Result;
use axum::Router;
use axum::extract::{Request, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use tower_http::cors::CorsLayer;

use crate::app::App;

/// Tool permissions for a request from `peer`: this machine's files only for local requests,
/// unless `tools.remote_file_access` is set.
pub fn scope_for(app: &App, peer: SocketAddr) -> crate::tools::Scope {
    crate::tools::Scope {
        files: peer.ip().is_loopback() || app.config.tools.remote_file_access,
        extra_read: Vec::new(),
    }
}

pub async fn serve(app: App, host: &str, port: u16) -> Result<()> {
    let app_tools_on = app.tools.policy.enabled;
    let tools_desc = app.tools.policy.describe();
    let api_key = app.config.server.effective_api_key();
    let protected = Router::new()
        .merge(openai::routes())
        .merge(api::routes())
        .merge(admin::routes())
        .route_layer(middleware::from_fn_with_state(app.clone(), require_key));
    let router = Router::new()
        .merge(protected)
        .merge(ui::routes())
        // Room for base64 images in chat requests.
        .layer(axum::extract::DefaultBodyLimit::max(32 * 1024 * 1024))
        // Browser-based OpenAI clients on other localhost ports need CORS; the listener is local-only by default.
        .layer(CorsLayer::permissive())
        .with_state(app);
    let addr: SocketAddr = format!("{host}:{port}").parse()?;
    let listener = tokio::net::TcpListener::bind(addr).await?;
    println!("rustAI listening on http://{addr}");
    match &api_key {
        Some(_) => println!("  Auth:        API key required (Authorization: Bearer <key>)"),
        None if addr.ip().is_loopback() => println!("  Auth:        none (local-only)"),
        None => println!(
            "  ! WARNING:   listening on {} with NO API key — anyone on the network can use it. \
             Run `rustai api-key` to create one.",
            addr.ip()
        ),
    }
    println!("  Web UI:      http://{addr}/");
    println!("  OpenAI API:  http://{addr}/v1  (POST /v1/chat/completions, GET /v1/models)");
    if app_tools_on {
        println!("  Tools:       on ({})", tools_desc);
    }
    axum::serve(
        listener,
        router.into_make_service_with_connect_info::<SocketAddr>(),
    )
    .with_graceful_shutdown(async {
        let _ = tokio::signal::ctrl_c().await;
    })
    .await?;
    Ok(())
}

/// Rejects /v1 and /api requests without the configured API key (`Authorization: Bearer <key>`
/// or `X-API-Key: <key>`). No key configured = open access.
async fn require_key(
    State(app): State<App>,
    headers: HeaderMap,
    req: Request,
    next: Next,
) -> Response {
    let Some(expected) = app.config.server.effective_api_key() else {
        return next.run(req).await;
    };
    let given = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| {
            v.strip_prefix("Bearer ")
                .or_else(|| v.strip_prefix("bearer "))
        })
        .or_else(|| headers.get("x-api-key").and_then(|v| v.to_str().ok()))
        .unwrap_or("");
    if constant_time_eq(given.trim().as_bytes(), expected.as_bytes()) {
        next.run(req).await
    } else {
        ApiError(
            StatusCode::UNAUTHORIZED,
            "missing or invalid API key".into(),
        )
        .into_response()
    }
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

/// Error type rendered as OpenAI-style JSON.
pub struct ApiError(pub StatusCode, pub String);

impl ApiError {
    pub fn bad_request(msg: impl Into<String>) -> Self {
        Self(StatusCode::BAD_REQUEST, msg.into())
    }
    pub fn not_found(msg: impl Into<String>) -> Self {
        Self(StatusCode::NOT_FOUND, msg.into())
    }
}

impl From<anyhow::Error> for ApiError {
    fn from(e: anyhow::Error) -> Self {
        Self(StatusCode::INTERNAL_SERVER_ERROR, format!("{e:#}"))
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let body = serde_json::json!({"error": {"message": self.1, "type": "rustai_error", "code": self.0.as_u16()}});
        (self.0, axum::Json(body)).into_response()
    }
}
