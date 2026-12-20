//! Route table for the SolTTS HTTP API (`/api/tts/*`) and WebUI hosting.

pub mod catalog;
pub mod converter;
pub mod fs;
pub mod tts;

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use axum::extract::Request;
use axum::http::StatusCode;
use axum::middleware::{self, Next};
use axum::response::Response;
use axum::routing::{delete, get, post};
use axum::Router;
use tower_http::services::ServeDir;

use crate::engine_state::ServerState;

/// Build the full application router. Static files from `web_root` are served
/// as the fallback so the existing WebUI continues to be hosted unchanged.
pub fn build_router(state: Arc<ServerState>, web_root: Option<PathBuf>) -> Router {
    let api = Router::new()
        // Synthesis
        .route("/api/tts/predict", post(tts::predict))
        .route("/api/tts/predict-stream", get(tts::predict_stream))
        .route("/api/tts/stream/create", post(tts::create_stream_session))
        .route("/api/tts/stream/sessions", get(tts::list_stream_sessions))
        .route(
            "/api/tts/stream/{sessionId}",
            get(tts::get_stream).delete(tts::cancel_stream_session),
        )
        // Catalog / status / config
        .route(
            "/api/tts/avatars",
            get(catalog::list_avatars).post(catalog::upsert_avatar),
        )
        .route(
            "/api/tts/avatars/{avatarId}",
            get(catalog::get_avatar).delete(catalog::delete_avatar),
        )
        .route(
            "/api/tts/avatars/{avatarId}/refs",
            get(catalog::get_avatar_refs),
        )
        .route(
            "/api/tts/avatars/{avatarId}/references",
            post(catalog::add_reference),
        )
        .route(
            "/api/tts/avatars/{avatarId}/references/{refId}",
            delete(catalog::delete_reference),
        )
        .route("/api/tts/info", get(catalog::info))
        .route("/api/tts/status", get(catalog::status))
        .route("/api/tts/emotions", get(catalog::emotions))
        .route(
            "/api/tts/config",
            get(catalog::get_config).post(catalog::update_config),
        )
        .route("/api/tts/config/reset", post(catalog::reset_config))
        .route("/api/tts/reload", post(catalog::reload))
        // Filesystem helpers used by the WebUI
        .route("/api/tts/fs/avatars", get(fs::list_avatar_directories))
        .route(
            "/api/tts/fs/avatars/{avatarId}/references",
            get(fs::list_reference_files),
        )
        .route("/api/tts/fs/browse", get(fs::browse))
        .route("/api/tts/fs/copy-file", post(fs::copy_file))
        .route("/api/tts/fs/open-folder", post(fs::open_folder))
        // Python converter subprocess wrapper (not a Rust converter)
        .route("/api/tts/converter/status", get(converter::status))
        .route("/api/tts/converter/run", get(converter::run))
        .with_state(state);

    let router = match web_root {
        Some(root) if root.is_dir() => {
            api.fallback_service(ServeDir::new(root).append_index_html_on_directories(true))
        }
        _ => api,
    };

    router.layer(middleware::from_fn(log_requests))
}

async fn log_requests(request: Request, next: Next) -> Response {
    let method = request.method().clone();
    let path = request.uri().path().to_string();
    let started = Instant::now();
    let response = next.run(request).await;
    let status = response.status();
    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
    if status == StatusCode::INTERNAL_SERVER_ERROR {
        tracing::error!(%method, %path, status = status.as_u16(), elapsed_ms, "request failed");
    } else {
        tracing::info!(%method, %path, status = status.as_u16(), elapsed_ms, "request completed");
    }
    response
}
