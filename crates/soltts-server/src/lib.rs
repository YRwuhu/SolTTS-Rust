//! `soltts-server`: asynchronous Rust HTTP host for the SolTTS API and WebUI.
//!
//! Inference is driven through the contract [`soltts_contract::TtsEngine`]
//! trait and runtime-backed engine factory. The binary's default factory
//! creates the V1 ONNX runtime engine.

pub mod audio_util;
pub mod engine_state;
pub mod error;
pub mod json_util;
pub mod paths;
pub mod query;
pub mod routes;
pub mod sessions;
pub mod validation;

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use soltts_contract::Config;

pub use engine_state::{
    resolve_startup_config, EngineFactory, Runtime, RuntimeEngineFactory, ServerState,
    UnlinkedEngineFactory,
};

/// Server construction options (all explicit for library/test callers).
#[derive(Debug, Clone)]
pub struct ServerOptions {
    /// Path to the configuration file (YAML/JSON) that may be read and written.
    pub config_path: PathBuf,
    /// Base directory for resolving a relative `ResourcesDir`
    /// (defaults to the config file's parent directory when constructed via
    /// [`ServerOptions::from_config_path`]).
    pub base_dir: PathBuf,
    /// Directory containing the existing WebUI static assets (`index.html`, `js/`, `css/`).
    pub web_root: Option<PathBuf>,
    /// Session manager limits.
    pub max_sessions: usize,
    pub completed_session_ttl: Duration,
    pub stale_session_ttl: Duration,
}

impl ServerOptions {
    pub fn from_config_path(config_path: PathBuf, web_root: Option<PathBuf>) -> Self {
        let config_path = paths::absolute_normalized(&config_path);
        let base_dir = config_path
            .parent()
            .map(|p| p.to_path_buf())
            .unwrap_or_else(|| PathBuf::from("."));
        Self {
            config_path,
            base_dir,
            web_root,
            max_sessions: sessions::DEFAULT_MAX_SESSIONS,
            completed_session_ttl: sessions::DEFAULT_COMPLETED_TTL,
            stale_session_ttl: sessions::DEFAULT_STALE_TTL,
        }
    }
}

/// Build the shared server state and router from a parsed config.
pub async fn build_app(
    options: ServerOptions,
    config: Config,
    factory: Arc<dyn EngineFactory>,
) -> Result<(Arc<ServerState>, Router), soltts_contract::TtsError> {
    let state = ServerState::new_with_sessions(
        options.config_path.clone(),
        options.base_dir.clone(),
        config,
        factory,
        Arc::new(sessions::SessionManager::new(
            options.max_sessions,
            options.completed_session_ttl,
            options.stale_session_ttl,
        )),
    )
    .await?;
    let router = routes::build_router(state.clone(), options.web_root);
    Ok((state, router))
}

/// Spawn the session cleanup loop bound to the provided shutdown future.
pub fn spawn_session_cleanup(
    state: Arc<ServerState>,
    mut shutdown: tokio::sync::watch::Receiver<bool>,
    interval: Duration,
) {
    tokio::spawn(async move {
        let mut ticker = tokio::time::interval(interval);
        loop {
            tokio::select! {
                _ = ticker.tick() => {
                    let removed = state.sessions.cleanup(chrono::Utc::now());
                    if removed > 0 {
                        tracing::debug!(removed, "expired streaming sessions cleaned up");
                    }
                }
                result = shutdown.changed() => {
                    if result.is_err() || *shutdown.borrow() {
                        break;
                    }
                }
            }
        }
    });
}

/// Bind a TCP listener and serve `router` until `shutdown` resolves.
pub async fn serve(
    listener: tokio::net::TcpListener,
    router: Router,
    shutdown: impl std::future::Future<Output = ()> + Send + 'static,
) -> std::io::Result<()> {
    let addr: SocketAddr = listener.local_addr()?;
    tracing::info!(%addr, "SolTTS server listening");
    axum::serve(listener, router)
        .with_graceful_shutdown(shutdown)
        .await
}
