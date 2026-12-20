//! Shared runtime state: active config, loaded engine, reload/apply logic.
//!
//! This crate never implements inference itself; it drives an injected
//! [`TtsEngine`] from `soltts-contract`. The binary's default factory reports
//! that no inference runtime crate is linked until the runtime crate is merged;
//! tests and future hosts inject their own factory.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use async_trait::async_trait;
use soltts_contract::{
    AudioFormat, AudioStream, Avatar, Config, EmotionInfo, ResourcePaths, StreamControl, TtsEngine,
    TtsError, TtsOptions, TtsResult,
};
use soltts_runtime::V1TtsEngine;
use tokio::sync::{Mutex, RwLock};

use crate::sessions::SessionManager;

/// Creates brand-new (unloaded) engines for a configuration. The server calls
/// [`TtsEngine::load`] on the returned value before publishing it.
#[async_trait]
pub trait EngineFactory: Send + Sync {
    async fn create(&self, config: &Config) -> Result<Box<dyn TtsEngine>, TtsError>;
}

/// Default factory that creates the real Rust V1 ONNX inference engine.
#[derive(Debug, Clone, Copy, Default)]
pub struct RuntimeEngineFactory;

#[async_trait]
impl EngineFactory for RuntimeEngineFactory {
    async fn create(&self, _config: &Config) -> Result<Box<dyn TtsEngine>, TtsError> {
        Ok(Box::new(V1TtsEngine::new()))
    }
}

/// Explicit no-inference factory for hosts that need to expose management and
/// WebUI endpoints when model resources are unavailable.
///
/// The production binary uses [`RuntimeEngineFactory`], which fails startup
/// clearly when required model resources are missing.
pub struct UnlinkedEngineFactory;

struct UnlinkedEngine {
    config: std::sync::Mutex<Option<Config>>,
}

#[async_trait]
impl TtsEngine for UnlinkedEngine {
    fn audio_format(&self) -> AudioFormat {
        AudioFormat::DEFAULT
    }

    async fn load(&mut self, config: &Config) -> Result<(), TtsError> {
        *self
            .config
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(config.clone());
        Ok(())
    }

    fn emotion_catalog(&self) -> Option<Vec<EmotionInfo>> {
        None
    }

    fn avatar_catalog(&self) -> Vec<Avatar> {
        self.config
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .as_ref()
            .map(|config| config.avatars.clone())
            .unwrap_or_default()
    }

    async fn synthesize(&self, _text: &str, _options: &TtsOptions) -> Result<TtsResult, TtsError> {
        Err(TtsError::model_load(
            "runtime",
            "no inference runtime crate is linked into soltts-server; inject a soltts-runtime engine factory",
        ))
    }

    fn synthesize_stream<'a>(
        &'a self,
        _text: &'a str,
        _options: &'a TtsOptions,
        _control: StreamControl,
    ) -> Result<AudioStream<'a>, TtsError> {
        Err(TtsError::model_load(
            "runtime",
            "no inference runtime crate is linked into soltts-server; inject a soltts-runtime engine factory",
        ))
    }
}

#[async_trait]
impl EngineFactory for UnlinkedEngineFactory {
    async fn create(&self, _config: &Config) -> Result<Box<dyn TtsEngine>, TtsError> {
        tracing::warn!(
            "no inference runtime crate is linked; synthesis endpoints will return errors until a runtime EngineFactory is injected"
        );
        Ok(Box::new(UnlinkedEngine {
            config: std::sync::Mutex::new(None),
        }))
    }
}

/// One consistent snapshot of config + loaded engine.
pub struct Runtime {
    pub config: Config,
    pub engine: Arc<dyn TtsEngine>,
    pub paths: ResourcePaths,
}

impl Runtime {
    pub fn audio_format(&self) -> AudioFormat {
        let format = self.engine.audio_format();
        if format.validate().is_ok() {
            format
        } else {
            AudioFormat::DEFAULT
        }
    }

    pub fn sample_rate(&self) -> u32 {
        self.audio_format().sample_rate
    }
}

/// Shared application state handed to every route.
pub struct ServerState {
    /// Absolute path of the active configuration file (writable).
    pub config_path: PathBuf,
    /// Directory used to resolve a relative `ResourcesDir` (the config file's
    /// parent directory).
    pub base_dir: PathBuf,
    runtime: RwLock<Arc<Runtime>>,
    factory: Arc<dyn EngineFactory>,
    /// Serializes config file mutations + engine swaps.
    config_lock: Mutex<()>,
    pub sessions: Arc<SessionManager>,
}

impl ServerState {
    /// Build state from an already parsed config. Loads and validates the
    /// initial engine before returning.
    pub async fn new(
        config_path: PathBuf,
        base_dir: PathBuf,
        config: Config,
        factory: Arc<dyn EngineFactory>,
    ) -> Result<Arc<Self>, TtsError> {
        Self::new_with_sessions(
            config_path,
            base_dir,
            config,
            factory,
            Arc::new(SessionManager::default()),
        )
        .await
    }

    /// Build state with a caller-supplied session manager (custom limits).
    pub async fn new_with_sessions(
        config_path: PathBuf,
        base_dir: PathBuf,
        config: Config,
        factory: Arc<dyn EngineFactory>,
        sessions: Arc<SessionManager>,
    ) -> Result<Arc<Self>, TtsError> {
        let runtime = build_runtime(&config, &base_dir, factory.as_ref()).await?;
        Ok(Arc::new(Self {
            config_path,
            base_dir,
            runtime: RwLock::new(Arc::new(runtime)),
            factory,
            config_lock: Mutex::new(()),
            sessions,
        }))
    }

    /// Current immutable config+engine snapshot.
    pub async fn runtime(&self) -> Arc<Runtime> {
        self.runtime.read().await.clone()
    }

    /// Acquire the config mutation lock (save/reload/avatar edits).
    pub async fn lock_config(&self) -> tokio::sync::MutexGuard<'_, ()> {
        self.config_lock.lock().await
    }

    /// Save `config` to the active config path (YAML/JSON by extension).
    pub async fn save_config(&self, config: &Config) -> Result<(), TtsError> {
        let path = self.config_path.clone();
        let config = config.clone();
        tokio::task::spawn_blocking(move || config.save(&path))
            .await
            .map_err(|err| TtsError::inference(format!("config save task failed: {err}")))?
    }

    /// Load the configuration file from disk, replacing the active runtime.
    pub async fn reload_from_disk(&self) -> Result<Arc<Runtime>, TtsError> {
        let _guard = self.lock_config().await;
        let config = load_config_strict(&self.config_path).await?;
        config.validate()?;
        let runtime = self.install_config(config).await?;
        Ok(runtime)
    }

    /// Publish a new configuration while the caller already holds `config_lock`.
    pub async fn apply_config_locked(&self, config: Config) -> Result<Arc<Runtime>, TtsError> {
        self.install_config(config).await
    }

    /// Publish a new configuration (engine is loaded before the swap; on
    /// failure the previous runtime stays active).
    pub async fn apply_config(&self, config: Config) -> Result<Arc<Runtime>, TtsError> {
        let _guard = self.lock_config().await;
        self.install_config(config).await
    }

    /// Must be called with `config_lock` held.
    async fn install_config(&self, config: Config) -> Result<Arc<Runtime>, TtsError> {
        let runtime =
            Arc::new(build_runtime(&config, &self.base_dir, self.factory.as_ref()).await?);
        let mut guard = self.runtime.write().await;
        *guard = runtime.clone();
        Ok(runtime)
    }
}

async fn build_runtime(
    config: &Config,
    base_dir: &Path,
    factory: &dyn EngineFactory,
) -> Result<Runtime, TtsError> {
    let mut engine = factory.create(config).await?;
    engine.load(config).await?;
    let format = engine.audio_format();
    format.validate()?;
    Ok(Runtime {
        config: config.clone(),
        engine: Arc::from(engine),
        paths: config.resolve_paths(base_dir),
    })
}

/// Strict loader used by reload/config endpoints: missing or malformed files
/// are surfaced as errors instead of silently falling back to defaults.
pub async fn load_config_strict(path: &Path) -> Result<Config, TtsError> {
    let path = path.to_path_buf();
    tokio::task::spawn_blocking(move || Config::from_file(&path))
        .await
        .map_err(|err| TtsError::inference(format!("config load task failed: {err}")))?
}

/// Startup loader matching the legacy host: search standard locations when no
/// explicit path is given, create a default file if none exists, and fall back
/// to defaults (with a warning) when an existing file cannot be parsed.
pub fn resolve_startup_config(explicit: Option<&Path>) -> (PathBuf, Config) {
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf))
        .unwrap_or_else(|| PathBuf::from("."));

    if let Some(path) = explicit {
        let abs = crate::paths::absolute_normalized(path);
        if !abs.exists() {
            tracing::warn!(path = %abs.display(), "config file not found; creating default config");
            let default = Config::default();
            if let Some(parent) = abs.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            if let Err(err) = default.save(&abs) {
                tracing::error!(error = %err, "failed to create default config file");
            }
            return (abs, default);
        }
        let config = load_or_default(&abs);
        return (abs, config);
    }

    let candidates = [
        PathBuf::from("config.yaml"),
        PathBuf::from("config.json"),
        exe_dir.join("config.yaml"),
        exe_dir.join("config.json"),
    ];
    for candidate in candidates {
        if candidate.exists() {
            let abs = crate::paths::absolute_normalized(&candidate);
            let config = load_or_default(&abs);
            return (abs, config);
        }
    }
    let abs = crate::paths::absolute_normalized(&exe_dir.join("config.yaml"));
    tracing::warn!(path = %abs.display(), "no config file found; creating default config");
    let default = Config::default();
    if let Some(parent) = abs.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if let Err(err) = default.save(&abs) {
        tracing::error!(error = %err, "failed to create default config file");
    }
    (abs, default)
}

fn load_or_default(path: &Path) -> Config {
    match Config::from_file(path) {
        Ok(config) => config,
        Err(err) => {
            tracing::warn!(path = %path.display(), error = %err, "failed to load config; using defaults");
            Config::default()
        }
    }
}
