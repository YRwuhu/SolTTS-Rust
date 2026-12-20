//! ONNX Runtime session management, model metadata validation, and execution
//! provider selection / fallback.
//!
//! The crate uses the `ort` Rust bindings (rc.15) in dynamic-loading mode. The
//! runtime library is resolved from (in order):
//!
//! 1. an explicit `[OrtRuntimeConfig]` path,
//! 2. the `SOLTTS_ORT_DYLIB` environment variable,
//! 3. the `ORT_DYLIB_PATH` environment variable,
//! 4. `onnxruntime.dll` / `libonnxruntime.so` / `libonnxruntime.dylib` next to
//!    the current executable,
//! 5. sibling artifacts in this repository (`artifacts/experience_publish_*`,
//!    `artifacts/package_sync_selfcontained`, `SolTTS.Core/third_party`).
//!
//! Built-in ONNX Runtime providers are compiled in through `ort` features:
//! `coreml` (macOS) and `directml` (Windows). Both are optional and never
//! required. The `ggml` plugin EP (`onnxruntime_ggml.dll` / `.so` / `.dylib`)
//! is loaded dynamically through ORT's plugin API when a library path exists.
//! Every GPU/accelerator attempt falls back to the CPU provider with a logged
//! reason; CPU is always the runnable baseline.

use std::collections::HashMap;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use ort::environment::Environment;
use ort::session::builder::{AutoDevicePolicy, GraphOptimizationLevel, SessionBuilder};
use ort::session::Session;
use ort::value::{Outlet, TensorElementType, ValueType};
use soltts_contract::{Config, TtsError};

/// Provider selected for a model session.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProviderKind {
    Cpu,
    GgmlPlugin {
        device: String,
        library: PathBuf,
    },
    #[cfg(feature = "coreml")]
    CoreMl {
        compute_units: String,
    },
    #[cfg(feature = "directml")]
    DirectMl {
        device_id: i32,
    },
}

impl fmt::Display for ProviderKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cpu => f.write_str("CPUExecutionProvider"),
            Self::GgmlPlugin { device, .. } => write!(f, "ggml plugin EP (device={device})"),
            #[cfg(feature = "coreml")]
            Self::CoreMl { compute_units } => write!(f, "CoreML (compute_units={compute_units})"),
            #[cfg(feature = "directml")]
            Self::DirectMl { device_id } => write!(f, "DirectML (device_id={device_id})"),
        }
    }
}

/// Configuration for ONNX Runtime initialization.
#[derive(Debug, Clone)]
pub struct OrtRuntimeConfig {
    /// Explicit path to the ONNX Runtime dynamic library. When `None`, the
    /// discovery order documented on the module is used.
    pub dylib_path: Option<PathBuf>,
    /// Explicit path to the ggml plugin EP library. When `None`,
    /// `SOLTTS_GGML_LIBRARY` and files next to the executable / repository
    /// artifacts are searched.
    pub ggml_library: Option<PathBuf>,
    /// Enable the directml provider (Windows, `directml` feature) when
    /// configured by the host. The C# reference only exposes CoreML.
    pub enable_directml: bool,
    /// DirectML adapter id (0 = default adapter).
    pub directml_device_id: i32,
    /// Minimum log level for ORT (`0` verbose .. `4` fatal). `3` (error) is
    /// used by default to keep test output clean.
    pub log_level: i32,
}

impl Default for OrtRuntimeConfig {
    fn default() -> Self {
        Self {
            dylib_path: None,
            ggml_library: None,
            enable_directml: false,
            directml_device_id: 0,
            log_level: 3,
        }
    }
}

/// Process-wide ONNX Runtime state: loaded environment and ggml registration.
pub struct OrtRuntime {
    env: Environment,
    library_path: PathBuf,
    ggml: Mutex<GgmlState>,
}

/// Diagnostics for the ggml plugin execution provider.
#[derive(Debug, Clone)]
pub struct GgmlState {
    /// Whether the plugin library registered successfully.
    pub registered: bool,
    /// Whether the plugin reported at least one usable device.
    pub available: bool,
    /// Path of the loaded plugin library, when found.
    pub library: Option<PathBuf>,
    /// Reason the plugin is unavailable (missing library, registration error,
    /// or no devices).
    pub reason: Option<String>,
}

static GLOBAL_RUNTIME: OnceLock<Arc<OrtRuntime>> = OnceLock::new();
static GLOBAL_LOCK: Mutex<()> = Mutex::new(());

/// A created ONNX session together with diagnostics about the provider used.
pub struct LoadedSession {
    pub session: Session,
    pub provider: ProviderKind,
    pub fallbacks: Vec<String>,
    pub model_path: PathBuf,
}

/// Model tensor metadata extracted from a session for validation and error
/// diagnostics.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorMeta {
    pub name: String,
    pub dtype: Option<TensorElementType>,
    pub shape: Vec<i64>,
}

impl TensorMeta {
    pub fn from_outlet(o: &Outlet) -> Self {
        let (dtype, shape) = match o.dtype() {
            ValueType::Tensor { ty, shape, .. } => (Some(*ty), shape.iter().copied().collect()),
            _ => (None, Vec::new()),
        };
        Self {
            name: o.name().to_string(),
            dtype,
            shape,
        }
    }
}

impl fmt::Display for TensorMeta {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.name)?;
        if let Some(dt) = self.dtype {
            write!(f, ": {dt}")?;
        }
        write!(f, "{:?}", self.shape)
    }
}

/// Validate the public ONNX interface of a loaded session against expected
/// input/output metadata. A mismatch is reported with the complete actual and
/// expected signatures so resource problems are easy to diagnose.
pub fn validate_signature(
    model: &str,
    path: &Path,
    session: &Session,
    expected_inputs: &[&str],
    expected_outputs: &[&str],
) -> Result<(), TtsError> {
    let actual_inputs: Vec<TensorMeta> = session
        .inputs()
        .iter()
        .map(TensorMeta::from_outlet)
        .collect();
    let actual_outputs: Vec<TensorMeta> = session
        .outputs()
        .iter()
        .map(TensorMeta::from_outlet)
        .collect();

    let missing_in: Vec<&str> = expected_inputs
        .iter()
        .copied()
        .filter(|name| !session.inputs().iter().any(|i| i.name() == *name))
        .collect();
    let missing_out: Vec<&str> = expected_outputs
        .iter()
        .copied()
        .filter(|name| !session.outputs().iter().any(|o| o.name() == *name))
        .collect();

    if !missing_in.is_empty() || !missing_out.is_empty() {
        let mut msg = String::new();
        if !missing_in.is_empty() {
            msg.push_str(&format!("missing inputs {missing_in:?}; "));
        }
        if !missing_out.is_empty() {
            msg.push_str(&format!("missing outputs {missing_out:?}; "));
        }
        msg.push_str(&format!(
            "actual inputs [{}], outputs [{}]",
            actual_inputs
                .iter()
                .map(|m| m.to_string())
                .collect::<Vec<_>>()
                .join(", "),
            actual_outputs
                .iter()
                .map(|m| m.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        ));
        return Err(TtsError::model_load(
            model,
            format!("invalid model interface in '{}': {msg}", path.display()),
        ));
    }
    Ok(())
}

/// Check a tensor's actual runtime shape against the expected signature
/// (dynamic dimensions encoded as `None`).
pub fn check_shape(
    context: &str,
    actual: &[i64],
    expected: &[Option<i64>],
) -> Result<(), TtsError> {
    let shape_matches = actual.len() == expected.len()
        && actual
            .iter()
            .zip(expected.iter())
            .all(|(a, e)| e.is_none_or(|e| e == *a));
    if shape_matches {
        Ok(())
    } else {
        let expected_desc: Vec<String> = expected
            .iter()
            .map(|d| d.map(|v| v.to_string()).unwrap_or_else(|| "*".to_string()))
            .collect();
        Err(TtsError::inference(format!(
            "{context}: expected output shape {:?}, got {:?}",
            expected_desc, actual
        )))
    }
}

fn platform_dylib_name() -> &'static str {
    if cfg!(target_os = "windows") {
        "onnxruntime.dll"
    } else if cfg!(target_os = "macos") {
        "libonnxruntime.dylib"
    } else {
        "libonnxruntime.so"
    }
}

fn platform_ggml_name() -> &'static str {
    if cfg!(target_os = "windows") {
        "onnxruntime_ggml.dll"
    } else if cfg!(target_os = "macos") {
        "libonnxruntime_ggml.dylib"
    } else {
        "libonnxruntime_ggml.so"
    }
}

/// Candidate root directories around the current executable and source tree
/// that may contain shipped ONNX Runtime / plugin binaries.
fn candidate_roots() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        let mut dir = exe.parent();
        for _ in 0..5 {
            if let Some(d) = dir {
                roots.push(d.to_path_buf());
                dir = d.parent();
            } else {
                break;
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        roots.push(cwd.clone());
        roots.push(cwd.join("artifacts"));
        roots.push(cwd.join("SolTTS.Core").join("third_party"));
    }
    roots.push(PathBuf::from(env!("CARGO_MANIFEST_DIR")));
    roots.push(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join(".."),
    );
    roots
}

fn find_in_artifacts(name: &str) -> Option<PathBuf> {
    let mut roots = candidate_roots();
    roots.sort();
    roots.dedup();
    let mut artifact_dirs: Vec<PathBuf> = Vec::new();
    for root in &roots {
        let artifacts = root.join("artifacts");
        if let Ok(entries) = std::fs::read_dir(&artifacts) {
            for entry in entries.flatten() {
                let p = entry.path();
                if p.is_dir() {
                    artifact_dirs.push(p);
                }
            }
        }
        let third_party = root.join("SolTTS.Core").join("third_party");
        if third_party.is_dir() {
            artifact_dirs.push(third_party);
        }
    }
    artifact_dirs.sort();
    for dir in artifact_dirs {
        let candidate = dir.join(name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

/// Discover the ONNX Runtime dynamic library path.
pub fn resolve_ort_library(explicit: Option<&Path>) -> Result<PathBuf, TtsError> {
    if let Some(path) = explicit {
        if path.is_file() {
            return Ok(path.to_path_buf());
        }
        return Err(TtsError::model_load(
            "onnxruntime",
            format!(
                "ONNX Runtime library not found at configured path '{}'",
                path.display()
            ),
        ));
    }
    for var in ["SOLTTS_ORT_DYLIB", "ORT_DYLIB_PATH"] {
        if let Ok(value) = std::env::var(var) {
            if !value.trim().is_empty() {
                let path = PathBuf::from(&value);
                if path.is_file() {
                    return Ok(path);
                }
                return Err(TtsError::model_load(
                    "onnxruntime",
                    format!("{var}='{value}' does not point to an existing ONNX Runtime library"),
                ));
            }
        }
    }
    let name = platform_dylib_name();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            for candidate in [
                dir.join(name),
                dir.join("runtimes")
                    .join("win-x64")
                    .join("native")
                    .join(name),
                dir.join("runtimes")
                    .join("linux-x64")
                    .join("native")
                    .join(name),
                dir.join("runtimes")
                    .join("osx-x64")
                    .join("native")
                    .join(name),
            ] {
                if candidate.is_file() {
                    return Ok(candidate);
                }
            }
        }
    }
    if let Some(found) = find_in_artifacts(name) {
        return Ok(found);
    }
    Err(TtsError::model_load(
        "onnxruntime",
        format!(
            "ONNX Runtime library '{name}' not found. Set SOLTTS_ORT_DYLIB or ORT_DYLIB_PATH, \
             place '{name}' next to the executable, or install it under artifacts/."
        ),
    ))
}

/// Discover the ggml plugin execution-provider library path.
pub fn resolve_ggml_library(explicit: Option<&Path>) -> Option<PathBuf> {
    if let Some(path) = explicit {
        if path.is_file() {
            return Some(path.to_path_buf());
        }
        return None;
    }
    if let Ok(value) = std::env::var("SOLTTS_GGML_LIBRARY") {
        if !value.trim().is_empty() {
            let p = PathBuf::from(value);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    let name = platform_ggml_name();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let candidate = dir.join(name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    find_in_artifacts(name)
}

impl OrtRuntime {
    /// Initialize (or reuse) the process-wide ONNX Runtime environment.
    pub fn global(cfg: &OrtRuntimeConfig) -> Result<Arc<Self>, TtsError> {
        let _guard = GLOBAL_LOCK
            .lock()
            .map_err(|_| TtsError::inference("ONNX Runtime initialization lock poisoned"))?;
        if let Some(existing) = GLOBAL_RUNTIME.get() {
            return Ok(existing.clone());
        }
        let rt = Arc::new(Self::create(cfg)?);
        let _ = GLOBAL_RUNTIME.set(rt.clone());
        Ok(rt)
    }

    fn create(cfg: &OrtRuntimeConfig) -> Result<Self, TtsError> {
        let path = resolve_ort_library(cfg.dylib_path.as_deref())?;
        let builder = ort::init_from(&path).map_err(|e| {
            TtsError::model_load(
                "onnxruntime",
                format!(
                    "failed to load ONNX Runtime dynamic library '{}': {e}",
                    path.display()
                ),
            )
        })?;
        let env = builder.with_telemetry(false).build().map_err(|e| {
            TtsError::model_load(
                "onnxruntime",
                format!(
                    "failed to create ONNX Runtime environment using '{}': {e}",
                    path.display()
                ),
            )
        })?;
        // Keep ORT quiet unless the caller explicitly asks for verbose logging.
        let level = match cfg.log_level {
            0 => ort::logging::LogLevel::Verbose,
            1 => ort::logging::LogLevel::Info,
            2 => ort::logging::LogLevel::Warning,
            3 => ort::logging::LogLevel::Error,
            _ => ort::logging::LogLevel::Fatal,
        };
        env.set_log_level(level);

        Ok(Self {
            env,
            library_path: path,
            ggml: Mutex::new(GgmlState {
                registered: false,
                available: false,
                library: None,
                reason: None,
            }),
        })
    }

    pub fn environment(&self) -> &Environment {
        &self.env
    }

    /// Path of the ONNX Runtime dynamic library loaded by this process.
    pub fn ort_library_path(&self) -> &Path {
        &self.library_path
    }

    fn try_register_ggml(&self, explicit: Option<&Path>) -> GgmlState {
        let mut state = self.ggml.lock().map(|g| g.clone()).unwrap_or(GgmlState {
            registered: false,
            available: false,
            library: None,
            reason: Some("ggml state lock poisoned".to_string()),
        });
        if state.registered {
            return state;
        }
        let Some(lib) = resolve_ggml_library(explicit) else {
            state.reason = Some(
                "ggml plugin library not found (set SOLTTS_GGML_LIBRARY or place \
                 onnxruntime_ggml.dll/.so/.dylib next to the executable)"
                    .to_string(),
            );
            if let Ok(mut guard) = self.ggml.lock() {
                *guard = state.clone();
            }
            return state;
        };
        match self.env.register_ep_library("ggml", &lib) {
            Ok(()) => {
                let has_device = self.env.devices().any(|d| {
                    d.ep()
                        .map(|e| e.eq_ignore_ascii_case("ggml"))
                        .unwrap_or(false)
                });
                if has_device {
                    state.registered = true;
                    state.available = true;
                    state.library = Some(lib);
                    state.reason = None;
                } else {
                    state.registered = true;
                    state.available = false;
                    state.library = Some(lib);
                    state.reason = Some(
                        "ggml plugin registered but reported no devices (missing Vulkan/Metal runtime?)"
                            .to_string(),
                    );
                }
            }
            Err(e) => {
                state.reason = Some(format!(
                    "failed to register ggml plugin '{}': {e}",
                    lib.display()
                ));
            }
        }
        if let Ok(mut guard) = self.ggml.lock() {
            *guard = state.clone();
        }
        state
    }

    /// Current ggml plugin availability diagnostics.
    pub fn ggml_status(&self, cfg: &OrtRuntimeConfig) -> GgmlState {
        let state = self.try_register_ggml(cfg.ggml_library.as_deref());
        state
    }

    fn build_builder(
        &self,
        config: &Config,
        provider: &ProviderKind,
    ) -> Result<SessionBuilder, String> {
        let mut builder = Session::builder(&self.env)
            .map_err(|e| format!("session builder: {e}"))?
            // ort's default auto-device policy (MaxEfficiency) would register
            // any EP available in the environment (including the ggml plugin
            // or CoreML on macOS) into every session. Force explicit EP
            // selection so CPU sessions stay on CPU and accelerators are only
            // attached when this crate requests them.
            .with_auto_device(AutoDevicePolicy::PreferCPU)
            .map_err(|e| format!("failed to set CPU auto-device policy: {e}"))?;
        if config.intra_op_num_threads > 0 {
            builder = match builder.with_intra_threads(config.intra_op_num_threads as usize) {
                Ok(b) => b,
                Err(e) => {
                    return Err(format!(
                        "failed to set IntraOpNumThreads={}: {e}",
                        config.intra_op_num_threads
                    ))
                }
            };
        }
        if config.inter_op_num_threads > 0 {
            builder = match builder.with_inter_threads(config.inter_op_num_threads as usize) {
                Ok(b) => b,
                Err(e) => {
                    return Err(format!(
                        "failed to set InterOpNumThreads={}: {e}",
                        config.inter_op_num_threads
                    ))
                }
            };
        } else if config.inter_op_num_threads == 0 {
            // Match the .NET reference: 0 leaves ORT's default; do not set.
        }
        let opt = match config.graph_optimization_level {
            0 => GraphOptimizationLevel::Disable,
            1 => GraphOptimizationLevel::Level1,
            _ => GraphOptimizationLevel::All,
        };
        builder = builder
            .with_optimization_level(opt)
            .map_err(|e| format!("failed to set graph optimization level: {e}"))?;
        builder = builder
            .with_parallel_execution(config.parallel_execution)
            .map_err(|e| format!("failed to set parallel execution mode: {e}"))?;
        builder = builder
            .with_memory_pattern(true)
            .map_err(|e| format!("failed to enable memory pattern: {e}"))?;
        let spin = if cfg!(target_os = "macos") {
            true
        } else {
            config.intra_op_allow_spinning
        };
        builder = builder
            .with_config_entry(
                "session.intra_op.allow_spinning",
                if spin { "1" } else { "0" },
            )
            .map_err(|e| format!("failed to set intra_op allow_spinning: {e}"))?;

        match provider {
            ProviderKind::Cpu => Ok(builder),
            ProviderKind::GgmlPlugin { device, .. } => {
                let devices: Vec<_> = self
                    .env
                    .devices()
                    .filter(|d| {
                        d.ep()
                            .map(|e| e.eq_ignore_ascii_case("ggml"))
                            .unwrap_or(false)
                    })
                    .collect();
                if devices.is_empty() {
                    return Err("ggml plugin reported no devices".to_string());
                }
                let options = vec![
                    ("ggml.device".to_string(), device.clone()),
                    ("ggml.gpu_min_weight_mb".to_string(), "0".to_string()),
                ];
                let b = builder
                    .with_devices(devices, Some(&options))
                    .map_err(|e| format!("failed to attach ggml EP: {e}"))?;
                Ok(b)
            }
            #[cfg(feature = "coreml")]
            ProviderKind::CoreMl { compute_units } => {
                use ort::ep::coreml::{ComputeUnits, ModelFormat};
                use ort::ep::CoreML;
                let units = match compute_units.as_str() {
                    "ANEOnly" | "CPUAndNeuralEngine" => ComputeUnits::CPUAndNeuralEngine,
                    "CPUOnly" => ComputeUnits::CPUOnly,
                    _ => ComputeUnits::All,
                };
                let ep = CoreML::default()
                    .with_subgraphs((config.coreml_flags & 0x2) != 0)
                    .with_compute_units(units)
                    .with_model_format(if (config.coreml_flags & 0x10) != 0 {
                        ModelFormat::MLProgram
                    } else {
                        ModelFormat::NeuralNetwork
                    })
                    .with_static_input_shapes((config.coreml_flags & 0x8) != 0)
                    .build()
                    .error_on_failure();
                let b = builder
                    .with_execution_providers([ep])
                    .map_err(|e| format!("failed to attach CoreML EP: {e}"))?;
                Ok(b)
            }
            #[cfg(feature = "directml")]
            ProviderKind::DirectMl { device_id } => {
                use ort::ep::DirectML;
                let ep = DirectML::default()
                    .with_device_id(*device_id)
                    .build()
                    .error_on_failure();
                let b = builder
                    .with_execution_providers([ep])
                    .map_err(|e| format!("failed to attach DirectML EP: {e}"))?;
                Ok(b)
            }
        }
    }

    fn commit(
        &self,
        config: &Config,
        path: &Path,
        provider: ProviderKind,
        fallbacks: &mut Vec<String>,
    ) -> Result<Session, TtsError> {
        let mut builder = match self.build_builder(config, &provider) {
            Ok(b) => b,
            Err(msg) => {
                fallbacks.push(format!("{provider} session options failed: {msg}"));
                if provider == ProviderKind::Cpu {
                    return Err(TtsError::model_load(
                        "onnxruntime",
                        format!("failed to configure CPU session: {msg}"),
                    ));
                }
                let cpu = ProviderKind::Cpu;
                return self.commit(config, path, cpu, fallbacks);
            }
        };
        match builder.commit_from_file(path) {
            Ok(session) => Ok(session),
            Err(e) => {
                fallbacks.push(format!(
                    "{provider} failed to load '{}': {e}",
                    path.display()
                ));
                if provider == ProviderKind::Cpu {
                    Err(TtsError::model_load(
                        "onnxruntime",
                        format!("failed to load model '{}': {e}", path.display()),
                    ))
                } else {
                    let cpu = ProviderKind::Cpu;
                    self.commit(config, path, cpu, fallbacks)
                }
            }
        }
    }

    /// Load a model on the CPU baseline provider.
    pub fn load_cpu(&self, config: &Config, path: &Path) -> Result<LoadedSession, TtsError> {
        if !path.is_file() {
            return Err(TtsError::model_load(
                "onnx",
                format!("model file not found: '{}'", path.display()),
            ));
        }
        let mut fallbacks = Vec::new();
        let session = self.commit(config, path, ProviderKind::Cpu, &mut fallbacks)?;
        Ok(LoadedSession {
            session,
            provider: ProviderKind::Cpu,
            fallbacks,
            model_path: path.to_path_buf(),
        })
    }

    /// Load a model preferring CoreML (when feature-enabled, on macOS, and
    /// enabled by `config.use_coreml`), falling back to CPU with a logged reason.
    pub fn load_with_coreml_fallback(
        &self,
        config: &Config,
        path: &Path,
    ) -> Result<LoadedSession, TtsError> {
        #[cfg(feature = "coreml")]
        {
            if cfg!(target_os = "macos") && config.use_coreml && path.is_file() {
                let compute_units = if (config.coreml_flags & 0x4) != 0 {
                    "ANEOnly".to_string()
                } else {
                    "ALL".to_string()
                };
                let mut fallbacks = Vec::new();
                let provider = ProviderKind::CoreMl { compute_units };
                match self.commit(config, path, provider.clone(), &mut fallbacks) {
                    Ok(session) => {
                        return Ok(LoadedSession {
                            session,
                            provider,
                            fallbacks,
                            model_path: path.to_path_buf(),
                        })
                    }
                    Err(e) => {
                        // `commit` already falls back internally; reaching here
                        // means even CPU failed.
                        return Err(e);
                    }
                }
            }
        }
        let _ = (config, path);
        self.load_cpu(config, path)
    }

    /// Load a model with optional DirectML (`directml` feature, Windows) when
    /// the caller enables it; otherwise CPU with CoreML fallback behavior.
    pub fn load_default(
        &self,
        config: &Config,
        path: &Path,
        ort_cfg: &OrtRuntimeConfig,
    ) -> Result<LoadedSession, TtsError> {
        #[cfg(feature = "directml")]
        {
            if cfg!(target_os = "windows") && ort_cfg.enable_directml && path.is_file() {
                let mut fallbacks = Vec::new();
                let provider = ProviderKind::DirectMl {
                    device_id: ort_cfg.directml_device_id,
                };
                let session = self.commit(config, path, provider.clone(), &mut fallbacks)?;
                return Ok(LoadedSession {
                    session,
                    provider,
                    fallbacks,
                    model_path: path.to_path_buf(),
                });
            }
        }
        let _ = ort_cfg;
        self.load_with_coreml_fallback(config, path)
    }

    /// Load the VITS vocoder. Tries the ggml plugin EP first when
    /// `config.use_vocoder_ggml` is set, then falls back to the default
    /// (CoreML/CPU) path. Every fallback reason is recorded and logged.
    pub fn load_vocoder_with_fallback(
        &self,
        config: &Config,
        path: &Path,
        ort_cfg: &OrtRuntimeConfig,
    ) -> Result<LoadedSession, TtsError> {
        let mut fallbacks = Vec::new();
        if config.use_vocoder_ggml {
            #[cfg(feature = "ggml")]
            {
                let ggml = self.try_register_ggml(ort_cfg.ggml_library.as_deref());
                if ggml.available {
                    if let Some(lib) = ggml.library.clone() {
                        let provider = ProviderKind::GgmlPlugin {
                            device: "gpu".to_string(),
                            library: lib,
                        };
                        match self.commit(config, path, provider.clone(), &mut fallbacks) {
                            Ok(session) => {
                                for msg in &fallbacks {
                                    log_warn(&format!("[Hybrid mode] {msg}"));
                                }
                                return Ok(LoadedSession {
                                    session,
                                    provider,
                                    fallbacks,
                                    model_path: path.to_path_buf(),
                                });
                            }
                            Err(e) => {
                                return Err(e);
                            }
                        }
                    }
                } else if let Some(reason) = ggml.reason {
                    fallbacks.push(format!("ggml EP unavailable: {reason}"));
                }
            }
            #[cfg(not(feature = "ggml"))]
            {
                fallbacks.push("ggml feature is disabled at compile time".to_string());
            }
        }
        let loaded = self.load_default(config, path, ort_cfg)?;
        fallbacks.extend(loaded.fallbacks);
        for msg in &fallbacks {
            log_warn(&format!("[Vocoder] falling back to CPU: {msg}"));
        }
        Ok(LoadedSession {
            session: loaded.session,
            provider: loaded.provider,
            fallbacks,
            model_path: loaded.model_path,
        })
    }
}

/// Log a runtime warning to stderr with the crate prefix.
pub fn log_warn(message: &str) {
    eprintln!("[soltts-runtime] {message}");
}

/// A session guarded by a mutex, because `ort::Session::run` requires `&mut self`.
pub struct LockedSession {
    inner: Mutex<Session>,
    provider: ProviderKind,
    model_path: PathBuf,
    fallbacks: Vec<String>,
}

impl LockedSession {
    pub fn new(loaded: LoadedSession) -> Self {
        Self {
            inner: Mutex::new(loaded.session),
            provider: loaded.provider,
            model_path: loaded.model_path,
            fallbacks: loaded.fallbacks,
        }
    }

    pub fn provider(&self) -> &ProviderKind {
        &self.provider
    }

    pub fn model_path(&self) -> &Path {
        &self.model_path
    }

    pub fn fallbacks(&self) -> &[String] {
        &self.fallbacks
    }

    pub fn with_session<T>(
        &self,
        f: impl FnOnce(&mut Session) -> Result<T, TtsError>,
    ) -> Result<T, TtsError> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| TtsError::inference("ONNX session lock poisoned"))?;
        f(&mut guard)
    }

    pub fn input_metas(&self) -> Vec<TensorMeta> {
        self.with_session(|s| Ok(s.inputs().iter().map(TensorMeta::from_outlet).collect()))
            .unwrap_or_default()
    }

    pub fn output_metas(&self) -> Vec<TensorMeta> {
        self.with_session(|s| Ok(s.outputs().iter().map(TensorMeta::from_outlet).collect()))
            .unwrap_or_default()
    }
}

/// Map an `ort::Error` to a `TtsError::inference` with phase context.
pub fn ort_infer_err(context: &str, err: impl fmt::Display) -> TtsError {
    TtsError::inference(format!("{context}: ONNX Runtime error: {err}"))
}

/// Helper to build a tensor from owned data with an explicit shape.
pub fn tensor_f32(
    data: Vec<f32>,
    shape: impl Into<ort::value::Shape>,
) -> Result<ort::value::Tensor<f32>, TtsError> {
    ort::value::Tensor::from_array((shape.into(), data))
        .map_err(|e| ort_infer_err("create float tensor", e))
}

/// Borrow a float slice as a zero-copy tensor for a session run. Used for
/// the large KV cache inputs, which must not be cloned on every decode step.
pub fn tensor_f32_view<'a>(
    data: &'a [f32],
    shape: impl Into<ort::value::Shape>,
) -> Result<ort::value::TensorRef<'a, f32>, TtsError> {
    ort::value::TensorRef::from_array_view((shape.into(), data))
        .map_err(|e| ort_infer_err("create float tensor view", e))
}

/// Borrow an int64 slice as a zero-copy tensor for a session run.
pub fn tensor_i64_view<'a>(
    data: &'a [i64],
    shape: impl Into<ort::value::Shape>,
) -> Result<ort::value::TensorRef<'a, i64>, TtsError> {
    ort::value::TensorRef::from_array_view((shape.into(), data))
        .map_err(|e| ort_infer_err("create int64 tensor view", e))
}

pub fn tensor_i64(
    data: Vec<i64>,
    shape: impl Into<ort::value::Shape>,
) -> Result<ort::value::Tensor<i64>, TtsError> {
    ort::value::Tensor::from_array((shape.into(), data))
        .map_err(|e| ort_infer_err("create int64 tensor", e))
}

pub fn tensor_bool(
    data: Vec<bool>,
    shape: impl Into<ort::value::Shape>,
) -> Result<ort::value::Tensor<bool>, TtsError> {
    ort::value::Tensor::from_array((shape.into(), data))
        .map_err(|e| ort_infer_err("create bool tensor", e))
}

/// Build a rank-0 int64 tensor. ONNX graphs export scalar loop controls with
/// an empty shape; passing `[0usize]` creates a zero-length vector instead.
pub fn tensor_i64_scalar(value: i64) -> Result<ort::value::Tensor<i64>, TtsError> {
    ort::value::Tensor::from_array(((), vec![value]))
        .map_err(|e| ort_infer_err("create scalar int64 tensor", e))
}

/// Borrow a scalar int64 value as a rank-0 tensor for a session run.
pub fn tensor_i64_scalar_view(value: &i64) -> Result<ort::value::TensorRef<'_, i64>, TtsError> {
    ort::value::TensorRef::from_array_view(((), std::slice::from_ref(value)))
        .map_err(|e| ort_infer_err("create scalar int64 tensor view", e))
}

/// Build a rank-0 bool tensor (used by the loop decoder condition input).
pub fn tensor_bool_scalar(value: bool) -> Result<ort::value::Tensor<bool>, TtsError> {
    ort::value::Tensor::from_array(((), vec![value]))
        .map_err(|e| ort_infer_err("create scalar bool tensor", e))
}

/// Convenience map for named session inputs.
pub type NamedInputs<'a> = HashMap<&'a str, ort::session::SessionInputValue<'a>>;
