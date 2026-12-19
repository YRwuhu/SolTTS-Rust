//! Unified error type for all SolTTS Rust crates.
//!
//! Every fallible contract API returns [`TtsError`]. Variants are deliberately
//! coarse so that callers (CLI, HTTP, engine pool) can map them to user-facing
//! behavior and status codes without string matching.

use std::io;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Coarse classification of a [`TtsError`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TtsErrorKind {
    /// Configuration parsing or configuration validation failed.
    Config,
    /// A required model, dictionary, reference audio, avatar, or other resource is missing.
    ResourceMissing,
    /// A model/vocoder/ONNX resource exists but failed to load or initialize.
    ModelLoad,
    /// Request input failed validation (empty text, bad emotion, out-of-range option, ...).
    Validation,
    /// Synthesis or streaming inference failed.
    Inference,
    /// Underlying filesystem / OS I/O error.
    Io,
    /// Operation was cancelled by the caller.
    Cancelled,
}

/// Serialisable error envelope for IPC / HTTP error bodies.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ErrorEnvelope {
    pub kind: TtsErrorKind,
    pub message: String,
}

/// Unified error type shared by SolTTS crates.
#[derive(Debug, Error)]
pub enum TtsError {
    /// Invalid configuration file or configuration value.
    #[error("configuration error: {0}")]
    Config(String),

    /// A required resource (resource file, dictionary, avatar, reference audio, emotion vector, ...)
    /// was not found.
    #[error("missing resource '{resource}' (path: {path:?})")]
    ResourceMissing {
        resource: String,
        path: Option<PathBuf>,
    },

    /// A model file could not be loaded or initialized (for example ONNX Runtime session creation).
    #[error("failed to load model '{model}': {message}")]
    ModelLoad { model: String, message: String },

    /// Invalid user input (empty text, unknown emotion, out-of-range alpha, ...).
    #[error("invalid input: {0}")]
    Validation(String),

    /// Inference/generation failure that is not a model load error.
    #[error("inference failed: {0}")]
    Inference(String),

    /// Filesystem or OS I/O failure.
    #[error("I/O error{}: {source}", .path.as_ref().map(|p| format!(" at {}", p.display())).unwrap_or_default())]
    Io {
        path: Option<PathBuf>,
        #[source]
        source: io::Error,
    },

    /// The caller cancelled the operation via [`crate::CancellationToken`] or dropped the stream.
    #[error("operation cancelled")]
    Cancelled,
}

impl TtsError {
    pub fn config(message: impl Into<String>) -> Self {
        Self::Config(message.into())
    }

    pub fn resource_missing(resource: impl Into<String>, path: Option<impl AsRef<Path>>) -> Self {
        Self::ResourceMissing {
            resource: resource.into(),
            path: path.map(|p| p.as_ref().to_path_buf()),
        }
    }

    pub fn model_load(model: impl Into<String>, message: impl Into<String>) -> Self {
        Self::ModelLoad {
            model: model.into(),
            message: message.into(),
        }
    }

    pub fn validation(message: impl Into<String>) -> Self {
        Self::Validation(message.into())
    }

    pub fn inference(message: impl Into<String>) -> Self {
        Self::Inference(message.into())
    }

    pub fn io(source: io::Error) -> Self {
        Self::Io { path: None, source }
    }

    pub fn io_at(path: impl AsRef<Path>, source: io::Error) -> Self {
        Self::Io {
            path: Some(path.as_ref().to_path_buf()),
            source,
        }
    }

    /// Coarse error class for callers that need to branch on error category.
    pub fn kind(&self) -> TtsErrorKind {
        match self {
            Self::Config(_) => TtsErrorKind::Config,
            Self::ResourceMissing { .. } => TtsErrorKind::ResourceMissing,
            Self::ModelLoad { .. } => TtsErrorKind::ModelLoad,
            Self::Validation(_) => TtsErrorKind::Validation,
            Self::Inference(_) => TtsErrorKind::Inference,
            Self::Io { .. } => TtsErrorKind::Io,
            Self::Cancelled => TtsErrorKind::Cancelled,
        }
    }

    pub fn is_cancelled(&self) -> bool {
        matches!(self, Self::Cancelled)
    }

    /// Convert to a serialisable envelope (for example for JSON error responses).
    pub fn to_envelope(&self) -> ErrorEnvelope {
        ErrorEnvelope {
            kind: self.kind(),
            message: self.to_string(),
        }
    }
}

impl From<io::Error> for TtsError {
    fn from(source: io::Error) -> Self {
        Self::Io { path: None, source }
    }
}

/// Convenience result alias used throughout the SolTTS Rust workspace.
pub type TtsResultOf<T> = Result<T, TtsError>;
