//! Error type and process exit codes for the CLI.

use std::fmt;

use soltts_contract::{TtsError, TtsErrorKind};

/// Successful completion.
pub const EXIT_OK: i32 = 0;
/// Engine, model, resource, inference or filesystem failure.
pub const EXIT_RUNTIME: i32 = 1;
/// Invalid command-line usage, configuration or request input.
pub const EXIT_USAGE: i32 = 2;
/// Operation cancelled by the user (Ctrl+C); matches shell convention 128+SIGINT.
pub const EXIT_CANCELLED: i32 = 130;

/// CLI error carrying a process exit code and a user-facing diagnostic.
#[derive(Debug, Clone)]
pub struct CliError {
    pub code: i32,
    pub message: String,
}

impl CliError {
    pub fn new(code: i32, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }

    pub fn usage(message: impl Into<String>) -> Self {
        Self::new(EXIT_USAGE, message)
    }

    pub fn config(message: impl Into<String>) -> Self {
        Self::new(
            EXIT_USAGE,
            format!("configuration error: {}", message.into()),
        )
    }

    pub fn runtime(message: impl Into<String>) -> Self {
        Self::new(EXIT_RUNTIME, message)
    }

    pub fn cancelled() -> Self {
        Self::new(EXIT_CANCELLED, "operation cancelled")
    }

    /// Map a contract error to a CLI error with a clear category label and
    /// exit code. Branch on [`TtsError::kind`], never on message text.
    pub fn from_tts(err: TtsError) -> Self {
        if err.is_cancelled() {
            return Self::cancelled();
        }
        let kind = err.kind();
        let code = match kind {
            TtsErrorKind::Config | TtsErrorKind::Validation => EXIT_USAGE,
            TtsErrorKind::ResourceMissing
            | TtsErrorKind::ModelLoad
            | TtsErrorKind::Inference
            | TtsErrorKind::Io => EXIT_RUNTIME,
            TtsErrorKind::Cancelled => EXIT_CANCELLED,
        };
        let label = match kind {
            TtsErrorKind::Config => "configuration error",
            TtsErrorKind::ResourceMissing => "missing resource",
            TtsErrorKind::ModelLoad => "model load error",
            TtsErrorKind::Validation => "invalid input",
            TtsErrorKind::Inference => "inference error",
            TtsErrorKind::Io => "I/O error",
            TtsErrorKind::Cancelled => "cancelled",
        };
        Self::new(code, format!("{label}: {err}"))
    }

    pub fn exit_code(&self) -> i32 {
        self.code
    }
}

impl fmt::Display for CliError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for CliError {}

impl From<TtsError> for CliError {
    fn from(err: TtsError) -> Self {
        Self::from_tts(err)
    }
}

impl From<std::io::Error> for CliError {
    fn from(err: std::io::Error) -> Self {
        Self::runtime(format!("I/O error: {err}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_contract_error_kinds_to_exit_codes() {
        assert_eq!(
            CliError::from_tts(TtsError::config("bad")).exit_code(),
            EXIT_USAGE
        );
        assert_eq!(
            CliError::from_tts(TtsError::validation("bad")).exit_code(),
            EXIT_USAGE
        );
        assert_eq!(
            CliError::from_tts(TtsError::resource_missing("model", None::<&str>)).exit_code(),
            EXIT_RUNTIME
        );
        assert_eq!(
            CliError::from_tts(TtsError::model_load("vits", "boom")).exit_code(),
            EXIT_RUNTIME
        );
        assert_eq!(
            CliError::from_tts(TtsError::inference("boom")).exit_code(),
            EXIT_RUNTIME
        );
        assert_eq!(
            CliError::from_tts(TtsError::Cancelled).exit_code(),
            EXIT_CANCELLED
        );
    }

    #[test]
    fn error_messages_include_category() {
        let err = CliError::from_tts(TtsError::validation("bad alpha"));
        assert!(err.message.starts_with("invalid input:"));
    }
}
