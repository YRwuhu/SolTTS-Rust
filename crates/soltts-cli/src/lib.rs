//! # soltts-cli
//!
//! Command-line and interactive TTS client for SolTTS, compatible with the
//! legacy `SolTTS.CLI/Program.cs` flags and interactive commands.
//!
//! The crate is split into small modules so argument parsing, configuration,
//! output writing and playback can be tested independently from the runtime
//! engine:
//!
//! * [`args`] — legacy-compatible flag parsing and help text.
//! * [`config`] — config discovery/loading and CLI overrides.
//! * [`app`] — one-shot, streaming and interactive session logic.
//! * [`output`] — output path rules, WAV/PCM writing, optional playback.
//! * [`error`] — exit codes and user-facing diagnostics.
//! * [`format`] — banner and status/emotion formatting helpers.
//! * [`interrupt`] — cross-platform Ctrl+C cancellation.
//! * [`engine`] — thin adapter over `soltts-runtime`'s public interface.

pub mod app;
pub mod args;
pub mod config;
pub mod engine;
pub mod error;
pub mod format;
pub mod interrupt;
pub mod output;
