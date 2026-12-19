//! # soltts-contract
//!
//! Stable data types, traits, and error conventions shared by all SolTTS Rust
//! crates. The contract preserves the existing .NET configuration, request,
//! emotion, and audio output behavior:
//!
//! * Configuration keys and defaults match `config.template.yaml`
//!   ([`Config`], [`Avatar`], [`ReferenceAudio`]).
//! * Requests/options/results match the HTTP API and `TtsOptions`
//!   ([`TtsRequest`], [`TtsOptions`], [`TtsResult`]).
//! * Audio defaults to **32 kHz, mono, `f32le`** ([`AudioFormat::DEFAULT`]).
//! * The 19-label emotion taxonomy, aliases, weighted blends and readiness
//!   match `EmotionCatalog.cs` ([`EMOTION_DEFINITIONS`], [`parse_emotion_blend`]).
//! * [`TtsEngine`] is an object-safe async trait with cancellation and
//!   backpressure for streaming.
//! * [`TtsError`] distinguishes config, missing resource, model load,
//!   validation, inference, I/O and cancellation errors.
//!
//! See `README.md` in this crate for a concise type/error reference.

pub mod audio;
pub mod avatar;
pub mod config;
pub mod emotion;
pub mod engine;
pub mod error;
pub mod request;

pub use audio::{AudioChunk, AudioFormat, SampleFormat, DEFAULT_CHANNELS, DEFAULT_SAMPLE_RATE};
pub use avatar::{Avatar, ReferenceAudio};
pub use config::{Config, G2pConfig, InferenceConfig, ResourcePaths};
pub use emotion::{
    directional_definitions, find_definition, is_baseline, is_known_emotion, normalize_emotion,
    normalize_emotion_or_error, parse_emotion_blend, recommended_speed_factor,
    validate_emotion_alpha, EmotionComponent, EmotionDefinition, EmotionId, EmotionInfo,
    EmotionReadiness, ParsedEmotion, BASELINE_EMOTION, EMOTION_DEFINITIONS, MAX_EMOTION_ALPHA,
};
pub use engine::{
    AudioStream, CancellationToken, SharedEngine, StreamControl, TtsEngine,
    DEFAULT_STREAM_BUFFER_CHUNKS,
};
pub use error::{ErrorEnvelope, TtsError, TtsErrorKind, TtsResultOf};
pub use request::{TtsOptions, TtsRequest, TtsResult, MAX_SPEED, MIN_SPEED};
