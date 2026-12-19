//! The `TtsEngine` trait and streaming control primitives.
//!
//! The trait is object-safe (`Box<dyn TtsEngine>` / `Arc<dyn TtsEngine>`) so
//! hosts can pool engines. Initialization is asynchronous; after loading an
//! engine must be safe to call from multiple tasks (`Send + Sync`).
//!
//! # Streaming contract
//!
//! [`TtsEngine::synthesize_stream`] returns a **pull-based** [`futures_core::Stream`].
//!
//! * **Backpressure**: the engine must advance synthesis only when the consumer
//!   polls the stream, and must never buffer more than
//!   [`StreamControl::max_buffered_chunks`] chunks ahead of demand. Engines
//!   that use a producer task must use a bounded channel of that capacity and
//!   await sends, so a slow consumer stalls generation instead of growing an
//!   unbounded queue.
//! * **Cancellation**: `StreamControl::cancellation` is a
//!   [`CancellationToken`]. Engines must check it between token/chunk steps and
//!   while waiting to send. When cancellation is observed, the engine stops
//!   work promptly, releases sessions/leases, yields a final
//!   `Err(TtsError::Cancelled)` item, and then ends the stream. Dropping the
//!   stream must also cancel internal work and release resources.
//! * **Errors**: input/resource errors caught before streaming starts may be
//!   returned from the method itself or as the first stream item. Mid-stream
//!   failures are yielded as `Err(TtsError::...)` and terminate the stream.
//! * **Chunks**: each `Ok(AudioChunk)` must be non-empty and in the format
//!   returned by [`TtsEngine::audio_format`]; concatenating all chunks yields
//!   the complete audio in generation order.

use std::pin::Pin;
use std::sync::Arc;

use async_trait::async_trait;
use futures_core::Stream;

use crate::audio::{AudioChunk, AudioFormat};
use crate::avatar::Avatar;
use crate::config::Config;
use crate::emotion::EmotionInfo;
use crate::error::TtsError;
use crate::request::{TtsOptions, TtsResult};

pub use tokio_util::sync::CancellationToken;

/// Default cap on chunks buffered ahead of the consumer while streaming.
pub const DEFAULT_STREAM_BUFFER_CHUNKS: usize = 2;

/// Cancellation and backpressure controls for a streaming synthesis call.
#[derive(Clone, Debug)]
pub struct StreamControl {
    /// Cancel handle. Clones share the same cancellation state.
    pub cancellation: CancellationToken,
    /// Maximum number of generated chunks that may sit buffered ahead of the
    /// consumer. Always at least 1.
    pub max_buffered_chunks: usize,
}

impl StreamControl {
    /// Create controls with the given cancellation token and buffer cap
    /// (clamped to at least 1).
    pub fn new(cancellation: CancellationToken, max_buffered_chunks: usize) -> Self {
        Self {
            cancellation,
            max_buffered_chunks: max_buffered_chunks.max(1),
        }
    }

    /// Create controls with a fresh cancellation token and default buffer cap.
    pub fn with_new_token() -> Self {
        Self {
            cancellation: CancellationToken::new(),
            max_buffered_chunks: DEFAULT_STREAM_BUFFER_CHUNKS,
        }
    }

    /// Whether cancellation has been requested.
    pub fn is_cancelled(&self) -> bool {
        self.cancellation.is_cancelled()
    }
}

impl Default for StreamControl {
    fn default() -> Self {
        Self::with_new_token()
    }
}

/// Boxed pull-based stream of audio chunks produced by [`TtsEngine::synthesize_stream`].
///
/// The stream borrows the engine and inputs for `'a`; it is `Send` so it can be
/// moved across async tasks.
pub type AudioStream<'a> = Pin<Box<dyn Stream<Item = Result<AudioChunk, TtsError>> + Send + 'a>>;

/// SolTTS inference engine contract.
///
/// Method names map to `SolTTS.Core/Core/ITtsEngine.cs` as follows:
///
/// | Rust | .NET |
/// |---|---|
/// | [`TtsEngine::load`] | `LoadAsync(config)` |
/// | [`TtsEngine::audio_format`] / [`TtsEngine::sample_rate`] | `SamplingRate` |
/// | [`TtsEngine::emotion_catalog`] | `GetEmotionCatalog()` |
/// | [`TtsEngine::avatar_catalog`] | avatar list from the active config / SDK |
/// | [`TtsEngine::synthesize`] | `PredictAsync(text, options)` |
/// | [`TtsEngine::synthesize_stream`] | `PredictStreamAsync(text, options, token)` |
#[async_trait]
pub trait TtsEngine: Send + Sync {
    /// Output audio format. Defaults to 32 kHz mono f32le.
    fn audio_format(&self) -> AudioFormat {
        AudioFormat::DEFAULT
    }

    /// Output sample rate in Hz (convenience wrapper around [`Self::audio_format`]).
    fn sample_rate(&self) -> u32 {
        self.audio_format().sample_rate
    }

    /// Asynchronously load models and resources described by `config`.
    ///
    /// Implementations should be idempotent or reject a second load explicitly.
    /// Must not block the async executor; use blocking work offloading as needed.
    async fn load(&mut self, config: &Config) -> Result<(), TtsError>;

    /// Snapshot of the 19 emotion labels and their current readiness.
    ///
    /// Returns `None` when emotion control is disabled or unsupported, matching
    /// the .NET `GetEmotionCatalog()` null contract.
    fn emotion_catalog(&self) -> Option<Vec<EmotionInfo>>;

    /// Snapshot of the voice catalog configured for this engine.
    fn avatar_catalog(&self) -> Vec<Avatar>;

    /// Full-sentence (non-streaming) synthesis.
    ///
    /// `text` must be non-empty after trimming; validation failures are
    /// returned as [`TtsError::Validation`].
    async fn synthesize(&self, text: &str, options: &TtsOptions) -> Result<TtsResult, TtsError>;

    /// Streaming synthesis returning a pull-based stream of [`AudioChunk`].
    ///
    /// See the module-level documentation for the cancellation and backpressure
    /// contract. `audio_format()` describes the format of every emitted chunk.
    fn synthesize_stream<'a>(
        &'a self,
        text: &'a str,
        options: &'a TtsOptions,
        control: StreamControl,
    ) -> Result<AudioStream<'a>, TtsError>;
}

/// Blanket `Arc` forwarding is intentionally not provided; hosts should store
/// `Arc<dyn TtsEngine>` and call through deref. This helper documents the
/// intended pooling type.
pub type SharedEngine = Arc<dyn TtsEngine>;
