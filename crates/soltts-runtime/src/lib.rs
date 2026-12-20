//! # soltts-runtime
//!
//! GPT-SoVITS v2ProPlus V1 inference runtime for SolTTS, implemented with the
//! `ort` Rust bindings for ONNX Runtime.
//!
//! The crate implements [`soltts_contract::TtsEngine`] and provides:
//!
//! * [`V1TtsEngine`] — model loading, reference preparation, emotion τ
//!   injection and weighted blending, full-sentence and chunked streaming
//!   synthesis, reference/emotion switching caches.
//! * [`inference`] — real ONNX model loading (T2S encoder, first-stage and
//!   stage decoders in flat / native-KV / QKV / loop variants, VITS vocoder,
//!   prompt encoder, HuBERT, speaker encoder, RoBERTa BERT), metadata
//!   validation, KV cache handling, retry/EOS/length checks and vocoder
//!   speed stretching.
//! * [`ort_runtime`] — ONNX Runtime dynamic library discovery, session
//!   options, execution provider selection (CPU baseline, optional CoreML,
//!   DirectML and ggml plugin EP) with explicit logged CPU fallbacks.
//! * [`emotion`] — strict emotion manifest/vector loading, catalog readiness,
//!   weighted blends and α injection (`x_new = x_base + α·||x_base||·τ̂`).
//! * [`audio`] — WAV decoding (PCM8/16/24/32, float32/64, extensible),
//!   mono downmix, resampling and semantic-token stretching.
//! * [`openjtalk`] — native OpenJTalk label extraction backend injected into
//!   `soltts-frontend`.
//! * [`frontend_adapter`] — integration with `soltts-frontend` (G2P,
//!   tokenizer, BERT extraction/cache) plus the legacy segmented BERT merge
//!   logic.
//!
//! # Sampling parameters
//!
//! The exported GPT-SoVITS decoder graphs contain their own top-k (15),
//! temperature (1.35) and Gumbel-style noise (`RandomNormalLike`) sampling
//! nodes. As in the .NET reference, `TtsOptions::{noise_scale, temperature,
//! top_k}` are validated but not fed into the model. The observable sampling
//! controls that *do* affect behavior are `streaming_chunk_size`,
//! `vocoder_retrigger_factor`, `speed`, `max_retries` and the per-language
//! minimum-token multipliers.
//!
//! # GPU execution providers
//!
//! CPU is always the runnable baseline. Optional accelerators:
//!
//! | Provider | Feature / config | Fallback |
//! |---|---|---|
//! | ggml plugin EP (vocoder) | `ggml` feature (default), `UseVocoderGgml: true`, `SOLTTS_GGML_LIBRARY` or `onnxruntime_ggml.*` next to the executable / artifacts | CPU, reason recorded in diagnostics and logged |
//! | CoreML (macOS) | `coreml` feature, `UseCoreML: true` | CPU, reason logged |
//! | DirectML (Windows) | `directml` feature, [`OrtRuntimeConfig::enable_directml`] | CPU, reason recorded |
//!
//! # Example
//!
//! ```no_run
//! use soltts_contract::{Config, TtsEngine, TtsOptions};
//! use soltts_runtime::V1TtsEngine;
//!
//! # async fn demo() -> Result<(), soltts_contract::TtsError> {
//! let config = Config::from_file("config.yaml")?;
//! let mut engine = V1TtsEngine::new();
//! engine.load(&config).await?;
//! let options = TtsOptions {
//!     avatar_id: Some("atri".into()),
//!     emotion_id: Some("happy:0.6,shy:0.4".into()),
//!     ..TtsOptions::default()
//! };
//! let result = engine.synthesize("こんにちは。", &options).await?;
//! println!("{} samples, {} tokens", result.audio.len(), result.token_count);
//! # Ok(())
//! # }
//! ```

pub mod audio;
pub mod emotion;
pub mod engine;
pub mod frontend_adapter;
pub mod inference;
pub mod openjtalk;
pub mod ort_runtime;

pub use engine::V1TtsEngine;
pub use ort_runtime::{OrtRuntimeConfig, ProviderKind};
