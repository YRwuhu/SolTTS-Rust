//! Synthesis request, resolved options, and result types.
//!
//! [`TtsRequest`] mirrors `SolTTS.Web/Models/TtsRequest.cs` (JSON payload with
//! nullable overrides). [`TtsOptions`] mirrors `SolTTS.Core/Core/ITtsEngine.cs`
//! `TtsOptions` (concrete values with defaults). [`TtsOptions::from_request`]
//! merges a request over [`Config`] defaults the same way `TtsController`
//! does.

use serde::{Deserialize, Serialize};

use crate::audio::AudioFormat;
use crate::config::Config;
use crate::emotion::{validate_emotion_alpha, MAX_EMOTION_ALPHA};
use crate::error::TtsError;

/// Maximum supported speaking rate.
pub const MAX_SPEED: f32 = 2.0;
/// Minimum supported speaking rate.
pub const MIN_SPEED: f32 = 0.5;

fn default_speed() -> f32 {
    1.0
}
fn default_noise_scale() -> f32 {
    0.35
}
fn default_temperature() -> f32 {
    1.0
}
fn default_top_k() -> i32 {
    15
}
fn default_streaming_chunk_size() -> i32 {
    24
}
fn default_vocoder_retrigger_factor() -> f32 {
    4.0
}

/// HTTP/CLI synthesis request. All option fields are optional overrides; unset
/// fields fall back to the active [`Config`].
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct TtsRequest {
    /// Text to synthesize.
    #[serde(alias = "Text")]
    pub text: String,

    /// Voice id. Uses the default voice when unset.
    #[serde(alias = "AvatarId")]
    pub avatar_id: Option<String>,

    /// Reference audio id. Uses the voice's default reference when unset.
    #[serde(alias = "ReferenceId")]
    pub reference_id: Option<String>,

    /// Emotion id, Chinese name, alias, or weighted blend (`happy:0.6,shy:0.4`).
    /// Unset or baseline (`calm`/`neutral`) means no injection.
    #[serde(alias = "EmotionId")]
    pub emotion_id: Option<String>,

    /// Emotion strength α (`0.0..=1.5`). Uses the configured default when unset.
    #[serde(alias = "EmotionAlpha")]
    pub emotion_alpha: Option<f32>,

    /// Speaking rate (`0.5..=2.0`).
    #[serde(alias = "Speed")]
    pub speed: Option<f32>,

    /// Noise scale.
    #[serde(alias = "NoiseScale")]
    pub noise_scale: Option<f32>,

    /// Sampling temperature.
    #[serde(alias = "Temperature")]
    pub temperature: Option<f32>,

    /// Top-K sampling.
    #[serde(alias = "TopK")]
    pub top_k: Option<i32>,

    /// Streaming token chunk size.
    #[serde(alias = "StreamingChunkSize")]
    pub streaming_chunk_size: Option<i32>,

    /// G2P priority mode: `0` dictionary first, `1` dictionary only, `2` model first.
    #[serde(alias = "G2PPriorityMode")]
    pub g2p_priority_mode: Option<i32>,

    /// Allowed languages (for example `["zh", "en"]`).
    #[serde(alias = "Languages")]
    pub languages: Option<Vec<String>>,
}

impl TtsRequest {
    /// Create a request with only text set.
    pub fn new(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            ..Self::default()
        }
    }

    /// Validate text and option ranges. Emotion catalog readiness is checked by
    /// the engine/host, not here.
    pub fn validate(&self) -> Result<(), TtsError> {
        if self.text.trim().is_empty() {
            return Err(TtsError::validation("text must not be empty"));
        }
        if let Some(speed) = self.speed {
            if !speed.is_finite() || !(MIN_SPEED..=MAX_SPEED).contains(&speed) {
                return Err(TtsError::validation(format!(
                    "speed must be in [{MIN_SPEED}, {MAX_SPEED}], got {speed}"
                )));
            }
        }
        if let Some(noise) = self.noise_scale {
            if !noise.is_finite() || noise < 0.0 {
                return Err(TtsError::validation(format!(
                    "noiseScale must be a finite value >= 0, got {noise}"
                )));
            }
        }
        if let Some(temp) = self.temperature {
            if !temp.is_finite() || temp <= 0.0 {
                return Err(TtsError::validation(format!(
                    "temperature must be a finite value > 0, got {temp}"
                )));
            }
        }
        if let Some(top_k) = self.top_k {
            if top_k <= 0 {
                return Err(TtsError::validation(format!(
                    "topK must be > 0, got {top_k}"
                )));
            }
        }
        if let Some(chunk) = self.streaming_chunk_size {
            if chunk <= 0 {
                return Err(TtsError::validation(format!(
                    "streamingChunkSize must be > 0, got {chunk}"
                )));
            }
        }
        if let Some(mode) = self.g2p_priority_mode {
            if !(0..=2).contains(&mode) {
                return Err(TtsError::validation(format!(
                    "g2pPriorityMode must be 0, 1 or 2, got {mode}"
                )));
            }
        }
        if let Some(langs) = &self.languages {
            if langs.len() > 2 {
                return Err(TtsError::validation(format!(
                    "languages accepts at most two entries, got {}",
                    langs.len()
                )));
            }
            for lang in langs {
                if !matches!(lang.to_ascii_lowercase().as_str(), "zh" | "en" | "ja") {
                    return Err(TtsError::validation(format!(
                        "unsupported language '{lang}' (expected zh/en/ja)"
                    )));
                }
            }
        }
        validate_emotion_alpha(self.emotion_alpha)?;
        Ok(())
    }

    /// Merge this request over configuration defaults to produce concrete
    /// engine options. Mirrors `TtsController`'s mapping.
    pub fn to_options(&self, config: &Config) -> TtsOptions {
        TtsOptions {
            speed: self.speed.unwrap_or(config.speed),
            noise_scale: self.noise_scale.unwrap_or(config.noise_scale),
            temperature: self.temperature.unwrap_or(config.temperature),
            top_k: self.top_k.unwrap_or(config.top_k),
            streaming_chunk_size: self
                .streaming_chunk_size
                .unwrap_or(config.streaming_chunk_size),
            vocoder_retrigger_factor: config.vocoder_retrigger_factor,
            avatar_id: Some(
                self.avatar_id
                    .clone()
                    .unwrap_or_else(|| config.default_avatar_id.clone()),
            ),
            reference_id: self.reference_id.clone(),
            emotion_id: self.emotion_id.clone(),
            emotion_alpha: self.emotion_alpha,
            g2p_priority_mode: Some(self.g2p_priority_mode.unwrap_or(config.g2p.priority_mode)),
            max_retries: Some(config.inference.max_retries),
            min_token_multiplier_chinese: Some(config.inference.min_token_multiplier_chinese),
            min_token_multiplier_japanese: Some(config.inference.min_token_multiplier_japanese),
            min_token_multiplier_english: Some(config.inference.min_token_multiplier_english),
            min_token_multiplier_other: Some(config.inference.min_token_multiplier_other),
            debug_mode: Some(config.debug_mode),
            languages: self
                .languages
                .clone()
                .or_else(|| Some(config.g2p.languages.clone())),
        }
    }
}

/// Concrete inference options. Defaults match `TtsOptions` in
/// `SolTTS.Core/Core/ITtsEngine.cs`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct TtsOptions {
    /// Speech rate (`0.5..=2.0`).
    #[serde(default = "default_speed")]
    pub speed: f32,

    /// Noise scale affecting timbre expressiveness.
    #[serde(default = "default_noise_scale")]
    pub noise_scale: f32,

    /// Sampling temperature affecting generation diversity.
    #[serde(default = "default_temperature")]
    pub temperature: f32,

    /// Top-K sampling parameter.
    #[serde(default = "default_top_k")]
    pub top_k: i32,

    /// Streaming chunk size used as the V1 T2S sampling interval.
    #[serde(default = "default_streaming_chunk_size")]
    pub streaming_chunk_size: i32,

    /// Growth factor for the streaming vocoder retrigger threshold.
    #[serde(default = "default_vocoder_retrigger_factor")]
    pub vocoder_retrigger_factor: f32,

    /// Requested voice id (optional).
    pub avatar_id: Option<String>,

    /// Requested reference audio id (optional).
    pub reference_id: Option<String>,

    /// Emotion id / blend (optional). Baseline or unset means no injection.
    pub emotion_id: Option<String>,

    /// Emotion strength α override (optional).
    pub emotion_alpha: Option<f32>,

    /// G2P priority mode override (optional): `0` dictionary first, `1` dictionary only, `2` model first.
    pub g2p_priority_mode: Option<i32>,

    /// Maximum retries override (optional).
    pub max_retries: Option<i32>,

    /// Chinese minimum expected token multiplier override.
    pub min_token_multiplier_chinese: Option<f32>,

    /// Japanese minimum expected token multiplier override.
    pub min_token_multiplier_japanese: Option<f32>,

    /// English minimum expected token multiplier override.
    pub min_token_multiplier_english: Option<f32>,

    /// Punctuation/other minimum expected token multiplier override.
    pub min_token_multiplier_other: Option<f32>,

    /// Debug mode override.
    pub debug_mode: Option<bool>,

    /// Allowed language list override (for example `["zh", "en"]`).
    pub languages: Option<Vec<String>>,
}

impl Default for TtsOptions {
    fn default() -> Self {
        Self {
            speed: default_speed(),
            noise_scale: default_noise_scale(),
            temperature: default_temperature(),
            top_k: default_top_k(),
            streaming_chunk_size: default_streaming_chunk_size(),
            vocoder_retrigger_factor: default_vocoder_retrigger_factor(),
            avatar_id: None,
            reference_id: None,
            emotion_id: None,
            emotion_alpha: None,
            g2p_priority_mode: None,
            max_retries: None,
            min_token_multiplier_chinese: None,
            min_token_multiplier_japanese: None,
            min_token_multiplier_english: None,
            min_token_multiplier_other: None,
            debug_mode: None,
            languages: None,
        }
    }
}

impl TtsOptions {
    /// Validate option ranges.
    pub fn validate(&self) -> Result<(), TtsError> {
        if !self.speed.is_finite() || !(MIN_SPEED..=MAX_SPEED).contains(&self.speed) {
            return Err(TtsError::validation(format!(
                "speed must be in [{MIN_SPEED}, {MAX_SPEED}], got {}",
                self.speed
            )));
        }
        if !self.noise_scale.is_finite() || self.noise_scale < 0.0 {
            return Err(TtsError::validation(format!(
                "noiseScale must be a finite value >= 0, got {}",
                self.noise_scale
            )));
        }
        if !self.temperature.is_finite() || self.temperature <= 0.0 {
            return Err(TtsError::validation(format!(
                "temperature must be a finite value > 0, got {}",
                self.temperature
            )));
        }
        if self.top_k <= 0 {
            return Err(TtsError::validation(format!(
                "topK must be > 0, got {}",
                self.top_k
            )));
        }
        if self.streaming_chunk_size <= 0 {
            return Err(TtsError::validation(format!(
                "streamingChunkSize must be > 0, got {}",
                self.streaming_chunk_size
            )));
        }
        if !self.vocoder_retrigger_factor.is_finite()
            || !(1.2..=4.0).contains(&self.vocoder_retrigger_factor)
        {
            return Err(TtsError::validation(format!(
                "vocoderRetriggerFactor must be in [1.2, 4.0], got {}",
                self.vocoder_retrigger_factor
            )));
        }
        if let Some(mode) = self.g2p_priority_mode {
            if !(0..=2).contains(&mode) {
                return Err(TtsError::validation(format!(
                    "g2pPriorityMode must be 0, 1 or 2, got {mode}"
                )));
            }
        }
        if let Some(langs) = &self.languages {
            if langs.len() > 2 {
                return Err(TtsError::validation(format!(
                    "languages accepts at most two entries, got {}",
                    langs.len()
                )));
            }
            for lang in langs {
                if !matches!(lang.to_ascii_lowercase().as_str(), "zh" | "en" | "ja") {
                    return Err(TtsError::validation(format!(
                        "unsupported language '{lang}' (expected zh/en/ja)"
                    )));
                }
            }
        }
        validate_emotion_alpha(self.emotion_alpha)?;
        Ok(())
    }

    /// Resolve the effective emotion strength: explicit `emotion_alpha` when
    /// set, otherwise the configured default capped at [`MAX_EMOTION_ALPHA`].
    pub fn effective_emotion_alpha(&self, config: &Config) -> f32 {
        self.emotion_alpha
            .unwrap_or(config.emotion_alpha)
            .clamp(0.0, MAX_EMOTION_ALPHA)
    }

    /// Resolve the effective voice id, falling back to the configured default.
    pub fn effective_avatar_id<'a>(&'a self, config: &'a Config) -> &'a str {
        self.avatar_id
            .as_deref()
            .unwrap_or(&config.default_avatar_id)
    }
}

/// Complete non-streaming synthesis result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TtsResult {
    /// Interleaved PCM samples in [`Self::audio_format`].
    #[serde(default)]
    pub audio: Vec<f32>,
    /// Number of generated semantic tokens.
    #[serde(default)]
    pub token_count: u32,
    /// Format of [`Self::audio`]. Defaults to 32 kHz mono f32le.
    #[serde(default)]
    pub audio_format: AudioFormat,
    /// Whether this result was returned from an in-process result cache.
    /// A cache hit is an audio replay, not a new decoder run, so callers must
    /// not report its wall time as model token throughput.
    #[serde(default)]
    pub cached: bool,
    /// Wall time of the original model generation that produced this result,
    /// in milliseconds. Zero means unknown/not measured.
    #[serde(default)]
    pub generation_time_ms: f64,
}

impl Default for TtsResult {
    fn default() -> Self {
        Self {
            audio: Vec::new(),
            token_count: 0,
            audio_format: AudioFormat::DEFAULT,
            cached: false,
            generation_time_ms: 0.0,
        }
    }
}

impl TtsResult {
    /// Build a result with the default output format.
    pub fn new(audio: Vec<f32>, token_count: u32) -> Self {
        Self {
            audio,
            token_count,
            audio_format: AudioFormat::DEFAULT,
            cached: false,
            generation_time_ms: 0.0,
        }
    }

    /// Build a result with an explicit output format.
    pub fn with_format(audio: Vec<f32>, token_count: u32, audio_format: AudioFormat) -> Self {
        Self {
            audio,
            token_count,
            audio_format,
            cached: false,
            generation_time_ms: 0.0,
        }
    }

    /// Attach cache provenance and the original generation duration.
    pub fn with_cache_provenance(mut self, cached: bool, generation_time_ms: f64) -> Self {
        self.cached = cached;
        self.generation_time_ms = generation_time_ms.max(0.0);
        self
    }

    pub fn is_empty(&self) -> bool {
        self.audio.is_empty()
    }

    /// Audio duration in seconds.
    pub fn duration_secs(&self) -> f64 {
        self.audio_format.duration_secs(self.audio.len())
    }
}
