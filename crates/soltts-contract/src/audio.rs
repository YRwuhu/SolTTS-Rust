//! Audio output format and streaming chunk types.
//!
//! SolTTS produces mono, 32 kHz, little-endian IEEE float PCM (`f32le`) by
//! default, matching the existing .NET engine and HTTP streaming contract.

use serde::{Deserialize, Serialize};

use crate::error::TtsError;

/// Default output sample rate in Hz.
pub const DEFAULT_SAMPLE_RATE: u32 = 32_000;
/// Default output channel count (mono).
pub const DEFAULT_CHANNELS: u16 = 1;

/// PCM sample encoding.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SampleFormat {
    /// 32-bit IEEE-754 float, little-endian (raw bytes, no container header).
    #[default]
    #[serde(rename = "f32le")]
    F32Le,
    /// Signed 16-bit integer, little-endian.
    #[serde(rename = "i16le")]
    I16Le,
}

impl SampleFormat {
    /// Wire/header spelling (`f32le`, `i16le`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F32Le => "f32le",
            Self::I16Le => "i16le",
        }
    }

    pub const fn bytes_per_sample(self) -> usize {
        match self {
            Self::F32Le => 4,
            Self::I16Le => 2,
        }
    }
}

/// Explicit PCM output format: sample rate, channel count and sample encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct AudioFormat {
    /// Sample rate in Hz.
    #[serde(alias = "SampleRate")]
    pub sample_rate: u32,
    /// Interleaved channel count.
    #[serde(alias = "Channels")]
    pub channels: u16,
    /// Sample encoding.
    #[serde(alias = "SampleFormat")]
    pub sample_format: SampleFormat,
}

impl AudioFormat {
    /// Default SolTTS output: 32 kHz, mono, f32le.
    pub const DEFAULT: Self = Self {
        sample_rate: DEFAULT_SAMPLE_RATE,
        channels: DEFAULT_CHANNELS,
        sample_format: SampleFormat::F32Le,
    };

    pub const fn new(sample_rate: u32, channels: u16, sample_format: SampleFormat) -> Self {
        Self {
            sample_rate,
            channels,
            sample_format,
        }
    }

    pub const fn bytes_per_frame(&self) -> usize {
        self.channels as usize * self.sample_format.bytes_per_sample()
    }

    /// Validate that the format describes a usable PCM stream.
    pub fn validate(&self) -> Result<(), TtsError> {
        if self.sample_rate == 0 {
            return Err(TtsError::validation("sample rate must be greater than 0"));
        }
        if self.channels == 0 {
            return Err(TtsError::validation("channel count must be greater than 0"));
        }
        Ok(())
    }

    /// Duration in seconds of a buffer containing `samples` interleaved f32 samples.
    pub fn duration_secs(&self, samples: usize) -> f64 {
        if self.sample_rate == 0 || self.channels == 0 {
            return 0.0;
        }
        samples as f64 / (self.sample_rate as f64 * self.channels as f64)
    }
}

impl Default for AudioFormat {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// One chunk emitted by a streaming synthesis call.
///
/// Chunk format is the engine's [`crate::TtsEngine::audio_format`] (default
/// [`AudioFormat::DEFAULT`]). Samples are interleaved f32 values in the order
/// produced by the engine.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AudioChunk {
    /// Interleaved PCM samples.
    #[serde(default)]
    pub samples: Vec<f32>,
}

impl AudioChunk {
    pub fn new(samples: Vec<f32>) -> Self {
        Self { samples }
    }

    pub fn len(&self) -> usize {
        self.samples.len()
    }

    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    /// Duration in seconds when interpreted with the given format.
    pub fn duration_secs(&self, format: AudioFormat) -> f64 {
        format.duration_secs(self.samples.len())
    }
}
