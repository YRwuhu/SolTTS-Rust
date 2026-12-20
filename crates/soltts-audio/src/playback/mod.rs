//! Real-time playback abstraction.
//!
//! The core crate always provides [`AudioPlayer`], [`NullPlayer`], and
//! [`MemoryPlayer`], so playback logic can be built and tested without any
//! platform audio dependency. Device-backed output is opt-in through crate
//! features:
//!
//! * `cpal-backend` enables [`CpalPlayer`], a cross-platform output backend
//!   (WASAPI on Windows, CoreAudio on macOS, ALSA on Linux). It is off by
//!   default so non-desktop/non-Windows builds never fail.
//! * `wasapi` is a Windows-oriented alias for `cpal-backend`; on Windows CPAL
//!   uses WASAPI shared mode and honors the `low_latency` buffer-size hint
//!   where the device reports a fixed range. `exclusive_mode` is currently an
//!   advisory hint and does not force exclusive WASAPI streams.
//!
//! Playback contract:
//! * Producers encode audio bytes in [`AudioPlayer::format`] and call
//!   [`AudioPlayer::enqueue`]. Enqueue is non-blocking and all-or-nothing: when
//!   the internal ring buffer lacks space, the whole block is dropped and `0`
//!   is returned (matching `LockFreeWaveProvider`).
//! * Consumers (audio callbacks) fill underruns with silence.
//! * [`AudioPlayer`] implementations are `Send`; callers still serialize calls
//!   through `&mut self`.

#[cfg(all(feature = "cpal-backend", not(target_arch = "wasm32")))]
use std::thread;
use std::time::Duration;
#[cfg(all(feature = "cpal-backend", not(target_arch = "wasm32")))]
use std::time::Instant;

#[cfg(all(feature = "cpal-backend", not(target_arch = "wasm32")))]
use std::sync::mpsc;

use soltts_contract::{
    AudioFormat, SampleFormat, TtsError, TtsResultOf, DEFAULT_CHANNELS, DEFAULT_SAMPLE_RATE,
};

use crate::dsp::AudioPipeline;
use crate::samples::{decode_samples, encode_samples_into, validate_format, validate_interleaved};

#[cfg(all(feature = "cpal-backend", not(target_arch = "wasm32")))]
mod cpal_backend;

#[cfg(all(feature = "cpal-backend", not(target_arch = "wasm32")))]
pub use cpal_backend::CpalPlayer;

/// Default playback ring buffer size in bytes (matches `LockFreeBufferSize`
/// in `config.template.yaml`).
pub const DEFAULT_PLAYBACK_BUFFER_BYTES: usize = 65_536 * 32;

/// Default pre-buffer chunk count (matches `StreamingPreBufferChunks`).
pub const DEFAULT_PREBUFFER_CHUNKS: usize = 2;

/// Playback configuration mirroring the CLI audio settings.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlaybackConfig {
    /// Output format. Defaults to 32 kHz mono PCM16 (`I16Le`), matching the
    /// existing CLI streaming playback path.
    pub format: AudioFormat,
    /// Internal ring buffer size in bytes.
    pub buffer_size_bytes: usize,
    /// Number of chunks buffered before playback starts automatically.
    pub prebuffer_chunks: usize,
    /// Advisory WASAPI exclusive-mode request (unsupported by the CPAL backend).
    pub exclusive_mode: bool,
    /// Request a low-latency device period where the backend supports it.
    pub low_latency: bool,
}

impl Default for PlaybackConfig {
    fn default() -> Self {
        Self {
            format: AudioFormat::new(DEFAULT_SAMPLE_RATE, DEFAULT_CHANNELS, SampleFormat::I16Le),
            buffer_size_bytes: DEFAULT_PLAYBACK_BUFFER_BYTES,
            prebuffer_chunks: DEFAULT_PREBUFFER_CHUNKS,
            exclusive_mode: false,
            low_latency: false,
        }
    }
}

impl PlaybackConfig {
    /// Validate the configured format and buffer size.
    pub fn validate(&self) -> TtsResultOf<()> {
        validate_format(self.format)?;
        if self.buffer_size_bytes < std::mem::size_of::<f32>() {
            return Err(TtsError::validation(format!(
                "playback buffer_size_bytes must be at least {}, got {}",
                std::mem::size_of::<f32>(),
                self.buffer_size_bytes
            )));
        }
        Ok(())
    }
}

/// Playback state of a device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlaybackState {
    /// Playback is stopped or paused.
    Stopped,
    /// Playback is running.
    Playing,
}

/// Real-time playback backend abstraction.
pub trait AudioPlayer: Send {
    /// Short backend name (`null`, `memory`, `cpal`, ...).
    fn backend_name(&self) -> &'static str;

    /// PCM format accepted by [`AudioPlayer::enqueue`].
    fn format(&self) -> AudioFormat;

    /// Start or resume device playback.
    fn start(&mut self) -> TtsResultOf<()>;

    /// Stop/pause device playback.
    fn stop(&mut self) -> TtsResultOf<()>;

    /// Enqueue encoded PCM bytes in [`AudioPlayer::format`].
    ///
    /// Returns the number of bytes accepted. Non-blocking, all-or-nothing: `0`
    /// means the ring buffer had insufficient space and the whole block was
    /// dropped.
    fn enqueue(&mut self, pcm_bytes: &[u8]) -> TtsResultOf<usize>;

    /// Approximate bytes currently buffered.
    fn buffered_bytes(&self) -> usize;

    /// Total ring-buffer capacity in bytes.
    fn buffer_capacity_bytes(&self) -> usize;

    /// Whether device playback is currently active.
    fn is_playing(&self) -> bool;

    /// Wait until the internal buffer drains or `timeout` elapses. Returns
    /// `true` when drained.
    fn wait_drained(&mut self, timeout: Duration) -> bool;
}

pub(crate) fn validate_pcm_block(pcm_bytes: &[u8], format: AudioFormat) -> TtsResultOf<()> {
    validate_format(format)?;
    if pcm_bytes.is_empty() {
        return Err(TtsError::validation("PCM byte block must not be empty"));
    }
    let frame_bytes = format.bytes_per_frame();
    if pcm_bytes.len() % frame_bytes != 0 {
        return Err(TtsError::validation(format!(
            "PCM byte length {} is not a multiple of frame size {frame_bytes}",
            pcm_bytes.len()
        )));
    }
    Ok(())
}

/// Backend that validates and discards all audio immediately.
#[derive(Debug)]
pub struct NullPlayer {
    format: AudioFormat,
    playing: bool,
}

impl NullPlayer {
    /// Create a null player for `format`.
    pub fn new(format: AudioFormat) -> TtsResultOf<Self> {
        validate_format(format)?;
        Ok(Self {
            format,
            playing: false,
        })
    }
}

impl AudioPlayer for NullPlayer {
    fn backend_name(&self) -> &'static str {
        "null"
    }

    fn format(&self) -> AudioFormat {
        self.format
    }

    fn start(&mut self) -> TtsResultOf<()> {
        self.playing = true;
        Ok(())
    }

    fn stop(&mut self) -> TtsResultOf<()> {
        self.playing = false;
        Ok(())
    }

    fn enqueue(&mut self, pcm_bytes: &[u8]) -> TtsResultOf<usize> {
        validate_pcm_block(pcm_bytes, self.format)?;
        let _ = decode_samples(pcm_bytes, self.format.sample_format)?;
        Ok(pcm_bytes.len())
    }

    fn buffered_bytes(&self) -> usize {
        0
    }

    fn buffer_capacity_bytes(&self) -> usize {
        DEFAULT_PLAYBACK_BUFFER_BYTES
    }

    fn is_playing(&self) -> bool {
        self.playing
    }

    fn wait_drained(&mut self, _timeout: Duration) -> bool {
        true
    }
}

/// In-memory playback sink for tests and offline verification. Accepted bytes
/// are decoded and appended to an inspectable `f32` buffer.
#[derive(Debug)]
pub struct MemoryPlayer {
    format: AudioFormat,
    samples: Vec<f32>,
    playing: bool,
}

impl MemoryPlayer {
    /// Create an in-memory player for `format`.
    pub fn new(format: AudioFormat) -> TtsResultOf<Self> {
        validate_format(format)?;
        Ok(Self {
            format,
            samples: Vec::new(),
            playing: false,
        })
    }

    /// All decoded samples accepted so far.
    pub fn samples(&self) -> &[f32] {
        &self.samples
    }

    /// Take the accumulated decoded samples.
    pub fn take_samples(&mut self) -> Vec<f32> {
        std::mem::take(&mut self.samples)
    }
}

impl AudioPlayer for MemoryPlayer {
    fn backend_name(&self) -> &'static str {
        "memory"
    }

    fn format(&self) -> AudioFormat {
        self.format
    }

    fn start(&mut self) -> TtsResultOf<()> {
        self.playing = true;
        Ok(())
    }

    fn stop(&mut self) -> TtsResultOf<()> {
        self.playing = false;
        Ok(())
    }

    fn enqueue(&mut self, pcm_bytes: &[u8]) -> TtsResultOf<usize> {
        validate_pcm_block(pcm_bytes, self.format)?;
        let decoded = decode_samples(pcm_bytes, self.format.sample_format)?;
        self.samples.extend_from_slice(&decoded);
        Ok(pcm_bytes.len())
    }

    fn buffered_bytes(&self) -> usize {
        0
    }

    fn buffer_capacity_bytes(&self) -> usize {
        DEFAULT_PLAYBACK_BUFFER_BYTES
    }

    fn is_playing(&self) -> bool {
        self.playing
    }

    fn wait_drained(&mut self, _timeout: Duration) -> bool {
        true
    }
}

/// Name of the backend used by [`open_default_player`].
pub fn default_backend_name() -> &'static str {
    if cfg!(all(feature = "cpal-backend", not(target_arch = "wasm32"))) {
        "cpal"
    } else {
        "unavailable"
    }
}

/// Whether a device playback backend is compiled in.
pub fn default_backend_enabled() -> bool {
    cfg!(all(feature = "cpal-backend", not(target_arch = "wasm32")))
}

/// Open the default device backend for `config`.
///
/// Without the `cpal-backend` (or `wasapi`) feature this returns a clear
/// validation error instead of failing to compile.
pub fn open_default_player(config: &PlaybackConfig) -> TtsResultOf<Box<dyn AudioPlayer>> {
    config.validate()?;
    #[cfg(all(feature = "cpal-backend", not(target_arch = "wasm32")))]
    {
        Ok(Box::new(cpal_backend::CpalPlayer::open(config)?))
    }
    #[cfg(not(all(feature = "cpal-backend", not(target_arch = "wasm32"))))]
    {
        Err(TtsError::validation(
            "real-time playback backend is not enabled; enable the `cpal-backend` (or `wasapi`) crate feature",
        ))
    }
}

/// Streaming synthesis -> DSP pipeline -> playback queue adapter.
///
/// Mirrors the CLI streaming path: each chunk passes through the high-pass
/// filter and crossfade pipeline, the tail is held back for the next chunk, and
/// encoded PCM is queued into the player. Chunks are started once
/// `pre_buffer_chunks` have been queued (or immediately on the final chunk).
pub struct StreamingPlayback<P: AudioPlayer> {
    player: P,
    format: AudioFormat,
    pipelines: Vec<AudioPipeline>,
    channel_scratch: Vec<Vec<f32>>,
    interleaved: Vec<f32>,
    encoded: Vec<u8>,
    prebuffer_chunks: usize,
    chunks_seen: usize,
    started: bool,
    dropped_chunks: usize,
}

impl<P: AudioPlayer> StreamingPlayback<P> {
    /// Create a streaming playback adapter with default pre-buffer behavior.
    pub fn new(player: P) -> TtsResultOf<Self> {
        Self::with_prebuffer(player, DEFAULT_PREBUFFER_CHUNKS)
    }

    /// Create a streaming playback adapter that starts after `prebuffer_chunks`
    /// chunks (clamped to at least 1).
    pub fn with_prebuffer(player: P, prebuffer_chunks: usize) -> TtsResultOf<Self> {
        let format = player.format();
        validate_format(format)?;
        let channels = usize::from(format.channels);
        let mut pipelines = Vec::with_capacity(channels);
        for _ in 0..channels {
            pipelines.push(AudioPipeline::new(format.sample_rate)?);
        }
        Ok(Self {
            player,
            format,
            pipelines,
            channel_scratch: vec![Vec::new(); channels],
            interleaved: Vec::new(),
            encoded: Vec::new(),
            prebuffer_chunks: prebuffer_chunks.max(1),
            chunks_seen: 0,
            started: false,
            dropped_chunks: 0,
        })
    }

    /// Create a streaming playback adapter from a [`PlaybackConfig`].
    pub fn from_config(player: P, config: &PlaybackConfig) -> TtsResultOf<Self> {
        config.validate()?;
        if player.format() != config.format {
            return Err(TtsError::validation(
                "playback config format does not match player format",
            ));
        }
        Self::with_prebuffer(player, config.prebuffer_chunks)
    }

    /// Underlying player.
    pub fn player(&self) -> &P {
        &self.player
    }

    /// Mutable access to the underlying player.
    pub fn player_mut(&mut self) -> &mut P {
        &mut self.player
    }

    /// Number of chunks dropped because the player ring buffer was full.
    pub fn dropped_chunks(&self) -> usize {
        self.dropped_chunks
    }

    /// Whether playback has started.
    pub fn is_started(&self) -> bool {
        self.started
    }

    /// Process and enqueue one chunk. `is_final` fades out the tail of the
    /// final chunk.
    ///
    /// Returns the number of encoded bytes accepted by the player, or `0` when
    /// the whole block was dropped due to backpressure.
    pub fn push_chunk(&mut self, samples: &[f32], is_final: bool) -> TtsResultOf<usize> {
        validate_interleaved(samples, self.format)?;
        let channels = usize::from(self.format.channels);
        let frames = samples.len() / channels;

        let mut ready: Option<usize> = None;
        for channel in 0..channels {
            let work = &mut self.channel_scratch[channel];
            work.clear();
            work.reserve(frames);
            for frame in 0..frames {
                work.push(samples[frame * channels + channel]);
            }
            let channel_ready = self.pipelines[channel].process_chunk(work, is_final)?;
            match ready {
                None => ready = Some(channel_ready),
                Some(previous) if previous != channel_ready => {
                    return Err(TtsError::validation(
                        "internal audio pipeline channel length mismatch",
                    ));
                }
                Some(_) => {}
            }
        }
        let ready = ready.unwrap_or(0);

        self.interleaved.clear();
        self.interleaved.reserve(ready * channels);
        for frame in 0..ready {
            for channel in 0..channels {
                self.interleaved.push(self.channel_scratch[channel][frame]);
            }
        }

        self.encoded.clear();
        encode_samples_into(
            &self.interleaved,
            self.format.sample_format,
            &mut self.encoded,
        )?;

        let accepted = self.player.enqueue(&self.encoded)?;
        if accepted == 0 {
            self.dropped_chunks += 1;
        }
        self.chunks_seen += 1;
        if !self.started && (self.chunks_seen >= self.prebuffer_chunks || is_final) {
            self.player.start()?;
            self.started = true;
        }
        Ok(accepted)
    }

    /// Flush the crossfade tail (if any) with a short faded silence chunk and
    /// ensure playback has started.
    pub fn finish(&mut self) -> TtsResultOf<usize> {
        let pending_tail = self
            .pipelines
            .first()
            .map(|p| p.pending_tail_len())
            .unwrap_or(0);
        let mut accepted = 0;
        if pending_tail > 0 {
            let crossfade = self.pipelines[0].crossfade_samples();
            let frames = crossfade.saturating_add(1).max(1);
            let channels = usize::from(self.format.channels);
            let silence = vec![0.0f32; frames * channels];
            accepted = self.push_chunk(&silence, true)?;
        } else if !self.started && self.chunks_seen > 0 {
            self.player.start()?;
            self.started = true;
        }
        Ok(accepted)
    }

    /// Wait until the player's internal buffer drains or `timeout` elapses.
    pub fn wait_drained(&mut self, timeout: Duration) -> bool {
        self.player.wait_drained(timeout)
    }
}

/// Command sent to the CPAL worker thread.
#[cfg(all(feature = "cpal-backend", not(target_arch = "wasm32")))]
pub(crate) enum PlayerCommand {
    Play(mpsc::Sender<Result<(), String>>),
    Pause(mpsc::Sender<Result<(), String>>),
    Shutdown,
}

/// Common helper for waiting on a buffer length without busy-spinning hard.
#[cfg(all(feature = "cpal-backend", not(target_arch = "wasm32")))]
pub(crate) fn wait_until_drained(mut buffered: impl FnMut() -> usize, timeout: Duration) -> bool {
    let deadline = Instant::now() + timeout;
    loop {
        if buffered() == 0 {
            return true;
        }
        if Instant::now() >= deadline {
            return false;
        }
        thread::sleep(Duration::from_millis(5));
    }
}
