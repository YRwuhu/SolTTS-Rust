//! # soltts-audio
//!
//! Audio I/O and real-time DSP layer for SolTTS.
//!
//! * [`wav`] — RIFF/WAVE decoding (8/16/24/32-bit PCM and 32/64-bit float,
//!   including `WAVE_FORMAT_EXTENSIBLE`) and encoding (standard PCM16 or IEEE
//!   float32 WAV).
//! * [`samples`] — format validation, `f32` ↔ PCM16 conversion, raw `f32le` /
//!   `i16le` encoding, and mono/channel mixing.
//! * [`dsp`] — first-order high-pass filter, crossfade/fade, streaming
//!   band-limited resampler, and the chunk-oriented [`dsp::AudioPipeline`].
//! * [`stream`] — streaming `f32le` encoding and cancellable asynchronous
//!   writes built on `tokio` + `soltts_contract::CancellationToken`.
//! * [`ring`] — lock-free SPSC ring buffer with explicit producer/consumer
//!   handles and documented full/empty behavior.
//! * [`playback`] — real-time playback abstraction ([`playback::AudioPlayer`]),
//!   always-available [`playback::NullPlayer`] / [`playback::MemoryPlayer`],
//!   and an optional CPAL device backend behind the `cpal-backend` / `wasapi`
//!   features.
//!
//! Default audio contract: mono, 32 kHz, little-endian IEEE float (`f32le`) for
//! streaming, matching `soltts-contract` and the existing .NET engine.

#![forbid(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs)]

pub mod dsp;
pub mod playback;
pub mod ring;
pub mod samples;
pub mod stream;
pub mod wav;

pub use dsp::{
    apply_gain, crossfade, fade_in, fade_out, hpf_alpha, resample, AudioPipeline, HighPassFilter,
    Resampler,
};
pub use playback::{
    default_backend_enabled, default_backend_name, open_default_player, AudioPlayer, MemoryPlayer,
    NullPlayer, PlaybackConfig, PlaybackState, StreamingPlayback, DEFAULT_PLAYBACK_BUFFER_BYTES,
    DEFAULT_PREBUFFER_CHUNKS,
};
pub use ring::{
    read_pcm_with_silence, ByteRingBuffer, RingConsumer, RingProducer, SampleRingBuffer,
    SpscRingBuffer,
};
pub use samples::{
    convert_channels, decode_samples, downmix_to_mono, encode_samples, encode_samples_into,
    f32_to_i16, i16_to_f32, samples_f32_to_i16, samples_i16_to_f32, upmix_mono_to_channels,
    validate_finite, validate_format, validate_interleaved, validate_samples,
};
pub use stream::{
    encode_f32le, encode_f32le_into, pump_f32le_stream, write_f32le, write_f32le_async,
    F32LeEncoder, F32LeStreamWriter, F32LE_BYTES_PER_SAMPLE,
};
pub use wav::{
    encode_wav, encode_wav_f32, encode_wav_pcm16, read_wav, read_wav_bytes, read_wav_mono,
    write_wav, write_wav_f32, write_wav_pcm16, WavAudio, WavEncoding,
};

#[cfg(all(feature = "cpal-backend", not(target_arch = "wasm32")))]
pub use playback::CpalPlayer;

pub use soltts_contract::{
    AudioChunk, AudioFormat, CancellationToken, SampleFormat, TtsError, TtsResultOf,
};
