# soltts-audio

Audio I/O, streaming, real-time playback, and DSP primitives for SolTTS.

This crate depends on `soltts-contract` for shared types (`AudioFormat`,
`SampleFormat`, `AudioChunk`, `CancellationToken`) and the unified `TtsError`.
It contains no model inference or CLI code.

## Modules

| Module | Contents |
|---|---|
| `wav` | RIFF/WAVE decode (PCM 8/16/24/32-bit, IEEE float 32/64-bit, `WAVE_FORMAT_EXTENSIBLE`) to interleaved `f32`; encode standard PCM16 WAV or IEEE float32 WAV; `read_wav_mono` (downmix + resample, matching `AudioHelper.ReadWav`). |
| `samples` | Format/sample validation, `f32 ↔ i16` conversion (`(short)(clamp(x,-1,1)*32767)`), raw `f32le`/`i16le` encode/decode, mono downmix/upmix, channel conversion. |
| `dsp` | First-order high-pass filter (bit-identical to `HighPassFilter.cs` / `sol_hpf_process`), crossfade/fade-in/fade-out, streaming Hann-windowed sinc resampler, and `AudioPipeline` matching `AudioPipeline.cs`. |
| `stream` | Raw `f32le` chunk encoder and `F32LeStreamWriter` / `pump_f32le_stream` with `CancellationToken` observed before and during async I/O. |
| `ring` | Lock-free SPSC ring buffer (`SpscRingBuffer`, `RingProducer`, `RingConsumer`) with explicit all-or-nothing overflow and empty behavior. |
| `playback` | `AudioPlayer` trait, always-available `NullPlayer` / `MemoryPlayer`, `StreamingPlayback` adapter (DSP pipeline → player), and optional CPAL device backend. |

## Features and platforms

| Feature | Effect |
|---|---|
| *(default)* | Pure Rust, no platform audio dependency. Builds on Windows, Linux, macOS, and wasm. `open_default_player` returns a `Validation` error explaining how to enable a backend. |
| `cpal-backend` | Enables `CpalPlayer` via CPAL: WASAPI (shared mode) on Windows, CoreAudio on macOS, ALSA on Linux. Not available on `wasm32`. |
| `wasapi` | Alias for `cpal-backend` (Windows-oriented name). On non-Windows targets it enables the portable CPAL backend. |

`CpalPlayer::open` opens the default output device, resamples/channel-converts in
the audio callback, honors `PlaybackConfig::low_latency` by requesting the
device's minimum buffer period when the device reports a fixed range, and fills
underruns with silence. `PlaybackConfig::exclusive_mode` is currently advisory
and does not force WASAPI exclusive streams.

## Behavior contracts

- **Ring buffer**: single producer + single consumer; `push_slice` drops the
  whole block and returns `0` when free capacity is insufficient (matching
  `LockFreeWaveProvider`); `pop_into` returns `0` when empty; `push_prefix` is the
  partial-write variant. Capacity is rounded up to a power of two (min 2).
- **Errors**: empty buffers, zero sample rates/channel counts, partial frames,
  non-finite samples, and malformed/truncated/unsupported WAV files return
  `TtsError::Validation` (or `TtsError::Io` for filesystem failures) instead of
  panicking.
- **Streaming**: `f32le` is little-endian raw PCM with no header; cancellation
  yields `TtsError::Cancelled` and stops writing promptly.
- **DSP state**: filters/pipelines/resamplers are `Send` but not `Sync`; use one
  instance per stream from one thread at a time.

## Workspace integration

The workspace root `Cargo.toml` must include this crate:

```toml
[workspace]
members = ["crates/soltts-contract", "crates/soltts-audio"]
```

`cpal` is an optional dependency and is only pulled in by the `cpal-backend` /
`wasapi` features.
