//! Reusable DSP primitives: high-pass filter, crossfade/fade, resampling, and
//! the chunk-oriented playback pipeline used by SolTTS streaming playback.
//!
//! All DSP types here are plain owned state and are `Send` but not `Sync`:
//! process one audio stream from one thread at a time. Wrap in a mutex if
//! shared access is required.

use std::f32::consts::PI;
use std::f64::consts::PI as PI_F64;

use soltts_contract::{TtsError, TtsResultOf};

use crate::samples::{f32_to_i16, validate_finite, validate_samples};

/// Validate a sample rate.
fn validate_rate(rate: u32, label: &str) -> TtsResultOf<()> {
    if rate == 0 {
        return Err(TtsError::validation(format!(
            "{label} sample rate must be greater than 0"
        )));
    }
    Ok(())
}

/// First-order high-pass filter removing DC offset, bit-compatible with the
/// .NET `HighPassFilter` and `native/sol_audio::sol_hpf_process`.
#[derive(Debug, Clone)]
pub struct HighPassFilter {
    alpha: f32,
    prev_input: f32,
    prev_output: f32,
}

impl HighPassFilter {
    /// Create a filter for `sample_rate` Hz and `cutoff_hz`.
    pub fn new(sample_rate: f32, cutoff_hz: f32) -> TtsResultOf<Self> {
        if !sample_rate.is_finite() || sample_rate <= 0.0 {
            return Err(TtsError::validation(format!(
                "high-pass sample rate must be finite and > 0, got {sample_rate}"
            )));
        }
        if !cutoff_hz.is_finite() || cutoff_hz <= 0.0 {
            return Err(TtsError::validation(format!(
                "high-pass cutoff must be finite and > 0, got {cutoff_hz}"
            )));
        }
        Ok(Self {
            alpha: hpf_alpha(sample_rate, cutoff_hz),
            prev_input: 0.0,
            prev_output: 0.0,
        })
    }

    /// Filter coefficient `rc / (rc + dt)`, matching the managed/native math.
    pub fn alpha(&self) -> f32 {
        self.alpha
    }

    /// Reset filter memory to silence.
    pub fn reset(&mut self) {
        self.prev_input = 0.0;
        self.prev_output = 0.0;
    }

    /// Filter `samples` in place. Rejects non-finite input.
    ///
    /// The arithmetic order is identical to `HighPassFilter.Process`:
    /// `alpha * (prev_output + input - prev_input)`.
    pub fn process(&mut self, samples: &mut [f32]) -> TtsResultOf<()> {
        validate_finite(samples)?;
        let mut prev_input = self.prev_input;
        let mut prev_output = self.prev_output;
        for sample in samples.iter_mut() {
            let input = *sample;
            let output = self.alpha * (prev_output + input - prev_input);
            prev_input = input;
            prev_output = output;
            *sample = output;
        }
        self.prev_input = prev_input;
        self.prev_output = prev_output;
        Ok(())
    }

    /// Filter `samples` returning a new buffer, leaving the input untouched.
    pub fn process_to_vec(&mut self, samples: &[f32]) -> TtsResultOf<Vec<f32>> {
        validate_finite(samples)?;
        let mut out = samples.to_vec();
        self.process(&mut out)?;
        Ok(out)
    }
}

/// Compute the first-order high-pass coefficient.
///
/// Returns `0.0` for invalid parameters instead of panicking, matching the
/// native FFI helper.
pub fn hpf_alpha(sample_rate: f32, cutoff_hz: f32) -> f32 {
    if !sample_rate.is_finite() || !cutoff_hz.is_finite() || sample_rate <= 0.0 || cutoff_hz <= 0.0
    {
        return 0.0;
    }
    let rc = 1.0f32 / (2.0f32 * PI * cutoff_hz);
    let dt = 1.0f32 / sample_rate;
    rc / (rc + dt)
}

/// Crossfade `dst` (fading in) with `src` (previous tail, fading out):
/// `dst[i] = src[i] * (1 - a) + dst[i] * a`, `a = i / denom`.
///
/// Bit-compatible with `AudioPipeline` and `sol_crossfade`.
pub fn crossfade(dst: &mut [f32], src: &[f32], denom: usize) -> TtsResultOf<()> {
    if dst.is_empty() {
        return Ok(());
    }
    if denom == 0 {
        return Err(TtsError::validation("crossfade denominator must be > 0"));
    }
    if src.len() < dst.len() {
        return Err(TtsError::validation(format!(
            "crossfade source length {} is shorter than destination length {}",
            src.len(),
            dst.len()
        )));
    }
    validate_finite(dst)?;
    validate_finite(&src[..dst.len()])?;
    let denom = denom as f32;
    for (i, out) in dst.iter_mut().enumerate() {
        let alpha = i as f32 / denom;
        *out = src[i] * (1.0 - alpha) + *out * alpha;
    }
    Ok(())
}

/// Linear fade-out starting at `samples[start..start + n]`.
///
/// Matches `sol_fade_out`: multiplies by `1 - i / denom`.
pub fn fade_out(samples: &mut [f32], start: usize, n: usize, denom: usize) -> TtsResultOf<()> {
    if n == 0 {
        return Ok(());
    }
    if denom == 0 {
        return Err(TtsError::validation("fade-out denominator must be > 0"));
    }
    let end = start
        .checked_add(n)
        .ok_or_else(|| TtsError::validation("fade-out range overflows usize"))?;
    if end > samples.len() {
        return Err(TtsError::validation(format!(
            "fade-out range {start}..{end} exceeds buffer length {}",
            samples.len()
        )));
    }
    validate_finite(&samples[..end])?;
    let denom = denom as f32;
    for (i, sample) in samples[start..end].iter_mut().enumerate() {
        let factor = 1.0 - i as f32 / denom;
        *sample *= factor;
    }
    Ok(())
}

/// Linear fade-in over `samples[..n]`: multiplies sample `i` by `i / denom`.
pub fn fade_in(samples: &mut [f32], n: usize, denom: usize) -> TtsResultOf<()> {
    if n == 0 {
        return Ok(());
    }
    if denom == 0 {
        return Err(TtsError::validation("fade-in denominator must be > 0"));
    }
    if n > samples.len() {
        return Err(TtsError::validation(format!(
            "fade-in length {n} exceeds buffer length {}",
            samples.len()
        )));
    }
    validate_finite(&samples[..n])?;
    let denom = denom as f32;
    for (i, sample) in samples[..n].iter_mut().enumerate() {
        *sample *= i as f32 / denom;
    }
    Ok(())
}

/// Multiply every sample by a finite gain.
pub fn apply_gain(samples: &mut [f32], gain: f32) -> TtsResultOf<()> {
    if !gain.is_finite() {
        return Err(TtsError::validation(format!(
            "gain must be finite, got {gain}"
        )));
    }
    validate_finite(samples)?;
    for sample in samples.iter_mut() {
        *sample *= gain;
    }
    Ok(())
}

/// Streaming chunk pipeline matching `SolTTS.Core/Core/AudioPipeline.cs`.
///
/// Order per chunk: high-pass filter, crossfade with the previous chunk's tail,
/// hold back the current tail until the next chunk, and on the final chunk
/// apply a fade-out instead of holding back a tail.
#[derive(Debug, Clone)]
pub struct AudioPipeline {
    sample_rate: u32,
    crossfade_samples: usize,
    hpf: HighPassFilter,
    prev_tail: Vec<f32>,
    prev_tail_len: usize,
}

impl AudioPipeline {
    /// Create a pipeline matching C# defaults: 20 ms crossfade and 20 Hz HPF.
    pub fn new(sample_rate: u32) -> TtsResultOf<Self> {
        Self::with_options(sample_rate, 20, 20.0)
    }

    /// Create a pipeline with an explicit crossfade duration in milliseconds
    /// and high-pass cutoff in Hz.
    pub fn with_options(
        sample_rate: u32,
        crossfade_ms: u32,
        hp_cutoff_hz: f32,
    ) -> TtsResultOf<Self> {
        validate_rate(sample_rate, "pipeline")?;
        let crossfade_samples =
            ((u64::from(sample_rate) * u64::from(crossfade_ms)) / 1000) as usize;
        let hpf = HighPassFilter::new(sample_rate as f32, hp_cutoff_hz)?;
        Ok(Self {
            sample_rate,
            crossfade_samples,
            hpf,
            prev_tail: vec![0.0; crossfade_samples],
            prev_tail_len: 0,
        })
    }

    /// Sample rate this pipeline was configured for.
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Crossfade length in samples.
    pub fn crossfade_samples(&self) -> usize {
        self.crossfade_samples
    }

    /// Number of samples currently held back for the next crossfade.
    pub fn pending_tail_len(&self) -> usize {
        self.prev_tail_len
    }

    /// Reset filter memory and pending crossfade tail.
    pub fn reset(&mut self) {
        self.hpf.reset();
        self.prev_tail.fill(0.0);
        self.prev_tail_len = 0;
    }

    /// Process one mono chunk in place and return the number of samples that
    /// are ready to play (`input[..ready]`).
    ///
    /// Mirrors `AudioPipeline.ProcessChunk(input, length, isFinal)`. Rejects
    /// non-finite input.
    pub fn process_chunk(&mut self, input: &mut [f32], is_final: bool) -> TtsResultOf<usize> {
        validate_finite(input)?;
        self.hpf.process(input)?;

        let length = input.len();
        let mut effective_len = length;

        // Blend with the previous chunk's tail when both chunks are long enough.
        if self.prev_tail_len > 0 && effective_len > self.crossfade_samples {
            crossfade(
                &mut input[..self.crossfade_samples],
                &self.prev_tail,
                self.crossfade_samples,
            )?;
        }

        if !is_final && effective_len > self.crossfade_samples {
            // Hide the tail; it is blended into the next chunk.
            self.prev_tail
                .copy_from_slice(&input[effective_len - self.crossfade_samples..]);
            self.prev_tail_len = self.crossfade_samples;
            effective_len -= self.crossfade_samples;
        } else {
            if is_final && effective_len > self.crossfade_samples {
                let start = effective_len - self.crossfade_samples;
                fade_out(input, start, self.crossfade_samples, self.crossfade_samples)?;
            }
            self.prev_tail_len = 0;
        }

        Ok(effective_len)
    }

    /// Process one chunk and convert the ready samples to PCM16
    /// (`(short)(clamp(x, -1, 1) * 32767)`, matching the managed pipeline).
    pub fn process_chunk_to_pcm16(
        &mut self,
        input: &mut [f32],
        is_final: bool,
    ) -> TtsResultOf<Vec<i16>> {
        let ready = self.process_chunk(input, is_final)?;
        Ok(input[..ready].iter().copied().map(f32_to_i16).collect())
    }
}

/// Streaming band-limited resampler for interleaved audio.
///
/// Uses a Hann-windowed sinc kernel and maintains input history across calls,
/// so it can be used on every streaming chunk. Processing is single-threaded.
#[derive(Debug, Clone)]
pub struct Resampler {
    input_rate: u32,
    output_rate: u32,
    channels: usize,
    half_taps: usize,
    cutoff: f64,
    /// Interleaved input history frames.
    buffer: Vec<f32>,
    /// Absolute input frame index of `buffer[0]`.
    buffer_start: i64,
    /// Total input frames received.
    total_input_frames: i64,
    /// Next absolute output frame index to produce.
    next_output_frame: i64,
}

impl Resampler {
    /// Create a resampler converting `input_rate` to `output_rate`.
    pub fn new(input_rate: u32, output_rate: u32, channels: u16) -> TtsResultOf<Self> {
        validate_rate(input_rate, "input")?;
        validate_rate(output_rate, "output")?;
        if channels == 0 {
            return Err(TtsError::validation("channel count must be greater than 0"));
        }
        let ratio = f64::from(output_rate) / f64::from(input_rate);
        let cutoff = if input_rate == output_rate {
            1.0
        } else {
            ratio.min(1.0) * 0.95
        };
        Ok(Self {
            input_rate,
            output_rate,
            channels: usize::from(channels),
            half_taps: 16,
            cutoff,
            buffer: Vec::new(),
            buffer_start: 0,
            total_input_frames: 0,
            next_output_frame: 0,
        })
    }

    /// Input sample rate in Hz.
    pub fn input_rate(&self) -> u32 {
        self.input_rate
    }

    /// Output sample rate in Hz.
    pub fn output_rate(&self) -> u32 {
        self.output_rate
    }

    /// Interleaved channel count.
    pub fn channels(&self) -> u16 {
        self.channels as u16
    }

    /// Prepare for a new independent stream, discarding history.
    pub fn reset(&mut self) {
        self.buffer.clear();
        self.buffer_start = 0;
        self.total_input_frames = 0;
        self.next_output_frame = 0;
    }

    fn frames_available(&self) -> i64 {
        (self.buffer.len() / self.channels) as i64
    }

    /// Feed interleaved input frames and return all output frames that can be
    /// produced without look-ahead beyond the supplied input.
    ///
    /// `input` must contain a non-empty whole number of frames with finite
    /// samples.
    pub fn push(&mut self, input: &[f32]) -> TtsResultOf<Vec<f32>> {
        let mut out = Vec::new();
        self.push_into(input, &mut out)?;
        Ok(out)
    }

    /// Same as [`Resampler::push`], appending output to `out`.
    pub fn push_into(&mut self, input: &[f32], out: &mut Vec<f32>) -> TtsResultOf<()> {
        if input.is_empty() {
            return Err(TtsError::validation(
                "resampler input buffer must not be empty",
            ));
        }
        validate_finite(input)?;
        if input.len() % self.channels != 0 {
            return Err(TtsError::validation(format!(
                "resampler input length {} is not a multiple of channel count {}",
                input.len(),
                self.channels
            )));
        }
        if self.input_rate == self.output_rate {
            out.extend_from_slice(input);
            return Ok(());
        }
        let incoming_frames = (input.len() / self.channels) as i64;
        self.buffer.extend_from_slice(input);
        self.total_input_frames += incoming_frames;
        self.produce_into(false, out)
    }

    /// Flush remaining output frames, zero-padding the tail of the kernel.
    pub fn finish(&mut self) -> TtsResultOf<Vec<f32>> {
        let mut out = Vec::new();
        self.finish_into(&mut out)?;
        Ok(out)
    }

    /// Same as [`Resampler::finish`], appending output to `out`.
    pub fn finish_into(&mut self, out: &mut Vec<f32>) -> TtsResultOf<()> {
        if self.input_rate == self.output_rate {
            return Ok(());
        }
        self.produce_into(true, out)
    }

    fn produce_into(&mut self, flush: bool, out: &mut Vec<f32>) -> TtsResultOf<()> {
        let channels = self.channels;
        let buffer_frames = self.frames_available();
        let half = self.half_taps as i64;
        if buffer_frames == 0 {
            return Ok(());
        }
        let rate_ratio = f64::from(self.input_rate) / f64::from(self.output_rate);
        if self.next_output_frame < 0 {
            self.next_output_frame = 0;
        }

        loop {
            let t = self.next_output_frame as f64 * rate_ratio;
            let center = t.floor() as i64;
            let right_edge = center + half;
            if !flush && right_edge >= self.buffer_start + buffer_frames {
                break;
            }
            if flush && t >= self.total_input_frames as f64 {
                break;
            }
            let frac = t - center as f64;
            for channel in 0..channels {
                let mut acc = 0.0f64;
                for k in -half..=half {
                    let frame = center + k;
                    if frame < self.buffer_start || frame >= self.buffer_start + buffer_frames {
                        continue;
                    }
                    let dist = frac - k as f64;
                    let x = dist / half as f64;
                    if x.abs() >= 1.0 {
                        continue;
                    }
                    let sinc = {
                        let a = PI_F64 * self.cutoff * dist;
                        if a.abs() < 1e-12 {
                            1.0
                        } else {
                            (a.sin() / a) * self.cutoff
                        }
                    };
                    let window = 0.5 * (1.0 + (PI_F64 * x).cos());
                    let weight = sinc * window;
                    let idx = (frame - self.buffer_start) as usize * channels + channel;
                    acc += f64::from(self.buffer[idx]) * weight;
                }
                out.push(acc as f32);
            }
            self.next_output_frame += 1;
        }

        if !flush {
            let next_t = self.next_output_frame as f64 * rate_ratio;
            let keep_from = (next_t.floor() as i64 - half).max(self.buffer_start);
            let drop_frames = (keep_from - self.buffer_start).max(0) as usize;
            if drop_frames > 0 {
                let drop_samples = drop_frames * channels;
                if drop_samples >= self.buffer.len() {
                    self.buffer.clear();
                    self.buffer_start = keep_from;
                } else {
                    self.buffer.drain(..drop_samples);
                    self.buffer_start = keep_from;
                }
            }
        } else {
            self.buffer.clear();
            self.buffer_start = self.total_input_frames;
        }

        Ok(())
    }
}

/// One-shot band-limited resampling of interleaved samples.
pub fn resample(
    samples: &[f32],
    input_rate: u32,
    output_rate: u32,
    channels: u16,
) -> TtsResultOf<Vec<f32>> {
    if channels == 0 {
        return Err(TtsError::validation("channel count must be greater than 0"));
    }
    validate_samples(samples)?;
    let channels_usize = usize::from(channels);
    if samples.len() % channels_usize != 0 {
        return Err(TtsError::validation(format!(
            "interleaved sample count {} is not a multiple of channel count {channels}",
            samples.len()
        )));
    }
    let mut resampler = Resampler::new(input_rate, output_rate, channels)?;
    if input_rate == output_rate {
        return Ok(samples.to_vec());
    }
    let mut out = resampler.push(samples)?;
    out.extend(resampler.finish()?);
    Ok(out)
}
