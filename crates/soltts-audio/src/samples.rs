//! Sample format conversion, validation, and channel layout helpers.
//!
//! All in-memory audio uses interleaved `f32` samples normalized to roughly
//! `[-1.0, 1.0]`. Wire encodings follow [`SampleFormat`] from
//! `soltts-contract` (`f32le` / `i16le`).

use soltts_contract::{AudioFormat, SampleFormat, TtsError, TtsResultOf};

/// Validate an [`AudioFormat`] (non-zero sample rate and channel count).
pub fn validate_format(format: AudioFormat) -> TtsResultOf<()> {
    format.validate()
}

/// Validate that `samples` is non-empty and contains only finite values.
pub fn validate_samples(samples: &[f32]) -> TtsResultOf<()> {
    if samples.is_empty() {
        return Err(TtsError::validation(
            "audio sample buffer must not be empty",
        ));
    }
    validate_finite(samples)
}

/// Validate that `samples` contains only finite values (empty is allowed).
pub fn validate_finite(samples: &[f32]) -> TtsResultOf<()> {
    for (index, &sample) in samples.iter().enumerate() {
        if !sample.is_finite() {
            return Err(TtsError::validation(format!(
                "non-finite audio sample at index {index}: {sample}"
            )));
        }
    }
    Ok(())
}

/// Validate an interleaved buffer against its format: usable format, non-empty,
/// whole frames, and finite samples.
pub fn validate_interleaved(samples: &[f32], format: AudioFormat) -> TtsResultOf<()> {
    validate_format(format)?;
    validate_samples(samples)?;
    let channels = usize::from(format.channels);
    if samples.len() % channels != 0 {
        return Err(TtsError::validation(format!(
            "interleaved sample count {} is not a multiple of channel count {channels}",
            samples.len()
        )));
    }
    Ok(())
}

/// Convert one normalized `f32` sample to signed 16-bit PCM.
///
/// Matches the existing .NET/native implementation exactly:
/// `(short)(clamp(x, -1, 1) * 32767)`, truncating toward zero.
///
/// Callers handling untrusted audio should validate finite samples first;
/// non-finite inputs are handled by [`validate_samples`].
#[inline]
pub fn f32_to_i16(sample: f32) -> i16 {
    (sample.clamp(-1.0, 1.0) * 32767.0) as i16
}

/// Convert one signed 16-bit PCM sample to normalized `f32`.
#[inline]
pub fn i16_to_f32(sample: i16) -> f32 {
    f32::from(sample) / 32768.0
}

/// Convert a non-empty float slice to PCM16, validating finite inputs.
pub fn samples_f32_to_i16(samples: &[f32]) -> TtsResultOf<Vec<i16>> {
    validate_samples(samples)?;
    Ok(samples.iter().copied().map(f32_to_i16).collect())
}

/// Convert a non-empty PCM16 slice to normalized floats.
pub fn samples_i16_to_f32(samples: &[i16]) -> TtsResultOf<Vec<f32>> {
    if samples.is_empty() {
        return Err(TtsError::validation("PCM sample buffer must not be empty"));
    }
    Ok(samples.iter().copied().map(i16_to_f32).collect())
}

/// Append `samples` encoded as `format` (little-endian raw PCM) to `out`.
///
/// Rejects empty buffers and non-finite samples. On error `out` is left
/// unchanged.
pub fn encode_samples_into(
    samples: &[f32],
    format: SampleFormat,
    out: &mut Vec<u8>,
) -> TtsResultOf<()> {
    validate_samples(samples)?;
    let bytes_per_sample = format.bytes_per_sample();
    let byte_len = samples
        .len()
        .checked_mul(bytes_per_sample)
        .ok_or_else(|| TtsError::validation("encoded audio size overflows usize"))?;
    out.try_reserve(byte_len).map_err(|err| {
        TtsError::validation(format!(
            "failed to allocate {byte_len} bytes for encoded audio: {err}"
        ))
    })?;

    match format {
        SampleFormat::F32Le => {
            for &sample in samples {
                out.extend_from_slice(&sample.to_le_bytes());
            }
        }
        SampleFormat::I16Le => {
            for &sample in samples {
                out.extend_from_slice(&f32_to_i16(sample).to_le_bytes());
            }
        }
    }
    Ok(())
}

/// Encode non-empty samples to raw little-endian bytes in `format`.
pub fn encode_samples(samples: &[f32], format: SampleFormat) -> TtsResultOf<Vec<u8>> {
    let byte_len = samples
        .len()
        .checked_mul(format.bytes_per_sample())
        .ok_or_else(|| TtsError::validation("encoded audio size overflows usize"))?;
    let mut out = Vec::new();
    out.try_reserve_exact(byte_len).map_err(|err| {
        TtsError::validation(format!(
            "failed to allocate {byte_len} bytes for encoded audio: {err}"
        ))
    })?;
    encode_samples_into(samples, format, &mut out)?;
    Ok(out)
}

/// Decode raw little-endian PCM bytes into interleaved `f32` samples.
///
/// Rejects empty input, byte lengths that are not a whole number of samples,
/// and non-finite float samples.
pub fn decode_samples(bytes: &[u8], format: SampleFormat) -> TtsResultOf<Vec<f32>> {
    if bytes.is_empty() {
        return Err(TtsError::validation(
            "encoded audio buffer must not be empty",
        ));
    }
    let bytes_per_sample = format.bytes_per_sample();
    if bytes.len() % bytes_per_sample != 0 {
        return Err(TtsError::validation(format!(
            "encoded audio length {} is not a multiple of sample size {bytes_per_sample}",
            bytes.len()
        )));
    }
    match format {
        SampleFormat::F32Le => {
            let sample_count = bytes.len() / bytes_per_sample;
            let mut samples = Vec::new();
            samples.try_reserve_exact(sample_count).map_err(|err| {
                TtsError::validation(format!(
                    "failed to allocate {sample_count} decoded samples: {err}"
                ))
            })?;
            for (index, chunk) in bytes.chunks_exact(4).enumerate() {
                let sample = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                if !sample.is_finite() {
                    return Err(TtsError::validation(format!(
                        "non-finite audio sample at index {index}: {sample}"
                    )));
                }
                samples.push(sample);
            }
            Ok(samples)
        }
        SampleFormat::I16Le => {
            let sample_count = bytes.len() / bytes_per_sample;
            let mut samples = Vec::new();
            samples.try_reserve_exact(sample_count).map_err(|err| {
                TtsError::validation(format!(
                    "failed to allocate {sample_count} decoded samples: {err}"
                ))
            })?;
            for chunk in bytes.chunks_exact(2) {
                let sample = i16::from_le_bytes([chunk[0], chunk[1]]);
                samples.push(i16_to_f32(sample));
            }
            Ok(samples)
        }
    }
}

/// Downmix interleaved samples to mono by averaging all channels per frame.
///
/// Mirrors `AudioHelper.ReadWav`'s managed downmix. Rejects zero channels,
/// empty input, non-finite samples, and partial frames.
pub fn downmix_to_mono(samples: &[f32], channels: u16) -> TtsResultOf<Vec<f32>> {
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
    if channels == 1 {
        return Ok(samples.to_vec());
    }
    let frames = samples.len() / channels_usize;
    let mut mono = Vec::new();
    mono.try_reserve_exact(frames).map_err(|err| {
        TtsError::validation(format!("failed to allocate {frames} mono samples: {err}"))
    })?;
    for frame in samples.chunks_exact(channels_usize) {
        let mut sum = 0.0f32;
        for &sample in frame {
            sum += sample;
        }
        mono.push(sum / channels_usize as f32);
    }
    Ok(mono)
}

/// Replicate a mono buffer across `channels` interleaved channels.
pub fn upmix_mono_to_channels(mono: &[f32], channels: u16) -> TtsResultOf<Vec<f32>> {
    if channels == 0 {
        return Err(TtsError::validation("channel count must be greater than 0"));
    }
    validate_samples(mono)?;
    if channels == 1 {
        return Ok(mono.to_vec());
    }
    let channels_usize = usize::from(channels);
    let total = mono
        .len()
        .checked_mul(channels_usize)
        .ok_or_else(|| TtsError::validation("interleaved sample count overflows usize"))?;
    let mut out = Vec::new();
    out.try_reserve_exact(total).map_err(|err| {
        TtsError::validation(format!(
            "failed to allocate {total} interleaved samples: {err}"
        ))
    })?;
    for &sample in mono {
        for _ in 0..channels_usize {
            out.push(sample);
        }
    }
    Ok(out)
}

/// Convert an interleaved buffer between channel counts.
///
/// Mono is replicated to N channels; N channels are averaged to mono; any other
/// layout mismatch downmixes to mono and then replicates to the target layout.
pub fn convert_channels(
    samples: &[f32],
    from_channels: u16,
    to_channels: u16,
) -> TtsResultOf<Vec<f32>> {
    if from_channels == 0 || to_channels == 0 {
        return Err(TtsError::validation(
            "channel counts must be greater than 0",
        ));
    }
    validate_samples(samples)?;
    let from = usize::from(from_channels);
    if samples.len() % from != 0 {
        return Err(TtsError::validation(format!(
            "interleaved sample count {} is not a multiple of channel count {from_channels}",
            samples.len()
        )));
    }
    if from_channels == to_channels {
        return Ok(samples.to_vec());
    }
    if from_channels == 1 {
        return upmix_mono_to_channels(samples, to_channels);
    }
    let mono = downmix_to_mono(samples, from_channels)?;
    upmix_mono_to_channels(&mono, to_channels)
}
