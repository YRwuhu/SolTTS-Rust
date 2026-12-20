//! Audio utilities: WAV decoding, mono down-mix, resampling and semantic-token
//! stretching used by the VITS vocoder.

use std::fs;
use std::path::Path;

use soltts_contract::TtsError;

/// Maximum reference clip length accepted by `AudioHelper.ReadWav` (seconds).
pub const MAX_REFERENCE_SECONDS: usize = 60;

/// Semantic-token nearest-neighbour stretching (port of `StretchSemanticTokens`).
///
/// If `(speed - 1.0).abs() <= 0.01` the tokens are returned unchanged.
pub fn stretch_semantic_tokens(tokens: &[i64], speed: f32) -> Vec<i64> {
    if tokens.is_empty() {
        return Vec::new();
    }
    if (speed - 1.0).abs() <= 0.01 {
        return tokens.to_vec();
    }
    let ratio = tokens.len() as f32 / speed;
    // .NET Math.Round(double) uses banker's rounding (MidpointRounding.ToEven).
    let rounded = (ratio as f64).round_ties_even();
    let new_len = (rounded as i64).max(1) as usize;
    let mut result = Vec::with_capacity(new_len);
    for i in 0..new_len {
        let mut old_idx = (i as f32 * speed).floor() as i64;
        if old_idx < 0 {
            old_idx = 0;
        }
        let idx = old_idx.min(tokens.len() as i64 - 1) as usize;
        result.push(tokens[idx]);
    }
    result
}

/// Read a reference WAV file (port of `AudioHelper.ReadWav`).
///
/// Supports 8/16/24/32-bit PCM and 32/64-bit IEEE float, standard RIFF/WAVE
/// and WAVE_FORMAT_EXTENSIBLE, down-mixes to mono by averaging channels and
/// resamples to `target_sample_rate`. Reads at most 60 seconds.
pub fn read_wav(path: &Path, target_sample_rate: u32) -> Result<Vec<f32>, TtsError> {
    let bytes = fs::read(path).map_err(|e| TtsError::io_at(path, e))?;
    let (samples, src_rate) = decode_wav_mono(&bytes, path)?;
    let mut out = resample_mono(&samples, src_rate, target_sample_rate);
    let cap = target_sample_rate as usize * MAX_REFERENCE_SECONDS;
    if out.len() > cap {
        out.truncate(cap);
    }
    Ok(out)
}

struct WavInfo {
    format: u16,
    channels: u16,
    sample_rate: u32,
    bits: u16,
}

fn decode_wav_mono(bytes: &[u8], path: &Path) -> Result<(Vec<f32>, u32), TtsError> {
    let err = |msg: String| {
        TtsError::inference(format!("failed to decode WAV '{}': {msg}", path.display()))
    };
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(err("not a RIFF/WAVE file".to_string()));
    }

    let mut info: Option<WavInfo> = None;
    let mut data: Option<&[u8]> = None;
    let mut pos = 12usize;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let body_start = pos + 8;
        if body_start > bytes.len() {
            break;
        }
        let body_end = body_start.saturating_add(size).min(bytes.len());
        let body = &bytes[body_start..body_end];
        match id {
            b"fmt " => {
                if body.len() < 16 {
                    return Err(err("fmt chunk too short".to_string()));
                }
                let mut format = u16::from_le_bytes([body[0], body[1]]);
                let channels = u16::from_le_bytes([body[2], body[3]]);
                let sample_rate = u32::from_le_bytes(body[4..8].try_into().unwrap());
                let bits = u16::from_le_bytes([body[14], body[15]]);
                if format == 0xFFFE && body.len() >= 40 {
                    // WAVE_FORMAT_EXTENSIBLE: first two bytes of SubFormat GUID are the format tag.
                    format = u16::from_le_bytes([body[24], body[25]]);
                }
                info = Some(WavInfo {
                    format,
                    channels,
                    sample_rate,
                    bits,
                });
            }
            b"data" => data = Some(body),
            _ => {}
        }
        // Chunks are word-aligned.
        let next = body_start + size + (size & 1);
        if next <= pos {
            break;
        }
        pos = next;
    }

    let info = info.ok_or_else(|| err("missing fmt chunk".to_string()))?;
    let data = data.ok_or_else(|| err("missing data chunk".to_string()))?;
    if info.channels == 0 {
        return Err(err("zero channels".to_string()));
    }
    if info.sample_rate == 0 {
        return Err(err("zero sample rate".to_string()));
    }
    let channels = info.channels as usize;
    let bytes_per_sample = (info.bits as usize).div_ceil(8);
    if bytes_per_sample == 0 {
        return Err(err("invalid bit depth".to_string()));
    }
    let frame_bytes = channels * bytes_per_sample;
    if frame_bytes == 0 {
        return Err(err("invalid frame size".to_string()));
    }

    let decode = |frame: &[u8]| -> Result<Vec<f32>, String> {
        let mut vals = Vec::with_capacity(channels);
        for c in 0..channels {
            let b = &frame[c * bytes_per_sample..(c + 1) * bytes_per_sample];
            let v = match info.format {
                1 => match info.bits {
                    8 => (b[0] as f32 - 128.0) / 128.0,
                    16 => i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0,
                    24 => {
                        let raw =
                            ((b[0] as i32) | ((b[1] as i32) << 8) | ((b[2] as i32) << 16)) << 8;
                        (raw >> 8) as f32 / 8_388_608.0
                    }
                    32 => i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32 / 2_147_483_648.0,
                    other => return Err(format!("unsupported PCM bit depth {other}")),
                },
                3 => match info.bits {
                    32 => f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
                    64 => f64::from_le_bytes(b.try_into().unwrap()) as f32,
                    other => return Err(format!("unsupported float bit depth {other}")),
                },
                other => return Err(format!("unsupported WAV format tag {other}")),
            };
            vals.push(v);
        }
        Ok(vals)
    };

    let frames = data.len() / frame_bytes;
    let mut mono = Vec::with_capacity(frames);
    for f in 0..frames {
        let frame = &data[f * frame_bytes..(f + 1) * frame_bytes];
        let vals = decode(frame).map_err(&err)?;
        if channels == 1 {
            mono.push(vals[0]);
        } else {
            let mut sum = 0.0f32;
            for v in &vals {
                sum += *v;
            }
            mono.push(sum / channels as f32);
        }
    }
    Ok((mono, info.sample_rate))
}

/// Windowed-sinc mono resampler.
///
/// Uses a Hann-windowed sinc kernel (32 taps, cutoff scaled for decimation) and
/// per-output normalization. This approximates NAudio's `WdlResamplingSampleProvider`.
pub fn resample_mono(input: &[f32], src_rate: u32, dst_rate: u32) -> Vec<f32> {
    if src_rate == dst_rate || input.is_empty() {
        return input.to_vec();
    }
    let src = src_rate as f64;
    let dst = dst_rate as f64;
    let out_len = ((input.len() as f64) * dst / src).round().max(1.0) as usize;
    let cutoff = (dst / src).min(1.0) * 0.96;
    let half = 16i64;
    let step = src / dst;
    let mut out = Vec::with_capacity(out_len);
    let n = input.len() as i64;
    for i in 0..out_len {
        let t = i as f64 * step;
        let center = t.floor() as i64;
        let mut acc = 0.0f64;
        let mut wsum = 0.0f64;
        for k in (center - half + 1)..=(center + half) {
            if k < 0 || k >= n {
                continue;
            }
            let d = t - k as f64;
            let x = d * cutoff;
            let sinc = if x.abs() < 1e-8 {
                1.0
            } else {
                let px = std::f64::consts::PI * x;
                px.sin() / px
            };
            let win = 0.5 + 0.5 * (std::f64::consts::PI * d / half as f64).cos();
            let w = sinc * win;
            acc += w * input[k as usize] as f64;
            wsum += w;
        }
        let v = if wsum.abs() > 1e-12 { acc / wsum } else { 0.0 };
        out.push(v as f32);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stretch_identity_and_ratio() {
        let t = vec![1, 2, 3, 4, 5, 6, 7, 8];
        assert_eq!(stretch_semantic_tokens(&t, 1.0), t);
        assert_eq!(stretch_semantic_tokens(&t, 1.01), t);
        let fast = stretch_semantic_tokens(&t, 2.0);
        assert_eq!(fast, vec![1, 3, 5, 7]);
        let slow = stretch_semantic_tokens(&t, 0.5);
        assert_eq!(slow.len(), 16);
        assert_eq!(slow[0], 1);
        assert_eq!(slow[1], 1);
        assert_eq!(slow[2], 2);
        assert_eq!(slow[15], 8);
    }

    #[test]
    fn resample_lengths() {
        let x = vec![0.0f32; 4800];
        let y16 = resample_mono(&x, 48000, 16000);
        assert_eq!(y16.len(), 1600);
        let y32 = resample_mono(&x, 48000, 32000);
        assert_eq!(y32.len(), 3200);
    }

    #[test]
    fn decodes_wav_header() {
        // 1-channel 16-bit PCM sine-ish
        let samples: Vec<i16> = vec![0, 16384, -16384, 32767];
        let data: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
        let mut wav = Vec::new();
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36u32 + data.len() as u32).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&32000u32.to_le_bytes());
        wav.extend_from_slice(&64000u32.to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&(data.len() as u32).to_le_bytes());
        wav.extend_from_slice(&data);
        let (decoded, rate) = decode_wav_mono(&wav, Path::new("test.wav")).unwrap();
        assert_eq!(rate, 32000);
        assert_eq!(decoded.len(), 4);
        assert!((decoded[1] - 0.5).abs() < 1e-4);
    }
}
