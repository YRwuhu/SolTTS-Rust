//! Audio wire-encoding adapters.
//!
//! Encoding is delegated to the public API of the shared `soltts-audio` crate
//! (`encode_samples` for raw PCM chunks and `encode_wav` for the full WAV
//! response). The server crate only maps contract errors to HTTP responses and
//! keeps a tiny fallback for the legacy "empty audio still yields a valid WAV
//! header" behavior.

use soltts_contract::{AudioFormat, SampleFormat, TtsError, TtsResultOf};

/// Encode samples to raw little-endian PCM in the requested format.
pub fn encode_pcm(samples: &[f32], format: SampleFormat) -> TtsResultOf<Vec<u8>> {
    soltts_audio::samples::encode_samples(samples, format)
}

/// Encode a WAV file matching the legacy `AudioHelper.SaveWav` output
/// (IEEE float32 mono for the default `f32le` format, PCM16 for `i16le`).
pub fn encode_wav(samples: &[f32], format: AudioFormat) -> TtsResultOf<Vec<u8>> {
    if samples.is_empty() {
        return Ok(empty_wav(format));
    }
    soltts_audio::wav::encode_wav(samples, format)
}

fn empty_wav(format: AudioFormat) -> Vec<u8> {
    let channels = format.channels.max(1);
    let bits_per_sample: u16 = match format.sample_format {
        SampleFormat::F32Le => 32,
        SampleFormat::I16Le => 16,
    };
    let format_tag: u16 = match format.sample_format {
        SampleFormat::F32Le => 3, // WAVE_FORMAT_IEEE_FLOAT
        SampleFormat::I16Le => 1, // WAVE_FORMAT_PCM
    };
    let block_align = channels * format.sample_format.bytes_per_sample() as u16;
    let byte_rate = format.sample_rate.saturating_mul(block_align as u32);
    let mut out = Vec::with_capacity(44);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&36u32.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&format_tag.to_le_bytes());
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&format.sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&bits_per_sample.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&0u32.to_le_bytes());
    out
}

/// Convert an encoding error into a `TtsError` without losing its kind.
pub fn map_encode_error(err: TtsError) -> TtsError {
    err
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wav_header_is_ieee_float_mono_32k() {
        let wav = encode_wav(&[0.0, 0.5, -0.5], AudioFormat::DEFAULT).unwrap();
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
        assert_eq!(&wav[12..16], b"fmt ");
        assert_eq!(u16::from_le_bytes([wav[20], wav[21]]), 3);
        assert_eq!(u16::from_le_bytes([wav[22], wav[23]]), 1);
        assert_eq!(
            u32::from_le_bytes([wav[24], wav[25], wav[26], wav[27]]),
            32000
        );
        assert_eq!(u16::from_le_bytes([wav[34], wav[35]]), 32);
        assert_eq!(wav.len(), 44 + 12);
    }

    #[test]
    fn empty_audio_yields_valid_header() {
        let wav = encode_wav(&[], AudioFormat::DEFAULT).unwrap();
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(wav.len(), 44);
        assert_eq!(u32::from_le_bytes([wav[40], wav[41], wav[42], wav[43]]), 0);
    }

    #[test]
    fn pcm_f32le_round_trips() {
        let samples = [1.0f32, -0.25, 0.0];
        let bytes = encode_pcm(&samples, SampleFormat::F32Le).unwrap();
        assert_eq!(bytes.len(), 12);
        for (i, sample) in samples.iter().enumerate() {
            let chunk = &bytes[i * 4..i * 4 + 4];
            assert_eq!(f32::from_le_bytes(chunk.try_into().unwrap()), *sample);
        }
    }

    #[test]
    fn pcm_i16le_matches_audio_crate() {
        let samples = [0.5f32, -0.5];
        let bytes = encode_pcm(&samples, SampleFormat::I16Le).unwrap();
        let expected =
            soltts_audio::samples::encode_samples(&samples, SampleFormat::I16Le).unwrap();
        assert_eq!(bytes, expected);
    }
}
