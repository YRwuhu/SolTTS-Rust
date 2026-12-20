//! RIFF/WAVE reading and writing.
//!
//! * [`read_wav`] / [`read_wav_bytes`] accept standard PCM WAV (8/16/24/32-bit
//!   integer) and IEEE float WAV (32/64-bit), including `WAVE_FORMAT_EXTENSIBLE`
//!   PCM/float files, and normalize samples to interleaved `f32`.
//! * [`write_wav`] / [`encode_wav`] write standard PCM16 WAV
//!   (`SampleFormat::I16Le`) or IEEE float32 WAV (`SampleFormat::F32Le`),
//!   matching the existing .NET `AudioHelper.SaveWav` float format and
//!   providing standard PCM output for external players.
//!
//! All malformed inputs (bad RIFF headers, truncated chunks, unsupported
//! encodings, non-finite float samples, empty audio) return a [`TtsError`]
//! instead of panicking.

use std::fs;
use std::path::Path;

use soltts_contract::{AudioFormat, SampleFormat, TtsError, TtsResultOf};

use crate::samples::{f32_to_i16, validate_format, validate_interleaved};

const FORMAT_PCM: u16 = 0x0001;
const FORMAT_IEEE_FLOAT: u16 = 0x0003;
const FORMAT_EXTENSIBLE: u16 = 0xFFFE;

/// Decoded WAV audio, normalized to interleaved `f32`.
#[derive(Debug, Clone, PartialEq)]
pub struct WavAudio {
    /// Sample rate and channel count; `sample_format` is always
    /// [`SampleFormat::F32Le`] for in-memory samples.
    pub format: AudioFormat,
    /// Interleaved normalized samples.
    pub samples: Vec<f32>,
    /// Original container encoding (PCM integer width or float width).
    pub source_encoding: WavEncoding,
}

/// Original sample encoding of a decoded WAV file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WavEncoding {
    /// Unsigned 8-bit PCM.
    Pcm8,
    /// Signed 16-bit PCM.
    Pcm16,
    /// Signed 24-bit PCM.
    Pcm24,
    /// Signed 32-bit PCM.
    Pcm32,
    /// IEEE-754 32-bit float.
    Float32,
    /// IEEE-754 64-bit float.
    Float64,
}

impl WavAudio {
    /// Number of frames (samples per channel).
    pub fn frames(&self) -> usize {
        self.samples.len() / usize::from(self.format.channels)
    }

    /// Duration in seconds.
    pub fn duration_secs(&self) -> f64 {
        self.format.duration_secs(self.samples.len())
    }

    /// Return a mono mixdown (average across channels).
    pub fn to_mono(&self) -> TtsResultOf<Vec<f32>> {
        crate::samples::downmix_to_mono(&self.samples, self.format.channels)
    }
}

fn malformed(message: impl Into<String>) -> TtsError {
    TtsError::validation(format!("malformed WAV: {}", message.into()))
}

fn read_u16_le(bytes: &[u8], offset: usize) -> Option<u16> {
    let slice = bytes.get(offset..offset.checked_add(2)?)?;
    Some(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32_le(bytes: &[u8], offset: usize) -> Option<u32> {
    let slice = bytes.get(offset..offset.checked_add(4)?)?;
    Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

/// Decode a WAV file from disk.
pub fn read_wav(path: impl AsRef<Path>) -> TtsResultOf<WavAudio> {
    let path = path.as_ref();
    let bytes = fs::read(path).map_err(|err| TtsError::io_at(path, err))?;
    read_wav_bytes(&bytes)
}

/// Decode WAV bytes into interleaved normalized `f32`.
pub fn read_wav_bytes(bytes: &[u8]) -> TtsResultOf<WavAudio> {
    if bytes.len() < 12 {
        return Err(malformed("file is shorter than a RIFF/WAVE header"));
    }
    if &bytes[0..4] != b"RIFF" {
        return Err(malformed("missing 'RIFF' signature"));
    }
    if &bytes[8..12] != b"WAVE" {
        return Err(malformed("missing 'WAVE' signature"));
    }

    let mut cursor = 12usize;
    let mut fmt: Option<WavFmt> = None;
    let mut data_ranges: Vec<(usize, usize)> = Vec::new();

    while cursor < bytes.len() {
        if bytes.len() - cursor < 8 {
            return Err(malformed("truncated chunk header"));
        }
        let chunk_id = &bytes[cursor..cursor + 4];
        let chunk_size = read_u32_le(bytes, cursor + 4)
            .ok_or_else(|| malformed("truncated chunk size"))? as usize;
        let payload_start = cursor + 8;
        let payload_end = payload_start
            .checked_add(chunk_size)
            .ok_or_else(|| malformed("chunk size overflows address space"))?;
        if payload_end > bytes.len() {
            return Err(malformed(format!(
                "chunk '{}' size {chunk_size} extends past end of file",
                String::from_utf8_lossy(chunk_id)
            )));
        }

        if chunk_id == b"fmt " {
            if fmt.is_some() {
                return Err(malformed("duplicate 'fmt ' chunk"));
            }
            fmt = Some(parse_fmt(&bytes[payload_start..payload_end])?);
        } else if chunk_id == b"data" {
            data_ranges.push((payload_start, payload_end));
        }

        // Chunks are word-aligned; odd-sized chunks have one pad byte.
        cursor = payload_end
            .checked_add(chunk_size & 1)
            .ok_or_else(|| malformed("chunk offset overflows address space"))?;
        if cursor > bytes.len() && payload_end < bytes.len() {
            // Missing final pad byte is tolerated only at EOF.
            cursor = bytes.len();
        }
    }

    let fmt = fmt.ok_or_else(|| malformed("missing 'fmt ' chunk"))?;
    if data_ranges.is_empty() {
        return Err(malformed("missing 'data' chunk"));
    }

    let channels = fmt.channels;
    let sample_rate = fmt.sample_rate;
    let encoding = fmt.encoding;
    let bytes_per_sample = encoding.bytes_per_sample();
    let frame_size = usize::from(channels) * bytes_per_sample;

    let mut total_data_bytes = 0usize;
    for &(start, end) in &data_ranges {
        let len = end - start;
        if len % frame_size != 0 {
            return Err(malformed(format!(
                "'data' chunk length {len} is not a multiple of frame size {frame_size}"
            )));
        }
        total_data_bytes = total_data_bytes
            .checked_add(len)
            .ok_or_else(|| malformed("total data size overflows address space"))?;
    }
    if total_data_bytes == 0 {
        return Err(TtsError::validation("WAV contains no audio samples"));
    }

    let sample_count = total_data_bytes / bytes_per_sample;
    let mut samples = Vec::new();
    samples.try_reserve_exact(sample_count).map_err(|err| {
        TtsError::validation(format!(
            "failed to allocate {sample_count} samples for WAV decoding: {err}"
        ))
    })?;

    for &(start, end) in &data_ranges {
        let data = &bytes[start..end];
        decode_pcm(data, encoding, &mut samples)?;
    }

    Ok(WavAudio {
        format: AudioFormat::new(sample_rate, channels, SampleFormat::F32Le),
        samples,
        source_encoding: encoding,
    })
}

struct WavFmt {
    encoding: WavEncoding,
    channels: u16,
    sample_rate: u32,
}

impl WavEncoding {
    fn bytes_per_sample(self) -> usize {
        match self {
            Self::Pcm8 => 1,
            Self::Pcm16 => 2,
            Self::Pcm24 => 3,
            Self::Pcm32 | Self::Float32 => 4,
            Self::Float64 => 8,
        }
    }
}

fn parse_fmt(payload: &[u8]) -> TtsResultOf<WavFmt> {
    if payload.len() < 16 {
        return Err(malformed(format!(
            "'fmt ' chunk is too short ({} bytes, need at least 16)",
            payload.len()
        )));
    }
    let field = |offset, what: &str| -> TtsResultOf<u16> {
        read_u16_le(payload, offset)
            .ok_or_else(|| malformed(format!("'fmt ' chunk is truncated before {what}")))
    };
    let mut format_tag = field(0, "format tag")?;
    let channels = field(2, "channel count")?;
    let sample_rate = read_u32_le(payload, 4)
        .ok_or_else(|| malformed("'fmt ' chunk is truncated before sample rate"))?;
    let block_align = field(12, "block align")?;
    let bits_per_sample = field(14, "bits per sample")?;

    if format_tag == FORMAT_EXTENSIBLE {
        if payload.len() < 40 {
            return Err(malformed(
                "WAVE_FORMAT_EXTENSIBLE 'fmt ' chunk is shorter than 40 bytes",
            ));
        }
        let cb_size = field(16, "cbSize")?;
        if cb_size < 22 {
            return Err(malformed(format!(
                "WAVE_FORMAT_EXTENSIBLE cbSize is {cb_size}, expected at least 22"
            )));
        }
        // The first two bytes of the SubFormat GUID hold the actual format tag;
        // the remaining 14 bytes are the fixed KSDATAFORMAT_SUBTYPE tail.
        format_tag = field(24, "subformat tag")?;
        let tail = &payload[26..40];
        const STANDARD_TAIL: [u8; 14] = [
            0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
        ];
        if tail != STANDARD_TAIL {
            return Err(malformed(
                "WAVE_FORMAT_EXTENSIBLE subformat GUID is not a standard PCM/float GUID",
            ));
        }
    }

    if channels == 0 {
        return Err(malformed("channel count is 0"));
    }
    if sample_rate == 0 {
        return Err(malformed("sample rate is 0"));
    }

    let encoding = match (format_tag, bits_per_sample) {
        (FORMAT_PCM, 8) => WavEncoding::Pcm8,
        (FORMAT_PCM, 16) => WavEncoding::Pcm16,
        (FORMAT_PCM, 24) => WavEncoding::Pcm24,
        (FORMAT_PCM, 32) => WavEncoding::Pcm32,
        (FORMAT_IEEE_FLOAT, 32) => WavEncoding::Float32,
        (FORMAT_IEEE_FLOAT, 64) => WavEncoding::Float64,
        (FORMAT_PCM, bits) => {
            return Err(malformed(format!(
                "unsupported PCM bit depth {bits} (supported: 8, 16, 24, 32)"
            )))
        }
        (FORMAT_IEEE_FLOAT, bits) => {
            return Err(malformed(format!(
                "unsupported IEEE float bit depth {bits} (supported: 32, 64)"
            )))
        }
        (other, _) => {
            return Err(malformed(format!(
                "unsupported WAV format tag 0x{other:04X}"
            )))
        }
    };

    let expected_align = usize::from(channels) * encoding.bytes_per_sample();
    if block_align != 0 && usize::from(block_align) != expected_align {
        return Err(malformed(format!(
            "block align {block_align} does not match channels {channels} * bytes/sample {}",
            encoding.bytes_per_sample()
        )));
    }

    Ok(WavFmt {
        encoding,
        channels,
        sample_rate,
    })
}

fn decode_pcm(data: &[u8], encoding: WavEncoding, out: &mut Vec<f32>) -> TtsResultOf<()> {
    match encoding {
        WavEncoding::Pcm8 => {
            for &byte in data {
                out.push((f32::from(byte) - 128.0) / 128.0);
            }
        }
        WavEncoding::Pcm16 => {
            for chunk in data.chunks_exact(2) {
                let value = i16::from_le_bytes([chunk[0], chunk[1]]);
                out.push(f32::from(value) / 32768.0);
            }
        }
        WavEncoding::Pcm24 => {
            for chunk in data.chunks_exact(3) {
                let raw = i32::from_le_bytes([0, chunk[0], chunk[1], chunk[2]]);
                let value = raw >> 8; // sign-extend 24-bit two's complement
                out.push(value as f32 / 8_388_608.0);
            }
        }
        WavEncoding::Pcm32 => {
            for chunk in data.chunks_exact(4) {
                let value = i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                out.push(value as f32 / 2_147_483_648.0);
            }
        }
        WavEncoding::Float32 => {
            for chunk in data.chunks_exact(4) {
                let value = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                if !value.is_finite() {
                    return Err(TtsError::validation(format!(
                        "non-finite float sample in WAV at sample index {}",
                        out.len()
                    )));
                }
                out.push(value);
            }
        }
        WavEncoding::Float64 => {
            for chunk in data.chunks_exact(8) {
                let value = f64::from_le_bytes([
                    chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
                ]);
                if !value.is_finite() {
                    return Err(TtsError::validation(format!(
                        "non-finite float sample in WAV at sample index {}",
                        out.len()
                    )));
                }
                out.push(value as f32);
            }
        }
    }
    Ok(())
}

/// Encode interleaved `f32` samples as a WAV byte stream.
///
/// `format.sample_format` selects the container encoding:
/// * [`SampleFormat::I16Le`] writes standard PCM16 WAV (format tag 1).
/// * [`SampleFormat::F32Le`] writes IEEE float32 WAV (format tag 3), matching
///   the existing .NET `AudioHelper.SaveWav`.
///
/// Rejects invalid formats, empty buffers, non-finite samples, partial frames,
/// and files larger than the 32-bit RIFF size limit.
pub fn encode_wav(samples: &[f32], format: AudioFormat) -> TtsResultOf<Vec<u8>> {
    validate_format(format)?;
    validate_interleaved(samples, format)?;

    let channels = usize::from(format.channels);
    let sample_rate = format.sample_rate;
    let bytes_per_sample = format.sample_format.bytes_per_sample();
    let frame_size = channels
        .checked_mul(bytes_per_sample)
        .ok_or_else(|| TtsError::validation("WAV frame size overflows usize"))?;
    let data_len = samples
        .len()
        .checked_mul(bytes_per_sample)
        .ok_or_else(|| TtsError::validation("WAV data size overflows usize"))?;
    let riff_size = 36usize
        .checked_add(data_len)
        .ok_or_else(|| TtsError::validation("WAV RIFF size overflows usize"))?;
    if riff_size > u32::MAX as usize {
        return Err(TtsError::validation(
            "WAV output exceeds the 4 GiB RIFF size limit",
        ));
    }
    let block_align = u16::try_from(frame_size)
        .map_err(|_| TtsError::validation("WAV block align exceeds u16"))?;
    let byte_rate_u64 = u64::from(sample_rate) * frame_size as u64;
    let byte_rate = u32::try_from(byte_rate_u64)
        .map_err(|_| TtsError::validation("WAV byte rate exceeds u32"))?;

    let (format_tag, bits_per_sample) = match format.sample_format {
        SampleFormat::I16Le => (FORMAT_PCM, 16u16),
        SampleFormat::F32Le => (FORMAT_IEEE_FLOAT, 32u16),
    };

    let mut out = Vec::new();
    out.try_reserve_exact(44 + data_len).map_err(|err| {
        TtsError::validation(format!(
            "failed to allocate {} bytes for WAV output: {err}",
            44 + data_len
        ))
    })?;

    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(riff_size as u32).to_le_bytes());
    out.extend_from_slice(b"WAVE");

    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&format_tag.to_le_bytes());
    out.extend_from_slice(&format.channels.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&bits_per_sample.to_le_bytes());

    out.extend_from_slice(b"data");
    out.extend_from_slice(&(data_len as u32).to_le_bytes());

    match format.sample_format {
        SampleFormat::I16Le => {
            for &sample in samples {
                out.extend_from_slice(&f32_to_i16(sample).to_le_bytes());
            }
        }
        SampleFormat::F32Le => {
            for &sample in samples {
                out.extend_from_slice(&sample.to_le_bytes());
            }
        }
    }

    debug_assert_eq!(out.len(), 44 + data_len);
    Ok(out)
}

/// Write a WAV file. See [`encode_wav`] for format semantics.
pub fn write_wav(path: impl AsRef<Path>, samples: &[f32], format: AudioFormat) -> TtsResultOf<()> {
    let path = path.as_ref();
    let bytes = encode_wav(samples, format)?;
    fs::write(path, bytes).map_err(|err| TtsError::io_at(path, err))
}

/// Write mono standard PCM16 WAV (the default external-facing output).
pub fn write_wav_pcm16(
    path: impl AsRef<Path>,
    samples: &[f32],
    sample_rate: u32,
) -> TtsResultOf<()> {
    write_wav(
        path,
        samples,
        AudioFormat::new(sample_rate, 1, SampleFormat::I16Le),
    )
}

/// Write mono IEEE float32 WAV (matching the .NET `AudioHelper.SaveWav`).
pub fn write_wav_f32(path: impl AsRef<Path>, samples: &[f32], sample_rate: u32) -> TtsResultOf<()> {
    write_wav(
        path,
        samples,
        AudioFormat::new(sample_rate, 1, SampleFormat::F32Le),
    )
}

/// Encode mono standard PCM16 WAV bytes.
pub fn encode_wav_pcm16(samples: &[f32], sample_rate: u32) -> TtsResultOf<Vec<u8>> {
    encode_wav(
        samples,
        AudioFormat::new(sample_rate, 1, SampleFormat::I16Le),
    )
}

/// Encode mono IEEE float32 WAV bytes.
pub fn encode_wav_f32(samples: &[f32], sample_rate: u32) -> TtsResultOf<Vec<u8>> {
    encode_wav(
        samples,
        AudioFormat::new(sample_rate, 1, SampleFormat::F32Le),
    )
}

/// Read a WAV file and downmix to mono, resampling to `target_sample_rate`
/// when needed (mirrors `AudioHelper.ReadWav`).
pub fn read_wav_mono(path: impl AsRef<Path>, target_sample_rate: u32) -> TtsResultOf<Vec<f32>> {
    if target_sample_rate == 0 {
        return Err(TtsError::validation(
            "target sample rate must be greater than 0",
        ));
    }
    let audio = read_wav(path)?;
    let mono = audio.to_mono()?;
    if audio.format.sample_rate == target_sample_rate {
        Ok(mono)
    } else {
        crate::dsp::resample(&mono, audio.format.sample_rate, target_sample_rate, 1)
    }
}
