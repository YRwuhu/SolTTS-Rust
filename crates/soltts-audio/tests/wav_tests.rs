use soltts_audio::{
    encode_wav, encode_wav_f32, encode_wav_pcm16, read_wav, read_wav_bytes, read_wav_mono,
    write_wav, write_wav_f32, WavEncoding,
};
use soltts_contract::{AudioFormat, SampleFormat, TtsError};

fn approx_eq(a: f32, b: f32, eps: f32) -> bool {
    (a - b).abs() <= eps
}

#[test]
fn wav_roundtrip_pcm16_is_standard_and_lossy_within_quantization() {
    let samples: Vec<f32> = (0..320).map(|i| (i as f32 * 0.05).sin() * 0.8).collect();
    let bytes = encode_wav_pcm16(&samples, 32_000).expect("encode");

    // Standard 44-byte canonical PCM header.
    assert_eq!(&bytes[0..4], b"RIFF");
    assert_eq!(&bytes[8..12], b"WAVE");
    assert_eq!(&bytes[12..16], b"fmt ");
    assert_eq!(u16::from_le_bytes([bytes[20], bytes[21]]), 1); // PCM
    assert_eq!(u16::from_le_bytes([bytes[22], bytes[23]]), 1); // mono
    assert_eq!(
        u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]),
        32_000
    );
    assert_eq!(u16::from_le_bytes([bytes[34], bytes[35]]), 16); // bits
    assert_eq!(&bytes[36..40], b"data");
    assert_eq!(bytes.len(), 44 + samples.len() * 2);

    let decoded = read_wav_bytes(&bytes).expect("decode");
    assert_eq!(decoded.format.sample_rate, 32_000);
    assert_eq!(decoded.format.channels, 1);
    assert_eq!(decoded.source_encoding, WavEncoding::Pcm16);
    assert_eq!(decoded.samples.len(), samples.len());
    for (orig, got) in samples.iter().zip(&decoded.samples) {
        assert!(approx_eq(*orig, *got, 1.0 / 32767.0 + 1e-4));
    }
}

#[test]
fn wav_roundtrip_f32_is_bit_exact() {
    let samples = vec![0.0, 0.25, -0.5, 0.999, -1.0, 1.0 / 3.0];
    let bytes = encode_wav_f32(&samples, 24_000).expect("encode");
    assert_eq!(u16::from_le_bytes([bytes[20], bytes[21]]), 3); // IEEE float
    let decoded = read_wav_bytes(&bytes).expect("decode");
    assert_eq!(decoded.source_encoding, WavEncoding::Float32);
    assert_eq!(decoded.samples, samples);
}

#[test]
fn wav_rejects_empty_non_finite_and_zero_rate() {
    assert!(matches!(
        encode_wav_pcm16(&[], 32_000),
        Err(TtsError::Validation(_))
    ));
    assert!(matches!(
        encode_wav_f32(&[0.0, f32::NAN], 32_000),
        Err(TtsError::Validation(_))
    ));
    assert!(matches!(
        encode_wav_f32(&[f32::INFINITY], 32_000),
        Err(TtsError::Validation(_))
    ));
    assert!(matches!(
        encode_wav_f32(&[0.0], 0),
        Err(TtsError::Validation(_))
    ));
    assert!(matches!(
        encode_wav(
            &[0.0, 0.0, 0.0],
            AudioFormat::new(32_000, 2, SampleFormat::F32Le)
        ),
        Err(TtsError::Validation(_))
    ));
}

#[test]
fn wav_rejects_malformed_inputs_without_panicking() {
    // Too short.
    assert!(read_wav_bytes(b"RIFF").is_err());
    // Wrong magic.
    assert!(read_wav_bytes(b"RIFX\x00\x00\x00\x00WAVE").is_err());
    // Missing fmt.
    let mut missing_fmt = Vec::new();
    missing_fmt.extend_from_slice(b"RIFF");
    missing_fmt.extend_from_slice(&4u32.to_le_bytes());
    missing_fmt.extend_from_slice(b"WAVE");
    missing_fmt.extend_from_slice(b"data");
    missing_fmt.extend_from_slice(&0u32.to_le_bytes());
    assert!(read_wav_bytes(&missing_fmt).is_err());

    // Truncated data chunk.
    let mut truncated = encode_wav_f32(&[0.1, 0.2, 0.3], 32_000).unwrap();
    truncated.truncate(truncated.len() - 3);
    assert!(read_wav_bytes(&truncated).is_err());

    // Unsupported format tag (e.g. ADPCM 0x0002).
    let mut bad_tag = encode_wav_f32(&[0.1], 32_000).unwrap();
    bad_tag[20] = 2;
    bad_tag[21] = 0;
    assert!(read_wav_bytes(&bad_tag).is_err());

    // Non-finite float sample in data.
    let mut nan_data = encode_wav_f32(&[0.1, 0.2], 32_000).unwrap();
    let last = nan_data.len() - 4;
    nan_data[last..].copy_from_slice(&f32::NAN.to_le_bytes());
    assert!(read_wav_bytes(&nan_data).is_err());

    // Partial frame (odd byte count for 16-bit mono).
    let mut odd = encode_wav_pcm16(&[0.1, 0.2], 32_000).unwrap();
    let len = odd.len();
    odd[len - 1] = 0; // keep valid length; now craft wrong data size
    let bad_len = odd.len() - 1;
    odd.truncate(bad_len);
    // Fix RIFF/data size fields to match truncated payload so the frame check triggers.
    let data_len = (bad_len - 44) as u32;
    odd[40..44].copy_from_slice(&data_len.to_le_bytes());
    let riff_len = (bad_len - 8) as u32;
    odd[4..8].copy_from_slice(&riff_len.to_le_bytes());
    assert!(read_wav_bytes(&odd).is_err());
}

#[test]
fn wav_reads_24bit_and_extensible_pcm() {
    // Build a 24-bit stereo WAV manually: two frames of L/R.
    let frames: [(i32, i32); 2] = [(0x7F_FFFF, -0x80_0000), (0, 0x40_0000)];
    let mut data = Vec::new();
    for (l, r) in frames {
        for v in [l, r] {
            let bytes = v.to_le_bytes();
            data.extend_from_slice(&bytes[..3]);
        }
    }
    let mut wav = Vec::new();
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data.len() as u32).to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&48_000u32.to_le_bytes());
    wav.extend_from_slice(&(48_000u32 * 6).to_le_bytes());
    wav.extend_from_slice(&6u16.to_le_bytes());
    wav.extend_from_slice(&24u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&(data.len() as u32).to_le_bytes());
    wav.extend_from_slice(&data);

    let decoded = read_wav_bytes(&wav).expect("24-bit decode");
    assert_eq!(decoded.format.channels, 2);
    assert_eq!(decoded.format.sample_rate, 48_000);
    assert_eq!(decoded.source_encoding, WavEncoding::Pcm24);
    assert!((decoded.samples[0] - 1.0).abs() < 1e-6);
    assert!((decoded.samples[1] + 1.0).abs() < 1e-6);
    assert_eq!(decoded.samples[2], 0.0);
    assert!((decoded.samples[3] - 0.5).abs() < 1e-6);

    // WAVE_FORMAT_EXTENSIBLE wrapping PCM16.
    let mono = vec![0.5f32, -0.5];
    let base = encode_wav_pcm16(&mono, 16_000).unwrap();
    let data_bytes = &base[44..];
    let mut ext = Vec::new();
    ext.extend_from_slice(b"RIFF");
    ext.extend_from_slice(&(60u32 + data_bytes.len() as u32).to_le_bytes());
    ext.extend_from_slice(b"WAVE");
    ext.extend_from_slice(b"fmt ");
    ext.extend_from_slice(&40u32.to_le_bytes());
    ext.extend_from_slice(&0xFFFEu16.to_le_bytes()); // extensible
    ext.extend_from_slice(&1u16.to_le_bytes());
    ext.extend_from_slice(&16_000u32.to_le_bytes());
    ext.extend_from_slice(&(16_000u32 * 2).to_le_bytes());
    ext.extend_from_slice(&2u16.to_le_bytes());
    ext.extend_from_slice(&16u16.to_le_bytes());
    ext.extend_from_slice(&22u16.to_le_bytes());
    ext.extend_from_slice(&16u16.to_le_bytes()); // valid bits
    ext.extend_from_slice(&4u32.to_le_bytes()); // channel mask
    ext.extend_from_slice(&1u16.to_le_bytes()); // subformat PCM
    ext.extend_from_slice(&[
        0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
    ]);
    ext.extend_from_slice(b"data");
    ext.extend_from_slice(&(data_bytes.len() as u32).to_le_bytes());
    ext.extend_from_slice(data_bytes);

    let decoded_ext = read_wav_bytes(&ext).expect("extensible decode");
    assert_eq!(decoded_ext.source_encoding, WavEncoding::Pcm16);
    assert_eq!(decoded_ext.samples.len(), 2);
    assert!((decoded_ext.samples[0] - 0.5).abs() < 1e-3);
}

#[test]
fn wav_file_roundtrip_and_mono_downmix() {
    let dir = std::env::temp_dir().join(format!(
        "soltts_audio_test_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("out.wav");
    let samples = vec![0.1f32, 0.2, 0.3, 0.4, 0.5, 0.6];
    let stereo = AudioFormat::new(16_000, 2, SampleFormat::F32Le);
    write_wav(&path, &samples, stereo).unwrap();
    let audio = read_wav(&path).unwrap();
    assert_eq!(audio.samples, samples);
    let mono = audio.to_mono().unwrap();
    assert_eq!(mono.len(), 3);
    assert!((mono[0] - 0.15).abs() < 1e-6);
    let _ = std::fs::remove_dir_all(&dir);

    // read_wav_mono resamples to the target rate and rejects zero.
    let path2 = dir.join("mono.wav");
    let _ = std::fs::create_dir_all(&dir);
    let tone: Vec<f32> = (0..1600)
        .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16_000.0).sin())
        .collect();
    write_wav_f32(&path2, &tone, 16_000).unwrap();
    let resampled = read_wav_mono(&path2, 32_000).unwrap();
    assert!(resampled.len() >= 3000 && resampled.len() <= 3400);
    assert!(read_wav_mono(&path2, 0).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn encode_wav_validates_format_and_size_limits() {
    let format = AudioFormat::new(32_000, 1, SampleFormat::F32Le);
    let bytes = encode_wav(&[0.0, 0.5], format).unwrap();
    assert_eq!(bytes.len(), 44 + 8);
    assert!(encode_wav(
        &[0.0, 0.5],
        AudioFormat::new(32_000, 0, SampleFormat::F32Le)
    )
    .is_err());
}
