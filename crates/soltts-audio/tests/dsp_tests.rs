use std::f32::consts::PI;

use soltts_audio::{
    convert_channels, crossfade, decode_samples, downmix_to_mono, encode_samples, f32_to_i16,
    fade_out, hpf_alpha, i16_to_f32, resample, upmix_mono_to_channels, AudioPipeline,
    HighPassFilter, Resampler,
};
use soltts_contract::{AudioFormat, SampleFormat, TtsError};

#[test]
fn sample_conversion_matches_managed_truncation() {
    assert_eq!(f32_to_i16(-1.0), -32767);
    assert_eq!(f32_to_i16(1.0), 32767);
    assert_eq!(f32_to_i16(1.5), 32767);
    assert_eq!(f32_to_i16(-1.5), -32767);
    assert_eq!(f32_to_i16(0.5), 16383); // truncation toward zero
    assert_eq!(f32_to_i16(-0.5), -16383);
    assert_eq!(f32_to_i16(1.0 / 3.0), 10922);
    assert_eq!(f32_to_i16(0.0), 0);
    assert_eq!(i16_to_f32(32767), 32767.0 / 32768.0);
    assert_eq!(i16_to_f32(-32768), -1.0);
}

#[test]
fn encode_decode_samples_roundtrip_and_errors() {
    let samples = vec![0.0f32, 0.5, -0.5, 1.0, -1.0];
    let f32_bytes = encode_samples(&samples, SampleFormat::F32Le).unwrap();
    assert_eq!(f32_bytes.len(), samples.len() * 4);
    assert_eq!(
        decode_samples(&f32_bytes, SampleFormat::F32Le).unwrap(),
        samples
    );

    let i16_bytes = encode_samples(&samples, SampleFormat::I16Le).unwrap();
    assert_eq!(i16_bytes.len(), samples.len() * 2);
    let decoded = decode_samples(&i16_bytes, SampleFormat::I16Le).unwrap();
    assert_eq!(decoded.len(), samples.len());
    assert!((decoded[1] - 0.5).abs() < 1e-4);

    assert!(encode_samples(&[], SampleFormat::F32Le).is_err());
    assert!(encode_samples(&[f32::NAN], SampleFormat::F32Le).is_err());
    assert!(decode_samples(&[], SampleFormat::F32Le).is_err());
    assert!(decode_samples(&[0u8; 3], SampleFormat::F32Le).is_err());
    let mut bad = vec![0u8; 4];
    bad.copy_from_slice(&f32::INFINITY.to_le_bytes());
    assert!(decode_samples(&bad, SampleFormat::F32Le).is_err());
}

#[test]
fn channel_conversion_and_downmix() {
    let stereo = vec![0.2f32, 0.4, -0.2, 0.0];
    let mono = downmix_to_mono(&stereo, 2).unwrap();
    assert_eq!(mono.len(), 2);
    assert!((mono[0] - 0.3).abs() < 1e-6);
    assert!((mono[1] + 0.1).abs() < 1e-6);

    let up = upmix_mono_to_channels(&mono, 2).unwrap();
    assert_eq!(up, vec![mono[0], mono[0], mono[1], mono[1]]);

    let converted = convert_channels(&mono, 1, 3).unwrap();
    assert_eq!(converted.len(), 6);
    assert!(convert_channels(&stereo, 0, 1).is_err());
    assert!(downmix_to_mono(&[0.1, 0.2, 0.3], 2).is_err());
    assert!(downmix_to_mono(&[], 1).is_err());
}

#[test]
fn high_pass_filter_is_bit_exact_with_reference_formula() {
    const N: usize = 3200;
    let mut input = vec![0.0f32; N];
    for (i, s) in input.iter_mut().enumerate() {
        *s = ((i as f32) * 0.017).sin() * 0.6 + 0.25; // includes DC offset
    }
    let mut expected = input.clone();
    let alpha = hpf_alpha(32_000.0, 20.0);
    let mut prev_in = 0.0f32;
    let mut prev_out = 0.0f32;
    for x in expected.iter_mut() {
        let input = *x;
        let output = alpha * (prev_out + input - prev_in);
        prev_in = input;
        prev_out = output;
        *x = output;
    }

    let mut filter = HighPassFilter::new(32_000.0, 20.0).unwrap();
    assert_eq!(filter.alpha().to_bits(), alpha.to_bits());
    let mut actual = input.clone();
    filter.process(&mut actual).unwrap();
    for (a, e) in actual.iter().zip(&expected) {
        assert_eq!(a.to_bits(), e.to_bits());
    }
    // DC offset is strongly attenuated.
    let mut dc = vec![0.5f32; N];
    filter.reset();
    filter.process(&mut dc).unwrap();
    assert!(dc[N - 1].abs() < 1e-4, "DC tail = {}", dc[N - 1]);

    // Invalid parameters are rejected.
    assert!(HighPassFilter::new(0.0, 20.0).is_err());
    assert!(HighPassFilter::new(32_000.0, 0.0).is_err());
    assert!(HighPassFilter::new(f32::NAN, 20.0).is_err());
    assert_eq!(hpf_alpha(0.0, 20.0), 0.0);
    assert_eq!(hpf_alpha(32_000.0, -1.0), 0.0);

    // Non-finite input rejected.
    let mut nan_buf = [f32::NAN];
    assert!(filter.process(&mut nan_buf).is_err());
}

#[test]
fn crossfade_and_fade_out_match_reference() {
    let n = 640usize;
    let prev: Vec<f32> = (0..n).map(|i| (i as f32 * 0.01).sin()).collect();
    let cur: Vec<f32> = (0..n).map(|i| (i as f32 * 0.013).cos()).collect();
    let mut expected = cur.clone();
    for i in 0..n {
        let a = i as f32 / n as f32;
        expected[i] = prev[i] * (1.0 - a) + cur[i] * a;
    }
    let mut actual = cur.clone();
    crossfade(&mut actual, &prev, n).unwrap();
    for (a, e) in actual.iter().zip(&expected) {
        assert_eq!(a.to_bits(), e.to_bits());
    }

    assert!(crossfade(&mut [0.0; 4], &[0.0; 2], 4).is_err());
    assert!(crossfade(&mut [0.0; 4], &[0.0; 4], 0).is_err());
    assert!(crossfade(&mut [], &[], 4).is_ok());

    let mut buf = vec![1.0f32; 10];
    fade_out(&mut buf, 6, 4, 4).unwrap();
    assert_eq!(buf[5], 1.0);
    assert_eq!(buf[6], 1.0);
    assert_eq!(buf[9], 0.25);
    assert!(fade_out(&mut buf, 8, 4, 4).is_err());
    assert!(fade_out(&mut buf, 0, 4, 0).is_err());
}

#[test]
fn audio_pipeline_matches_managed_chunk_sequence() {
    // Reference implementation of AudioPipeline.ProcessChunk in Rust.
    const SAMPLE_RATE: u32 = 32_000;
    let crossfade = (SAMPLE_RATE as usize * 20) / 1000;
    let alpha = hpf_alpha(SAMPLE_RATE as f32, 20.0);

    let mut prev_tail = vec![0.0f32; crossfade];
    let mut prev_tail_len = 0usize;
    let mut prev_in = 0.0f32;
    let mut prev_out = 0.0f32;

    let mut pipeline = AudioPipeline::new(SAMPLE_RATE).unwrap();
    assert_eq!(pipeline.crossfade_samples(), crossfade);

    let chunk_len = 4000usize;
    for chunk_index in 0..4 {
        let is_final = chunk_index == 3;
        let mut source: Vec<f32> = (0..chunk_len)
            .map(|i| ((chunk_index * chunk_len + i) as f32 * 0.003).sin() * 0.4 + 0.05)
            .collect();
        let mut reference = source.clone();

        // 1. HPF
        for x in reference.iter_mut() {
            let input = *x;
            let output = alpha * (prev_out + input - prev_in);
            prev_in = input;
            prev_out = output;
            *x = output;
        }
        // 2. Crossfade + tail management
        let mut effective = reference.len();
        if prev_tail_len > 0 && effective > crossfade {
            for i in 0..crossfade {
                let a = i as f32 / crossfade as f32;
                reference[i] = prev_tail[i] * (1.0 - a) + reference[i] * a;
            }
        }
        if !is_final && effective > crossfade {
            prev_tail.copy_from_slice(&reference[effective - crossfade..]);
            prev_tail_len = crossfade;
            effective -= crossfade;
        } else {
            if is_final && effective > crossfade {
                let start = effective - crossfade;
                for i in 0..crossfade {
                    let factor = 1.0 - i as f32 / crossfade as f32;
                    reference[start + i] *= factor;
                }
            }
            prev_tail_len = 0;
        }

        let ready = pipeline.process_chunk(&mut source, is_final).unwrap();
        assert_eq!(ready, effective);
        for (a, e) in source[..ready].iter().zip(&reference[..ready]) {
            assert_eq!(a.to_bits(), e.to_bits());
        }
    }

    // Non-finite input rejected.
    assert!(pipeline.process_chunk(&mut [f32::NAN, 0.0], false).is_err());
    pipeline.reset();
    assert_eq!(pipeline.pending_tail_len(), 0);
}

#[test]
fn audio_pipeline_pcm16_output_and_small_chunks() {
    let mut pipeline = AudioPipeline::with_options(16_000, 10, 20.0).unwrap();
    // Chunks shorter than the crossfade are passed through unchanged (no tail).
    let mut short = vec![0.5f32; 10];
    let ready = pipeline.process_chunk(&mut short, false).unwrap();
    assert_eq!(ready, 10);
    assert_eq!(pipeline.pending_tail_len(), 0);

    let mut chunk = vec![0.25f32; 800];
    let pcm = pipeline.process_chunk_to_pcm16(&mut chunk, true).unwrap();
    assert_eq!(pcm.len(), 800);
    // Last sample is faded to zero.
    assert_eq!(*pcm.last().unwrap(), 0);
}

#[test]
fn resampler_streaming_matches_oneshot_and_preserves_tone() {
    let input_rate = 16_000u32;
    let output_rate = 32_000u32;
    let samples: Vec<f32> = (0..1600)
        .map(|i| (2.0 * PI * 440.0 * i as f32 / input_rate as f32).sin())
        .collect();

    let oneshot = resample(&samples, input_rate, output_rate, 1).unwrap();
    assert!(oneshot.len() >= 3150 && oneshot.len() <= 3300);

    // Streaming in uneven chunks should produce nearly the same length/output.
    let mut streamer = Resampler::new(input_rate, output_rate, 1).unwrap();
    let mut streamed = Vec::new();
    for chunk in samples.chunks(257) {
        streamed.extend(streamer.push(chunk).unwrap());
    }
    streamed.extend(streamer.finish().unwrap());
    assert!((streamed.len() as i64 - oneshot.len() as i64).abs() <= 2);

    // Dominant frequency remains ~440 Hz: zero crossings over 0.05 s should be ~44.
    let window = &streamed[1000..1000 + 1600];
    let mut crossings = 0usize;
    for pair in window.windows(2) {
        if (pair[0] <= 0.0 && pair[1] > 0.0) || (pair[0] >= 0.0 && pair[1] < 0.0) {
            crossings += 1;
        }
    }
    // 1600 samples at 32 kHz = 0.05 s; 440 Hz -> 22 full cycles -> ~44 crossings.
    assert!(
        (36..=52).contains(&crossings),
        "unexpected zero crossings: {crossings}"
    );

    // Pass-through at equal rate is exact.
    assert_eq!(resample(&samples, 32_000, 32_000, 1).unwrap(), samples);

    // Errors.
    assert!(Resampler::new(0, 32_000, 1).is_err());
    assert!(Resampler::new(16_000, 32_000, 0).is_err());
    let mut bad = Resampler::new(16_000, 32_000, 2).unwrap();
    assert!(bad.push(&[0.0, 0.0, 0.0]).is_err());
    assert!(bad.push(&[f32::NAN, 0.0]).is_err());
    assert!(resample(&[], 16_000, 32_000, 1).is_err());
}

#[test]
fn format_validation_errors_are_validation_kind() {
    let err = AudioFormat::new(0, 1, SampleFormat::F32Le)
        .validate()
        .unwrap_err();
    assert!(matches!(err, TtsError::Validation(_)));
}
