use std::time::Duration;

use soltts_audio::{
    default_backend_enabled, default_backend_name, open_default_player, AudioPlayer, MemoryPlayer,
    NullPlayer, PlaybackConfig, StreamingPlayback,
};
use soltts_contract::{AudioFormat, SampleFormat, TtsError};

fn pcm16_format() -> AudioFormat {
    AudioFormat::new(32_000, 1, SampleFormat::I16Le)
}

#[test]
fn playback_config_defaults_match_legacy_cli() {
    let config = PlaybackConfig::default();
    assert_eq!(config.format.sample_rate, 32_000);
    assert_eq!(config.format.channels, 1);
    assert_eq!(config.format.sample_format, SampleFormat::I16Le);
    assert_eq!(config.buffer_size_bytes, 65_536 * 32);
    assert_eq!(config.prebuffer_chunks, 2);
    assert!(!config.exclusive_mode);
    assert!(config.validate().is_ok());

    let mut bad = config.clone();
    bad.buffer_size_bytes = 2;
    assert!(bad.validate().is_err());

    let mut bad_format = config;
    bad_format.format.sample_rate = 0;
    assert!(bad_format.validate().is_err());
}

#[test]
fn null_and_memory_players_validate_input() {
    let format = pcm16_format();
    let mut null = NullPlayer::new(format).unwrap();
    assert_eq!(null.backend_name(), "null");
    assert!(!null.is_playing());
    null.start().unwrap();
    assert!(null.is_playing());
    assert_eq!(null.enqueue(&[0u8; 4]).unwrap(), 4);
    assert!(null.enqueue(&[]).is_err());
    assert!(null.enqueue(&[0u8; 3]).is_err()); // partial frame
    null.stop().unwrap();
    assert!(!null.is_playing());
    assert!(NullPlayer::new(AudioFormat::new(0, 1, SampleFormat::I16Le)).is_err());

    let mut mem = MemoryPlayer::new(AudioFormat::new(16_000, 1, SampleFormat::F32Le)).unwrap();
    let mut bytes = Vec::new();
    for sample in [0.25f32, -0.5] {
        bytes.extend_from_slice(&sample.to_le_bytes());
    }
    assert_eq!(mem.enqueue(&bytes).unwrap(), 8);
    assert_eq!(mem.samples(), &[0.25, -0.5]);
    // Non-finite bytes rejected.
    let nan = f32::NAN.to_le_bytes();
    assert!(mem.enqueue(&nan).is_err());
}

#[test]
fn streaming_playback_matches_cli_pipeline_behavior() {
    // 16 kHz mono with the default 20 ms crossfade => 320 samples.
    let format = AudioFormat::new(16_000, 1, SampleFormat::F32Le);
    let player = MemoryPlayer::new(format).unwrap();
    let mut playback = StreamingPlayback::with_prebuffer(player, 2).unwrap();
    assert_eq!(playback.dropped_chunks(), 0);

    let chunk_len = 800usize;
    let mut total_ready = 0usize;
    for chunk_index in 0..3 {
        let chunk: Vec<f32> = (0..chunk_len)
            .map(|i| ((chunk_index * chunk_len + i) as f32 * 0.01).sin() * 0.5)
            .collect();
        let is_final = chunk_index == 2;
        let accepted = playback.push_chunk(&chunk, is_final).unwrap();
        let expected_samples = if is_final { chunk_len } else { chunk_len - 320 };
        assert_eq!(accepted, expected_samples * 4);
        total_ready += expected_samples;
        if chunk_index == 1 {
            assert!(playback.is_started(), "should start after prebuffer");
        }
    }
    assert!(playback.is_started());
    let samples = playback.player().samples();
    assert_eq!(samples.len(), total_ready);
    // Final chunk's last sample was strongly faded out.
    assert!(
        samples.last().unwrap().abs() < 0.01,
        "last sample was not faded: {}",
        samples.last().unwrap()
    );
    assert!(playback.wait_drained(Duration::from_millis(10)));

    // Invalid chunk rejected.
    assert!(playback.push_chunk(&[], false).is_err());
    assert!(playback.push_chunk(&[f32::NAN], false).is_err());
}

#[test]
fn streaming_playback_finish_flushes_pending_tail() {
    let format = AudioFormat::new(16_000, 1, SampleFormat::F32Le);
    let player = MemoryPlayer::new(format).unwrap();
    let mut playback = StreamingPlayback::new(player).unwrap();
    let chunk = vec![0.3f32; 800];
    playback.push_chunk(&chunk, false).unwrap();
    let before = playback.player().samples().len();
    assert_eq!(before, 800 - 320); // default 20 ms crossfade at 16 kHz
    playback.finish().unwrap();
    assert!(playback.player().samples().len() > before);
    assert!(playback.is_started());
}

#[test]
fn default_backend_is_optional() {
    assert_eq!(default_backend_enabled(), cfg!(feature = "cpal-backend"));
    assert_eq!(
        default_backend_name(),
        if cfg!(feature = "cpal-backend") {
            "cpal"
        } else {
            "unavailable"
        }
    );

    let config = PlaybackConfig::default();
    let result = open_default_player(&config);
    if cfg!(feature = "cpal-backend") {
        // On a machine with an output device this opens; otherwise it must be a
        // clean I/O error, never a panic.
        match result {
            Ok(mut player) => {
                assert_eq!(player.backend_name(), "cpal");
                let _ = player.stop();
            }
            Err(TtsError::Io { .. }) | Err(TtsError::Validation(_)) => {}
            Err(other) => panic!("unexpected error: {other}"),
        }
    } else {
        let err = result.err().expect("backend disabled must error");
        assert!(matches!(err, TtsError::Validation(_)));
        assert!(err.to_string().contains("cpal-backend"));
    }
}
