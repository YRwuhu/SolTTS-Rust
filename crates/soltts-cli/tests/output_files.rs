use std::fs;
use std::path::PathBuf;

use soltts_cli::output;
use soltts_contract::{AudioFormat, SampleFormat};

fn temp_path(name: &str) -> PathBuf {
    let mut path = std::env::temp_dir();
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    path.push(format!("soltts-cli-test-{stamp}-{name}"));
    path
}

#[test]
fn wav_output_roundtrips_float_samples() {
    let path = temp_path("out.wav");
    let samples = vec![0.0f32, 0.25, -0.5, 0.75, -1.0];
    let format = AudioFormat::new(32_000, 1, SampleFormat::F32Le);
    output::write_wav_output(&path, &samples, format).unwrap();
    let decoded = soltts_audio::read_wav(&path).unwrap();
    assert_eq!(decoded.format.sample_rate, 32_000);
    assert_eq!(decoded.format.channels, 1);
    assert_eq!(decoded.samples, samples);
    let _ = fs::remove_file(path);
}

#[test]
fn pcm_output_writes_raw_f32le_bytes() {
    let path = temp_path("out.pcm");
    let samples = vec![0.0f32, 0.5, -0.25];
    output::write_pcm_file(&path, &samples).unwrap();
    let bytes = fs::read(&path).unwrap();
    assert_eq!(bytes.len(), samples.len() * 4);
    let mut decoded = Vec::new();
    for chunk in bytes.chunks_exact(4) {
        decoded.push(f32::from_le_bytes(chunk.try_into().unwrap()));
    }
    assert_eq!(decoded, samples);
    let _ = fs::remove_file(path);
}

#[test]
fn output_path_resolution_matches_legacy_rules() {
    assert_eq!(
        output::resolve_output_path(Some("out.wav"), "atri", "wav"),
        PathBuf::from("out.wav")
    );
    let dir_path = output::resolve_output_path(Some("outdir"), "atri", "wav");
    assert_eq!(dir_path.parent().unwrap(), std::path::Path::new("outdir"));
    assert!(dir_path
        .file_name()
        .unwrap()
        .to_string_lossy()
        .starts_with("atri_"));
}
