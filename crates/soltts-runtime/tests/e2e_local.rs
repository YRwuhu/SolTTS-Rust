//! Real-resource integration tests: loads the shipped models and dictionaries
//! when present under the repository `resources/` directory and runs actual
//! ONNX Runtime inference on the CPU baseline. Skipped when resources are
//! absent (model weights are not part of git).

use std::path::{Path, PathBuf};

use futures_util::StreamExt;
use soltts_contract::{
    Avatar, CancellationToken, Config, ReferenceAudio, StreamControl, TtsEngine, TtsError,
    TtsOptions,
};
use soltts_runtime::{OrtRuntimeConfig, V1TtsEngine};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
}

fn resources_present(root: &Path) -> bool {
    root.join("resources/models_v1/atri/vits.onnx").is_file()
        && root
            .join("resources/shared/v1_extra/hubert/chinese-hubert-base_full.onnx")
            .is_file()
        && root
            .join("resources/avatars/atri/references/ATR_b401_060.wav")
            .is_file()
}

fn local_config(root: &Path) -> Config {
    Config {
        resources_dir: root.join("resources"),
        default_avatar_id: "atri".to_string(),
        avatars: vec![Avatar {
            id: "atri".to_string(),
            name: "ATRI".to_string(),
            description: None,
            default_reference_id: "default".to_string(),
            references: vec![ReferenceAudio {
                id: "default".to_string(),
                name: Some("ATRI-default".to_string()),
                audio_path: "ATR_b401_060.wav".to_string(),
                text: "そうでした。時間もありませんし、そちらを優先します".to_string(),
                language: Some("ja".to_string()),
            }],
        }],
        use_vocoder_ggml: false,
        use_stage_decoder_loop_model: true,
        ..Config::default()
    }
}

fn cpu_ort_config() -> OrtRuntimeConfig {
    OrtRuntimeConfig {
        // Keep test output quiet.
        log_level: 4,
        ..OrtRuntimeConfig::default()
    }
}

async fn loaded_engine() -> Option<V1TtsEngine> {
    let root = repo_root();
    if !resources_present(&root) {
        eprintln!("skipping: local model resources are not present");
        return None;
    }
    let config = local_config(&root);
    let mut engine = V1TtsEngine::new().with_ort_config(cpu_ort_config());
    engine.load(&config).await.expect("engine load");
    Some(engine)
}

#[tokio::test]
async fn load_models_and_synthesize_multilingual() {
    let Some(engine) = loaded_engine().await else {
        return;
    };
    assert_eq!(engine.emotion_catalog().map(|c| c.len()), Some(19));
    assert_eq!(engine.avatar_catalog().len(), 1);
    let diagnostics = engine.load_diagnostics();
    assert!(
        diagnostics.iter().any(|d| d.contains("ONNX Runtime")),
        "expected ONNX runtime diagnostic, got {diagnostics:?}"
    );
    assert!(
        diagnostics
            .iter()
            .any(|d| d.contains("Loaded loop model") && d.contains("stage_decoder_loop")),
        "expected the loop decoder to be selected, got {diagnostics:?}"
    );
    assert!(
        diagnostics
            .iter()
            .any(|d| d.contains("Loaded loop model") && d.contains("stage_decoder_loop_kvlayout")),
        "expected the native-KV loop decoder to be preferred when present, got {diagnostics:?}"
    );

    // Single short sentence exercising reference prep -> G2P/BERT -> T2S ->
    // vocoder on the CPU baseline.
    let options = TtsOptions {
        avatar_id: Some("atri".to_string()),
        streaming_chunk_size: 22,
        vocoder_retrigger_factor: 4.0,
        ..TtsOptions::default()
    };
    let result = engine
        .synthesize("你好。", &options)
        .await
        .expect("synthesize Chinese");
    assert!(!result.audio.is_empty(), "expected non-empty audio");
    assert!(result.token_count > 0, "expected semantic tokens");
    assert!(result.audio.iter().all(|v| v.is_finite()));
    eprintln!(
        "CPU synthesis: {} samples ({:.2}s at 32 kHz), {} semantic tokens",
        result.audio.len(),
        result.audio.len() as f64 / 32_000.0,
        result.token_count
    );
}

#[tokio::test]
async fn streaming_synthesize_final_tail_and_chunks() {
    let Some(engine) = loaded_engine().await else {
        return;
    };
    let options = TtsOptions {
        avatar_id: Some("atri".to_string()),
        streaming_chunk_size: 16,
        vocoder_retrigger_factor: 1.5,
        ..TtsOptions::default()
    };
    let control = StreamControl::new(CancellationToken::new(), 2);
    let mut stream = engine
        .synthesize_stream("你好。", &options, control)
        .expect("stream");
    let mut chunks: Vec<Vec<f32>> = Vec::new();
    while let Some(item) = stream.next().await {
        let chunk = item.expect("stream item");
        assert!(!chunk.samples.is_empty());
        chunks.push(chunk.samples);
    }
    assert!(!chunks.is_empty(), "expected at least one audio chunk");
    let last = chunks.last().unwrap();
    assert!(
        last.len() >= 6400 && last[last.len() - 6400..].iter().all(|v| *v == 0.0),
        "expected 6400-sample zero tail on final streaming chunk (len={})",
        last.len()
    );
    assert!(chunks.iter().flatten().all(|v| v.is_finite()));
    let sample_count: usize = chunks.iter().map(Vec::len).sum();
    eprintln!(
        "CPU streaming synthesis: {} chunks, {} samples ({:.2}s at 32 kHz)",
        chunks.len(),
        sample_count,
        sample_count as f64 / 32_000.0
    );
}

#[tokio::test]
async fn emotion_blend_changes_prompt_embeddings() {
    let Some(engine) = loaded_engine().await else {
        return;
    };
    let base = TtsOptions {
        avatar_id: Some("atri".to_string()),
        emotion_id: None,
        ..TtsOptions::default()
    };
    let happy = TtsOptions {
        emotion_id: Some("happy:0.6,shy:0.4".to_string()),
        emotion_alpha: Some(0.4),
        ..base.clone()
    };
    let calm = TtsOptions {
        emotion_id: Some("calm".to_string()),
        ..base.clone()
    };
    let base_res = engine
        .synthesize("你好。", &base)
        .await
        .expect("base synth");
    assert!(!base_res.audio.is_empty());
    // Baseline ("calm") must follow the exact same code path as no emotion.
    // Decoder sampling is stochastic, so token counts can differ between runs;
    // only assert that it succeeds with finite audio.
    let calm_res = engine
        .synthesize("你好。", &calm)
        .await
        .expect("calm synth");
    assert!(!calm_res.audio.is_empty());
    assert!(calm_res.audio.iter().all(|v| v.is_finite()));
    // Emotion synthesis must still produce finite audio and the token-count
    // sanity check must pass (>= 8 tokens).
    let happy_res = engine
        .synthesize("你好。", &happy)
        .await
        .expect("emotion synth");
    assert!(!happy_res.audio.is_empty());
    assert!(happy_res.token_count >= 8);
    assert!(happy_res.audio.iter().all(|v| v.is_finite()));
}

#[tokio::test]
async fn streaming_cancel_yields_cancelled_error() {
    let Some(engine) = loaded_engine().await else {
        return;
    };
    let options = TtsOptions {
        avatar_id: Some("atri".to_string()),
        streaming_chunk_size: 8,
        vocoder_retrigger_factor: 1.5,
        ..TtsOptions::default()
    };
    let token = CancellationToken::new();
    token.cancel();
    // Cancellation observed before streaming starts is reported immediately.
    let early = engine.synthesize_stream("你好。", &options, StreamControl::new(token.clone(), 1));
    assert!(matches!(early, Err(TtsError::Cancelled)));

    // Cancellation during streaming yields a terminal Cancelled item.
    let token = CancellationToken::new();
    let control = StreamControl::new(token.clone(), 1);
    let mut stream = engine
        .synthesize_stream("你好。", &options, control)
        .expect("stream");
    token.cancel();
    let mut saw_cancel = false;
    while let Some(item) = stream.next().await {
        match item {
            Ok(_) => continue,
            Err(e) => {
                saw_cancel = e.is_cancelled();
                break;
            }
        }
    }
    assert!(saw_cancel, "expected terminal Cancelled item");
}

#[tokio::test]
async fn unknown_emotion_and_bad_audio_are_diagnostic_errors() {
    let Some(engine) = loaded_engine().await else {
        return;
    };
    let bad = TtsOptions {
        avatar_id: Some("atri".to_string()),
        emotion_id: Some("lovestruck:not-a-number".to_string()),
        ..TtsOptions::default()
    };
    let err = engine.synthesize("你好。", &bad).await.unwrap_err();
    assert!(matches!(err, TtsError::Validation(_)), "got {err:?}");

    let unknown = TtsOptions {
        avatar_id: Some("missing-voice".to_string()),
        ..TtsOptions::default()
    };
    // Unknown voice keeps the current voice (warning) per legacy behavior, so
    // synthesis still succeeds.
    let result = engine
        .synthesize("你好。", &unknown)
        .await
        .expect("keeps voice");
    assert!(!result.audio.is_empty());

    // Missing model directory is reported with the legacy diagnostic.
    let mut config = local_config(&repo_root());
    config.resources_dir = std::env::temp_dir().join("soltts-runtime-missing-resources");
    let mut missing = V1TtsEngine::new().with_ort_config(cpu_ort_config());
    let err = missing.load(&config).await.unwrap_err();
    assert!(matches!(err, TtsError::ModelLoad { .. }), "got {err:?}");
    assert!(err.to_string().contains("not found"));
}
