use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll, Waker};

use async_trait::async_trait;
use futures_core::Stream;
use soltts_contract::{
    parse_emotion_blend, AudioChunk, AudioFormat, AudioStream, Avatar, Config, EmotionInfo,
    EmotionReadiness, ReferenceAudio, SampleFormat, StreamControl, TtsEngine, TtsError,
    TtsErrorKind, TtsOptions, TtsRequest, TtsResult,
};

fn block_on<F: Future>(future: F) -> F::Output {
    let waker = Waker::noop();
    let mut cx = Context::from_waker(waker);
    let mut future = Box::pin(future);
    match future.as_mut().poll(&mut cx) {
        Poll::Ready(value) => value,
        Poll::Pending => panic!("future was not ready in block_on"),
    }
}

fn manifest_path(relative: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join(relative)
}

#[test]
fn config_template_yaml_parses_and_matches_defaults() {
    let path = manifest_path("config.template.yaml");
    let config = Config::from_file(&path).expect("config.template.yaml should parse");
    config.validate().expect("template config should validate");

    assert_eq!(config.resources_dir, PathBuf::from("./resources"));
    assert_eq!(config.default_avatar_id, "atri");
    assert_eq!(config.avatars.len(), 1);

    let atri = &config.avatars[0];
    assert_eq!(atri.id, "atri");
    assert_eq!(atri.name, "ATRI");
    assert_eq!(atri.default_reference_id, "default");
    assert_eq!(atri.references.len(), 1);
    assert_eq!(atri.references[0].id, "default");
    assert_eq!(atri.references[0].audio_path, "ATR_b401_060.wav");
    assert_eq!(atri.references[0].language.as_deref(), Some("ja"));

    // Engine / performance defaults from config.template.yaml.
    assert_eq!(config.intra_op_num_threads, 0);
    assert_eq!(config.inter_op_num_threads, 1);
    assert_eq!(config.graph_optimization_level, 2);
    assert!(config.intra_op_allow_spinning);
    assert!(!config.parallel_execution);
    assert_eq!(config.parallel_sentence_degree, 3);

    // Hardware acceleration.
    assert!(config.use_vocoder_ggml);
    assert!(config.use_bert_cache);
    assert!(!config.use_bert_no_loop_model);
    assert!(!config.use_bert_ggml);
    assert!(!config.use_stage_decoder_loop_model);
    assert!(!config.use_fused_qkv_decoder);
    assert!(config.use_native_kv_layout);
    assert!(!config.use_coreml);
    assert_eq!(config.coreml_flags, 2);

    // Emotion.
    assert!(config.use_emotion_control);
    assert_eq!(config.emotion_vector_path, PathBuf::from("emotion_vectors"));
    assert_eq!(config.emotion_alpha, 0.3);
    assert!(!config.use_emotion_prosody_presets);

    // Pool / synthesis / streaming.
    assert_eq!(config.pool_capacity, 1);
    assert!(config.reuse_memory);
    assert_eq!(config.speed, 1.0);
    assert!(config.streaming_mode);
    assert_eq!(config.streaming_chunk_size, 22);
    assert_eq!(config.streaming_pre_buffer_chunks, 2);
    assert_eq!(config.vocoder_retrigger_factor, 4.0);

    // Audio / debug.
    assert!(!config.wasapi_exclusive_mode);
    assert_eq!(config.lock_free_buffer_size, 2_097_152);
    assert!(!config.use_native_audio);
    assert!(!config.debug_mode);

    // Inference.
    assert_eq!(config.inference.max_retries, 3);
    assert_eq!(config.inference.min_token_multiplier_chinese, 2.0);
    assert_eq!(config.inference.min_token_multiplier_japanese, 1.7);
    assert_eq!(config.inference.min_token_multiplier_english, 1.3);
    assert_eq!(config.inference.min_token_multiplier_other, 0.5);

    // G2P.
    assert_eq!(
        config.g2p.custom_dict_path.as_deref(),
        Some("custom_dict.txt")
    );
    assert_eq!(config.g2p.priority_mode, 0);
    assert_eq!(config.g2p.languages, vec!["zh", "ja"]);

    // All scalar/section defaults match Config::default; only the template's
    // example avatar entry is data that Config::default intentionally omits.
    let mut without_avatars = config.clone();
    without_avatars.avatars.clear();
    assert_eq!(without_avatars, Config::default());
}

#[test]
fn config_template_json_parses_with_aliases_and_defaults() {
    let path = manifest_path("config.template.json");
    let config = Config::from_file(&path).expect("config.template.json should parse");
    assert_eq!(config.resources_dir, PathBuf::from("resources"));
    assert_eq!(config.default_avatar_id, "default");
    assert_eq!(config.avatars.len(), 1);
    assert_eq!(config.avatars[0].references[0].text, "良宵方始，不必心急。");
    assert_eq!(config.g2p.priority_mode, 0);
}

#[test]
fn config_yaml_round_trips() {
    let config = Config::default();
    let yaml = config.to_yaml_string().expect("serialize yaml");
    assert!(yaml.contains("ResourcesDir:"));
    assert!(yaml.contains("DefaultAvatarId:"));
    assert!(yaml.contains("IntraOpNumThreads:"));
    assert!(yaml.contains("G2P:"));
    let parsed = Config::from_yaml_str(&yaml).expect("deserialize yaml");
    assert_eq!(parsed, config);
}

#[test]
fn config_ignores_unknown_keys() {
    let yaml = "ResourcesDir: ./custom\nDefaultAvatarId: voice\nLegacyUnknownKey: 42\n";
    let config = Config::from_yaml_str(yaml).expect("unknown keys are ignored");
    assert_eq!(config.resources_dir, PathBuf::from("./custom"));
    assert_eq!(config.default_avatar_id, "voice");
    // Omitted fields keep defaults.
    assert_eq!(config.speed, 1.0);
}

#[test]
fn config_validate_rejects_out_of_range_values() {
    let config = Config {
        speed: 3.0,
        ..Config::default()
    };
    assert_eq!(config.validate().unwrap_err().kind(), TtsErrorKind::Config);

    let config = Config {
        emotion_alpha: 2.0,
        ..Config::default()
    };
    assert_eq!(config.validate().unwrap_err().kind(), TtsErrorKind::Config);

    let config = Config {
        g2p: soltts_contract::G2pConfig {
            languages: vec!["fr".to_string()],
            ..Default::default()
        },
        ..Config::default()
    };
    assert_eq!(config.validate().unwrap_err().kind(), TtsErrorKind::Config);
}

#[test]
fn resource_paths_match_dotnet_layout() {
    let config = Config::default();
    let base = PathBuf::from("/base");
    let paths = config.resolve_paths(&base);

    assert_eq!(paths.resources_dir, base.join("./resources"));
    assert_eq!(paths.shared_dir, paths.resources_dir.join("shared"));
    assert_eq!(
        paths.dictionaries_dir,
        paths.resources_dir.join("shared").join("dictionaries")
    );
    assert_eq!(
        paths.v1_extra_dir,
        paths.resources_dir.join("shared").join("v1_extra")
    );
    assert_eq!(
        paths.models_v1_base_dir,
        paths.resources_dir.join("models_v1")
    );
    assert_eq!(
        paths.models_v1_dir_for("atri"),
        paths.resources_dir.join("models_v1").join("atri")
    );
    assert_eq!(
        paths.hubert_path(),
        paths
            .v1_extra_dir
            .join("hubert")
            .join("chinese-hubert-base_full.onnx")
    );
    assert_eq!(
        paths.speaker_encoder_path(),
        paths.v1_extra_dir.join("speaker_encoder.onnx")
    );
    assert_eq!(
        paths.bert_model_path(),
        paths.v1_extra_dir.join("bert").join("roberta.onnx")
    );
    assert_eq!(
        paths.tokenizer_json_path(),
        paths
            .v1_extra_dir
            .join("bert")
            .join("tokenizer")
            .join("tokenizer.json")
    );
    assert_eq!(
        paths.cmu_dict(),
        paths.g2p_dicts_dir.join("english").join("cmudict.dict")
    );
    assert_eq!(
        paths.emotion_vector_full_path(),
        paths.resources_dir.join("emotion_vectors")
    );
    assert_eq!(
        paths.custom_dict_full_path(config.g2p.custom_dict_path.as_deref()),
        Some(paths.shared_dir.join("custom_dict.txt"))
    );
    assert_eq!(paths.avatars_dir, paths.resources_dir.join("avatars"));
}

#[test]
fn avatar_and_reference_fallbacks() {
    let avatar = Avatar {
        id: "atri".into(),
        name: "ATRI".into(),
        description: None,
        default_reference_id: "default".into(),
        references: vec![
            ReferenceAudio {
                id: "other".into(),
                name: None,
                audio_path: "other.wav".into(),
                text: "other".into(),
                language: Some("zh".into()),
            },
            ReferenceAudio {
                id: "default".into(),
                name: None,
                audio_path: "normal.wav".into(),
                text: "normal".into(),
                language: Some("ja".into()),
            },
        ],
    };

    assert_eq!(avatar.default_reference().unwrap().id, "default");
    assert_eq!(avatar.reference(None).unwrap().id, "default");
    assert_eq!(avatar.reference(Some("other")).unwrap().id, "other");
    // Unknown reference falls back to default, matching .NET GetReference.
    assert_eq!(avatar.reference(Some("missing")).unwrap().id, "default");

    let resolved = avatar.references[0].resolve_audio_path(&PathBuf::from("/res/avatars"), "atri");
    assert_eq!(
        resolved,
        PathBuf::from("/res/avatars")
            .join("atri")
            .join("references")
            .join("other.wav")
    );
}

#[test]
fn audio_format_defaults_to_32k_mono_f32le() {
    let format = AudioFormat::DEFAULT;
    assert_eq!(format.sample_rate, 32_000);
    assert_eq!(format.channels, 1);
    assert_eq!(format.sample_format, SampleFormat::F32Le);
    assert_eq!(format, AudioFormat::default());
    assert_eq!(format.bytes_per_frame(), 4);
    assert_eq!(SampleFormat::F32Le.as_str(), "f32le");
    assert!((format.duration_secs(32_000) - 1.0).abs() < 1e-9);

    let json = serde_json::to_string(&format).unwrap();
    assert!(
        json.contains("\"sampleFormat\":\"f32le\""),
        "json was {json}"
    );
    let back: AudioFormat = serde_json::from_str(&json).unwrap();
    assert_eq!(back, format);
}

#[test]
fn tts_request_camel_case_and_pascal_case_aliases() {
    let json = r#"{
        "text": "你好",
        "avatarId": "atri",
        "referenceId": "default",
        "emotionId": "happy",
        "emotionAlpha": 0.35,
        "speed": 1.1,
        "noiseScale": 0.4,
        "temperature": 0.9,
        "topK": 20,
        "streamingChunkSize": 16,
        "g2pPriorityMode": 2,
        "languages": ["zh", "ja"]
    }"#;
    let request: TtsRequest = serde_json::from_str(json).unwrap();
    assert_eq!(request.text, "你好");
    assert_eq!(request.avatar_id.as_deref(), Some("atri"));
    assert_eq!(request.emotion_alpha, Some(0.35));
    assert_eq!(request.top_k, Some(20));
    assert_eq!(
        request.languages.as_deref(),
        Some(&["zh".to_string(), "ja".to_string()][..])
    );
    request.validate().unwrap();

    let pascal = r#"{"Text":"hi","AvatarId":"atri","TopK":15,"G2PPriorityMode":1}"#;
    let request: TtsRequest = serde_json::from_str(pascal).unwrap();
    assert_eq!(request.text, "hi");
    assert_eq!(request.avatar_id.as_deref(), Some("atri"));
    assert_eq!(request.top_k, Some(15));
    assert_eq!(request.g2p_priority_mode, Some(1));
}

#[test]
fn tts_request_validation_rejects_bad_input() {
    let empty = TtsRequest::new("   ");
    assert_eq!(
        empty.validate().unwrap_err().kind(),
        TtsErrorKind::Validation
    );

    let mut bad_speed = TtsRequest::new("hello");
    bad_speed.speed = Some(3.0);
    assert_eq!(
        bad_speed.validate().unwrap_err().kind(),
        TtsErrorKind::Validation
    );

    let mut bad_alpha = TtsRequest::new("hello");
    bad_alpha.emotion_alpha = Some(1.6);
    assert_eq!(
        bad_alpha.validate().unwrap_err().kind(),
        TtsErrorKind::Validation
    );

    let mut bad_lang = TtsRequest::new("hello");
    bad_lang.languages = Some(vec!["fr".into()]);
    assert_eq!(
        bad_lang.validate().unwrap_err().kind(),
        TtsErrorKind::Validation
    );
}

#[test]
fn request_merges_over_config_defaults() {
    let config = Config::default();
    let request = TtsRequest {
        text: "hello".into(),
        avatar_id: None,
        reference_id: None,
        emotion_id: Some("happy".into()),
        emotion_alpha: None,
        speed: Some(1.2),
        noise_scale: None,
        temperature: None,
        top_k: None,
        streaming_chunk_size: Some(16),
        g2p_priority_mode: None,
        languages: None,
    };
    let options = request.to_options(&config);

    assert_eq!(options.speed, 1.2);
    assert_eq!(options.noise_scale, config.noise_scale);
    assert_eq!(options.temperature, config.temperature);
    assert_eq!(options.top_k, config.top_k);
    assert_eq!(options.streaming_chunk_size, 16);
    assert_eq!(
        options.vocoder_retrigger_factor,
        config.vocoder_retrigger_factor
    );
    assert_eq!(
        options.avatar_id.as_deref(),
        Some(config.default_avatar_id.as_str())
    );
    assert_eq!(options.emotion_id.as_deref(), Some("happy"));
    assert_eq!(options.languages, Some(config.g2p.languages.clone()));
    assert_eq!(options.max_retries, Some(config.inference.max_retries));
    assert_eq!(
        options.min_token_multiplier_chinese,
        Some(config.inference.min_token_multiplier_chinese)
    );
    options.validate().unwrap();
}

#[test]
fn tts_options_defaults_match_dotnet() {
    let options = TtsOptions::default();
    assert_eq!(options.speed, 1.0);
    assert_eq!(options.noise_scale, 0.35);
    assert_eq!(options.temperature, 1.0);
    assert_eq!(options.top_k, 15);
    assert_eq!(options.streaming_chunk_size, 24);
    assert_eq!(options.vocoder_retrigger_factor, 4.0);
    assert!(options.avatar_id.is_none());
    assert!(options.emotion_id.is_none());

    let config = Config::default();
    assert_eq!(options.effective_emotion_alpha(&config), 0.3);
    assert_eq!(options.effective_avatar_id(&config), "atri");
}

#[test]
fn tts_result_defaults_and_round_trip() {
    let result = TtsResult::new(vec![0.1, -0.2, 0.3], 7);
    assert_eq!(result.audio_format, AudioFormat::DEFAULT);
    assert_eq!(result.token_count, 7);
    assert!((result.duration_secs() - 3.0 / 32_000.0).abs() < 1e-12);

    let json = serde_json::to_string(&result).unwrap();
    let back: TtsResult = serde_json::from_str(&json).unwrap();
    assert_eq!(back, result);
}

#[test]
fn emotion_catalog_has_19_labels_with_calm_baseline() {
    assert_eq!(soltts_contract::EMOTION_DEFINITIONS.len(), 19);
    assert_eq!(soltts_contract::BASELINE_EMOTION, "calm");
    let baseline = soltts_contract::find_definition("calm").unwrap();
    assert!(baseline.is_baseline);
    assert_eq!(baseline.zh_name, "平静");
    assert_eq!(baseline.en_name, "Calm");
    assert_eq!(soltts_contract::directional_definitions().count(), 18);

    let info = EmotionInfo::from_definition(*baseline);
    assert_eq!(info.readiness, EmotionReadiness::Baseline);
    assert!(info.reason.is_none());
    assert_eq!(info.default_alpha_multiplier, 1.0);

    let happy = EmotionInfo::from_definition(*soltts_contract::find_definition("happy").unwrap());
    assert_eq!(happy.readiness, EmotionReadiness::Unavailable);
    assert!(!happy.readiness.is_usable());
    assert_eq!(happy.zh_name, "高兴");
}

#[test]
fn emotion_aliases_and_blends_match_dotnet_behavior() {
    assert_eq!(
        soltts_contract::normalize_emotion("高兴").as_deref(),
        Some("happy")
    );
    assert_eq!(
        soltts_contract::normalize_emotion("Happy").as_deref(),
        Some("happy")
    );
    assert_eq!(
        soltts_contract::normalize_emotion("sad").as_deref(),
        Some("crying")
    );
    assert_eq!(
        soltts_contract::normalize_emotion("neutral").as_deref(),
        Some("calm")
    );
    assert!(soltts_contract::normalize_emotion("unknown").is_none());

    // Single label.
    let parsed = parse_emotion_blend("高兴").unwrap();
    assert_eq!(parsed.canonical, "happy");
    assert_eq!(parsed.components.len(), 1);
    assert_eq!(parsed.components[0].id, "happy");
    assert_eq!(parsed.components[0].weight, 1.0);

    // Baseline means no injection.
    let parsed = parse_emotion_blend("calm").unwrap();
    assert!(parsed.components.is_empty());
    assert_eq!(parsed.canonical, "");

    let parsed = parse_emotion_blend("neutral").unwrap();
    assert!(parsed.components.is_empty());

    // Weighted blend, baseline dropped.
    let parsed = parse_emotion_blend("happy:0.6,calm:0.5,shy:0.4").unwrap();
    assert_eq!(parsed.canonical, "happy:0.6+shy:0.4");
    assert_eq!(parsed.components.len(), 2);
    assert_eq!(parsed.components[0].id, "happy");
    assert_eq!(parsed.components[1].id, "shy");

    // Duplicate terms merge by summing weights. A single remaining component
    // canonicalizes to its bare id, matching EmotionCatalog.TryParseBlend.
    let parsed = parse_emotion_blend("happy+joy").unwrap();
    assert_eq!(parsed.components.len(), 1);
    assert_eq!(parsed.components[0].weight, 2.0);
    assert_eq!(parsed.canonical, "happy");

    // Errors.
    assert_eq!(
        parse_emotion_blend("happy:0,shy").unwrap_err().kind(),
        TtsErrorKind::Validation
    );
    assert_eq!(
        parse_emotion_blend("happy:-1").unwrap_err().kind(),
        TtsErrorKind::Validation
    );
    assert_eq!(
        parse_emotion_blend("unknown").unwrap_err().kind(),
        TtsErrorKind::Validation
    );
}

#[test]
fn emotion_alpha_and_speed_presets() {
    assert!(soltts_contract::validate_emotion_alpha(None).is_ok());
    assert!(soltts_contract::validate_emotion_alpha(Some(0.0)).is_ok());
    assert!(soltts_contract::validate_emotion_alpha(Some(1.5)).is_ok());
    assert_eq!(
        soltts_contract::validate_emotion_alpha(Some(1.51))
            .unwrap_err()
            .kind(),
        TtsErrorKind::Validation
    );
    assert_eq!(
        soltts_contract::validate_emotion_alpha(Some(-0.1))
            .unwrap_err()
            .kind(),
        TtsErrorKind::Validation
    );
    assert_eq!(
        soltts_contract::validate_emotion_alpha(Some(f32::NAN))
            .unwrap_err()
            .kind(),
        TtsErrorKind::Validation
    );

    assert_eq!(soltts_contract::recommended_speed_factor("excited"), 1.06);
    assert_eq!(soltts_contract::recommended_speed_factor("happy"), 1.03);
    assert_eq!(soltts_contract::recommended_speed_factor("crying"), 0.95);
    assert_eq!(soltts_contract::recommended_speed_factor("shy"), 0.97);
    assert_eq!(soltts_contract::recommended_speed_factor("calm"), 1.0);
}

#[test]
fn error_kinds_and_envelope() {
    let cases: Vec<(TtsError, TtsErrorKind)> = vec![
        (TtsError::config("bad"), TtsErrorKind::Config),
        (
            TtsError::resource_missing("model", Some("x.onnx")),
            TtsErrorKind::ResourceMissing,
        ),
        (
            TtsError::model_load("vits", "session failed"),
            TtsErrorKind::ModelLoad,
        ),
        (TtsError::validation("empty"), TtsErrorKind::Validation),
        (
            TtsError::inference("decode failed"),
            TtsErrorKind::Inference,
        ),
        (
            TtsError::io(std::io::Error::other("boom")),
            TtsErrorKind::Io,
        ),
        (TtsError::Cancelled, TtsErrorKind::Cancelled),
    ];

    for (error, expected) in cases {
        assert_eq!(error.kind(), expected);
        assert_eq!(error.to_envelope().kind, expected);
    }
    assert!(TtsError::Cancelled.is_cancelled());
    assert!(!TtsError::config("x").is_cancelled());

    let envelope = TtsError::validation("text must not be empty").to_envelope();
    let json = serde_json::to_string(&envelope).unwrap();
    assert!(json.contains("\"kind\":\"validation\""), "json was {json}");
    let back: soltts_contract::ErrorEnvelope = serde_json::from_str(&json).unwrap();
    assert_eq!(back, envelope);
}

/// Minimal engine used to prove the trait is object-safe and its streaming
/// contract is implementable.
struct DummyEngine {
    config: Option<Config>,
    chunks: Vec<Vec<f32>>,
}

impl DummyEngine {
    fn new(chunks: Vec<Vec<f32>>) -> Self {
        Self {
            config: None,
            chunks,
        }
    }
}

struct VecStream {
    chunks: std::vec::IntoIter<Vec<f32>>,
    cancelled: bool,
    control: StreamControl,
}

impl Stream for VecStream {
    type Item = Result<AudioChunk, TtsError>;

    fn poll_next(mut self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        if self.cancelled {
            return Poll::Ready(None);
        }
        if self.control.is_cancelled() {
            self.cancelled = true;
            return Poll::Ready(Some(Err(TtsError::Cancelled)));
        }
        match self.chunks.next() {
            Some(samples) => Poll::Ready(Some(Ok(AudioChunk::new(samples)))),
            None => Poll::Ready(None),
        }
    }
}

#[async_trait]
impl TtsEngine for DummyEngine {
    async fn load(&mut self, config: &Config) -> Result<(), TtsError> {
        config.validate()?;
        self.config = Some(config.clone());
        Ok(())
    }

    fn emotion_catalog(&self) -> Option<Vec<EmotionInfo>> {
        let config = self.config.as_ref()?;
        if !config.use_emotion_control {
            return None;
        }
        Some(
            soltts_contract::EMOTION_DEFINITIONS
                .iter()
                .map(|d| EmotionInfo::from_definition(*d))
                .collect(),
        )
    }

    fn avatar_catalog(&self) -> Vec<Avatar> {
        self.config
            .as_ref()
            .map(|c| c.avatars.clone())
            .unwrap_or_default()
    }

    async fn synthesize(&self, text: &str, options: &TtsOptions) -> Result<TtsResult, TtsError> {
        if text.trim().is_empty() {
            return Err(TtsError::validation("text must not be empty"));
        }
        options.validate()?;
        let audio: Vec<f32> = self.chunks.iter().flatten().copied().collect();
        Ok(TtsResult::new(audio, self.chunks.len() as u32))
    }

    fn synthesize_stream<'a>(
        &'a self,
        text: &'a str,
        options: &'a TtsOptions,
        control: StreamControl,
    ) -> Result<AudioStream<'a>, TtsError> {
        if text.trim().is_empty() {
            return Err(TtsError::validation("text must not be empty"));
        }
        options.validate()?;
        Ok(Box::pin(VecStream {
            chunks: self.chunks.clone().into_iter(),
            cancelled: false,
            control,
        }))
    }
}

#[test]
fn engine_trait_is_object_safe_and_honors_contract() {
    let mut engine = DummyEngine::new(vec![vec![0.1, 0.2], vec![0.3]]);
    let mut config = Config::default();
    config.avatars.push(Avatar::default());

    block_on(engine.load(&config)).unwrap();
    assert_eq!(engine.audio_format(), AudioFormat::DEFAULT);
    assert_eq!(engine.sample_rate(), 32_000);

    let boxed: Arc<dyn TtsEngine> = Arc::new(engine);
    assert_eq!(boxed.avatar_catalog().len(), 1);
    assert_eq!(boxed.emotion_catalog().unwrap().len(), 19);

    let result = block_on(boxed.synthesize("hello", &TtsOptions::default())).unwrap();
    assert_eq!(result.audio, vec![0.1, 0.2, 0.3]);
    assert_eq!(result.token_count, 2);

    assert_eq!(
        block_on(boxed.synthesize("  ", &TtsOptions::default()))
            .unwrap_err()
            .kind(),
        TtsErrorKind::Validation
    );

    // Stream chunks in order.
    let options = TtsOptions::default();
    let control = StreamControl::default();
    let mut stream = boxed.synthesize_stream("hello", &options, control).unwrap();
    let mut cx = Context::from_waker(Waker::noop());
    let mut collected = Vec::new();
    loop {
        match stream.as_mut().poll_next(&mut cx) {
            Poll::Ready(Some(Ok(chunk))) => collected.push(chunk.samples),
            Poll::Ready(Some(Err(e))) => panic!("unexpected error: {e}"),
            Poll::Ready(None) => break,
            Poll::Pending => panic!("stream should be ready"),
        }
    }
    assert_eq!(collected, vec![vec![0.1, 0.2], vec![0.3]]);

    // Cancellation terminates the stream with TtsError::Cancelled.
    let control = StreamControl::default();
    control.cancellation.cancel();
    let mut stream = boxed.synthesize_stream("hello", &options, control).unwrap();
    match stream.as_mut().poll_next(&mut cx) {
        Poll::Ready(Some(Err(TtsError::Cancelled))) => {}
        other => panic!("expected Cancelled, got {:?}", other.is_ready()),
    }
    assert!(matches!(
        stream.as_mut().poll_next(&mut cx),
        Poll::Ready(None)
    ));
}

#[test]
fn stream_control_clamps_buffer_to_at_least_one() {
    let control = StreamControl::new(soltts_contract::CancellationToken::new(), 0);
    assert_eq!(control.max_buffered_chunks, 1);
    assert!(!control.is_cancelled());
    control.cancellation.cancel();
    assert!(control.is_cancelled());
}
