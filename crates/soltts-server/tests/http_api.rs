use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use futures_util::StreamExt;
use soltts_contract::{
    AudioChunk, AudioFormat, AudioStream, Avatar, Config, EmotionInfo, EmotionReadiness,
    StreamControl, TtsEngine, TtsError, TtsOptions, TtsResult, EMOTION_DEFINITIONS,
};
use soltts_server::{build_app, EngineFactory, ServerOptions, ServerState};

const DEFAULT_CHUNKS: usize = 3;
const DEFAULT_SAMPLES_PER_CHUNK: usize = 160;

#[derive(Default)]
struct MockControl {
    chunks: AtomicUsize,
    delay_ms: AtomicU64,
    cancel_observed: AtomicBool,
    stream_dropped: AtomicBool,
    fail_synthesize: AtomicBool,
    fail_stream_start: AtomicBool,
    last_options: Mutex<Option<TtsOptions>>,
    last_text: Mutex<Option<String>>,
}

struct MockFactory {
    control: Arc<MockControl>,
}

impl MockFactory {
    fn new(control: Arc<MockControl>) -> Self {
        Self { control }
    }
}

#[async_trait]
impl EngineFactory for MockFactory {
    async fn create(&self, _config: &Config) -> Result<Box<dyn TtsEngine>, TtsError> {
        Ok(Box::new(MockEngine {
            control: self.control.clone(),
            config: Mutex::new(None),
        }))
    }
}

struct MockEngine {
    control: Arc<MockControl>,
    config: Mutex<Option<Config>>,
}

impl MockEngine {
    fn catalog() -> Vec<EmotionInfo> {
        EMOTION_DEFINITIONS
            .iter()
            .map(|def| EmotionInfo {
                id: def.id.to_string(),
                zh_name: def.zh_name.to_string(),
                en_name: def.en_name.to_string(),
                is_baseline: def.is_baseline,
                readiness: if def.is_baseline {
                    EmotionReadiness::Baseline
                } else {
                    EmotionReadiness::Ready
                },
                reason: None,
                sample_count: Some(12),
                consistency: Some(0.75),
                default_alpha_multiplier: 1.0,
            })
            .collect()
    }
}

#[async_trait]
impl TtsEngine for MockEngine {
    fn audio_format(&self) -> AudioFormat {
        AudioFormat::DEFAULT
    }

    async fn load(&mut self, config: &Config) -> Result<(), TtsError> {
        *self.config.lock().unwrap() = Some(config.clone());
        Ok(())
    }

    fn emotion_catalog(&self) -> Option<Vec<EmotionInfo>> {
        let enabled = self
            .config
            .lock()
            .unwrap()
            .as_ref()
            .map(|c| c.use_emotion_control)
            .unwrap_or(true);
        if enabled {
            Some(Self::catalog())
        } else {
            None
        }
    }

    fn avatar_catalog(&self) -> Vec<Avatar> {
        self.config
            .lock()
            .unwrap()
            .as_ref()
            .map(|c| c.avatars.clone())
            .unwrap_or_default()
    }

    async fn synthesize(&self, text: &str, options: &TtsOptions) -> Result<TtsResult, TtsError> {
        *self.control.last_text.lock().unwrap() = Some(text.to_string());
        *self.control.last_options.lock().unwrap() = Some(options.clone());
        if self.control.fail_synthesize.load(Ordering::SeqCst) {
            return Err(TtsError::inference("synthetic failure"));
        }
        let samples = vec![0.25f32; DEFAULT_SAMPLES_PER_CHUNK];
        Ok(TtsResult::new(samples, 7))
    }

    fn synthesize_stream<'a>(
        &'a self,
        text: &'a str,
        options: &'a TtsOptions,
        control: StreamControl,
    ) -> Result<AudioStream<'a>, TtsError> {
        *self.control.last_text.lock().unwrap() = Some(text.to_string());
        *self.control.last_options.lock().unwrap() = Some(options.clone());
        if self.control.fail_stream_start.load(Ordering::SeqCst) {
            return Err(TtsError::inference("stream start failure"));
        }
        let state = self.control.clone();
        let chunks = state.chunks.load(Ordering::SeqCst);
        let delay = Duration::from_millis(state.delay_ms.load(Ordering::SeqCst));

        struct DropFlag(Arc<MockControl>);
        impl Drop for DropFlag {
            fn drop(&mut self) {
                self.0.stream_dropped.store(true, Ordering::SeqCst);
            }
        }

        let stream = async_stream::stream! {
            let _drop_flag = DropFlag(state.clone());
            for _ in 0..chunks {
                if control.is_cancelled() {
                    state.cancel_observed.store(true, Ordering::SeqCst);
                    yield Err(TtsError::Cancelled);
                    return;
                }
                if control.cancellation.is_cancelled() {
                    state.cancel_observed.store(true, Ordering::SeqCst);
                    yield Err(TtsError::Cancelled);
                    return;
                }
                yield Ok(AudioChunk::new(vec![0.25f32; DEFAULT_SAMPLES_PER_CHUNK]));
                if !delay.is_zero() {
                    tokio::select! {
                        _ = control.cancellation.cancelled() => {
                            state.cancel_observed.store(true, Ordering::SeqCst);
                            yield Err(TtsError::Cancelled);
                            return;
                        }
                        _ = tokio::time::sleep(delay) => {}
                    }
                }
            }
        };
        Ok(Box::pin(stream))
    }
}

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .to_path_buf()
}

fn fixture_config_text() -> String {
    let template = workspace_root().join("config.template.yaml");
    std::fs::read_to_string(template).expect("read config.template.yaml")
}

struct TestApp {
    addr: SocketAddr,
    client: reqwest::Client,
    control: Arc<MockControl>,
    state: Arc<ServerState>,
    dir: tempfile::TempDir,
    _server: tokio::task::JoinHandle<()>,
}

async fn spawn_app_with(
    web_root: Option<PathBuf>,
    tweak_config: impl FnOnce(&str) -> String,
    configure_control: impl FnOnce(&MockControl),
) -> TestApp {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().to_path_buf();
    // Resources layout expected by fs endpoints.
    std::fs::create_dir_all(root.join("resources/models_v1/atri")).unwrap();
    std::fs::create_dir_all(root.join("resources/avatars/atri/references")).unwrap();
    for name in ["ref_a.wav", "ref_b.wav", "notes.txt"] {
        std::fs::write(
            root.join("resources/avatars/atri/references").join(name),
            b"x",
        )
        .unwrap();
    }
    std::fs::write(root.join("config.template.yaml"), fixture_config_text()).unwrap();
    let config_text = tweak_config(&fixture_config_text());
    let config_path = root.join("config.yaml");
    std::fs::write(&config_path, config_text).unwrap();

    let control = Arc::new(MockControl::default());
    control.chunks.store(DEFAULT_CHUNKS, Ordering::SeqCst);
    configure_control(&control);

    let config = soltts_contract::Config::from_file(&config_path).expect("fixture config parses");
    let mut options = ServerOptions::from_config_path(config_path, web_root);
    options.max_sessions = 4;
    let factory: Arc<dyn EngineFactory> = Arc::new(MockFactory::new(control.clone()));
    let (state, router) = build_app(options, config, factory)
        .await
        .expect("app builds");

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, router.into_make_service()).await;
    });

    TestApp {
        addr,
        client: reqwest::Client::new(),
        control,
        state,
        dir,
        _server: server,
    }
}

async fn spawn_app() -> TestApp {
    spawn_app_with(None, |text| text.to_string(), |_| {}).await
}

fn url(app: &TestApp, path: &str) -> String {
    format!("http://{}{}", app.addr, path)
}

#[tokio::test]
async fn status_info_and_emotions_endpoints() {
    let app = spawn_app().await;

    let status: serde_json::Value = app
        .client
        .get(url(&app, "/api/tts/status"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(status["status"], "Online");
    assert!(status["timestamp"].as_str().unwrap().contains('T'));

    let info: serde_json::Value = app
        .client
        .get(url(&app, "/api/tts/info"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(info["samplingRate"], 32000);
    assert_eq!(info["engine"], "V1 (Genie-TTS)");
    assert_eq!(info["defaultAvatarId"], "atri");
    assert_eq!(info["avatars"][0]["id"], "atri");

    let emotions: serde_json::Value = app
        .client
        .get(url(&app, "/api/tts/emotions"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(emotions["enabled"], true);
    assert_eq!(emotions["baseline"], "calm");
    assert_eq!(emotions["maxAlpha"], 1.5);
    assert_eq!(emotions["emotions"].as_array().unwrap().len(), 19);
    let happy = emotions["emotions"]
        .as_array()
        .unwrap()
        .iter()
        .find(|e| e["id"] == "happy")
        .unwrap();
    assert_eq!(happy["readiness"], "ready");
    assert_eq!(happy["usable"], true);
    assert_eq!(happy["defaultAlphaMultiplier"], 1.0);
    let calm = emotions["emotions"]
        .as_array()
        .unwrap()
        .iter()
        .find(|e| e["id"] == "calm")
        .unwrap();
    assert_eq!(calm["isBaseline"], true);
    assert_eq!(calm["readiness"], "baseline");
}

#[tokio::test]
async fn config_endpoints_round_trip_and_reset() {
    let app = spawn_app().await;

    let config: serde_json::Value = app
        .client
        .get(url(&app, "/api/tts/config"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(config["defaultAvatarId"], "atri");
    assert_eq!(config["g2P"]["languages"][0], "zh");
    assert_eq!(config["useEmotionControl"], true);
    assert!(config["avatars"].is_array());

    // Simulate the WebUI: camelCase snapshot + PascalCase overrides appended.
    let mut updated = config.clone();
    updated["speed"] = serde_json::json!(1.2);
    updated["Speed"] = serde_json::json!(1.25);
    updated["g2P"]["languages"] = serde_json::json!(["zh", "en"]);
    updated["G2P"]["Languages"] = serde_json::json!(["zh", "ja"]);
    let response = app
        .client
        .post(url(&app, "/api/tts/config"))
        .json(&updated)
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    let body: serde_json::Value = response.json().await.unwrap();
    assert_eq!(body["success"], true);

    let reloaded: serde_json::Value = app
        .client
        .get(url(&app, "/api/tts/config"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(reloaded["speed"], 1.25);
    assert_eq!(reloaded["g2P"]["languages"][1], "ja");

    let reset = app
        .client
        .post(url(&app, "/api/tts/config/reset"))
        .send()
        .await
        .unwrap();
    assert_eq!(reset.status(), 200);
    let reset_body: serde_json::Value = reset.json().await.unwrap();
    assert_eq!(reset_body["success"], true);
    let after_reset: serde_json::Value = app
        .client
        .get(url(&app, "/api/tts/config"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(after_reset["speed"], 1.0);

    // Corrupt config file and reload: legacy returns 500 success=false.
    let config_path = app.dir.path().join("config.yaml");
    std::fs::write(&config_path, "not: [valid: yaml").unwrap();
    let reload = app
        .client
        .post(url(&app, "/api/tts/reload"))
        .send()
        .await
        .unwrap();
    assert_eq!(reload.status(), 500);
    let reload_body: serde_json::Value = reload.json().await.unwrap();
    assert_eq!(reload_body["success"], false);
}

#[tokio::test]
async fn avatar_catalog_and_mutation_endpoints() {
    let app = spawn_app().await;

    let list: serde_json::Value = app
        .client
        .get(url(&app, "/api/tts/avatars"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(list[0]["id"], "atri");
    assert_eq!(list[0]["referenceCount"], 1);

    let detail: serde_json::Value = app
        .client
        .get(url(&app, "/api/tts/avatars/atri"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(detail["defaultReferenceId"], "default");
    assert_eq!(detail["references"][0]["audioPath"], "ATR_b401_060.wav");

    let missing = app
        .client
        .get(url(&app, "/api/tts/avatars/nope"))
        .send()
        .await
        .unwrap();
    assert_eq!(missing.status(), 404);
    let missing_body: serde_json::Value = missing.json().await.unwrap();
    assert_eq!(missing_body["error"], "Avatar 'nope' not found.");

    let refs: serde_json::Value = app
        .client
        .get(url(&app, "/api/tts/avatars/atri/refs"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(refs.as_array().unwrap().len(), 1);

    // Create/update avatar using camelCase payload (WebUI shape).
    let avatar = serde_json::json!({
        "id": "sol",
        "name": "Sol",
        "description": "test voice",
        "defaultReferenceId": "default",
        "references": [{
            "id": "default",
            "name": "Default",
            "language": "en",
            "audioPath": "a.wav",
            "text": "hello"
        }]
    });
    let response = app
        .client
        .post(url(&app, "/api/tts/avatars"))
        .json(&avatar)
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    assert_eq!(
        response.json::<serde_json::Value>().await.unwrap()["success"],
        true
    );

    let list: serde_json::Value = app
        .client
        .get(url(&app, "/api/tts/avatars"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(list.as_array().unwrap().len(), 2);

    // Add reference endpoint.
    let add_ref = serde_json::json!({
        "Id": "extra",
        "Name": "Extra",
        "AudioPath": "b.wav",
        "Text": "hi",
        "Language": "zh"
    });
    let response = app
        .client
        .post(url(&app, "/api/tts/avatars/sol/references"))
        .json(&add_ref)
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    let detail: serde_json::Value = app
        .client
        .get(url(&app, "/api/tts/avatars/sol"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(detail["references"].as_array().unwrap().len(), 2);

    let delete_ref = app
        .client
        .delete(url(&app, "/api/tts/avatars/sol/references/extra"))
        .send()
        .await
        .unwrap();
    assert_eq!(delete_ref.status(), 200);
    let delete_missing_ref = app
        .client
        .delete(url(&app, "/api/tts/avatars/sol/references/extra"))
        .send()
        .await
        .unwrap();
    assert_eq!(delete_missing_ref.status(), 404);

    // Empty id is a 400 plain-text error.
    let empty = app
        .client
        .post(url(&app, "/api/tts/avatars"))
        .json(&serde_json::json!({ "id": "" }))
        .send()
        .await
        .unwrap();
    assert_eq!(empty.status(), 400);
    assert_eq!(empty.text().await.unwrap(), "Avatar ID is required.");

    // Deleting the default avatar promotes the remaining one.
    let delete_default = app
        .client
        .delete(url(&app, "/api/tts/avatars/atri"))
        .send()
        .await
        .unwrap();
    assert_eq!(delete_default.status(), 200);
    let config: serde_json::Value = app
        .client
        .get(url(&app, "/api/tts/config"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(config["defaultAvatarId"], "sol");

    let delete_missing = app
        .client
        .delete(url(&app, "/api/tts/avatars/atri"))
        .send()
        .await
        .unwrap();
    assert_eq!(delete_missing.status(), 404);
    assert_eq!(
        delete_missing.text().await.unwrap(),
        "Avatar 'atri' not found."
    );
}

#[tokio::test]
async fn predict_returns_wav_with_headers_and_options() {
    let app = spawn_app().await;
    let response = app
        .client
        .post(url(&app, "/api/tts/predict"))
        .json(&serde_json::json!({
            "text": "hello",
            "emotionId": "高兴:0.6,害羞:0.4",
            "emotionAlpha": 0.5,
            "speed": 1.1,
            "avatarId": "atri"
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    assert_eq!(response.headers()["content-type"], "audio/wav");
    assert!(response.headers().get("x-synthesis-time").is_some());
    assert_eq!(response.headers()["x-token-count"], "7");
    let audio_duration: f64 = response.headers()["x-audio-duration"]
        .to_str()
        .unwrap()
        .parse()
        .unwrap();
    assert!((audio_duration - 0.005).abs() < 1e-4);
    let bytes = response.bytes().await.unwrap();
    assert_eq!(&bytes[0..4], b"RIFF");
    assert_eq!(&bytes[8..12], b"WAVE");
    assert_eq!(bytes.len(), 44 + DEFAULT_SAMPLES_PER_CHUNK * 4);

    let options = app.control.last_options.lock().unwrap().clone().unwrap();
    assert_eq!(options.emotion_id.as_deref(), Some("happy:0.6+shy:0.4"));
    assert_eq!(options.emotion_alpha, Some(0.5));
    assert_eq!(options.speed, 1.1);
    assert_eq!(options.avatar_id.as_deref(), Some("atri"));
    assert_eq!(options.g2p_priority_mode, Some(0));
    assert_eq!(
        options.languages.as_deref(),
        Some(&["zh".to_string(), "ja".to_string()][..])
    );
}

#[tokio::test]
async fn predict_validation_and_engine_errors_match_legacy_shapes() {
    let app = spawn_app().await;

    // Empty text -> 400 plain text.
    let response = app
        .client
        .post(url(&app, "/api/tts/predict"))
        .json(&serde_json::json!({ "text": "   " }))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 400);
    assert_eq!(response.text().await.unwrap(), "Text cannot be empty");

    // Unknown emotion -> 400 {"error": ...}.
    let response = app
        .client
        .post(url(&app, "/api/tts/predict"))
        .json(&serde_json::json!({ "text": "hi", "emotionId": "bogus" }))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 400);
    let body: serde_json::Value = response.json().await.unwrap();
    assert!(body["error"]
        .as_str()
        .unwrap()
        .starts_with("unknown emotion 'bogus'. Supported ids:"));

    // Alpha out of range -> 400 {"error": ...}.
    let response = app
        .client
        .post(url(&app, "/api/tts/predict"))
        .json(&serde_json::json!({ "text": "hi", "emotionId": "happy", "emotionAlpha": 2.0 }))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 400);
    let body: serde_json::Value = response.json().await.unwrap();
    assert_eq!(body["error"], "emotionAlpha must be <= 1.5");

    // Malformed JSON -> 400 problem details.
    let response = app
        .client
        .post(url(&app, "/api/tts/predict"))
        .header("content-type", "application/json")
        .body("{not json")
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 400);
    let content_type = response.headers()["content-type"]
        .to_str()
        .unwrap()
        .to_string();
    assert!(content_type.starts_with("application/problem+json"));
    let body: serde_json::Value = response.json().await.unwrap();
    assert_eq!(body["status"], 400);

    // Engine inference failure -> 500 middleware envelope.
    app.control.fail_synthesize.store(true, Ordering::SeqCst);
    let response = app
        .client
        .post(url(&app, "/api/tts/predict"))
        .json(&serde_json::json!({ "text": "hi" }))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 500);
    let body: serde_json::Value = response.json().await.unwrap();
    assert_eq!(body["success"], false);
    assert_eq!(body["message"], "synthetic failure");
    assert_eq!(body["type"], "InferenceException");

    // PascalCase request aliases are accepted.
    app.control.fail_synthesize.store(false, Ordering::SeqCst);
    let response = app
        .client
        .post(url(&app, "/api/tts/predict"))
        .json(&serde_json::json!({ "Text": "hi", "AvatarId": "atri", "Speed": 0.9 }))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
}

#[tokio::test]
async fn predict_stream_emits_pcm_chunks_and_headers() {
    let app = spawn_app().await;
    let response = app
        .client
        .get(url(
            &app,
            "/api/tts/predict-stream?text=hello&emotionId=happy&emotionAlpha=0.3",
        ))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    assert_eq!(response.headers()["content-type"], "audio/pcm");
    assert_eq!(response.headers()["x-audio-sample-rate"], "32000");
    assert_eq!(response.headers()["x-audio-channels"], "1");
    assert_eq!(response.headers()["x-audio-format"], "f32le");
    assert_eq!(
        response.headers()["content-disposition"],
        "inline; filename=\"stream.pcm\""
    );
    let bytes = response.bytes().await.unwrap();
    assert_eq!(bytes.len(), DEFAULT_CHUNKS * DEFAULT_SAMPLES_PER_CHUNK * 4);
    let first = f32::from_le_bytes(bytes[0..4].try_into().unwrap());
    assert_eq!(first, 0.25);

    // Missing text -> 400 plain text.
    let response = app
        .client
        .get(url(&app, "/api/tts/predict-stream"))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 400);
    assert_eq!(response.text().await.unwrap(), "text parameter is required");

    // Bad emotion -> 400 text/plain before headers.
    let response = app
        .client
        .get(url(&app, "/api/tts/predict-stream?text=hi&emotionId=bogus"))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 400);
    assert_eq!(
        response.headers()["content-type"],
        "text/plain; charset=utf-8"
    );

    // Repeated languages query params are accepted.
    let response = app
        .client
        .get(url(
            &app,
            "/api/tts/predict-stream?text=hi&languages=zh&languages=en",
        ))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    let _ = response.bytes().await.unwrap();
    let options = app.control.last_options.lock().unwrap().clone().unwrap();
    assert_eq!(
        options.languages.as_deref(),
        Some(&["zh".to_string(), "en".to_string()][..])
    );
}

#[tokio::test]
async fn stream_start_error_is_reported_before_headers() {
    let app = spawn_app_with(
        None,
        |t| t.to_string(),
        |control| {
            control.fail_stream_start.store(true, Ordering::SeqCst);
        },
    )
    .await;
    let response = app
        .client
        .get(url(&app, "/api/tts/predict-stream?text=hi"))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 500);
    let body: serde_json::Value = response.json().await.unwrap();
    assert_eq!(body["success"], false);
    assert_eq!(body["message"], "stream start failure");
}

#[tokio::test]
async fn two_step_stream_session_lifecycle() {
    let app = spawn_app().await;
    let create: serde_json::Value = app
        .client
        .post(url(&app, "/api/tts/stream/create"))
        .json(&serde_json::json!({ "text": "hello", "avatarId": "atri", "speed": 1.0 }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let session_id = create["sessionId"].as_str().unwrap().to_string();
    assert_eq!(create["streamUrl"], format!("/api/tts/stream/{session_id}"));
    assert_eq!(create["contentType"], "audio/pcm");
    assert_eq!(create["sampleRate"], 32000);
    assert_eq!(create["channels"], 1);
    assert_eq!(create["format"], "f32le");

    let sessions: serde_json::Value = app
        .client
        .get(url(&app, "/api/tts/stream/sessions"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(sessions.as_array().unwrap().len(), 1);
    assert_eq!(sessions[0]["sessionId"], session_id);
    assert_eq!(sessions[0]["isCompleted"], false);

    let stream = app
        .client
        .get(url(&app, &format!("/api/tts/stream/{session_id}")))
        .send()
        .await
        .unwrap();
    assert_eq!(stream.status(), 200);
    assert_eq!(stream.headers()["content-type"], "audio/pcm");
    assert_eq!(
        stream.headers()["content-disposition"],
        format!("inline; filename=\"{session_id}.pcm\"")
    );
    let bytes = stream.bytes().await.unwrap();
    assert_eq!(bytes.len(), DEFAULT_CHUNKS * DEFAULT_SAMPLES_PER_CHUNK * 4);

    // Consumed session is removed; second fetch is 404.
    let again = app
        .client
        .get(url(&app, &format!("/api/tts/stream/{session_id}")))
        .send()
        .await
        .unwrap();
    assert_eq!(again.status(), 404);

    // Create + DELETE cancels and removes.
    let create: serde_json::Value = app
        .client
        .post(url(&app, "/api/tts/stream/create"))
        .json(&serde_json::json!({ "text": "cancel me" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let cancel_id = create["sessionId"].as_str().unwrap().to_string();
    let cancel = app
        .client
        .delete(url(&app, &format!("/api/tts/stream/{cancel_id}")))
        .send()
        .await
        .unwrap();
    assert_eq!(cancel.status(), 200);
    assert_eq!(
        cancel.json::<serde_json::Value>().await.unwrap()["message"],
        "Session cancelled"
    );
    let delete_again = app
        .client
        .delete(url(&app, &format!("/api/tts/stream/{cancel_id}")))
        .send()
        .await
        .unwrap();
    assert_eq!(delete_again.status(), 404);
    let body: serde_json::Value = delete_again.json().await.unwrap();
    assert_eq!(body["error"], "Session not found");

    // Validation on create uses the JSON error shape.
    let bad = app
        .client
        .post(url(&app, "/api/tts/stream/create"))
        .json(&serde_json::json!({ "text": "" }))
        .send()
        .await
        .unwrap();
    assert_eq!(bad.status(), 400);
    assert_eq!(
        bad.json::<serde_json::Value>().await.unwrap()["error"],
        "Text cannot be empty"
    );

    // Session count is bounded (max_sessions = 4 in the test app).
    for _ in 0..4 {
        let response = app
            .client
            .post(url(&app, "/api/tts/stream/create"))
            .json(&serde_json::json!({ "text": "fill" }))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), 200);
    }
    let overflow = app
        .client
        .post(url(&app, "/api/tts/stream/create"))
        .json(&serde_json::json!({ "text": "overflow" }))
        .send()
        .await
        .unwrap();
    assert_eq!(overflow.status(), 429);
}

#[tokio::test]
async fn client_disconnect_cancels_streaming_inference() {
    let app = spawn_app_with(
        None,
        |t| t.to_string(),
        |control| {
            control.chunks.store(50, Ordering::SeqCst);
            control.delay_ms.store(40, Ordering::SeqCst);
        },
    )
    .await;

    let response = app
        .client
        .get(url(&app, "/api/tts/predict-stream?text=hello"))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    let mut stream = response.bytes_stream();
    let first = stream.next().await.expect("first chunk").unwrap();
    assert_eq!(first.len(), DEFAULT_SAMPLES_PER_CHUNK * 4);
    // Drop the response body without reading the rest.
    drop(stream);

    let mut observed = false;
    for _ in 0..50 {
        if app.control.cancel_observed.load(Ordering::SeqCst)
            || app.control.stream_dropped.load(Ordering::SeqCst)
        {
            observed = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(
        observed,
        "server must cancel/abort the engine stream when the client disconnects"
    );

    // A two-step session stream also cancels on disconnect and is removed.
    let create: serde_json::Value = app
        .client
        .post(url(&app, "/api/tts/stream/create"))
        .json(&serde_json::json!({ "text": "hello" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let session_id = create["sessionId"].as_str().unwrap().to_string();
    app.control.cancel_observed.store(false, Ordering::SeqCst);
    app.control.stream_dropped.store(false, Ordering::SeqCst);
    let response = app
        .client
        .get(url(&app, &format!("/api/tts/stream/{session_id}")))
        .send()
        .await
        .unwrap();
    let mut stream = response.bytes_stream();
    let _ = stream.next().await.expect("first chunk").unwrap();
    drop(stream);
    let mut cleaned = false;
    for _ in 0..50 {
        let cancelled = app.control.cancel_observed.load(Ordering::SeqCst)
            || app.control.stream_dropped.load(Ordering::SeqCst);
        if cancelled && app.state.sessions.get(&session_id).is_none() {
            cleaned = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(
        cleaned,
        "session stream must cancel and be removed on disconnect"
    );
}

#[tokio::test]
async fn filesystem_endpoints_browse_list_and_copy() {
    let app = spawn_app().await;

    let avatars: serde_json::Value = app
        .client
        .get(url(&app, "/api/tts/fs/avatars"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(avatars[0]["id"], "atri");
    assert_eq!(avatars[0]["hasModel"], true);
    assert_eq!(avatars[0]["hasAvatar"], true);
    assert_eq!(avatars[0]["valid"], true);

    let refs: serde_json::Value = app
        .client
        .get(url(&app, "/api/tts/fs/avatars/atri/references"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(refs, serde_json::json!(["ref_a.wav", "ref_b.wav"]));

    let browser_dir = app.dir.path().join("browse_me");
    std::fs::create_dir_all(browser_dir.join("sub")).unwrap();
    std::fs::write(browser_dir.join("model.ckpt"), b"12345").unwrap();
    std::fs::write(browser_dir.join("other.pth"), b"123").unwrap();
    let browse_url = format!(
        "/api/tts/fs/browse?path={}&pattern=*.ckpt",
        urlencoding(&browser_dir.to_string_lossy())
    );
    let browse: serde_json::Value = app
        .client
        .get(url(&app, &browse_url))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(browse["current"].as_str().unwrap().ends_with("browse_me"));
    let entries = browse["entries"].as_array().unwrap();
    let names: Vec<String> = entries
        .iter()
        .map(|e| e["name"].as_str().unwrap().to_string())
        .collect();
    assert!(names.contains(&"sub".to_string()));
    assert!(names.contains(&"model.ckpt".to_string()));
    assert!(!names.contains(&"other.pth".to_string()));
    let dir_entry = entries.iter().find(|e| e["name"] == "sub").unwrap();
    assert_eq!(dir_entry["isDir"], true);
    assert!(dir_entry["size"].is_null());
    let file_entry = entries.iter().find(|e| e["name"] == "model.ckpt").unwrap();
    assert_eq!(file_entry["size"], 5);

    // Copy into resources/... maps onto the configured ResourcesDir.
    let source = browser_dir.join("ref_a.wav");
    std::fs::write(&source, b"abc").unwrap();
    let copy_url = format!(
        "/api/tts/fs/copy-file?sourcePath={}&targetDir={}",
        urlencoding(&source.to_string_lossy()),
        urlencoding("resources/avatars/atri/references")
    );
    let response = app.client.post(url(&app, &copy_url)).send().await.unwrap();
    assert_eq!(response.status(), 200);
    let body: serde_json::Value = response.json().await.unwrap();
    assert_eq!(body["success"], true);
    assert_eq!(body["fileName"], "ref_a.wav");
    assert!(app
        .dir
        .path()
        .join("resources/avatars/atri/references/ref_a.wav")
        .is_file());

    // Missing source -> 400 plain text.
    let missing_source = format!(
        "/api/tts/fs/copy-file?sourcePath={}&targetDir={}",
        urlencoding("C:/definitely/missing/file.wav"),
        urlencoding("resources/avatars/atri/references")
    );
    let response = app
        .client
        .post(url(&app, &missing_source))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 400);
    assert_eq!(
        response.text().await.unwrap(),
        "Source file does not exist."
    );
}

fn urlencoding(value: &str) -> String {
    form_urlencoded::byte_serialize(value.as_bytes()).collect()
}

#[tokio::test]
async fn converter_status_and_run_errors() {
    let app = spawn_app().await;
    let status: serde_json::Value = app
        .client
        .get(url(&app, "/api/tts/converter/status"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(status["pythonPath"].is_string());
    assert!(status["scriptPath"].is_string());
    assert!(status["shellsDir"].is_string());
    assert!(status["converterDir"].is_string());
    assert!(status["available"].is_boolean());

    // Traversal avatarId is rejected via an SSE error + done pair.
    let response = app
        .client
        .get(url(&app, "/api/tts/converter/run?ckpt=a&pth=b&avatarId=.."))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    assert_eq!(response.headers()["content-type"], "text/event-stream");
    let text = response.text().await.unwrap();
    assert!(text.contains("\"type\":\"error\""));
    assert!(text.contains("\"type\":\"done\""));

    // Open-folder compatibility endpoint never launches processes.
    let response = app
        .client
        .post(url(&app, "/api/tts/fs/open-folder"))
        .json(&serde_json::json!({ "path": "C:/tmp" }))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 501);
}

#[tokio::test]
async fn static_webui_is_hosted_unchanged() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("index.html"),
        "<html><body>SolTTS UI</body></html>",
    )
    .unwrap();
    std::fs::create_dir_all(dir.path().join("js")).unwrap();
    std::fs::write(dir.path().join("js/core.js"), "console.log('ok');").unwrap();

    let app = spawn_app_with(Some(dir.path().to_path_buf()), |t| t.to_string(), |_| {}).await;

    let index = app.client.get(url(&app, "/")).send().await.unwrap();
    assert_eq!(index.status(), 200);
    assert!(index.text().await.unwrap().contains("SolTTS UI"));

    let js = app
        .client
        .get(url(&app, "/js/core.js"))
        .send()
        .await
        .unwrap();
    assert_eq!(js.status(), 200);
    assert_eq!(js.text().await.unwrap(), "console.log('ok');");

    // Unknown API path is not swallowed by the SPA fallback.
    let api_missing = app
        .client
        .get(url(&app, "/api/tts/does-not-exist"))
        .send()
        .await
        .unwrap();
    assert_eq!(api_missing.status(), 404);
}

#[tokio::test]
async fn unlinked_engine_factory_keeps_ui_available_but_reports_synthesis_error() {
    let dir = tempfile::tempdir().unwrap();
    let config_path = dir.path().join("config.yaml");
    std::fs::write(&config_path, fixture_config_text()).unwrap();
    let config = Config::from_file(&config_path).unwrap();
    let factory: Arc<dyn EngineFactory> = Arc::new(soltts_server::UnlinkedEngineFactory);
    let (state, router) = build_app(
        ServerOptions::from_config_path(config_path, None),
        config,
        factory,
    )
    .await
    .unwrap();
    let _ = state;
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });
    let client = reqwest::Client::new();
    let info: serde_json::Value = client
        .get(format!("http://{addr}/api/tts/info"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(info["samplingRate"], 32000);
    let response = client
        .post(format!("http://{addr}/api/tts/predict"))
        .json(&serde_json::json!({ "text": "hi" }))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 500);
    let body: serde_json::Value = response.json().await.unwrap();
    assert_eq!(body["success"], false);
    assert!(body["message"].as_str().unwrap().contains("runtime"));
}
