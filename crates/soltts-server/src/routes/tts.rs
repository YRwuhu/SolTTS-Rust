//! Synthesis endpoints: full WAV, direct streaming PCM, and two-step sessions.

use std::sync::Arc;
use std::time::Instant;

use axum::body::Body;
use axum::extract::{Path, State};
use axum::http::{header, HeaderValue, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use bytes::Bytes;
use futures_util::StreamExt;
use soltts_contract::{
    AudioChunk, CancellationToken, SampleFormat, StreamControl, TtsError, TtsOptions, TtsRequest,
    TtsResult,
};
use tokio::sync::mpsc;

use crate::audio_util::{encode_pcm, encode_wav};
use crate::engine_state::{Runtime, ServerState};
use crate::error::{
    bad_request_json, bad_request_text, json_ok, json_response, not_found_json, plain_text,
    tts_error_response,
};
use crate::json_util::normalize_tts_request_value;
use crate::query::QueryParams;
use crate::sessions::{ClaimOutcome, CreateOutcome, NewSession, Session, SessionManager};
use crate::validation::{effective_emotion_catalog, validate_emotion};

/// Guard that cancels engine work and aborts the producer task when the
/// response body is dropped (for example on client disconnect).
struct StreamTaskGuard {
    cancel: CancellationToken,
    abort: tokio::task::AbortHandle,
}

impl Drop for StreamTaskGuard {
    fn drop(&mut self) {
        self.cancel.cancel();
        self.abort.abort();
    }
}

/// Marks a session completed on clean end and removes it on drop (including
/// client disconnect), mirroring the legacy `finally { RemoveSession(...) }`.
struct SessionCleanupGuard {
    session: Option<(Arc<SessionManager>, Arc<Session>)>,
    completed: bool,
}

impl SessionCleanupGuard {
    fn new(session: Option<(Arc<SessionManager>, Arc<Session>)>) -> Self {
        Self {
            session,
            completed: false,
        }
    }

    fn mark_completed(&mut self) {
        self.completed = true;
    }
}

impl Drop for SessionCleanupGuard {
    fn drop(&mut self) {
        if let Some((manager, session)) = &self.session {
            if self.completed {
                manager.mark_completed(&session.id);
            }
            manager.remove(&session.id);
        }
    }
}

/// Parse and normalize a JSON `TtsRequest` body (camelCase or PascalCase).
fn parse_tts_request(body: &Bytes) -> Result<TtsRequest, Response> {
    let value: serde_json::Value = serde_json::from_slice(body).map_err(|err| {
        crate::error::problem_details_400(
            "$",
            &format!("The JSON value could not be converted: {err}"),
        )
    })?;
    let normalized = normalize_tts_request_value(value);
    serde_json::from_value(normalized).map_err(|err| {
        crate::error::problem_details_400(
            "$",
            &format!("The JSON value could not be converted: {err}"),
        )
    })
}

fn check_options(options: &TtsOptions) -> Result<(), Response> {
    options
        .validate()
        .map_err(|err| bad_request_json(crate::validation::inner_validation_message(&err)))
}

fn synthesis_headers(response: &mut Response, elapsed_ms: f64, result: &TtsResult) {
    let reported_generation_ms = if result.cached && result.generation_time_ms > 0.0 {
        result.generation_time_ms
    } else {
        elapsed_ms
    };
    let frames_per_sec =
        result.audio_format.sample_rate.max(1) as f64 * result.audio_format.channels.max(1) as f64;
    let duration = result.audio.len() as f64 / frames_per_sec;
    let rtf = if duration > 0.0 {
        (reported_generation_ms / 1000.0) / duration
    } else {
        0.0
    };
    let headers = response.headers_mut();
    if let Ok(value) = HeaderValue::from_str(&format!("{reported_generation_ms:.2}")) {
        headers.insert("X-Synthesis-Time", value);
    }
    if let Ok(value) = HeaderValue::from_str(&format!("{elapsed_ms:.2}")) {
        headers.insert("X-Request-Time", value);
    }
    headers.insert(
        "X-Synthesis-Cache",
        HeaderValue::from_static(if result.cached { "HIT" } else { "MISS" }),
    );
    if let Ok(value) = HeaderValue::from_str(&format!("{duration:.3}")) {
        headers.insert("X-Audio-Duration", value);
    }
    if let Ok(value) = HeaderValue::from_str(&format!("{rtf:.3}")) {
        headers.insert("X-RTF", value);
    }
    if let Ok(value) = HeaderValue::from_str(&result.token_count.to_string()) {
        headers.insert("X-Token-Count", value);
    }
}

/// `POST /api/tts/predict` — full synthesis returning `audio/wav`.
pub async fn predict(State(state): State<Arc<ServerState>>, body: Bytes) -> Response {
    let request = match parse_tts_request(&body) {
        Ok(request) => request,
        Err(response) => return response,
    };

    if request.text.trim().is_empty() {
        return bad_request_text("Text cannot be empty");
    }
    if let Err(err) = request.validate() {
        return bad_request_json(crate::validation::inner_validation_message(&err));
    }

    let runtime = state.runtime().await;
    let catalog = effective_emotion_catalog(&runtime.config, runtime.engine.emotion_catalog());
    let canonical_emotion = match validate_emotion(
        &runtime.config,
        catalog.as_deref(),
        request.emotion_id.as_deref(),
        request.emotion_alpha,
    ) {
        Ok(value) => value,
        Err(message) => return bad_request_json(message),
    };

    let mut request = request;
    request.emotion_id = canonical_emotion;
    let options = request.to_options(&runtime.config);
    if let Err(response) = check_options(&options) {
        return response;
    }

    let started = Instant::now();
    let result = match runtime.engine.synthesize(&request.text, &options).await {
        Ok(result) => result,
        Err(err) => return tts_error_response(&err),
    };
    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;

    let format = if result.audio_format.validate().is_ok() {
        result.audio_format
    } else {
        runtime.audio_format()
    };
    let wav = match encode_wav(&result.audio, format) {
        Ok(bytes) => bytes,
        Err(err) => return tts_error_response(&err),
    };
    let mut response = Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "audio/wav")
        .header(
            header::CONTENT_DISPOSITION,
            "attachment; filename=output.wav",
        )
        .body(Body::from(wav))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response());
    synthesis_headers(&mut response, elapsed_ms, &result);
    response
}

/// `GET /api/tts/predict-stream` — raw PCM float32 streaming.
pub async fn predict_stream(State(state): State<Arc<ServerState>>, uri: Uri) -> Response {
    let params = QueryParams::from_uri(&uri);
    let text = params.get("text").unwrap_or("").to_string();
    if text.trim().is_empty() {
        return bad_request_text("text parameter is required");
    }

    let speed = match params.parse_f32("speed") {
        Ok(value) => value,
        Err(message) => return crate::error::problem_details_400("speed", &message),
    };
    let noise_scale = match params.parse_f32("noiseScale") {
        Ok(value) => value,
        Err(message) => return crate::error::problem_details_400("noiseScale", &message),
    };
    let temperature = match params.parse_f32("temperature") {
        Ok(value) => value,
        Err(message) => return crate::error::problem_details_400("temperature", &message),
    };
    let top_k = match params.parse_i32("topK") {
        Ok(value) => value,
        Err(message) => return crate::error::problem_details_400("topK", &message),
    };
    let chunk_size = match params.parse_i32("chunkSize") {
        Ok(value) => value,
        Err(message) => return crate::error::problem_details_400("chunkSize", &message),
    };
    let emotion_alpha = match params.parse_f32("emotionAlpha") {
        Ok(value) => value,
        Err(message) => return crate::error::problem_details_400("emotionAlpha", &message),
    };
    let emotion_id = params.get_trimmed("emotionId").filter(|v| !v.is_empty());
    let avatar_id = params.get_trimmed("avatarId").filter(|v| !v.is_empty());
    let reference_id = params.get_trimmed("referenceId").filter(|v| !v.is_empty());
    let languages = params.parse_languages();

    let runtime = state.runtime().await;
    let catalog = effective_emotion_catalog(&runtime.config, runtime.engine.emotion_catalog());
    let canonical_emotion = match validate_emotion(
        &runtime.config,
        catalog.as_deref(),
        emotion_id.as_deref(),
        emotion_alpha,
    ) {
        Ok(value) => value,
        Err(message) => return bad_request_text(message),
    };

    let defaults = TtsRequest::new(&text).to_options(&runtime.config);
    let options = TtsOptions {
        speed: speed.unwrap_or(runtime.config.speed),
        noise_scale: noise_scale.unwrap_or(runtime.config.noise_scale),
        temperature: temperature.unwrap_or(runtime.config.temperature),
        top_k: top_k.unwrap_or(runtime.config.top_k),
        streaming_chunk_size: chunk_size.unwrap_or(runtime.config.streaming_chunk_size),
        vocoder_retrigger_factor: runtime.config.vocoder_retrigger_factor,
        avatar_id: Some(avatar_id.unwrap_or_else(|| runtime.config.default_avatar_id.clone())),
        reference_id,
        emotion_id: canonical_emotion,
        emotion_alpha,
        g2p_priority_mode: defaults.g2p_priority_mode,
        max_retries: defaults.max_retries,
        min_token_multiplier_chinese: defaults.min_token_multiplier_chinese,
        min_token_multiplier_japanese: defaults.min_token_multiplier_japanese,
        min_token_multiplier_english: defaults.min_token_multiplier_english,
        min_token_multiplier_other: defaults.min_token_multiplier_other,
        debug_mode: defaults.debug_mode,
        languages: languages.or_else(|| Some(runtime.config.g2p.languages.clone())),
    };
    if let Err(response) = check_options(&options) {
        return response;
    }

    let cancel = CancellationToken::new();
    stream_pcm_response(
        runtime,
        text,
        options,
        cancel,
        "inline; filename=\"stream.pcm\"".to_string(),
        None,
    )
    .await
}

/// `POST /api/tts/stream/create` — create a two-step streaming session.
pub async fn create_stream_session(State(state): State<Arc<ServerState>>, body: Bytes) -> Response {
    let request = match parse_tts_request(&body) {
        Ok(request) => request,
        Err(response) => return response,
    };

    if request.text.trim().is_empty() {
        return bad_request_json("Text cannot be empty");
    }
    if let Err(err) = request.validate() {
        return bad_request_json(crate::validation::inner_validation_message(&err));
    }

    let runtime = state.runtime().await;
    let catalog = effective_emotion_catalog(&runtime.config, runtime.engine.emotion_catalog());
    let canonical_emotion = match validate_emotion(
        &runtime.config,
        catalog.as_deref(),
        request.emotion_id.as_deref(),
        request.emotion_alpha,
    ) {
        Ok(value) => value,
        Err(message) => return bad_request_json(message),
    };

    let raw_avatar_id = request.avatar_id.clone();
    let raw_reference_id = request.reference_id.clone();
    let mut request = request;
    request.emotion_id = canonical_emotion;
    let options = request.to_options(&runtime.config);
    if let Err(response) = check_options(&options) {
        return response;
    }

    let new_session = NewSession {
        text: request.text.clone(),
        avatar_id: raw_avatar_id,
        reference_id: raw_reference_id,
        options,
    };
    match state.sessions.create(new_session) {
        CreateOutcome::Ok(session_id) => {
            let stream_url = format!("/api/tts/stream/{session_id}");
            let sample_rate = runtime.sample_rate();
            let channels = runtime.audio_format().channels;
            json_ok(&serde_json::json!({
                "sessionId": session_id,
                "streamUrl": stream_url,
                "contentType": "audio/pcm",
                "sampleRate": sample_rate,
                "channels": channels,
                "format": "f32le",
            }))
        }
        CreateOutcome::TooManySessions(limit) => json_response(
            StatusCode::TOO_MANY_REQUESTS,
            &serde_json::json!({
                "error": format!("Too many active streaming sessions (limit {limit})."),
            }),
        ),
    }
}

/// `GET /api/tts/stream/{sessionId}` — consume a session and stream PCM.
pub async fn get_stream(
    State(state): State<Arc<ServerState>>,
    Path(session_id): Path<String>,
) -> Response {
    let session = match state.sessions.claim(&session_id) {
        ClaimOutcome::Ok(session) => session,
        ClaimOutcome::NotFound => {
            return StatusCode::NOT_FOUND.into_response();
        }
        ClaimOutcome::AlreadyClaimed => {
            return json_response(
                StatusCode::CONFLICT,
                &serde_json::json!({ "error": "Session is already being streamed." }),
            );
        }
    };

    let runtime = state.runtime().await;
    let content_disposition = format!("inline; filename=\"{session_id}.pcm\"");
    stream_pcm_response(
        runtime,
        session.text.clone(),
        session.options.clone(),
        session.cancel.clone(),
        content_disposition,
        Some((state.sessions.clone(), session)),
    )
    .await
}

/// `DELETE /api/tts/stream/{sessionId}` — cancel and remove a session.
pub async fn cancel_stream_session(
    State(state): State<Arc<ServerState>>,
    Path(session_id): Path<String>,
) -> Response {
    if state.sessions.get(&session_id).is_none() {
        return not_found_json("Session not found");
    }
    state.sessions.remove(&session_id);
    json_ok(&serde_json::json!({ "message": "Session cancelled" }))
}

/// `GET /api/tts/stream/sessions` — list active streaming sessions.
pub async fn list_stream_sessions(State(state): State<Arc<ServerState>>) -> Response {
    json_ok(&state.sessions.list())
}

/// Spawn the engine stream producer, prefetch the first chunk so that
/// immediate errors can still produce a proper HTTP error response, then return
/// the streaming PCM response.
async fn stream_pcm_response(
    runtime: Arc<Runtime>,
    text: String,
    options: TtsOptions,
    cancel: CancellationToken,
    content_disposition: String,
    session: Option<(Arc<SessionManager>, Arc<Session>)>,
) -> Response {
    let format = runtime.audio_format();
    let buffer_chunks = runtime.config.streaming_pre_buffer_chunks.max(1) as usize;
    let control = StreamControl::new(cancel.clone(), buffer_chunks);
    let (tx, mut rx) = mpsc::channel::<Result<AudioChunk, TtsError>>(buffer_chunks);

    let engine = runtime.engine.clone();
    let producer_cancel = cancel.clone();
    let handle = tokio::spawn(async move {
        let stream_result = engine.synthesize_stream(&text, &options, control);
        let mut stream = match stream_result {
            Ok(stream) => stream,
            Err(err) => {
                let _ = tx.send(Err(err)).await;
                return;
            }
        };
        loop {
            let item = tokio::select! {
                biased;
                _ = producer_cancel.cancelled() => {
                    let _ = tx.send(Err(TtsError::Cancelled)).await;
                    break;
                }
                item = stream.next() => item,
            };
            let Some(item) = item else { break };
            let is_err = item.is_err();
            if tx.send(item).await.is_err() {
                break;
            }
            if is_err || producer_cancel.is_cancelled() {
                break;
            }
        }
    });
    let guard = StreamTaskGuard {
        cancel: cancel.clone(),
        abort: handle.abort_handle(),
    };

    // Wait for the first chunk, error, stream end, or cancellation.
    let first = tokio::select! {
        biased;
        _ = cancel.cancelled() => Err(TtsError::Cancelled),
        item = rx.recv() => Ok(item),
    };

    let first_chunk: Option<Result<AudioChunk, TtsError>> = match first {
        Ok(Some(Ok(chunk))) => Some(Ok(chunk)),
        Ok(Some(Err(err))) => {
            drop(guard);
            drop(SessionCleanupGuard::new(session));
            return stream_error_response(&err);
        }
        Ok(None) => None,
        Err(err) => {
            drop(guard);
            drop(SessionCleanupGuard::new(session));
            return stream_error_response(&err);
        }
    };

    let body_stream = build_body_stream(first_chunk, rx, guard, format.sample_format, session);

    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "audio/pcm")
        .header(header::CONTENT_DISPOSITION, content_disposition)
        .header("X-Audio-Sample-Rate", format.sample_rate.to_string())
        .header("X-Audio-Channels", format.channels.max(1).to_string())
        .header("X-Audio-Format", format.sample_format.as_str())
        .body(Body::from_stream(body_stream))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}

fn stream_error_response(err: &TtsError) -> Response {
    match err {
        TtsError::Cancelled => plain_text(
            StatusCode::from_u16(499).unwrap_or(StatusCode::BAD_REQUEST),
            "Stream cancelled by client",
        ),
        other => tts_error_response(other),
    }
}

fn build_body_stream(
    first_chunk: Option<Result<AudioChunk, TtsError>>,
    mut rx: mpsc::Receiver<Result<AudioChunk, TtsError>>,
    guard: StreamTaskGuard,
    sample_format: SampleFormat,
    session: Option<(Arc<SessionManager>, Arc<Session>)>,
) -> impl futures_util::Stream<Item = Result<Bytes, std::io::Error>> + Send + 'static {
    async_stream::stream! {
        let _guard = guard;
        let mut session_guard = SessionCleanupGuard::new(session);
        let mut failed = false;
        if let Some(Ok(chunk)) = first_chunk {
            match encode_pcm(&chunk.samples, sample_format) {
                Ok(bytes) if !bytes.is_empty() => {
                    yield Ok::<Bytes, std::io::Error>(Bytes::from(bytes));
                }
                Ok(_) => {}
                Err(err) => {
                    tracing::warn!(error = %err, "failed to encode PCM chunk");
                    failed = true;
                }
            }
        }
        while !failed {
            let Some(item) = rx.recv().await else { break };
            match item {
                Ok(chunk) => {
                    match encode_pcm(&chunk.samples, sample_format) {
                        Ok(bytes) if !bytes.is_empty() => {
                            yield Ok::<Bytes, std::io::Error>(Bytes::from(bytes));
                        }
                        Ok(_) => {}
                        Err(err) => {
                            tracing::warn!(error = %err, "failed to encode PCM chunk");
                            failed = true;
                        }
                    }
                }
                Err(err) => {
                    if err.is_cancelled() {
                        tracing::debug!("stream cancelled");
                    } else {
                        tracing::warn!(error = %err, "stream failed mid-response");
                    }
                    failed = true;
                }
            }
        }
        if !failed && !_guard.cancel.is_cancelled() {
            session_guard.mark_completed();
        }
    }
}
