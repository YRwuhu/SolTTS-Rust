//! Catalog, status, configuration, and avatar management endpoints.

use std::sync::Arc;

use axum::body::Bytes;
use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::response::Response;
use serde_json::json;
use soltts_contract::{
    Avatar, Config, EmotionInfo, EmotionReadiness, ReferenceAudio, BASELINE_EMOTION,
    EMOTION_DEFINITIONS, MAX_EMOTION_ALPHA,
};

use crate::engine_state::{load_config_strict, ServerState};
use crate::error::{
    bad_request_text, failure_response, json_ok, not_found_json, not_found_text, success_message,
    success_response,
};
use crate::json_util::{
    camelize_keys, normalize_avatar_value, normalize_config_value, normalize_reference_value,
};
use crate::validation::tts_error_message_public as tts_message;

fn config_to_json(config: &Config) -> serde_json::Value {
    match serde_json::to_value(config) {
        Ok(value) => camelize_keys(value),
        Err(_) => json!({}),
    }
}

fn reference_to_json(reference: &ReferenceAudio) -> serde_json::Value {
    json!({
        "id": reference.id,
        "name": reference.name,
        "text": reference.text,
        "language": reference.language,
        "audioPath": reference.audio_path,
    })
}

/// `GET /api/tts/avatars`
pub async fn list_avatars(State(state): State<Arc<ServerState>>) -> Response {
    let runtime = state.runtime().await;
    let list: Vec<_> = runtime
        .config
        .avatars
        .iter()
        .map(|avatar| {
            json!({
                "id": avatar.id,
                "name": avatar.name,
                "description": avatar.description,
                "referenceCount": avatar.references.len(),
            })
        })
        .collect();
    json_ok(&list)
}

/// `GET /api/tts/avatars/{avatarId}`
pub async fn get_avatar(
    State(state): State<Arc<ServerState>>,
    Path(avatar_id): Path<String>,
) -> Response {
    let runtime = state.runtime().await;
    let Some(avatar) = runtime.config.avatar(&avatar_id) else {
        return not_found_json(format!("Avatar '{avatar_id}' not found."));
    };
    json_ok(&json!({
        "id": avatar.id,
        "name": avatar.name,
        "description": avatar.description,
        "defaultReferenceId": avatar.default_reference_id,
        "references": avatar.references.iter().map(reference_to_json).collect::<Vec<_>>(),
    }))
}

/// `GET /api/tts/avatars/{avatarId}/refs`
pub async fn get_avatar_refs(
    State(state): State<Arc<ServerState>>,
    Path(avatar_id): Path<String>,
) -> Response {
    let runtime = state.runtime().await;
    let Some(avatar) = runtime.config.avatar(&avatar_id) else {
        return not_found_json(format!("Avatar '{avatar_id}' not found."));
    };
    let refs: Vec<_> = avatar.references.iter().map(reference_to_json).collect();
    json_ok(&refs)
}

/// `POST /api/tts/reload`
pub async fn reload(State(state): State<Arc<ServerState>>) -> Response {
    match state.reload_from_disk().await {
        Ok(_) => success_response("Configuration reloaded successfully."),
        Err(err) => failure_response(StatusCode::INTERNAL_SERVER_ERROR, tts_message(&err)),
    }
}

/// `GET /api/tts/info`
pub async fn info(State(state): State<Arc<ServerState>>) -> Response {
    let runtime = state.runtime().await;
    let avatars: Vec<_> = runtime
        .config
        .avatars
        .iter()
        .map(|avatar| json!({ "id": avatar.id, "name": avatar.name }))
        .collect();
    json_ok(&json!({
        "engine": "V1 (Genie-TTS)",
        "samplingRate": runtime.sample_rate(),
        "device": "CPU",
        "defaultAvatarId": runtime.config.default_avatar_id,
        "avatars": avatars,
    }))
}

/// `GET /api/tts/emotions`
pub async fn emotions(State(state): State<Arc<ServerState>>) -> Response {
    let runtime = state.runtime().await;
    let enabled = runtime.config.use_emotion_control;
    let catalog = if enabled {
        runtime.engine.emotion_catalog()
    } else {
        None
    };

    let entries: Vec<_> = EMOTION_DEFINITIONS
        .iter()
        .map(|def| {
            let info: Option<&EmotionInfo> = catalog.as_ref().and_then(|items| {
                items
                    .iter()
                    .find(|item| item.id.eq_ignore_ascii_case(def.id))
            });
            let readiness = if def.is_baseline {
                EmotionReadiness::Baseline
            } else {
                info.map(|item| item.readiness)
                    .unwrap_or(EmotionReadiness::Unavailable)
            };
            let readiness_str = match readiness {
                EmotionReadiness::Baseline => "baseline",
                EmotionReadiness::Ready => "ready",
                EmotionReadiness::Experimental => "experimental",
                EmotionReadiness::Unavailable => "unavailable",
            };
            json!({
                "id": def.id,
                "zhName": def.zh_name,
                "enName": def.en_name,
                "isBaseline": def.is_baseline,
                "readiness": readiness_str,
                "usable": readiness.is_usable(),
                "reason": info.and_then(|item| item.reason.clone()),
                "sampleCount": info.and_then(|item| item.sample_count),
                "consistency": info.and_then(|item| item.consistency),
                "defaultAlphaMultiplier": info.map(|item| item.default_alpha_multiplier).unwrap_or(1.0),
            })
        })
        .collect();

    json_ok(&json!({
        "enabled": enabled,
        "engine": "V1",
        "baseline": BASELINE_EMOTION,
        "maxAlpha": MAX_EMOTION_ALPHA,
        "defaultAlpha": runtime.config.emotion_alpha,
        "emotions": entries,
    }))
}

/// `GET /api/tts/status`
pub async fn status() -> Response {
    let timestamp = chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::AutoSi, true);
    json_ok(&json!({
        "status": "Online",
        "timestamp": timestamp,
    }))
}

/// `GET /api/tts/config`
pub async fn get_config(State(state): State<Arc<ServerState>>) -> Response {
    let runtime = state.runtime().await;
    json_ok(&config_to_json(&runtime.config))
}

fn parse_config_body(body: &Bytes) -> Result<Config, Response> {
    let value: serde_json::Value = serde_json::from_slice(body).map_err(|err| {
        crate::error::problem_details_400(
            "$",
            &format!("The JSON value could not be converted: {err}"),
        )
    })?;
    let normalized = normalize_config_value(value);
    serde_json::from_value::<Config>(normalized).map_err(|err| {
        crate::error::problem_details_400(
            "$",
            &format!("The JSON value could not be converted: {err}"),
        )
    })
}

/// `POST /api/tts/config`
pub async fn update_config(State(state): State<Arc<ServerState>>, body: Bytes) -> Response {
    let config = match parse_config_body(&body) {
        Ok(config) => config,
        Err(response) => return response,
    };
    if let Err(err) = config.validate() {
        return failure_response(StatusCode::INTERNAL_SERVER_ERROR, tts_message(&err));
    }
    let _guard = state.lock_config().await;
    if let Err(err) = state.save_config(&config).await {
        return failure_response(StatusCode::INTERNAL_SERVER_ERROR, tts_message(&err));
    }
    match state.apply_config_locked(config).await {
        Ok(_) => success_response("Configuration updated and saved successfully."),
        Err(err) => failure_response(StatusCode::INTERNAL_SERVER_ERROR, tts_message(&err)),
    }
}

/// `POST /api/tts/config/reset`
pub async fn reset_config(State(state): State<Arc<ServerState>>) -> Response {
    let _guard = state.lock_config().await;
    let config_path = state.config_path.clone();
    let config_dir = config_path
        .parent()
        .map(|p| p.to_path_buf())
        .unwrap_or_else(|| std::path::PathBuf::from("."));
    let template_path = config_dir.join("config.template.yaml");
    let template_exists = tokio::fs::try_exists(&template_path).await.unwrap_or(false);
    if !template_exists {
        return failure_response(
            StatusCode::NOT_FOUND,
            format!(
                "config.template.yaml not found at {}.",
                template_path.display()
            ),
        );
    }
    if let Err(err) = tokio::fs::copy(&template_path, &config_path).await {
        return failure_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("I/O error at {}: {err}", config_path.display()),
        );
    }
    match load_config_strict(&config_path).await {
        Ok(config) => match state.apply_config_locked(config).await {
            Ok(_) => success_response("Configuration reset to default successfully."),
            Err(err) => failure_response(StatusCode::INTERNAL_SERVER_ERROR, tts_message(&err)),
        },
        Err(err) => failure_response(StatusCode::INTERNAL_SERVER_ERROR, tts_message(&err)),
    }
}

fn parse_avatar_body(body: &Bytes) -> Result<Avatar, Response> {
    let value: serde_json::Value = serde_json::from_slice(body).map_err(|err| {
        crate::error::problem_details_400(
            "$",
            &format!("The JSON value could not be converted: {err}"),
        )
    })?;
    let normalized = normalize_avatar_value(value);
    serde_json::from_value::<Avatar>(normalized).map_err(|err| {
        crate::error::problem_details_400(
            "$",
            &format!("The JSON value could not be converted: {err}"),
        )
    })
}

fn parse_reference_body(body: &Bytes) -> Result<ReferenceAudio, Response> {
    let value: serde_json::Value = serde_json::from_slice(body).map_err(|err| {
        crate::error::problem_details_400(
            "$",
            &format!("The JSON value could not be converted: {err}"),
        )
    })?;
    let normalized = normalize_reference_value(value);
    serde_json::from_value::<ReferenceAudio>(normalized).map_err(|err| {
        crate::error::problem_details_400(
            "$",
            &format!("The JSON value could not be converted: {err}"),
        )
    })
}

/// `POST /api/tts/avatars`
pub async fn upsert_avatar(State(state): State<Arc<ServerState>>, body: Bytes) -> Response {
    let avatar = match parse_avatar_body(&body) {
        Ok(avatar) => avatar,
        Err(response) => return response,
    };
    if avatar.id.is_empty() {
        return bad_request_text("Avatar ID is required.");
    }

    let _guard = state.lock_config().await;
    let runtime = state.runtime().await;
    let mut config = runtime.config.clone();
    config.avatars.retain(|existing| existing.id != avatar.id);
    config.avatars.push(avatar);
    if let Err(err) = state.save_config(&config).await {
        return failure_response(StatusCode::INTERNAL_SERVER_ERROR, tts_message(&err));
    }
    match state.apply_config_locked(config).await {
        Ok(_) => json_ok(&success_message(true, "Changes saved and reloaded.")),
        Err(err) => failure_response(StatusCode::INTERNAL_SERVER_ERROR, tts_message(&err)),
    }
}

/// `DELETE /api/tts/avatars/{id}`
pub async fn delete_avatar(
    State(state): State<Arc<ServerState>>,
    Path(id): Path<String>,
) -> Response {
    let _guard = state.lock_config().await;
    let runtime = state.runtime().await;
    let mut config = runtime.config.clone();
    let Some(position) = config.avatars.iter().position(|avatar| avatar.id == id) else {
        return not_found_text(format!("Avatar '{id}' not found."));
    };
    config.avatars.remove(position);
    if config.default_avatar_id == id {
        config.default_avatar_id = config
            .avatars
            .first()
            .map(|avatar| avatar.id.clone())
            .unwrap_or_default();
    }
    if let Err(err) = state.save_config(&config).await {
        return failure_response(StatusCode::INTERNAL_SERVER_ERROR, tts_message(&err));
    }
    match state.apply_config_locked(config).await {
        Ok(_) => json_ok(&success_message(true, "Changes saved and reloaded.")),
        Err(err) => failure_response(StatusCode::INTERNAL_SERVER_ERROR, tts_message(&err)),
    }
}

/// `POST /api/tts/avatars/{avatarId}/references`
pub async fn add_reference(
    State(state): State<Arc<ServerState>>,
    Path(avatar_id): Path<String>,
    body: Bytes,
) -> Response {
    let reference = match parse_reference_body(&body) {
        Ok(reference) => reference,
        Err(response) => return response,
    };
    let _guard = state.lock_config().await;
    let runtime = state.runtime().await;
    let mut config = runtime.config.clone();
    let Some(avatar) = config.avatars.iter_mut().find(|a| a.id == avatar_id) else {
        return not_found_text(format!("Avatar '{avatar_id}' not found."));
    };
    avatar.references.retain(|r| r.id != reference.id);
    avatar.references.push(reference);
    if let Err(err) = state.save_config(&config).await {
        return failure_response(StatusCode::INTERNAL_SERVER_ERROR, tts_message(&err));
    }
    match state.apply_config_locked(config).await {
        Ok(_) => json_ok(&success_message(true, "Changes saved and reloaded.")),
        Err(err) => failure_response(StatusCode::INTERNAL_SERVER_ERROR, tts_message(&err)),
    }
}

/// `DELETE /api/tts/avatars/{avatarId}/references/{refId}`
pub async fn delete_reference(
    State(state): State<Arc<ServerState>>,
    Path((avatar_id, ref_id)): Path<(String, String)>,
) -> Response {
    let _guard = state.lock_config().await;
    let runtime = state.runtime().await;
    let mut config = runtime.config.clone();
    let Some(avatar) = config.avatars.iter_mut().find(|a| a.id == avatar_id) else {
        return not_found_text(format!("Avatar '{avatar_id}' not found."));
    };
    let Some(position) = avatar.references.iter().position(|r| r.id == ref_id) else {
        return not_found_text(format!("Reference '{ref_id}' not found."));
    };
    avatar.references.remove(position);
    if let Err(err) = state.save_config(&config).await {
        return failure_response(StatusCode::INTERNAL_SERVER_ERROR, tts_message(&err));
    }
    match state.apply_config_locked(config).await {
        Ok(_) => json_ok(&success_message(true, "Changes saved and reloaded.")),
        Err(err) => failure_response(StatusCode::INTERNAL_SERVER_ERROR, tts_message(&err)),
    }
}
