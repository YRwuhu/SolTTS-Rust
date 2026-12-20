//! HTTP error/response helpers matching the legacy controller/middleware shapes.

use axum::body::Body;
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use serde::Serialize;
use soltts_contract::{TtsError, TtsErrorKind};

/// Pretty-printed JSON response (legacy `WriteIndented = true`).
pub fn json_response<T: Serialize>(status: StatusCode, value: &T) -> Response {
    let body = serde_json::to_vec_pretty(value).unwrap_or_else(|_| b"{}".to_vec());
    Response::builder()
        .status(status)
        .header(header::CONTENT_TYPE, "application/json; charset=utf-8")
        .body(Body::from(body))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}

pub fn json_ok<T: Serialize>(value: &T) -> Response {
    json_response(StatusCode::OK, value)
}

/// `{ "error": message }` JSON body (legacy anonymous error object).
pub fn error_json(status: StatusCode, message: impl Into<String>) -> Response {
    json_response(status, &serde_json::json!({ "error": message.into() }))
}

pub fn bad_request_json(message: impl Into<String>) -> Response {
    error_json(StatusCode::BAD_REQUEST, message)
}

pub fn not_found_json(message: impl Into<String>) -> Response {
    error_json(StatusCode::NOT_FOUND, message)
}

pub fn plain_text(status: StatusCode, message: impl Into<String>) -> Response {
    Response::builder()
        .status(status)
        .header(header::CONTENT_TYPE, "text/plain; charset=utf-8")
        .body(Body::from(message.into()))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}

pub fn bad_request_text(message: impl Into<String>) -> Response {
    plain_text(StatusCode::BAD_REQUEST, message)
}

pub fn not_found_text(message: impl Into<String>) -> Response {
    plain_text(StatusCode::NOT_FOUND, message)
}

/// Legacy controller success/failure JSON `{ "success": bool, "message": str }`.
pub fn success_message(success: bool, message: impl Into<String>) -> serde_json::Value {
    serde_json::json!({ "success": success, "message": message.into() })
}

pub fn success_response(message: impl Into<String>) -> Response {
    json_ok(&success_message(true, message))
}

pub fn failure_response(status: StatusCode, message: impl Into<String>) -> Response {
    json_response(status, &success_message(false, message))
}

/// ASP.NET Core `[ApiController]` model-binding problem details (400).
pub fn problem_details_400(field: &str, message: &str) -> Response {
    let value = serde_json::json!({
        "type": "https://tools.ietf.org/html/rfc9110#section-15.5.1",
        "title": "One or more validation errors occurred.",
        "status": 400,
        "errors": { field: [message] },
    });
    let body = serde_json::to_vec_pretty(&value).unwrap_or_else(|_| b"{}".to_vec());
    Response::builder()
        .status(StatusCode::BAD_REQUEST)
        .header(
            header::CONTENT_TYPE,
            "application/problem+json; charset=utf-8",
        )
        .body(Body::from(body))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}

/// Extract the bare message from a contract error (without the Display prefix).
pub fn tts_error_message(err: &TtsError) -> String {
    match err {
        TtsError::Config(m) => m.clone(),
        TtsError::Validation(m) => m.clone(),
        TtsError::Inference(m) => m.clone(),
        TtsError::ModelLoad { model, message } => {
            format!("failed to load model '{model}': {message}")
        }
        TtsError::ResourceMissing { resource, path } => match path {
            Some(path) => format!("missing resource '{resource}' (path: {})", path.display()),
            None => format!("missing resource '{resource}'"),
        },
        TtsError::Io { path, source } => match path {
            Some(path) => format!("I/O error at {}: {source}", path.display()),
            None => format!("I/O error: {source}"),
        },
        TtsError::Cancelled => "operation cancelled".to_string(),
    }
}

fn error_type_name(kind: TtsErrorKind) -> &'static str {
    match kind {
        TtsErrorKind::Config => "ConfigException",
        TtsErrorKind::ResourceMissing => "ResourceMissingException",
        TtsErrorKind::ModelLoad => "ModelLoadException",
        TtsErrorKind::Validation => "ValidationException",
        TtsErrorKind::Inference => "InferenceException",
        TtsErrorKind::Io => "IOException",
        TtsErrorKind::Cancelled => "OperationCanceledException",
    }
}

/// Map a contract error to the legacy middleware response:
/// `{ "success": false, "message": ..., "type": ... }`.
pub fn tts_error_response(err: &TtsError) -> Response {
    match err {
        TtsError::Cancelled => plain_text(
            StatusCode::from_u16(499).unwrap_or(StatusCode::BAD_REQUEST),
            "Stream cancelled by client",
        ),
        TtsError::Validation(_) => json_response(
            StatusCode::BAD_REQUEST,
            &serde_json::json!({
                "success": false,
                "message": tts_error_message(err),
                "type": "InvalidOperationException",
            }),
        ),
        other => json_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            &serde_json::json!({
                "success": false,
                "message": tts_error_message(other),
                "type": error_type_name(other.kind()),
            }),
        ),
    }
}

pub fn tts_error_status(err: &TtsError) -> StatusCode {
    match err {
        TtsError::Cancelled => StatusCode::from_u16(499).unwrap_or(StatusCode::BAD_REQUEST),
        TtsError::Validation(_) => StatusCode::BAD_REQUEST,
        _ => StatusCode::INTERNAL_SERVER_ERROR,
    }
}
