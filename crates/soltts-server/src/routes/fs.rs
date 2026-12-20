//! Filesystem browsing and file copy endpoints used by the WebUI.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use axum::extract::{Path as AxumPath, State};
use axum::http::{StatusCode, Uri};
use axum::response::Response;
use serde_json::json;

use crate::engine_state::ServerState;
use crate::error::{bad_request_json, bad_request_text, error_json, json_ok};
use crate::paths::{default_browse_dir, is_safe_segment, root_fallback_dir, wildcard_match};
use crate::query::QueryParams;

/// `GET /api/tts/fs/avatars` — list model/avatar directories and validity.
pub async fn list_avatar_directories(State(state): State<Arc<ServerState>>) -> Response {
    let runtime = state.runtime().await;
    let paths = runtime.paths.clone();
    let result = tokio::task::spawn_blocking(move || {
        let model_ids = list_subdirectory_names(&paths.models_v1_base_dir);
        let avatar_ids = list_subdirectory_names(&paths.avatars_dir);
        let mut all: Vec<String> = model_ids.union(&avatar_ids).cloned().collect();
        all.sort();
        all.into_iter()
            .map(|id| {
                let has_model = model_ids.contains(&id);
                let has_avatar = avatar_ids.contains(&id);
                json!({
                    "id": id,
                    "hasModel": has_model,
                    "hasAvatar": has_avatar,
                    "valid": has_model && has_avatar,
                })
            })
            .collect::<Vec<_>>()
    })
    .await;
    match result {
        Ok(entries) => json_ok(&entries),
        Err(err) => crate::error::failure_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("directory listing task failed: {err}"),
        ),
    }
}

fn list_subdirectory_names(dir: &Path) -> std::collections::HashSet<String> {
    let mut names = std::collections::HashSet::new();
    let Ok(entries) = std::fs::read_dir(dir) else {
        return names;
    };
    for entry in entries.flatten() {
        if entry.file_type().map(|t| t.is_dir()).unwrap_or(false) {
            if let Some(name) = entry.file_name().to_str() {
                if !name.is_empty() {
                    names.insert(name.to_string());
                }
            }
        }
    }
    names
}

/// `GET /api/tts/fs/avatars/{avatarId}/references` — list audio files.
pub async fn list_reference_files(
    State(state): State<Arc<ServerState>>,
    AxumPath(avatar_id): AxumPath<String>,
) -> Response {
    if !is_safe_segment(&avatar_id) {
        return bad_request_json("Invalid avatarId.");
    }
    let runtime = state.runtime().await;
    let refs_dir = runtime
        .paths
        .avatars_dir
        .join(&avatar_id)
        .join("references");
    let result = tokio::task::spawn_blocking(move || -> Vec<String> {
        let mut files = Vec::new();
        let Ok(entries) = std::fs::read_dir(&refs_dir) else {
            return files;
        };
        for entry in entries.flatten() {
            if !entry.file_type().map(|t| t.is_file()).unwrap_or(false) {
                continue;
            }
            let Ok(name) = entry.file_name().into_string() else {
                continue;
            };
            let ext = Path::new(&name)
                .extension()
                .and_then(|e| e.to_str())
                .map(|e| e.to_ascii_lowercase())
                .unwrap_or_default();
            if matches!(ext.as_str(), "wav" | "mp3" | "flac" | "ogg") {
                files.push(name);
            }
        }
        files.sort();
        files
    })
    .await;
    match result {
        Ok(files) => json_ok(&files),
        Err(err) => crate::error::failure_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("reference listing task failed: {err}"),
        ),
    }
}

/// `GET /api/tts/fs/browse?path=...&pattern=...`
pub async fn browse(uri: Uri) -> Response {
    let params = QueryParams::from_uri(&uri);
    let requested = params
        .get("path")
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty());
    let pattern = params
        .get("pattern")
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty());

    let result = tokio::task::spawn_blocking(move || browse_blocking(requested, pattern)).await;
    match result {
        Ok(response) => response,
        Err(err) => error_json(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("browse task failed: {err}"),
        ),
    }
}

fn browse_blocking(requested: Option<String>, pattern: Option<String>) -> Response {
    let mut dir = requested
        .map(PathBuf::from)
        .unwrap_or_else(default_browse_dir);
    if !dir.is_dir() {
        dir = root_fallback_dir();
    }
    if !dir.is_dir() {
        return bad_request_json_with_path("Directory does not exist", &dir);
    }
    let canonical = std::fs::canonicalize(&dir).unwrap_or(dir.clone());
    let current = strip_verbatim_prefix(&canonical.to_string_lossy());
    let parent = canonical
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(|p| strip_verbatim_prefix(&p.to_string_lossy()));

    let read = match std::fs::read_dir(&canonical) {
        Ok(read) => read,
        Err(err) => {
            return error_json(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("I/O error at {}: {err}", dir.display()),
            )
        }
    };

    let mut dirs: Vec<String> = Vec::new();
    let mut files: Vec<(String, u64)> = Vec::new();
    for entry in read.flatten() {
        let Some(name) = entry.file_name().to_str().map(|s| s.to_string()) else {
            continue;
        };
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        if file_type.is_dir() {
            dirs.push(name);
        } else if file_type.is_file() {
            if let Some(pattern) = &pattern {
                if !wildcard_match(pattern, &name) {
                    continue;
                }
            }
            let size = entry.metadata().map(|m| m.len()).unwrap_or(0);
            files.push((name, size));
        }
    }
    dirs.sort_by(|a, b| a.to_lowercase().cmp(&b.to_lowercase()).then(a.cmp(b)));
    files.sort_by(|a, b| {
        a.0.to_lowercase()
            .cmp(&b.0.to_lowercase())
            .then(a.0.cmp(&b.0))
    });

    let mut entries: Vec<serde_json::Value> = Vec::with_capacity(dirs.len() + files.len());
    for name in dirs {
        entries.push(json!({ "name": name, "isDir": true, "size": serde_json::Value::Null }));
    }
    for (name, size) in files {
        entries.push(json!({ "name": name, "isDir": false, "size": size }));
    }

    let parent = parent.filter(|p| !p.is_empty());
    json_ok(&json!({
        "current": current,
        "parent": parent,
        "drives": crate::paths::list_drives(),
        "entries": entries,
    }))
}

fn strip_verbatim_prefix(path: &str) -> String {
    path.strip_prefix(r"\\?\").unwrap_or(path).to_string()
}

fn bad_request_json_with_path(message: &str, path: &Path) -> Response {
    crate::error::json_response(
        StatusCode::BAD_REQUEST,
        &json!({ "error": message, "path": path.display().to_string() }),
    )
}

/// `POST /api/tts/fs/copy-file?sourcePath=...&targetDir=...`
pub async fn copy_file(State(state): State<Arc<ServerState>>, uri: Uri) -> Response {
    let params = QueryParams::from_uri(&uri);
    let Some(source_raw) = params.get("sourcePath") else {
        return crate::error::problem_details_400(
            "sourcePath",
            "The sourcePath field is required.",
        );
    };
    let Some(target_raw) = params.get("targetDir") else {
        return crate::error::problem_details_400("targetDir", "The targetDir field is required.");
    };
    let source_path = source_raw.trim().to_string();
    let target_dir = target_raw.trim().to_string();

    let runtime = state.runtime().await;
    let resources_dir = runtime.paths.resources_dir.clone();
    let base_dir = state.base_dir.clone();

    let result = tokio::task::spawn_blocking(move || -> Result<Response, String> {
        if !Path::new(&source_path).is_file() {
            return Ok(bad_request_text("Source file does not exist."));
        }

        let physical_target_dir = if Path::new(&target_dir).is_absolute() {
            PathBuf::from(&target_dir)
        } else {
            let normalized = target_dir.replace('\\', "/");
            if normalized.to_ascii_lowercase().starts_with("resources/") {
                let relative = normalized["resources/".len()..].trim_start_matches('/');
                resources_dir.join(relative)
            } else {
                base_dir.join(&target_dir)
            }
        };

        if let Err(err) = std::fs::create_dir_all(&physical_target_dir) {
            return Err(format!(
                "I/O error at {}: {err}",
                physical_target_dir.display()
            ));
        }

        let source = Path::new(&source_path);
        let Some(file_name) = source.file_name().map(|n| n.to_os_string()) else {
            return Ok(bad_request_text("Source path has no file name."));
        };
        let dest_path = physical_target_dir.join(&file_name);
        if let Err(err) = std::fs::copy(source, &dest_path) {
            return Err(format!("I/O error at {}: {err}", dest_path.display()));
        }

        Ok(json_ok(&json!({
            "success": true,
            "fileName": file_name.to_string_lossy(),
            "destPath": dest_path.to_string_lossy(),
        })))
    })
    .await;

    match result {
        Ok(Ok(response)) => response,
        Ok(Err(message)) => error_json(StatusCode::INTERNAL_SERVER_ERROR, message),
        Err(err) => error_json(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("copy task failed: {err}"),
        ),
    }
}

/// `POST /api/tts/fs/open-folder`
///
/// The legacy ASP.NET controller removed this endpoint as unnecessary for a
/// headless server, while the WebUI still calls it and ignores the response
/// body. We keep an explicit compatibility endpoint that never launches OS
/// processes; the browser-side toast still works.
pub async fn open_folder(body: bytes::Bytes) -> Response {
    let path = serde_json::from_slice::<serde_json::Value>(&body)
        .ok()
        .and_then(|value| {
            value
                .get("path")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string())
        })
        .unwrap_or_default();
    let exists = !path.is_empty() && Path::new(&path).is_dir();
    crate::error::json_response(
        StatusCode::NOT_IMPLEMENTED,
        &json!({
            "success": false,
            "message": "Opening folders from the server is not supported; use the directory path directly.",
            "path": path,
            "exists": exists,
        }),
    )
}
