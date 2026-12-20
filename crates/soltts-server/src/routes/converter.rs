//! Model converter endpoints: thin wrappers around the external Python
//! converter (`tools/converter/v1_converter.py`). Conversion itself remains a
//! Python workflow; only the HTTP/SSE plumbing lives here.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;

use axum::body::Body;
use axum::extract::State;
use axum::http::{header, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use serde_json::json;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::Command;
use tokio::sync::mpsc;

use crate::engine_state::ServerState;
use crate::error::json_ok;
use crate::paths::is_safe_segment;
use crate::query::QueryParams;

struct ConverterPaths {
    converter_dir: PathBuf,
    python_path: String,
    script_path: PathBuf,
    shells_dir: PathBuf,
}

fn resolve_converter_paths(resources_dir: &Path) -> ConverterPaths {
    let base = crate::paths::absolute_normalized(resources_dir);
    let converter_dir =
        crate::paths::lexical_normalize(&base.join("..").join("tools").join("converter"));

    let python_path = if cfg!(windows) {
        converter_dir
            .join("runtime")
            .join("python.exe")
            .to_string_lossy()
            .to_string()
    } else {
        let local_venv = converter_dir.join(".venv").join("bin").join("python3");
        let docker_venv = PathBuf::from("/opt/venv/bin/python3");
        if local_venv.is_file() {
            local_venv.to_string_lossy().to_string()
        } else if docker_venv.is_file() {
            docker_venv.to_string_lossy().to_string()
        } else {
            "python3".to_string()
        }
    };

    ConverterPaths {
        script_path: converter_dir.join("v1_converter.py"),
        shells_dir: converter_dir.join("templates"),
        converter_dir,
        python_path,
    }
}

/// `GET /api/tts/converter/status`
pub async fn status(State(state): State<Arc<ServerState>>) -> Response {
    let runtime = state.runtime().await;
    let resources_dir = runtime.paths.resources_dir.clone();
    let paths = resolve_converter_paths(&resources_dir);

    let python_available = if cfg!(windows) {
        Path::new(&paths.python_path).is_file()
    } else {
        paths.python_path == "python3" || Path::new(&paths.python_path).is_file()
    };
    let status = tokio::task::spawn_blocking(move || {
        let script_exists = paths.script_path.is_file();
        let shells_exists = paths.shells_dir.is_dir();
        json!({
            "available": python_available && script_exists && shells_exists,
            "pythonPath": paths.python_path,
            "scriptPath": paths.script_path.to_string_lossy(),
            "shellsDir": paths.shells_dir.to_string_lossy(),
            "converterDir": paths.converter_dir.to_string_lossy(),
        })
    })
    .await;
    match status {
        Ok(value) => json_ok(&value),
        Err(err) => crate::error::failure_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("converter status task failed: {err}"),
        ),
    }
}

/// `GET /api/tts/converter/run` — run the Python converter and stream SSE logs.
pub async fn run(State(state): State<Arc<ServerState>>, uri: Uri) -> Response {
    let params = QueryParams::from_uri(&uri);
    let Some(ckpt_raw) = params.get("ckpt") else {
        return crate::error::problem_details_400("ckpt", "The ckpt field is required.");
    };
    let Some(pth_raw) = params.get("pth") else {
        return crate::error::problem_details_400("pth", "The pth field is required.");
    };
    let Some(avatar_raw) = params.get("avatarId") else {
        return crate::error::problem_details_400("avatarId", "The avatarId field is required.");
    };
    let ckpt = ckpt_raw.trim().to_string();
    let pth = pth_raw.trim().to_string();
    let avatar_id = avatar_raw.trim().to_string();
    let simplify = match params.parse_bool("simplify", false) {
        Ok(value) => value,
        Err(message) => return crate::error::problem_details_400("simplify", &message),
    };
    let quantize = match params.parse_bool("quantize", false) {
        Ok(value) => value,
        Err(message) => return crate::error::problem_details_400("quantize", &message),
    };
    let clean = match params.parse_bool("clean", true) {
        Ok(value) => value,
        Err(message) => return crate::error::problem_details_400("clean", &message),
    };

    let sse_headers = |body: Body| -> Response {
        Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "text/event-stream")
            .header(header::CACHE_CONTROL, "no-cache")
            .header("X-Accel-Buffering", "no")
            .body(body)
            .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
    };

    if !is_safe_segment(&avatar_id) {
        let (tx, rx) = mpsc::channel::<Result<bytes::Bytes, std::io::Error>>(8);
        let _ = tx
            .send(Ok(sse_event_bytes("error", "Invalid avatarId.")))
            .await;
        let _ = tx
            .send(Ok(sse_event_bytes("done", "Process finished.")))
            .await;
        return sse_headers(Body::from_stream(ReceiverStreamCompat::new(rx)));
    }

    let runtime = state.runtime().await;
    let resources_dir = runtime.paths.resources_dir.clone();
    let avatars_dir = runtime.paths.avatars_dir.clone();
    let paths = resolve_converter_paths(&resources_dir);

    let (tx, rx) = mpsc::channel::<Result<bytes::Bytes, std::io::Error>>(64);

    tokio::spawn(async move {
        let send = |event_type: &'static str, data: &str| {
            let tx = tx.clone();
            let bytes = sse_event_bytes(event_type, data);
            async move {
                tx.send(Ok::<bytes::Bytes, std::io::Error>(bytes))
                    .await
                    .is_ok()
            }
        };

        if cfg!(windows) && !Path::new(&paths.python_path).is_file() {
            let _ = send(
                "error",
                &format!("Windows Python runtime not found: {}", paths.python_path),
            )
            .await;
            return;
        }

        let out_dir = resources_dir.join("models_v1").join(&avatar_id);
        let mut command = Command::new(&paths.python_path);
        command
            .current_dir(&paths.converter_dir)
            .arg(&paths.script_path)
            .arg("--ckpt")
            .arg(&ckpt)
            .arg("--pth")
            .arg(&pth)
            .arg("--shells")
            .arg(&paths.shells_dir)
            .arg("--out")
            .arg(&out_dir);
        if simplify {
            command.arg("--simplify");
        }
        if quantize {
            command.arg("--quantize");
        }
        if clean {
            command.arg("--clean");
        }
        command
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .env("PYTHONUNBUFFERED", "1")
            .env("PYTHONIOENCODING", "utf-8")
            .kill_on_drop(true);
        if cfg!(windows) {
            command
                .env("PYTHONHOME", paths.converter_dir.join("runtime"))
                .env(
                    "PYTHONPATH",
                    paths
                        .converter_dir
                        .join("runtime")
                        .join("Lib")
                        .join("site-packages"),
                );
        }

        if !send(
            "info",
            &format!("Starting conversion for avatar '{avatar_id}'..."),
        )
        .await
        {
            return;
        }
        let _ = send("info", &format!("Output: {}", out_dir.display())).await;
        let script_name = paths
            .script_path
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_else(|| "v1_converter.py".to_string());
        let _ = send("info", &format!("Command: python {script_name} ...")).await;

        let mut child = match command.spawn() {
            Ok(child) => child,
            Err(err) => {
                let _ = send(
                    "error",
                    &format!("Failed to start converter process: {err}"),
                )
                .await;
                let _ = send("done", "Process finished.").await;
                return;
            }
        };

        let stdout = child.stdout.take();
        let stderr = child.stderr.take();
        let stdout_task = tokio::spawn(pump_lines(stdout, tx.clone(), "log"));
        let stderr_task = tokio::spawn(pump_lines(stderr, tx.clone(), "warn"));

        // Stop the subprocess when the SSE client disconnects (receiver dropped).
        let status = tokio::select! {
            _ = tx.closed() => {
                let _ = child.kill().await;
                let _ = child.wait().await;
                let _ = tokio::join!(stdout_task, stderr_task);
                tracing::info!("converter stream disconnected; child process killed");
                return;
            }
            status = child.wait() => status,
        };
        let _ = tokio::join!(stdout_task, stderr_task);
        let status = match status {
            Ok(status) => status,
            Err(err) => {
                let _ = send("error", &format!("Failed to wait for converter: {err}")).await;
                let _ = send("done", "Process finished with error.").await;
                return;
            }
        };

        if status.success() {
            let refs_dir = avatars_dir.join(&avatar_id).join("references");
            let _ = tokio::fs::create_dir_all(&refs_dir).await;
            let _ = send(
                "success",
                &format!(
                    "Conversion completed successfully! Exit code: {}",
                    status.code().unwrap_or(0)
                ),
            )
            .await;
            let _ = send("refs_dir", &refs_dir.to_string_lossy()).await;
        } else {
            let code = status
                .code()
                .map(|c| c.to_string())
                .unwrap_or_else(|| "unknown".to_string());
            let _ = send(
                "error",
                &format!("Conversion failed with exit code: {code}"),
            )
            .await;
        }
        let _ = send("done", "Process finished.").await;
    });

    sse_headers(Body::from_stream(ReceiverStreamCompat::new(rx)))
}

async fn pump_lines(
    reader: Option<impl tokio::io::AsyncRead + Unpin>,
    tx: mpsc::Sender<Result<bytes::Bytes, std::io::Error>>,
    event_type: &'static str,
) {
    let Some(reader) = reader else {
        return;
    };
    let mut lines = BufReader::new(reader).lines();
    loop {
        match lines.next_line().await {
            Ok(Some(line)) => {
                if tx
                    .send(Ok(sse_event_bytes(event_type, &line)))
                    .await
                    .is_err()
                {
                    break;
                }
            }
            Ok(None) | Err(_) => break,
        }
    }
}

fn sse_event_bytes(event_type: &str, data: &str) -> bytes::Bytes {
    let payload = json!({ "type": event_type, "data": data });
    let serialized = serde_json::to_string(&payload).unwrap_or_else(|_| "{}".to_string());
    bytes::Bytes::from(format!("data: {serialized}\n\n"))
}

/// Minimal stream wrapper over a Tokio mpsc receiver (keeps the crate free of
/// an extra tokio-stream dependency).
struct ReceiverStreamCompat {
    rx: mpsc::Receiver<Result<bytes::Bytes, std::io::Error>>,
}

impl ReceiverStreamCompat {
    fn new(rx: mpsc::Receiver<Result<bytes::Bytes, std::io::Error>>) -> Self {
        Self { rx }
    }
}

impl futures_core::Stream for ReceiverStreamCompat {
    type Item = Result<bytes::Bytes, std::io::Error>;

    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        self.rx.poll_recv(cx)
    }
}
