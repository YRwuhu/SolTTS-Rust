//! `soltts-server` binary: CLI parsing, logging, and async HTTP startup.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use soltts_server::{
    build_app, resolve_startup_config, spawn_session_cleanup, EngineFactory, RuntimeEngineFactory,
    ServerOptions,
};
use tokio::sync::watch;
use tracing_subscriber::EnvFilter;

struct Cli {
    config_path: Option<PathBuf>,
    bind: String,
    web_root: Option<PathBuf>,
    log_format: LogFormat,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LogFormat {
    Pretty,
    Json,
}

fn print_help() {
    println!(
        "soltts-server {version}\n\n\
USAGE:\n  soltts-server [OPTIONS]\n\n\
OPTIONS:\n\
  -c, --config <PATH>     Configuration file (.yaml/.yml/.json). Defaults to ./config.yaml, then ./config.json\n\
  -b, --bind <ADDR>       Bind address (host:port). Default: 127.0.0.1:5000 (env: SOLTTS_BIND)\n\
      --web-root <DIR>    Static WebUI directory. Default: ./wwwroot, or SolTTS.Web/wwwroot when found\n\
      --log-format <fmt>  Log format: pretty (default) or json (env: SOLTTS_LOG_FORMAT)\n\
  -h, --help              Show this help\n\
  -V, --version           Show version\n",
        version = env!("CARGO_PKG_VERSION")
    );
}

fn parse_args_from<I: IntoIterator<Item = String>>(iter: I) -> Result<Option<Cli>, String> {
    let mut args = iter.into_iter().peekable();
    let mut config_path: Option<PathBuf> = None;
    let mut bind = std::env::var("SOLTTS_BIND").unwrap_or_else(|_| "127.0.0.1:5000".to_string());
    let mut web_root: Option<PathBuf> = None;
    let mut log_format = match std::env::var("SOLTTS_LOG_FORMAT")
        .unwrap_or_else(|_| "pretty".to_string())
        .to_ascii_lowercase()
        .as_str()
    {
        "json" => LogFormat::Json,
        _ => LogFormat::Pretty,
    };

    while let Some(arg) = args.next() {
        let (flag, inline_value) = match arg.split_once('=') {
            Some((flag, value)) => (flag.to_string(), Some(value.to_string())),
            None => (arg.clone(), None),
        };
        match flag.as_str() {
            "-c" | "--config" => {
                let value = match inline_value {
                    Some(value) => value,
                    None => args
                        .next()
                        .ok_or_else(|| "error: missing value for --config".to_string())?,
                };
                config_path = Some(PathBuf::from(value));
            }
            "-b" | "--bind" | "--urls" => {
                let value = match inline_value {
                    Some(value) => value,
                    None => args
                        .next()
                        .ok_or_else(|| "error: missing value for --bind".to_string())?,
                };
                bind = value;
            }
            "--web-root" => {
                let value = match inline_value {
                    Some(value) => value,
                    None => args
                        .next()
                        .ok_or_else(|| "error: missing value for --web-root".to_string())?,
                };
                web_root = Some(PathBuf::from(value));
            }
            "--log-format" => {
                let value = match inline_value {
                    Some(value) => value,
                    None => args
                        .next()
                        .ok_or_else(|| "error: missing value for --log-format".to_string())?,
                };
                log_format = match value.to_ascii_lowercase().as_str() {
                    "json" => LogFormat::Json,
                    "pretty" => LogFormat::Pretty,
                    other => return Err(format!("error: unknown log format '{other}'")),
                };
            }
            "-h" | "--help" => {
                print_help();
                return Ok(None);
            }
            "-V" | "--version" => {
                println!("soltts-server {}", env!("CARGO_PKG_VERSION"));
                return Ok(None);
            }
            other if other.starts_with('-') => {
                return Err(format!("error: unknown argument '{other}' (try --help)"));
            }
            other => {
                return Err(format!("error: unexpected positional argument '{other}'"));
            }
        }
    }

    Ok(Some(Cli {
        config_path,
        bind,
        web_root,
        log_format,
    }))
}

fn init_logging(format: LogFormat, debug: bool) {
    let default_filter = if debug { "debug" } else { "info" };
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| {
        EnvFilter::new(format!("soltts_server={default_filter},tower_http=warn"))
    });
    let builder = tracing_subscriber::fmt().with_env_filter(filter);
    match format {
        LogFormat::Json => {
            let _ = builder.json().try_init();
        }
        LogFormat::Pretty => {
            let _ = builder.try_init();
        }
    }
}

/// Resolve the WebUI static directory: explicit flag, `./wwwroot`, or the
/// repository's existing `SolTTS.Web/wwwroot` during local development.
fn resolve_web_root(explicit: Option<PathBuf>) -> Option<PathBuf> {
    if let Some(path) = explicit {
        let abs = soltts_server::paths::absolute_normalized(&path);
        if abs.is_dir() {
            return Some(abs);
        }
        tracing::warn!(path = %abs.display(), "web root directory not found");
        return None;
    }
    let candidates = [
        PathBuf::from("wwwroot"),
        PathBuf::from("../wwwroot"),
        PathBuf::from("../../wwwroot"),
        PathBuf::from("SolTTS.Web/wwwroot"),
        PathBuf::from("../SolTTS.Web/wwwroot"),
        PathBuf::from("../../SolTTS.Web/wwwroot"),
    ];
    for candidate in candidates {
        if candidate.is_dir() {
            return Some(soltts_server::paths::absolute_normalized(&candidate));
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let candidate = dir.join("wwwroot");
            if candidate.is_dir() {
                return Some(soltts_server::paths::absolute_normalized(&candidate));
            }
        }
    }
    None
}

fn parse_bind(bind: &str) -> Result<std::net::SocketAddr, String> {
    // Accept ASP.NET-style wildcard forms (`http://+:5000`, `http://0.0.0.0:5000`).
    let normalized = bind
        .trim()
        .trim_start_matches("http://")
        .trim_start_matches("https://")
        .trim_end_matches('/');
    let normalized = normalized.replace("+:", "0.0.0.0:");
    if let Ok(addr) = normalized.parse::<std::net::SocketAddr>() {
        return Ok(addr);
    }
    use std::net::ToSocketAddrs;
    normalized
        .to_socket_addrs()
        .map_err(|err| format!("error: invalid bind address '{bind}': {err}"))?
        .next()
        .ok_or_else(|| format!("error: bind address '{bind}' resolved to no socket address"))
}

#[tokio::main]
async fn main() {
    let cli = match parse_args_from(std::env::args().skip(1)) {
        Ok(Some(cli)) => cli,
        Ok(None) => return,
        Err(message) => {
            eprintln!("{message}");
            std::process::exit(2);
        }
    };

    let (config_path, config) = resolve_startup_config(cli.config_path.as_deref());
    init_logging(cli.log_format, config.debug_mode);

    tracing::info!(config = %config_path.display(), "loading SolTTS configuration");
    if let Err(err) = config.validate() {
        tracing::warn!(error = %err, "configuration validation failed; continuing with loaded values");
    }

    let web_root = resolve_web_root(cli.web_root);
    tracing::info!(
        web_root = web_root
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "<none>".to_string()),
        "WebUI static root"
    );

    let options = ServerOptions::from_config_path(config_path, web_root.clone());
    let factory: Arc<dyn EngineFactory> = Arc::new(RuntimeEngineFactory);
    let (state, router) = match build_app(options, config, factory).await {
        Ok(pair) => pair,
        Err(err) => {
            eprintln!("error: failed to initialise server state: {err}");
            std::process::exit(1);
        }
    };

    let addr = match parse_bind(&cli.bind) {
        Ok(addr) => addr,
        Err(message) => {
            eprintln!("{message}");
            std::process::exit(2);
        }
    };
    let listener = match tokio::net::TcpListener::bind(addr).await {
        Ok(listener) => listener,
        Err(err) => {
            eprintln!("error: failed to bind {addr}: {err}");
            std::process::exit(1);
        }
    };

    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    spawn_session_cleanup(state.clone(), shutdown_rx.clone(), Duration::from_secs(1));

    let shutdown_signal = async move {
        let ctrl_c = async {
            let _ = tokio::signal::ctrl_c().await;
        };
        #[cfg(unix)]
        let terminate = async {
            if let Ok(mut sig) =
                tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
            {
                sig.recv().await;
            }
        };
        #[cfg(not(unix))]
        let terminate = std::future::pending::<()>();
        tokio::select! {
            _ = ctrl_c => {},
            _ = terminate => {},
        }
        tracing::info!("shutdown signal received");
        let _ = shutdown_tx.send(true);
    };

    tracing::info!(%addr, "SolTTS server starting");
    print_ready_banner(&addr, web_root.as_deref());
    if let Err(err) = soltts_server::serve(listener, router, shutdown_signal).await {
        eprintln!("error: server exited with error: {err}");
        std::process::exit(1);
    }
    tracing::info!("SolTTS server stopped");
}

/// Print a compact ready banner with the WebUI and API endpoints. The same
/// text is printed regardless of the configured log format so operators see
/// the URL they need to open.
fn print_ready_banner(addr: &std::net::SocketAddr, web_root: Option<&std::path::Path>) {
    let base = format!("http://{addr}");
    println!();
    println!("  SolTTS v{} is ready", env!("CARGO_PKG_VERSION"));
    println!("  WebUI:    {base}/");
    println!("  API:      {base}/api/tts");
    println!(
        "  Web root: {}",
        web_root
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "<none>".to_string())
    );
    println!("  Press Ctrl+C to stop.");
    println!();
}
