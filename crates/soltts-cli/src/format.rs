//! Console output helpers and status/diagnostic formatting.

use std::io::{IsTerminal, Write};
use std::path::Path;
use std::time::Duration;

use soltts_contract::{AudioFormat, EmotionInfo, EmotionReadiness, SampleFormat, TtsError};

pub const BANNER_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Print the startup banner. Colors are used only when stdout is a terminal
/// and the `NO_COLOR` environment variable is unset; Windows console UTF-8
/// output is enabled separately in `main`.
pub fn print_banner() {
    let blue = style_ansi("\x1b[94m");
    let cyan = style_ansi("\x1b[36m");
    let dim = style_ansi("\x1b[2m");
    let reset = style_ansi("\x1b[0m");
    println!("{blue} ____        _     _____ _____ ____ {reset}");
    println!("{blue}/ ___|  ___ | |   |_   _|_   _/ ___|{reset}");
    println!("{blue}\\___ \\ / _ \\| |     | |   | | \\___ \\{reset}");
    println!("{blue} ___) | (_) | |     | |   | |  ___) {reset}");
    println!("{blue}|____/ \\___/|_|     |_|   |_| |____/{reset}");
    println!("{cyan}  Local Voice. Your Expression.  {dim}v{BANNER_VERSION}{reset}");
    println!("{cyan}  ----------------------------------------{reset}");
}

fn style_ansi(code: &'static str) -> &'static str {
    if std::io::stdout().is_terminal() && std::env::var_os("NO_COLOR").is_none() {
        code
    } else {
        ""
    }
}

/// Print an error line to stderr with a red prefix when supported.
pub fn print_error(message: &str) {
    let red = if std::io::stderr().is_terminal() && std::env::var_os("NO_COLOR").is_none() {
        "\x1b[31m"
    } else {
        ""
    };
    let reset = if red.is_empty() { "" } else { "\x1b[0m" };
    eprintln!("{red}[Error]{reset} {message}");
}

/// Print a warning line.
pub fn print_warning(message: &str) {
    eprintln!("[Warning] {message}");
}

/// Print an informational line to stdout.
pub fn print_info(message: &str) {
    println!("{message}");
}

/// Human-readable sample format label.
pub fn sample_format_name(format: SampleFormat) -> &'static str {
    match format {
        SampleFormat::F32Le => "f32le",
        SampleFormat::I16Le => "i16le",
    }
}

/// Format an audio duration (seconds) compactly.
pub fn format_duration(secs: f64) -> String {
    if secs.is_finite() && secs >= 0.0 {
        format!("{secs:.2}s")
    } else {
        "0.00s".to_string()
    }
}

/// Format a millisecond elapsed time.
pub fn format_elapsed(elapsed: Duration) -> String {
    format!("{}ms", elapsed.as_millis())
}

/// Format an [`AudioFormat`] as `32000Hz mono f32le`.
pub fn format_audio_format(format: AudioFormat) -> String {
    format!(
        "{}Hz {} {}",
        format.sample_rate,
        if format.channels == 1 {
            "mono".to_string()
        } else {
            format!("{}ch", format.channels)
        },
        sample_format_name(format.sample_format)
    )
}

/// Render one emotion catalog entry as `id(中文名) [readiness]`.
pub fn format_emotion_entry(info: &EmotionInfo) -> String {
    let readiness = match info.readiness {
        EmotionReadiness::Baseline => "baseline",
        EmotionReadiness::Ready => "ready",
        EmotionReadiness::Experimental => "experimental",
        EmotionReadiness::Unavailable => "unavailable",
    };
    match &info.reason {
        Some(reason) if !reason.is_empty() => {
            format!("{}({}) [{readiness}: {reason}]", info.id, info.zh_name)
        }
        _ => format!("{}({}) [{readiness}]", info.id, info.zh_name),
    }
}

/// Render the 19 emotion choices compactly as `id(中文名), ...`.
pub fn format_emotion_choices() -> String {
    soltts_contract::EMOTION_DEFINITIONS
        .iter()
        .map(|d| format!("{}({})", d.id, d.zh_name))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Diagnostic for cancelled operations, including the legacy-style prefix.
pub fn cancelled_message(context: &str) -> String {
    format!("{context} cancelled.")
}

/// Print a TTS error with a kind-specific hint when useful.
pub fn print_tts_error(err: &TtsError) {
    match err.kind() {
        soltts_contract::TtsErrorKind::ResourceMissing => {
            print_error(&format!(
                "{err}\n  Hint: check ResourcesDir in config.yaml and that the resources directory is complete."
            ));
        }
        soltts_contract::TtsErrorKind::ModelLoad => {
            print_error(&format!(
                "{err}\n  Hint: verify ONNX model files and the onnxruntime runtime library."
            ));
        }
        soltts_contract::TtsErrorKind::Config => {
            print_error(&format!(
                "{err}\n  Hint: validate config.yaml against config.template.yaml."
            ));
        }
        soltts_contract::TtsErrorKind::Validation => {
            print_error(&format!(
                "{err}\n  Hint: check the text and option values (see --help)."
            ));
        }
        soltts_contract::TtsErrorKind::Inference => {
            print_error(&format!("{err}"));
        }
        soltts_contract::TtsErrorKind::Io => {
            print_error(&format!("{err}"));
        }
        soltts_contract::TtsErrorKind::Cancelled => {}
    }
}

/// Print a path with an `->` arrow used in status lines.
pub fn print_saved(path: &Path, note: &str) {
    println!("Saved to {} ({note})", path.display());
}

/// Flush stdout (useful before blocking work or exit).
pub fn flush_stdout() {
    let _ = std::io::stdout().flush();
}
