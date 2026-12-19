//! Command-line argument parsing compatible with the legacy `sol-cli`.
//!
//! Supported flags mirror `SolTTS.CLI/Program.cs`:
//! `-c/--config`, `-o/-O/--output`, `-s/--stream`, `-p/--priority`,
//! `-L/--langs`, `--debug`, `-e/--emotion`, `-a/--emotion-alpha`,
//! `-h/--help`, and `--` to stop flag parsing.
//!
//! In addition to the legacy forms, `--flag=value` is accepted (as in the old
//! CLI), flags are case-insensitive, and two opt-in output helpers are added:
//! `--pcm` (write raw 32 kHz mono `f32le` PCM instead of WAV) and `--play`
//! (play the non-streaming result through the local audio backend when
//! available).

use std::path::PathBuf;

use soltts_contract::{parse_emotion_blend, validate_emotion_alpha, EMOTION_DEFINITIONS};

use crate::error::CliError;

/// Parsed CLI arguments.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CliArgs {
    /// `-c`, `--config`: explicit configuration path.
    pub config_path: Option<PathBuf>,
    /// `-o`, `-O`, `--output`: output file/directory path, or `-` for stdout PCM.
    pub output_path: Option<String>,
    /// `-s`, `--stream`: enable streaming synthesis + playback.
    pub stream: bool,
    /// `-p`, `--priority`: per-request G2P priority override (0/1/2).
    pub priority_mode: Option<i32>,
    /// `-L`, `--langs`: per-run language override.
    pub langs: Option<Vec<String>>,
    /// `--debug`: force debug mode on.
    pub debug: bool,
    /// `-e`, `--emotion`: canonical emotion expression (None means baseline / no injection).
    pub emotion_id: Option<String>,
    /// `-a`, `--emotion-alpha`: explicit emotion strength.
    pub emotion_alpha: Option<f32>,
    /// Positional arguments joined with spaces to form the text.
    pub text_args: Vec<String>,
    /// `--pcm`: write raw `f32le` PCM instead of WAV.
    pub pcm: bool,
    /// `--play`: play a non-streaming result through the local audio backend.
    pub play: bool,
    /// `--help` / `-h` / `/?`.
    pub help: bool,
}

impl CliArgs {
    /// Text assembled from positional arguments (exact legacy join).
    pub fn text(&self) -> Option<String> {
        if self.text_args.is_empty() {
            None
        } else {
            Some(self.text_args.join(" "))
        }
    }
}

/// Parse `args` (excluding argv[0]).
///
/// Returns [`CliError`] with exit code 2 and a diagnostic for malformed usage.
/// `--help` is represented as `CliArgs { help: true, .. }` so the caller can
/// print usage and exit 0 without loading configuration or models.
pub fn parse_args<I, S>(args: I) -> Result<CliArgs, CliError>
where
    I: IntoIterator<Item = S>,
    S: Into<String>,
{
    let args: Vec<String> = args.into_iter().map(Into::into).collect();
    let mut parsed = CliArgs::default();
    let mut stop_flags = false;
    let mut i = 0usize;

    while i < args.len() {
        let arg = &args[i];

        if stop_flags {
            parsed.text_args.push(arg.clone());
            i += 1;
            continue;
        }

        if arg == "--" {
            stop_flags = true;
            i += 1;
            continue;
        }

        if arg == "/?" {
            parsed.help = true;
            return Ok(parsed);
        }

        if !arg.starts_with('-') || arg == "-" {
            parsed.text_args.push(arg.clone());
            i += 1;
            continue;
        }

        let (flag, inline_value) = match arg.split_once('=') {
            Some((flag, value)) => (flag.to_string(), Some(value.to_string())),
            None => (arg.clone(), None),
        };
        let lower = flag.to_ascii_lowercase();

        let mut take_value = |name: &str| -> Result<String, CliError> {
            if let Some(value) = inline_value.clone() {
                return Ok(value);
            }
            if i + 1 < args.len() {
                let next = &args[i + 1];
                // Match legacy behavior: a following token starting with '-'
                // is treated as another flag rather than a value, except for
                // the explicit stdout PCM path "-".
                if !next.starts_with('-') || next == "-" {
                    i += 1;
                    return Ok(next.clone());
                }
            }
            Err(CliError::usage(format!(
                "missing value for {name} flag (run with --help for usage)"
            )))
        };

        match lower.as_str() {
            "-c" | "--config" => {
                let value = take_value(&flag)?;
                parsed.config_path = Some(PathBuf::from(value));
            }
            "-o" | "-O" | "--output" => {
                let value = take_value(&flag)?;
                parsed.output_path = Some(value.trim_matches('"').to_string());
            }
            "-s" | "--stream" => {
                if inline_value.is_some() {
                    return Err(CliError::usage(format!(
                        "flag '{flag}' does not take a value"
                    )));
                }
                parsed.stream = true;
            }
            "-p" | "--priority" => {
                let value = take_value(&flag)?;
                let mode: i32 = value.trim().parse().map_err(|_| {
                    CliError::usage(format!(
                        "invalid priority '{value}': expected 0 (DictFirst), 1 (DictOnly) or 2 (ModelFirst)"
                    ))
                })?;
                if !(0..=2).contains(&mode) {
                    return Err(CliError::usage(format!(
                        "invalid priority '{mode}': expected 0, 1 or 2"
                    )));
                }
                parsed.priority_mode = Some(mode);
            }
            "-l" | "--langs" => {
                let value = take_value(&flag)?;
                let langs = parse_languages(&value)?;
                parsed.langs = Some(langs);
            }
            "--debug" => {
                if inline_value.is_some() {
                    return Err(CliError::usage(format!(
                        "flag '{flag}' does not take a value"
                    )));
                }
                parsed.debug = true;
            }
            "-e" | "--emotion" => {
                let value = take_value(&flag)?;
                let parsed_emotion = parse_emotion_blend(&value).map_err(|err| {
                    let choices = emotion_choices();
                    CliError::usage(format!("{err}. Known labels: {choices}"))
                })?;
                parsed.emotion_id = if parsed_emotion.components.is_empty() {
                    None
                } else {
                    Some(parsed_emotion.canonical)
                };
            }
            "-a" | "--emotion-alpha" => {
                let value = take_value(&flag)?;
                let alpha: f32 = value.trim().parse().map_err(|_| {
                    CliError::usage(format!(
                        "invalid emotion alpha '{value}': expected a number in [0, 1.5]"
                    ))
                })?;
                validate_emotion_alpha(Some(alpha)).map_err(CliError::from_tts)?;
                parsed.emotion_alpha = Some(alpha);
            }
            "-h" | "--help" => {
                parsed.help = true;
                return Ok(parsed);
            }
            "--pcm" => {
                if inline_value.is_some() {
                    return Err(CliError::usage(format!(
                        "flag '{flag}' does not take a value"
                    )));
                }
                parsed.pcm = true;
            }
            "--play" => {
                if inline_value.is_some() {
                    return Err(CliError::usage(format!(
                        "flag '{flag}' does not take a value"
                    )));
                }
                parsed.play = true;
            }
            _ => {
                return Err(CliError::usage(format!(
                    "unknown flag '{flag}' (run with --help for usage)"
                )));
            }
        }
        i += 1;
    }

    Ok(parsed)
}

/// Parse and validate the comma-separated language list.
pub fn parse_languages(value: &str) -> Result<Vec<String>, CliError> {
    let langs: Vec<String> = value
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.to_ascii_lowercase())
        .collect();
    if langs.is_empty() || langs.len() > 2 {
        return Err(CliError::usage(format!(
            "invalid --langs value '{value}': expected one or two languages (zh, en, ja)"
        )));
    }
    for lang in &langs {
        if !matches!(lang.as_str(), "zh" | "en" | "ja") {
            return Err(CliError::usage(format!(
                "unsupported language '{lang}' in --langs (expected zh, en or ja)"
            )));
        }
    }
    Ok(langs)
}

/// Format the 19-label catalog as `id(zh_name), ...` for diagnostics.
pub fn emotion_choices() -> String {
    EMOTION_DEFINITIONS
        .iter()
        .map(|d| format!("{}({})", d.id, d.zh_name))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Full help text, compatible with the legacy CLI options plus Rust additions.
pub fn usage_text() -> String {
    let mut out = String::new();
    out.push_str("Usage: sol-cli [options] [text]\n\n");
    out.push_str("[Options]\n");
    out.push_str(
        "  -c, --config <path>      Path to config.yaml/config.json (Default: config.yaml)\n",
    );
    out.push_str(
        "  -o, -O, --output <path>  Output file or directory path ('-' = raw PCM on stdout)\n",
    );
    out.push_str(
        "  -s, --stream             Enable real-time streaming playback (also saves output)\n",
    );
    out.push_str(
        "  -p, --priority <0|1|2>   G2P priority mode (0=DictFirst, 1=DictOnly, 2=ModelFirst)\n",
    );
    out.push_str("  -L, --langs <l1[,l2]>    Allowed languages (comma separated, e.g. zh,en)\n");
    out.push_str("  -e, --emotion <name>     Emotion guide (id, Chinese name, or blend; calm = no injection)\n");
    out.push_str("  -a, --emotion-alpha <f>  Emotion strength alpha (0..1.5; default: config EmotionAlpha)\n");
    out.push_str("      --debug              Enable detailed debug logging\n");
    out.push_str("      --pcm                Write raw 32 kHz mono f32le PCM instead of WAV\n");
    out.push_str(
        "      --play               Play a non-streaming result via the local audio backend\n",
    );
    out.push_str("  -h, --help               Show this help information\n");
    out.push_str("      --                   Treat all following arguments as text\n");
    out.push_str("\n[Interactive Commands]\n");
    out.push_str("  /avatar <id>             Switch to a different voice\n");
    out.push_str("  /avatars                 List all available voices\n");
    out.push_str("  /ref <id>                Switch reference audio within current voice\n");
    out.push_str("  /refs                    List all reference audios for current voice\n");
    out.push_str("  /stream                  Toggle streaming playback ON/OFF\n");
    out.push_str(
        "  /output <path>           Change output file or directory (off/clear to unset)\n",
    );
    out.push_str(
        "  /priority <0|1|2>        Change G2P priority mode (default resets to config)\n",
    );
    out.push_str(
        "  /langs <l1[,l2]>         Change allowed languages (comma separated, e.g. zh,en)\n",
    );
    out.push_str(
        "  /emotion <name> [a]      Set emotion guide (id/Chinese name/blend; calm disables)\n",
    );
    out.push_str("  /reload                  Reload configuration and reinitialize the engine\n");
    out.push_str("  /help                    Show this command list\n");
    out.push_str("  /exit                    Quit SolTTS CLI\n");
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_legacy_flags_and_text() {
        let args = parse_args([
            "-c", "cfg.yaml", "-O", "out.wav", "-s", "-p", "2", "-L", "zh,en", "--debug", "-e",
            "高兴", "-a", "0.35", "--", "你好", "世界",
        ])
        .unwrap();
        assert_eq!(args.config_path, Some(PathBuf::from("cfg.yaml")));
        assert_eq!(args.output_path.as_deref(), Some("out.wav"));
        assert!(args.stream);
        assert_eq!(args.priority_mode, Some(2));
        assert_eq!(args.langs, Some(vec!["zh".into(), "en".into()]));
        assert!(args.debug);
        assert_eq!(args.emotion_id.as_deref(), Some("happy"));
        assert_eq!(args.emotion_alpha, Some(0.35));
        assert_eq!(args.text().as_deref(), Some("你好 世界"));
    }

    #[test]
    fn supports_equals_and_case_insensitive_flags() {
        let args = parse_args(["--CONFIG=a.yaml", "-o=dir/", "-A=0.2"]).unwrap();
        assert_eq!(args.config_path, Some(PathBuf::from("a.yaml")));
        assert_eq!(args.output_path.as_deref(), Some("dir/"));
        assert_eq!(args.emotion_alpha, Some(0.2));
    }

    #[test]
    fn baseline_emotion_disables_injection() {
        let args = parse_args(["-e", "calm", "hi"]).unwrap();
        assert_eq!(args.emotion_id, None);
    }

    #[test]
    fn rejects_unknown_emotion_and_bad_alpha() {
        assert!(parse_args(["-e", "nope", "hi"]).is_err());
        assert!(parse_args(["-a", "2.0", "hi"]).is_err());
        assert!(parse_args(["-a", "abc", "hi"]).is_err());
    }

    #[test]
    fn rejects_missing_values_and_unknown_flags() {
        assert!(parse_args(["-c"]).is_err());
        assert!(parse_args(["--wat"]).is_err());
        assert!(parse_args(["-p", "9"]).is_err());
    }

    #[test]
    fn parses_langs_and_help() {
        assert_eq!(parse_languages("zh, ja").unwrap(), vec!["zh", "ja"]);
        assert!(parse_languages("zh,en,ja").is_err());
        assert!(parse_languages("fr").is_err());
        assert!(parse_args(["--help"]).unwrap().help);
        assert!(parse_args(["/?"]).unwrap().help);
    }

    #[test]
    fn output_trim_quotes() {
        let args = parse_args(["-o", "\"out file.wav\""]).unwrap();
        assert_eq!(args.output_path.as_deref(), Some("out file.wav"));
    }
}
