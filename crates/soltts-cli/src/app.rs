//! One-shot, streaming, and interactive session logic.

use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use soltts_contract::{
    parse_emotion_blend, validate_emotion_alpha, AudioChunk, AudioFormat, Avatar,
    CancellationToken, Config, StreamControl, TtsEngine, TtsError, TtsOptions, TtsRequest,
};
use tokio::io::{AsyncBufReadExt, BufReader};

use crate::args::{emotion_choices, parse_languages, CliArgs};
use crate::config::{load_config, LoadedConfig};
use crate::engine;
use crate::error::{CliError, EXIT_CANCELLED, EXIT_OK};
use crate::format::{
    cancelled_message, flush_stdout, format_audio_format, format_duration, format_elapsed,
    format_emotion_choices, print_error, print_warning,
};
use crate::interrupt::Interrupt;
use crate::output;

/// Mutable CLI state shared by one-shot and interactive modes.
pub struct App {
    pub config: Config,
    pub config_path: Option<PathBuf>,
    pub engine: Box<dyn TtsEngine>,
    pub avatar_id: String,
    pub reference_id: Option<String>,
    pub output_path: Option<String>,
    pub streaming: bool,
    pub priority_mode: Option<i32>,
    pub emotion_id: Option<String>,
    pub emotion_alpha: Option<f32>,
    pub pcm: bool,
    pub play: bool,
    pub debug: bool,
    pub langs_override: Option<Vec<String>>,
    pub stdout_pcm: bool,
    interrupt: Interrupt,
}

impl App {
    /// Build the application: load config, initialize the runtime engine, and
    /// apply CLI overrides.
    pub async fn new(args: &CliArgs, stdout_pcm: bool) -> Result<Self, CliError> {
        let info = |message: &str| {
            if stdout_pcm {
                eprintln!("{message}");
            } else {
                println!("{message}");
            }
        };
        let load_started = Instant::now();
        let LoadedConfig { config, path, note } = load_config(
            args.config_path.as_deref(),
            args.debug,
            args.langs.as_deref(),
        )?;
        if let Some(note) = note {
            info(&note);
        }
        match &path {
            Some(p) => info(&format!("Loading config from: {}", p.display())),
            None => info("Loading config from: (built-in defaults)"),
        }

        let interrupt = Interrupt::install();
        let streaming = args.stream || config.streaming_mode;

        info("Initializing engine...");
        let init_started = Instant::now();
        let mut engine = engine::create_engine();
        engine.load(&config).await.map_err(CliError::from_tts)?;
        info(&format!(
            "Engine initialized in {}.",
            format_elapsed(init_started.elapsed())
        ));
        info(&format!("Sampling Rate: {}Hz", engine.sample_rate()));
        info(&format!(
            "Audio Format: {}",
            format_audio_format(engine.audio_format())
        ));
        let avatar_count = engine.avatar_catalog().len().max(config.avatars.len());
        info(&format!("Available Avatars: {avatar_count}"));
        let _ = load_started;

        let avatar_id = config.default_avatar_id.clone();

        if config.debug_mode {
            print_debug_config(&config, &path);
        }

        Ok(Self {
            config,
            config_path: path,
            engine,
            avatar_id,
            reference_id: None,
            output_path: args.output_path.clone(),
            streaming,
            priority_mode: args.priority_mode,
            emotion_id: args.emotion_id.clone(),
            emotion_alpha: args.emotion_alpha,
            pcm: args.pcm,
            play: args.play,
            debug: args.debug,
            langs_override: args.langs.clone(),
            stdout_pcm,
            interrupt,
        })
    }

    fn status(&self, message: &str) {
        if self.stdout_pcm {
            eprintln!("{message}");
        } else {
            println!("{message}");
        }
    }

    fn status_error(&self, message: &str) {
        if self.stdout_pcm {
            eprintln!("[Error] {message}");
        } else {
            print_error(message);
        }
    }

    fn status_warning(&self, message: &str) {
        if self.stdout_pcm {
            eprintln!("[Warning] {message}");
        } else {
            print_warning(message);
        }
    }

    /// Determine the effective output kind for a request.
    fn output_extension(&self) -> &'static str {
        if self.pcm {
            "pcm"
        } else {
            "wav"
        }
    }

    fn is_raw_pcm_target(&self, path: &Path) -> bool {
        self.pcm
            || path
                .extension()
                .and_then(|e| e.to_str())
                .map(|e| e.eq_ignore_ascii_case("pcm"))
                .unwrap_or(false)
    }

    fn build_request(&self, text: &str) -> TtsRequest {
        TtsRequest {
            text: text.to_string(),
            avatar_id: Some(self.avatar_id.clone()),
            reference_id: self.reference_id.clone(),
            emotion_id: self.emotion_id.clone(),
            emotion_alpha: self.emotion_alpha,
            g2p_priority_mode: self.priority_mode,
            ..TtsRequest::default()
        }
    }

    fn build_options(&self, text: &str) -> Result<TtsOptions, CliError> {
        let request = self.build_request(text);
        request.validate().map_err(CliError::from_tts)?;
        let options = request.to_options(&self.config);
        options.validate().map_err(CliError::from_tts)?;
        Ok(options)
    }

    /// Run a single synthesis request.
    pub async fn synthesize_once(&mut self, text: &str) -> Result<(), CliError> {
        if self.streaming {
            self.synthesize_streaming(text).await
        } else {
            self.synthesize_full(text).await
        }
    }

    async fn synthesize_full(&mut self, text: &str) -> Result<(), CliError> {
        self.status(&format!("Synthesizing: {text}"));
        flush_stdout();
        let options = self.build_options(text)?;
        let token = CancellationToken::new();
        self.interrupt.register(&token);

        let started = Instant::now();
        let result = tokio::select! {
            biased;
            _ = token.cancelled() => {
                self.interrupt.clear();
                return Err(CliError::cancelled());
            }
            result = self.engine.synthesize(text, &options) => result,
        };
        let elapsed = started.elapsed();
        self.interrupt.clear();
        let result = result.map_err(CliError::from_tts)?;

        let format = result.audio_format;
        if format.validate().is_err() {
            return Err(CliError::runtime(format!(
                "engine returned invalid audio format: {format:?}"
            )));
        }
        let samples = &result.audio;
        if samples.is_empty() {
            return Err(CliError::runtime(
                "engine returned empty audio; nothing to write".to_string(),
            ));
        }
        self.status(&format!(
            "Synthesized {} audio ({} tokens) in {}",
            format_duration(result.duration_secs()),
            result.token_count,
            format_elapsed(elapsed)
        ));

        // Playback (optional) before writing output; a missing device is only a warning.
        if self.play && !self.stdout_pcm {
            let cancel = token.clone();
            let samples_owned = if format.channels == 1 {
                samples.clone()
            } else {
                soltts_audio::downmix_to_mono(samples, format.channels)
                    .map_err(CliError::from_tts)?
            };
            let buffer_size = self.config.lock_free_buffer_size.max(4096);
            let prebuffer = self.config.streaming_pre_buffer_chunks.max(0) as usize;
            let exclusive = self.config.wasapi_exclusive_mode;
            let (play_result, unavailable) = tokio::task::spawn_blocking(move || {
                let mut unavailable = None;
                let result = output::play_samples_blocking(
                    &samples_owned,
                    format.sample_rate,
                    buffer_size,
                    prebuffer,
                    exclusive,
                    &cancel,
                    &mut |reason| unavailable = Some(reason.to_string()),
                );
                (result, unavailable)
            })
            .await
            .map_err(|err| CliError::runtime(format!("playback task failed: {err}")))?;
            match play_result {
                Ok(true) => self.status("Playback complete."),
                Ok(false) => {
                    if let Some(reason) = unavailable {
                        self.status_warning(&format!(
                            "Playback unavailable: {reason}. Output file will still be written."
                        ));
                    }
                }
                Err(TtsError::Cancelled) => return Err(CliError::cancelled()),
                Err(err) => self.status_warning(&format!(
                    "Playback failed: {err}. Output file will still be written."
                )),
            }
        }

        self.write_audio_output(samples, format)
    }

    fn write_audio_output(&self, samples: &[f32], format: AudioFormat) -> Result<(), CliError> {
        let to_stdout = self.output_path.as_deref() == Some("-");
        if to_stdout {
            if !self.pcm && self.output_path.is_some() {
                // `-o -` is always raw PCM; make the intent explicit in diagnostics.
                self.status_warning(
                    "Writing raw f32le PCM to stdout; redirect output to a file (e.g. > out.pcm).",
                );
            }
            output::write_pcm_stdout(samples).map_err(CliError::from_tts)?;
            return Ok(());
        }

        let extension = self.output_extension();
        let path =
            output::resolve_output_path(self.output_path.as_deref(), &self.avatar_id, extension);
        if self.is_raw_pcm_target(&path) {
            output::write_pcm_file(&path, samples).map_err(CliError::from_tts)?;
            self.status(&format!("Saved PCM to {}", path.display()));
        } else {
            output::write_wav_output(&path, samples, format).map_err(CliError::from_tts)?;
            self.status(&format!(
                "Saved to {} ({}, {})",
                path.display(),
                format_audio_format(format),
                format_duration(format.duration_secs(samples.len()))
            ));
        }
        Ok(())
    }

    async fn synthesize_streaming(&mut self, text: &str) -> Result<(), CliError> {
        self.status(&format!("Synthesizing (streaming): {text}"));
        flush_stdout();
        let options = self.build_options(text)?;
        let token = CancellationToken::new();
        self.interrupt.register(&token);
        let format = self.engine.audio_format();
        if let Err(err) = format.validate() {
            self.interrupt.clear();
            return Err(CliError::from_tts(err));
        }

        // Try to open the device backend; absence is non-fatal.
        let mut disable_player = false;
        let mut player = if self.stdout_pcm {
            None
        } else {
            let buffer_size = self.config.lock_free_buffer_size.max(4096);
            let prebuffer = self.config.streaming_pre_buffer_chunks.max(0) as usize;
            match output::StreamPlayer::open(
                format.sample_rate,
                buffer_size,
                prebuffer,
                self.config.wasapi_exclusive_mode,
            ) {
                Ok(p) => {
                    self.status(&format!(
                        "Streaming playback via '{}' backend...",
                        p.backend_name()
                    ));
                    Some(p)
                }
                Err(reason) => {
                    self.status_warning(&format!(
                        "Streaming playback unavailable: {reason}. Synthesizing and writing output only."
                    ));
                    None
                }
            }
        };

        let control =
            StreamControl::new(token.clone(), soltts_contract::DEFAULT_STREAM_BUFFER_CHUNKS);
        let mut stream = self
            .engine
            .synthesize_stream(text, &options, control)
            .map_err(|err| {
                self.interrupt.clear();
                CliError::from_tts(err)
            })?;

        let started = Instant::now();
        let mut all_samples: Vec<f32> = Vec::new();
        let mut total_samples = 0usize;
        let mut chunk_count = 0usize;
        let mut failure: Option<TtsError> = None;
        let mut stdout_writer = StdoutPcm::new(self.output_path.as_deref() == Some("-"));
        if stdout_writer.enabled {
            eprintln!(
                "Writing raw f32le PCM to stdout ({}); diagnostics are on stderr.",
                format_audio_format(format)
            );
        }

        loop {
            let next = tokio::select! {
                biased;
                _ = token.cancelled() => {
                    failure = Some(TtsError::Cancelled);
                    break;
                }
                item = next_chunk(&mut stream) => item,
            };
            let Some(item) = next else { break };
            match item {
                Ok(chunk) => {
                    if chunk.samples.is_empty() {
                        continue;
                    }
                    chunk_count += 1;
                    total_samples += chunk.samples.len();
                    let dur = chunk.duration_secs(format);
                    if let Some(ref mut player) = player {
                        let mono;
                        let play_samples: &[f32] = if format.channels == 1 {
                            &chunk.samples
                        } else {
                            mono = soltts_audio::downmix_to_mono(&chunk.samples, format.channels)
                                .map_err(CliError::from_tts)?;
                            &mono
                        };
                        match player.push_chunk(play_samples, false, &token) {
                            Ok(_) => {}
                            Err(TtsError::Cancelled) => {
                                failure = Some(TtsError::Cancelled);
                                break;
                            }
                            Err(err) => {
                                self.status_warning(&format!(
                                    "Playback stopped due to error: {err}. Continuing to save output."
                                ));
                                player.stop();
                                disable_player = true;
                            }
                        }
                        if !self.stdout_pcm && !disable_player {
                            print!("\rChunk {chunk_count}: +{dur:.2}s  ");
                            flush_stdout();
                        }
                    }
                    if disable_player {
                        player = None;
                    }
                    if stdout_writer.enabled {
                        if let Err(err) = stdout_writer.write(&chunk.samples) {
                            failure = Some(err);
                            break;
                        }
                    }
                    all_samples.extend_from_slice(&chunk.samples);
                }
                Err(err) => {
                    failure = Some(err);
                    break;
                }
            }
        }

        if let Some(ref mut player) = player {
            if failure.is_none() {
                if let Err(err) = player.finish(&token) {
                    self.status_warning(&format!(
                        "Playback finish failed: {err}. Continuing to save output."
                    ));
                }
                player.wait_and_stop();
            } else {
                player.stop();
            }
        }
        if !self.stdout_pcm {
            println!();
        }
        self.interrupt.clear();

        if let Some(err) = failure {
            if !all_samples.is_empty()
                && !self.stdout_pcm
                && self.output_path.as_deref() != Some("-")
            {
                let _ = self.write_audio_output(&all_samples, format);
            }
            return Err(CliError::from_tts(err));
        }

        stdout_writer.finish().map_err(CliError::from_tts)?;
        let elapsed = started.elapsed();
        self.status(&format!(
            "Streaming complete | Chunks: {} | Audio: {} | Time: {}",
            chunk_count,
            format_duration(format.duration_secs(total_samples)),
            format_elapsed(elapsed)
        ));
        if all_samples.is_empty() {
            return Err(CliError::runtime(
                "engine stream produced no audio; nothing to write".to_string(),
            ));
        }
        if !stdout_writer.enabled {
            self.write_audio_output(&all_samples, format)?;
        }
        Ok(())
    }

    /// Interactive REPL loop.
    pub async fn run_interactive(&mut self) -> Result<i32, CliError> {
        print_usage_short();
        self.status("Entering interactive mode... (type /help for commands, /exit to quit)");
        let stdin = tokio::io::stdin();
        let mut reader = BufReader::new(stdin);
        let mut line = String::new();
        loop {
            self.interrupt.drain_events();
            if !self.stdout_pcm {
                print!("Input > ");
                flush_stdout();
            }
            line.clear();
            let read = tokio::select! {
                biased;
                _ = self.interrupt.wait_idle_event() => {
                    if !self.stdout_pcm {
                        println!();
                    }
                    self.status("Interrupted.");
                    return Ok(EXIT_CANCELLED);
                }
                read = reader.read_line(&mut line) => read,
            };
            let bytes = match read {
                Ok(0) => {
                    if !self.stdout_pcm {
                        println!();
                    }
                    break;
                }
                Ok(n) => n,
                Err(err) => {
                    return Err(CliError::runtime(format!("failed to read input: {err}")));
                }
            };
            if bytes == 0 {
                break;
            }
            let input = line.trim();
            if input.is_empty() {
                continue;
            }
            if input.starts_with('/') {
                match self.handle_command(input).await {
                    Ok(CommandAction::Continue) => continue,
                    Ok(CommandAction::Exit) => break,
                    Err(err) => {
                        self.status_error(&err.to_string());
                        continue;
                    }
                }
            }
            if let Err(err) = self.synthesize_once(input).await {
                match err.exit_code() {
                    EXIT_CANCELLED => {
                        self.status(&cancelled_message("Synthesis"));
                    }
                    _ => self.status_error(&err.to_string()),
                }
                // Interactive mode keeps running after per-request failures.
            }
        }
        Ok(EXIT_OK)
    }

    async fn handle_command(&mut self, input: &str) -> Result<CommandAction, CliError> {
        let (raw_command, arg) = split_command(input);
        let command = raw_command.to_ascii_lowercase();
        let arg = arg.map(str::trim).filter(|s| !s.is_empty());

        if command == "/help" || command == "/?" {
            print_full_usage();
            return Ok(CommandAction::Continue);
        }
        if command == "/exit" || command == "/quit" {
            return Ok(CommandAction::Exit);
        }

        const COMMANDS: &[&str] = &[
            "/reload",
            "/avatars",
            "/avatar",
            "/refs",
            "/ref",
            "/emotion",
            "/stream",
            "/output",
            "/priority",
            "/langs",
            "/help",
            "/exit",
        ];
        let resolved = if COMMANDS.contains(&command.as_str()) {
            command.clone()
        } else {
            let matches: Vec<&str> = COMMANDS
                .iter()
                .copied()
                .filter(|c| c.starts_with(command.as_str()))
                .collect();
            match matches.len() {
                0 => {
                    self.status_error(&format!(
                        "Unknown command: {raw_command}. Type /help for available commands."
                    ));
                    return Ok(CommandAction::Continue);
                }
                1 => {
                    self.status(&format!("[Fuzzy Match] Executing: {}", matches[0]));
                    matches[0].to_string()
                }
                _ => {
                    self.status_error(&format!(
                        "Ambiguous command '{raw_command}'. Possible matches: {}",
                        matches.join(", ")
                    ));
                    return Ok(CommandAction::Continue);
                }
            }
        };

        match resolved.as_str() {
            "/reload" => self.cmd_reload().await?,
            "/avatars" => self.cmd_avatars(),
            "/avatar" => self.cmd_avatar(arg),
            "/refs" => self.cmd_refs(),
            "/ref" => self.cmd_ref(arg),
            "/emotion" => self.cmd_emotion(arg),
            "/stream" => self.cmd_stream(),
            "/output" => self.cmd_output(arg),
            "/priority" => self.cmd_priority(arg).await?,
            "/langs" => self.cmd_langs(arg).await?,
            _ => {}
        }
        Ok(CommandAction::Continue)
    }

    async fn cmd_reload(&mut self) -> Result<(), CliError> {
        self.status("Reloading configuration...");
        let started = Instant::now();
        let LoadedConfig { config, path, note } = load_config(
            self.config_path.as_deref(),
            self.debug,
            self.langs_override.as_deref(),
        )?;
        if let Some(note) = note {
            self.status(&note);
        }
        let mut new_engine = engine::create_engine();
        new_engine.load(&config).await.map_err(CliError::from_tts)?;
        self.config = config;
        self.config_path = path;
        self.engine = new_engine;
        self.avatar_id = self.config.default_avatar_id.clone();
        self.reference_id = None;
        self.priority_mode = None;
        self.status(&format!(
            "Configuration reloaded in {}.",
            format_elapsed(started.elapsed())
        ));
        self.status(&format!("Current Avatar: {} (Synced)", self.avatar_id));
        self.status(&format!(
            "Available Avatars: {}",
            self.engine
                .avatar_catalog()
                .len()
                .max(self.config.avatars.len())
        ));
        Ok(())
    }

    fn cmd_avatars(&self) {
        let catalog = self.effective_avatars();
        if catalog.is_empty() {
            self.status("No avatars configured.");
            return;
        }
        self.status("Available Avatars:");
        for avatar in &catalog {
            let marker = if avatar.id == self.avatar_id {
                " [*]"
            } else {
                ""
            };
            self.status(&format!("  - {}: {}{}", avatar.id, avatar.name, marker));
        }
    }

    fn cmd_avatar(&mut self, arg: Option<&str>) {
        let Some(id) = arg else {
            self.status("Usage: /avatar <avatarId>");
            return;
        };
        let catalog = self.effective_avatars();
        match catalog.iter().find(|a| a.id == id) {
            Some(avatar) => {
                self.avatar_id = avatar.id.clone();
                self.reference_id = Some(avatar.default_reference_id.clone());
                self.status(&format!(
                    "Switched to avatar: {} (ID: {})",
                    avatar.name, avatar.id
                ));
            }
            None => {
                self.status(&format!("Avatar '{id}' not found."));
            }
        }
    }

    fn effective_avatars(&self) -> Vec<Avatar> {
        let from_engine = self.engine.avatar_catalog();
        if from_engine.is_empty() {
            self.config.avatars.clone()
        } else {
            from_engine
        }
    }

    fn current_avatar(&self) -> Option<Avatar> {
        self.effective_avatars()
            .into_iter()
            .find(|a| a.id == self.avatar_id)
    }

    fn cmd_refs(&self) {
        let Some(avatar) = self.current_avatar() else {
            self.status(&format!("Current avatar '{}' not found.", self.avatar_id));
            return;
        };
        if avatar.references.is_empty() {
            self.status(&format!(
                "No references configured for avatar '{}'.",
                avatar.name
            ));
            return;
        }
        self.status(&format!("References for '{}':", avatar.name));
        for reference in &avatar.references {
            let marker = if Some(&reference.id) == self.reference_id.as_ref()
                || (self.reference_id.is_none() && reference.id == avatar.default_reference_id)
            {
                " [*]"
            } else {
                ""
            };
            let label = reference
                .name
                .clone()
                .filter(|n| !n.is_empty())
                .unwrap_or_else(|| reference.audio_path.clone());
            self.status(&format!("  - {}: {}{}", reference.id, label, marker));
        }
    }

    fn cmd_ref(&mut self, arg: Option<&str>) {
        let Some(id) = arg else {
            self.status("Usage: /ref <referenceId>");
            return;
        };
        if let Some(avatar) = self.current_avatar() {
            if !avatar.references.is_empty() && !avatar.references.iter().any(|r| r.id == id) {
                self.status(&format!(
                    "Reference '{id}' not found for avatar '{}'. Use /refs to list references.",
                    avatar.id
                ));
                return;
            }
        }
        self.reference_id = Some(id.to_string());
        self.status(&format!("Reference audio set to: {id}"));
    }

    fn cmd_emotion(&mut self, arg: Option<&str>) {
        let Some(arg) = arg else {
            let current = self
                .emotion_id
                .clone()
                .unwrap_or_else(|| soltts_contract::BASELINE_EMOTION.to_string());
            let alpha = self
                .emotion_alpha
                .map(|a| format!(" (alpha={})", format_alpha(a)))
                .unwrap_or_default();
            self.status(&format!("Current emotion: {current}{alpha}"));
            self.status("Usage: /emotion <id or Chinese name or blend> [alpha]");
            self.status(&format!("  {}", emotion_choices()));
            return;
        };
        let mut parts = arg.split_whitespace();
        let Some(raw_name) = parts.next() else {
            return;
        };
        let name = match raw_name.to_ascii_lowercase().as_str() {
            "off" | "none" | "-" => soltts_contract::BASELINE_EMOTION,
            _ => raw_name,
        };
        let parsed = match parse_emotion_blend(name) {
            Ok(p) => p,
            Err(err) => {
                self.status_error(&format!(
                    "{err}. Known labels:\n  {}",
                    format_emotion_choices()
                ));
                return;
            }
        };
        let mut new_alpha = self.emotion_alpha;
        if let Some(alpha_raw) = parts.next() {
            match alpha_raw.parse::<f32>() {
                Ok(alpha) => {
                    if let Err(err) = validate_emotion_alpha(Some(alpha)) {
                        self.status_error(&err.to_string());
                        return;
                    }
                    new_alpha = Some(alpha);
                }
                Err(_) => {
                    self.status_error(&format!(
                        "Invalid emotion alpha '{alpha_raw}': expected a number in [0, 1.5]."
                    ));
                    return;
                }
            }
        }
        self.emotion_id = if parsed.components.is_empty() {
            None
        } else {
            Some(parsed.canonical.clone())
        };
        self.emotion_alpha = new_alpha;
        let shown = if parsed.components.is_empty() {
            soltts_contract::BASELINE_EMOTION.to_string()
        } else {
            parsed.canonical
        };
        let alpha = self
            .emotion_alpha
            .map(|a| format!(" (alpha={})", format_alpha(a)))
            .unwrap_or_default();
        self.status(&format!("Emotion guide set to: {shown}{alpha}"));
    }

    fn cmd_stream(&mut self) {
        self.streaming = !self.streaming;
        self.status(&format!(
            "Streaming playback: {}",
            if self.streaming { "ON" } else { "OFF" }
        ));
    }

    fn cmd_output(&mut self, arg: Option<&str>) {
        let Some(arg) = arg else {
            self.status(&format!(
                "Current output path: {}",
                self.output_path.as_deref().unwrap_or("(Default/Not Set)")
            ));
            self.status("Usage: /output <path> | off | clear");
            return;
        };
        match arg.to_ascii_lowercase().as_str() {
            "off" | "clear" | "none" | "-" => {
                self.output_path = None;
                self.status("Output path cleared. Will use default filename in current directory.");
            }
            _ => {
                let value = arg.trim_matches('"').to_string();
                self.output_path = Some(value.clone());
                let effective = output::resolve_output_path(
                    Some(&value),
                    &self.avatar_id,
                    self.output_extension(),
                );
                self.status(&format!("Output path base set to: {value}"));
                self.status(&format!("Example full path: {}", effective.display()));
            }
        }
    }

    async fn cmd_priority(&mut self, arg: Option<&str>) -> Result<(), CliError> {
        let Some(arg) = arg else {
            self.status(&format!(
                "Current G2P Priority: {}",
                self.priority_mode
                    .map(|p| p.to_string())
                    .unwrap_or_else(|| "Default".to_string())
            ));
            self.status("Usage: /priority <0|1|2|default>");
            return Ok(());
        };
        let lower = arg.to_ascii_lowercase();
        if lower == "default" || arg == "-1" {
            self.priority_mode = None;
            self.status("G2P Priority set to: Default (from config)");
            return Ok(());
        }
        let mode: i32 = arg.parse().map_err(|_| {
            CliError::usage(format!(
                "Invalid priority '{arg}': expected 0 (DictFirst), 1 (DictOnly), 2 (ModelFirst) or default"
            ))
        })?;
        if !(0..=2).contains(&mode) {
            return Err(CliError::usage(format!(
                "Invalid priority '{mode}': expected 0, 1 or 2"
            )));
        }
        self.priority_mode = Some(mode);
        self.status(&format!("G2P Priority set to: {mode}"));
        Ok(())
    }

    async fn cmd_langs(&mut self, arg: Option<&str>) -> Result<(), CliError> {
        let Some(arg) = arg else {
            self.status(&format!(
                "Current Allowed Languages: {}",
                self.config.g2p.languages.join(", ")
            ));
            self.status("Usage: /langs zh,en | zh,ja | en");
            return Ok(());
        };
        let langs = parse_languages(arg)?;
        self.config.g2p.languages = langs.clone();
        self.status(&format!("Allowed Languages set to: {}", langs.join(", ")));
        Ok(())
    }
}

enum CommandAction {
    Continue,
    Exit,
}

fn format_alpha(alpha: f32) -> String {
    let s = format!("{alpha:.3}");
    let trimmed = s.trim_end_matches('0').trim_end_matches('.');
    if trimmed.is_empty() {
        "0".to_string()
    } else {
        trimmed.to_string()
    }
}

fn split_command(input: &str) -> (&str, Option<&str>) {
    let trimmed = input.trim();
    match trimmed.split_once(char::is_whitespace) {
        Some((command, rest)) => (command, Some(rest)),
        None => (trimmed, None),
    }
}

async fn next_chunk<'a>(
    stream: &mut soltts_contract::AudioStream<'a>,
) -> Option<Result<AudioChunk, TtsError>> {
    std::future::poll_fn(|cx| stream.as_mut().poll_next(cx)).await
}

/// Stdin loop helper for line-based input with cancellation awareness.
#[allow(dead_code)]
async fn wait_for_cancel_or_duration(token: &CancellationToken, duration: Duration) {
    tokio::select! {
        _ = token.cancelled() => {}
        _ = tokio::time::sleep(duration) => {}
    }
}

/// Wrapper for optional streaming raw PCM output to stdout.
struct StdoutPcm {
    enabled: bool,
    lock: Option<io::StdoutLock<'static>>,
    bytes: usize,
}

impl StdoutPcm {
    fn new(enabled: bool) -> Self {
        let lock = if enabled {
            #[cfg(windows)]
            {
                extern "C" {
                    fn _setmode(fd: i32, mode: i32) -> i32;
                }
                const O_BINARY: i32 = 0x8000;
                unsafe {
                    let _ = _setmode(1, O_BINARY);
                }
            }
            Some(io::stdout().lock())
        } else {
            None
        };
        Self {
            enabled,
            lock,
            bytes: 0,
        }
    }

    fn write(&mut self, samples: &[f32]) -> Result<(), TtsError> {
        if let Some(lock) = self.lock.as_mut() {
            let bytes = soltts_audio::encode_f32le(samples)?;
            lock.write_all(&bytes).map_err(TtsError::io)?;
            self.bytes += bytes.len();
        }
        Ok(())
    }

    fn finish(&mut self) -> Result<(), TtsError> {
        if let Some(lock) = self.lock.as_mut() {
            lock.flush().map_err(TtsError::io)?;
        }
        Ok(())
    }
}

fn print_usage_short() {
    println!("Run with --help for all options and interactive commands.");
}

fn print_full_usage() {
    print!("{}", crate::args::usage_text());
}

fn print_debug_config(config: &Config, path: &Option<PathBuf>) {
    eprintln!("--- Debug configuration ---");
    eprintln!(
        "config_path: {}",
        path.as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "(defaults)".to_string())
    );
    eprintln!("ResourcesDir: {}", config.resources_dir.display());
    eprintln!("DefaultAvatarId: {}", config.default_avatar_id);
    eprintln!("Avatars: {}", config.avatars.len());
    eprintln!("StreamingMode: {}", config.streaming_mode);
    eprintln!("StreamingChunkSize: {}", config.streaming_chunk_size);
    eprintln!(
        "StreamingPreBufferChunks: {}",
        config.streaming_pre_buffer_chunks
    );
    eprintln!(
        "VocoderRetriggerFactor: {}",
        config.vocoder_retrigger_factor
    );
    eprintln!("UseEmotionControl: {}", config.use_emotion_control);
    eprintln!("EmotionAlpha: {}", config.emotion_alpha);
    eprintln!("G2P.PriorityMode: {}", config.g2p.priority_mode);
    eprintln!("G2P.Languages: {:?}", config.g2p.languages);
    eprintln!("DebugMode: {}", config.debug_mode);
}

/// Run one-shot mode with the already-parsed CLI arguments.
pub async fn run_one_shot(app: &mut App, text: &str) -> Result<i32, CliError> {
    match app.synthesize_once(text).await {
        Ok(()) => Ok(EXIT_OK),
        Err(err) => {
            let code = err.exit_code();
            if code == EXIT_CANCELLED {
                eprintln!("{}", cancelled_message("Synthesis"));
            } else {
                eprintln!("[Error] {}", err.message);
            }
            Ok(code)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;
    use std::pin::Pin;
    use std::task::{Context, Poll};

    use async_trait::async_trait;
    use futures_core::Stream;
    use soltts_contract::{
        AudioFormat, AudioStream, Avatar, EmotionInfo, SampleFormat, StreamControl, TtsEngine,
        TtsOptions, TtsResult,
    };

    struct MockStream {
        items: VecDeque<Result<AudioChunk, TtsError>>,
    }

    impl Stream for MockStream {
        type Item = Result<AudioChunk, TtsError>;
        fn poll_next(mut self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
            Poll::Ready(self.items.pop_front())
        }
    }

    struct MockEngine {
        samples: Vec<f32>,
        chunks: Vec<Vec<f32>>,
    }

    #[async_trait]
    impl TtsEngine for MockEngine {
        fn audio_format(&self) -> AudioFormat {
            AudioFormat::new(32_000, 1, SampleFormat::F32Le)
        }

        async fn load(&mut self, _config: &Config) -> Result<(), TtsError> {
            Ok(())
        }

        fn emotion_catalog(&self) -> Option<Vec<EmotionInfo>> {
            None
        }

        fn avatar_catalog(&self) -> Vec<Avatar> {
            vec![Avatar {
                id: "atri".into(),
                name: "ATRI".into(),
                default_reference_id: "default".into(),
                ..Avatar::default()
            }]
        }

        async fn synthesize(
            &self,
            text: &str,
            _options: &TtsOptions,
        ) -> Result<TtsResult, TtsError> {
            if text.trim().is_empty() {
                return Err(TtsError::validation("empty"));
            }
            Ok(TtsResult::new(self.samples.clone(), 1))
        }

        fn synthesize_stream<'a>(
            &'a self,
            _text: &'a str,
            _options: &'a TtsOptions,
            _control: StreamControl,
        ) -> Result<AudioStream<'a>, TtsError> {
            let items = self
                .chunks
                .iter()
                .cloned()
                .map(|c| Ok(AudioChunk::new(c)))
                .collect();
            Ok(Box::pin(MockStream { items }))
        }
    }

    fn test_app(
        engine: MockEngine,
        output_path: Option<String>,
        streaming: bool,
        pcm: bool,
    ) -> App {
        let config = Config {
            streaming_mode: streaming,
            ..Config::default()
        };
        App {
            config,
            config_path: None,
            engine: Box::new(engine),
            avatar_id: "atri".into(),
            reference_id: None,
            output_path,
            streaming,
            priority_mode: None,
            emotion_id: None,
            emotion_alpha: None,
            pcm,
            play: false,
            debug: false,
            langs_override: None,
            stdout_pcm: false,
            interrupt: Interrupt::install(),
        }
    }

    fn temp_file(name: &str) -> PathBuf {
        let mut path = std::env::temp_dir();
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        path.push(format!("soltts-cli-app-{stamp}-{name}"));
        path
    }

    #[tokio::test]
    async fn non_streaming_writes_wav() {
        let path = temp_file("full.wav");
        let mut app = test_app(
            MockEngine {
                samples: vec![0.0, 0.5, -0.5],
                chunks: vec![],
            },
            Some(path.to_string_lossy().to_string()),
            false,
            false,
        );
        app.synthesize_once("你好").await.unwrap();
        let wav = soltts_audio::read_wav(&path).unwrap();
        assert_eq!(wav.format.sample_rate, 32_000);
        assert_eq!(wav.samples, vec![0.0, 0.5, -0.5]);
        let _ = std::fs::remove_file(path);
    }

    #[tokio::test]
    async fn streaming_writes_output_without_playback_backend() {
        let path = temp_file("stream.wav");
        let mut app = test_app(
            MockEngine {
                samples: vec![],
                chunks: vec![vec![0.1, 0.2], vec![0.3]],
            },
            Some(path.to_string_lossy().to_string()),
            true,
            false,
        );
        app.synthesize_once("测试").await.unwrap();
        let wav = soltts_audio::read_wav(&path).unwrap();
        assert_eq!(wav.samples, vec![0.1, 0.2, 0.3]);
        let _ = std::fs::remove_file(path);
    }

    #[tokio::test]
    async fn pcm_output_writes_raw_f32le() {
        let path = temp_file("full.pcm");
        let mut app = test_app(
            MockEngine {
                samples: vec![0.25, -0.25],
                chunks: vec![],
            },
            Some(path.to_string_lossy().to_string()),
            false,
            true,
        );
        app.synthesize_once("hi").await.unwrap();
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(bytes.len(), 8);
        assert_eq!(f32::from_le_bytes(bytes[0..4].try_into().unwrap()), 0.25);
        assert_eq!(f32::from_le_bytes(bytes[4..8].try_into().unwrap()), -0.25);
        let _ = std::fs::remove_file(path);
    }

    #[tokio::test]
    async fn interactive_commands_update_state() {
        let mut app = test_app(
            MockEngine {
                samples: vec![0.0],
                chunks: vec![],
            },
            None,
            false,
            false,
        );
        app.handle_command("/emotion 高兴 0.4").await.unwrap();
        assert_eq!(app.emotion_id.as_deref(), Some("happy"));
        assert_eq!(app.emotion_alpha, Some(0.4));
        app.handle_command("/emotion off").await.unwrap();
        assert_eq!(app.emotion_id, None);
        app.handle_command("/avatar atri").await.unwrap();
        assert_eq!(app.avatar_id, "atri");
        assert_eq!(app.reference_id.as_deref(), Some("default"));
        app.handle_command("/langs zh,en").await.unwrap();
        assert_eq!(app.config.g2p.languages, vec!["zh", "en"]);
        app.handle_command("/priority 2").await.unwrap();
        assert_eq!(app.priority_mode, Some(2));
        app.handle_command("/priority default").await.unwrap();
        assert_eq!(app.priority_mode, None);
        app.handle_command("/stream").await.unwrap();
        assert!(app.streaming);
    }
}
