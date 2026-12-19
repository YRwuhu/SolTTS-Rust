//! Output path resolution, WAV/PCM writing, and optional local playback.
//!
//! Playback uses the public [`soltts_audio`] playback abstraction. When the
//! crate is built without the `cpal-backend` feature (or no audio device is
//! available), commands that request playback still write WAV/PCM output and
//! emit a clear diagnostic instead of failing.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use soltts_audio::{
    default_backend_enabled, encode_f32le, encode_samples, open_default_player, AudioPipeline,
    AudioPlayer, PlaybackConfig,
};
use soltts_contract::{AudioFormat, CancellationToken, SampleFormat, TtsError, TtsResultOf};

/// Default output file name matching the legacy CLI:
/// `{avatarId}_{yyyyMMdd_HHmmss}.wav`.
pub fn default_output_file_name(avatar_id: &str, extension: &str) -> String {
    let stamp = chrono::Local::now().format("%Y%m%d_%H%M%S");
    format!("{avatar_id}_{stamp}.{extension}")
}

/// Resolve the effective output path using the legacy rules:
/// 1. An existing directory, a path ending with a separator, or a path with no
///    extension is treated as a directory and gets a timestamped file name.
/// 2. Otherwise it is treated as the exact output file path.
///
/// Relative paths are resolved against the current directory.
pub fn resolve_output_path(requested: Option<&str>, avatar_id: &str, extension: &str) -> PathBuf {
    let Some(raw) = requested.map(str::trim).filter(|s| !s.is_empty()) else {
        return PathBuf::from(default_output_file_name(avatar_id, extension));
    };

    let path = PathBuf::from(raw.trim_matches('"'));
    let text = path.to_string_lossy();
    let is_explicit_dir = path.is_dir() || text.ends_with('/') || text.ends_with('\\');
    let has_extension = path.extension().is_some();

    if is_explicit_dir || !has_extension {
        path.join(default_output_file_name(avatar_id, extension))
    } else {
        path
    }
}

/// Create parent directories for `path` when needed.
pub fn ensure_parent_dir(path: &Path) -> TtsResultOf<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() && !parent.exists() {
            fs::create_dir_all(parent).map_err(|err| TtsError::io_at(parent, err))?;
        }
    }
    Ok(())
}

/// Write mono float samples as an IEEE float32 WAV file, matching the legacy
/// `AudioHelper.SaveWav` behavior.
pub fn write_wav_output(path: &Path, samples: &[f32], format: AudioFormat) -> TtsResultOf<()> {
    ensure_parent_dir(path)?;
    soltts_audio::write_wav(
        path,
        samples,
        AudioFormat::new(format.sample_rate, format.channels, SampleFormat::F32Le),
    )
}

/// Write raw `f32le` PCM to a file (no container header).
pub fn write_pcm_file(path: &Path, samples: &[f32]) -> TtsResultOf<()> {
    ensure_parent_dir(path)?;
    let bytes = encode_f32le(samples)?;
    fs::write(path, bytes).map_err(|err| TtsError::io_at(path, err))
}

/// Write raw `f32le` PCM to stdout.
pub fn write_pcm_stdout(samples: &[f32]) -> TtsResultOf<()> {
    let bytes = encode_f32le(samples)?;
    #[cfg(windows)]
    set_stdout_binary();
    let stdout = std::io::stdout();
    let mut lock = stdout.lock();
    lock.write_all(&bytes).map_err(TtsError::io)?;
    lock.flush().map_err(TtsError::io)?;
    Ok(())
}

#[cfg(windows)]
fn set_stdout_binary() {
    // Set the CRT stdout file descriptor to binary mode so raw PCM bytes are
    // not newline-translated. Errors are ignored: on non-console pipes the
    // default is already binary.
    extern "C" {
        fn _setmode(fd: i32, mode: i32) -> i32;
    }
    const O_BINARY: i32 = 0x8000;
    unsafe {
        let _ = _setmode(1, O_BINARY);
    }
}

/// Result of attempting to open the local playback device.
pub enum PlaybackAttempt {
    /// A device backend was opened.
    Player(Box<dyn AudioPlayer>),
    /// Playback was requested but is unavailable or failed; carries a
    /// user-facing reason. Callers should still write output files.
    Unavailable(String),
}

/// Open the default local playback backend using the configured stream
/// settings. Never fails hard: returns [`PlaybackAttempt::Unavailable`] with a
/// clear diagnostic when the backend or device is missing.
pub fn try_open_player(
    sample_rate: u32,
    buffer_size_bytes: usize,
    prebuffer_chunks: usize,
    exclusive_mode: bool,
) -> PlaybackAttempt {
    if !default_backend_enabled() {
        return PlaybackAttempt::Unavailable(
            "local audio playback backend is not compiled in (rebuild soltts-cli with `--features playback`)"
                .to_string(),
        );
    }
    let config = PlaybackConfig {
        format: AudioFormat::new(sample_rate, 1, SampleFormat::I16Le),
        buffer_size_bytes,
        prebuffer_chunks,
        exclusive_mode,
        low_latency: true,
    };
    match open_default_player(&config) {
        Ok(player) => PlaybackAttempt::Player(player),
        Err(err) => PlaybackAttempt::Unavailable(format!(
            "could not open local audio playback device: {err}"
        )),
    }
}

/// Streaming player combining the shared DSP pipeline (high-pass + crossfade)
/// with the audio crate's device abstraction.
pub struct StreamPlayer {
    player: Box<dyn AudioPlayer>,
    pipeline: AudioPipeline,
    prebuffer_chunks: usize,
    chunks_seen: usize,
    started: bool,
    dropped_chunks: usize,
}

impl StreamPlayer {
    /// Open the local playback backend for streaming chunks.
    pub fn open(
        sample_rate: u32,
        buffer_size_bytes: usize,
        prebuffer_chunks: usize,
        exclusive_mode: bool,
    ) -> Result<Self, String> {
        let player = match try_open_player(
            sample_rate,
            buffer_size_bytes,
            prebuffer_chunks,
            exclusive_mode,
        ) {
            PlaybackAttempt::Player(player) => player,
            PlaybackAttempt::Unavailable(reason) => return Err(reason),
        };
        let pipeline = AudioPipeline::new(sample_rate).map_err(|err| err.to_string())?;
        Ok(Self {
            player,
            pipeline,
            prebuffer_chunks: prebuffer_chunks.max(1),
            chunks_seen: 0,
            started: false,
            dropped_chunks: 0,
        })
    }

    pub fn backend_name(&self) -> &'static str {
        self.player.backend_name()
    }

    pub fn dropped_chunks(&self) -> usize {
        self.dropped_chunks
    }

    /// Process one mono chunk through the DSP pipeline and enqueue it.
    pub fn push_chunk(
        &mut self,
        samples: &[f32],
        is_final: bool,
        cancel: &CancellationToken,
    ) -> TtsResultOf<usize> {
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        if samples.is_empty() {
            return Ok(0);
        }
        let mut work = samples.to_vec();
        let ready = self.pipeline.process_chunk(&mut work, is_final)?;
        if ready == 0 {
            return Ok(0);
        }
        let pcm = encode_samples(&work[..ready], self.player.format().sample_format)?;
        let accepted = self.enqueue_wait(&pcm, cancel)?;
        if accepted == 0 {
            self.dropped_chunks += 1;
        }
        self.chunks_seen += 1;
        if !self.started && (self.chunks_seen >= self.prebuffer_chunks || is_final) {
            self.player.start()?;
            self.started = true;
        }
        Ok(accepted)
    }

    fn enqueue_wait(&mut self, pcm: &[u8], cancel: &CancellationToken) -> TtsResultOf<usize> {
        let deadline = Instant::now() + Duration::from_secs(30);
        while self.player.buffered_bytes() + pcm.len() > self.player.buffer_capacity_bytes() {
            if cancel.is_cancelled() {
                return Err(TtsError::Cancelled);
            }
            if Instant::now() >= deadline {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        self.player.enqueue(pcm)
    }

    /// Flush the crossfade tail with a short faded silence chunk and ensure
    /// playback starts even if fewer than `prebuffer_chunks` arrived.
    pub fn finish(&mut self, cancel: &CancellationToken) -> TtsResultOf<()> {
        let pending_tail = self.pipeline.pending_tail_len();
        if pending_tail > 0 {
            let frames = self.pipeline.crossfade_samples().saturating_add(1).max(1);
            let silence = vec![0.0f32; frames];
            self.push_chunk(&silence, true, cancel)?;
        } else if !self.started && self.chunks_seen > 0 {
            self.player.start()?;
            self.started = true;
        }
        self.pipeline.reset();
        Ok(())
    }

    /// Wait until the device buffer drains, then stop playback.
    pub fn wait_and_stop(&mut self) {
        self.player.wait_drained(Duration::from_secs(30));
        let _ = self.player.stop();
    }

    pub fn stop(&mut self) {
        let _ = self.player.stop();
    }
}

/// Play a complete buffer through the local device (used by non-streaming
/// `--play`). Returns `Ok(true)` when played, `Ok(false)` when playback is
/// unavailable (reason passed to `on_unavailable`).
pub fn play_samples_blocking(
    samples: &[f32],
    sample_rate: u32,
    buffer_size_bytes: usize,
    prebuffer_chunks: usize,
    exclusive_mode: bool,
    cancel: &CancellationToken,
    on_unavailable: &mut dyn FnMut(&str),
) -> TtsResultOf<bool> {
    let mut player = match try_open_player(
        sample_rate,
        buffer_size_bytes,
        prebuffer_chunks,
        exclusive_mode,
    ) {
        PlaybackAttempt::Player(player) => player,
        PlaybackAttempt::Unavailable(reason) => {
            on_unavailable(&reason);
            return Ok(false);
        }
    };
    if samples.is_empty() {
        return Ok(false);
    }
    let pcm = encode_samples(samples, player.format().sample_format)?;
    let max_block = player.buffer_capacity_bytes().max(2);
    let target = (sample_rate as usize).max(2); // ~500 ms PCM16 mono (2 bytes/sample)
    let chunk_bytes = target.min(max_block);
    let chunk_bytes = (chunk_bytes - (chunk_bytes % 2)).max(2);
    let deadline = Instant::now() + Duration::from_secs(30);
    let mut index = 0usize;
    while index < pcm.len() {
        if cancel.is_cancelled() {
            let _ = player.stop();
            return Err(TtsError::Cancelled);
        }
        let end = (index + chunk_bytes).min(pcm.len());
        let block = &pcm[index..end];
        while player.buffered_bytes() + block.len() > player.buffer_capacity_bytes() {
            if cancel.is_cancelled() {
                let _ = player.stop();
                return Err(TtsError::Cancelled);
            }
            if Instant::now() >= deadline {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        if player.enqueue(block)? == 0 {
            if Instant::now() >= deadline {
                let _ = player.stop();
                return Err(TtsError::inference(
                    "playback buffer remained full; audio could not be queued",
                ));
            }
            std::thread::sleep(Duration::from_millis(5));
            continue;
        }
        if !player.is_playing() {
            player.start()?;
        }
        index = end;
    }
    player.wait_drained(Duration::from_secs(30));
    let _ = player.stop();
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_with_extension_is_file() {
        let path = resolve_output_path(Some("out/test.wav"), "atri", "wav");
        assert_eq!(path, PathBuf::from("out/test.wav"));
    }

    #[test]
    fn output_without_extension_is_directory() {
        let path = resolve_output_path(Some("results"), "atri", "wav");
        assert_eq!(path.parent(), Some(Path::new("results")));
        assert!(path
            .file_name()
            .unwrap()
            .to_string_lossy()
            .starts_with("atri_"));
    }

    #[test]
    fn trailing_separator_is_directory() {
        let path = resolve_output_path(Some("out/"), "atri", "wav");
        assert_eq!(path.parent(), Some(Path::new("out")));
    }

    #[test]
    fn default_output_uses_avatar_and_stamp() {
        let path = resolve_output_path(None, "atri", "wav");
        let name = path.file_name().unwrap().to_string_lossy().to_string();
        assert!(name.starts_with("atri_"));
        assert!(name.ends_with(".wav"));
    }

    #[test]
    fn pcm_extension_is_preserved() {
        let path = resolve_output_path(Some("out.pcm"), "atri", "pcm");
        assert_eq!(path, PathBuf::from("out.pcm"));
    }
}
