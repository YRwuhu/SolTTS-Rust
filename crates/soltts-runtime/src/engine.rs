//! V1 TTS engine implementing [`soltts_contract::TtsEngine`].
//!
//! Port of `SolTTS.Core/Core/TtsEngineV1.cs` on top of [`crate::inference`].
//!
//! # Responsibilities
//!
//! * Model + frontend loading from `soltts_contract::ResourcePaths`.
//! * Reference-audio preprocessing: WAV read at 16 kHz and 32 kHz, HuBERT SSL
//!   features, speaker embedding, emotion τ injection, prompt embeddings
//!   (`ge`/`ge_advanced`), reference text G2P and BERT features.
//! * Reference cache and fast emotion-only switching with a per-reference
//!   prompt cache keyed by `(canonical emotion, effective alpha)` and cleared
//!   at 32 entries.
//! * Emotion resolution/validation, default alpha calibration via manifest
//!   `default_alpha_multiplier`, optional prosody speed presets.
//! * Non-streaming synthesis: sentence splitting, frontend preprocessing,
//!   per-sentence T2S + vocoder in order, concatenated audio and token count.
//! * Streaming synthesis: token-chunk emission with exponential vocoder
//!   retrigger threshold, audio watermark preserved across retries, final
//!   6400-sample (200 ms @ 32 kHz) silent tail padding, cancellation and
//!   bounded backpressure through a bounded channel.

use std::cell::Cell;
use std::collections::HashMap;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use futures_core::Stream;
use soltts_contract::{
    parse_emotion_blend, recommended_speed_factor, AudioChunk, AudioFormat, AudioStream, Avatar,
    CancellationToken, Config, EmotionInfo, ResourcePaths, StreamControl, TtsEngine, TtsError,
    TtsOptions, TtsResult, MAX_EMOTION_ALPHA,
};
use soltts_frontend::g2p::G2pResult;
use tokio::sync::mpsc;

use crate::emotion::EmotionDirectionController;
use crate::frontend_adapter::{self, BertModelAdapter, Frontend};
use crate::inference::{self, V1Models};
use crate::ort_runtime::OrtRuntimeConfig;

/// Default cap on cached emotion prompt pairs per reference.
const EMOTION_PROMPT_CACHE_CAP: usize = 32;
/// Silent tail appended to the final streaming chunk (200 ms @ 32 kHz).
const FINAL_TAIL_PADDING_SAMPLES: usize = 6400;
/// Minimum retrigger growth factor fallback when the configured value is not
/// greater than 1.05 (port of the legacy streaming callback).
const RETRIGGER_FALLBACK_FACTOR: f32 = 1.5;
/// Bounded in-memory result cache for repeated identical non-streaming text.
const RESULT_CACHE_CAP: usize = 16;

fn synthesis_cache_key(text: &str, options: &TtsOptions) -> String {
    format!(
        "{text}\u{1f}{:?}\u{1f}{:?}\u{1f}{:?}\u{1f}{:?}\u{1f}{:?}\u{1f}{:?}\u{1f}{:?}\u{1f}{:?}\u{1f}{:?}\u{1f}{:?}\u{1f}{:?}\u{1f}{:?}\u{1f}{:?}\u{1f}{:?}",
        options.speed,
        options.noise_scale,
        options.temperature,
        options.top_k,
        options.streaming_chunk_size,
        options.vocoder_retrigger_factor,
        options.avatar_id,
        options.reference_id,
        options.emotion_id,
        options.emotion_alpha,
        options.g2p_priority_mode,
        options.languages,
        options.max_retries,
        options.debug_mode,
    )
}

fn alpha_key(alpha: f32) -> u32 {
    if alpha == 0.0 {
        0f32.to_bits()
    } else {
        alpha.to_bits()
    }
}

/// Cached per-reference preprocessing results used by the emotion-only fast
/// path. The heavy arrays (SSL content, reference phones/BERT) live in
/// [`PreparedState`]; this cache holds the base speaker embedding, 32 kHz
/// reference audio, and the prompt-embedding cache keyed by
/// `(canonical emotion, effective alpha)`.
struct ReferenceCache {
    ref_audio_32k: Vec<f32>,
    sv_emb_base: Vec<f32>,
    prompt_cache: HashMap<(String, u32), (Vec<f32>, Vec<f32>)>,
    valid: bool,
}

/// Resolved emotion request context for a single synthesis call.
#[derive(Debug, Clone)]
struct EmotionResolution {
    canonical: Option<String>,
    tau: Option<Vec<f32>>,
    /// Default alpha multiplier from the manifest (caller applies alpha logic).
    multiplier: f32,
}

/// Mutable reference/emotion selection state.
#[derive(Default)]
struct PreparedState {
    ref_cache: Option<ReferenceCache>,
    current_avatar_id: Option<String>,
    current_reference_id: Option<String>,
    current_emotion_id: Option<String>,
    current_emotion_alpha: f32,
    ref_audio_32k: Vec<f32>,
    ref_phone_ids: Vec<i64>,
    ref_bert_flat: Vec<f32>,
    ssl_content: Vec<f32>,
    ge: Vec<f32>,
    ge_advanced: Vec<f32>,
}

/// Snapshot of the reference-side inputs for one synthesis call.
#[derive(Clone)]
struct SynthesisContext {
    ref_audio_32k: Vec<f32>,
    ref_phone_ids: Vec<i64>,
    ref_bert_flat: Vec<f32>,
    ssl_content: Vec<f32>,
    ge: Vec<f32>,
    ge_advanced: Vec<f32>,
    effective_speed: f32,
}

/// V1 TTS engine (GPT-SoVITS v2ProPlus V1).
pub struct V1TtsEngine {
    state: Mutex<Option<Arc<LoadedEngine>>>,
    loaded: AtomicBool,
    ort_config: Option<OrtRuntimeConfig>,
}

struct LoadedEngine {
    config: Config,
    paths: ResourcePaths,
    emotion_vector_path: PathBuf,
    models: Arc<V1Models>,
    frontend: Frontend,
    emotion: Option<EmotionDirectionController>,
    state: Mutex<PreparedState>,
    result_cache: Mutex<HashMap<String, TtsResult>>,
    diagnostics: Vec<String>,
}

impl std::fmt::Debug for LoadedEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LoadedEngine")
            .field("config", &self.config)
            .field("diagnostics", &self.diagnostics)
            .finish_non_exhaustive()
    }
}

impl V1TtsEngine {
    /// Create an unloaded V1 engine.
    pub fn new() -> Self {
        Self {
            state: Mutex::new(None),
            loaded: AtomicBool::new(false),
            ort_config: None,
        }
    }

    /// Override ONNX Runtime loading settings (dylib path, ggml library, log
    /// level, DirectML toggle). Call before [`TtsEngine::load`].
    pub fn with_ort_config(mut self, ort_cfg: OrtRuntimeConfig) -> Self {
        self.ort_config = Some(ort_cfg);
        self
    }

    /// Diagnostics captured during the most recent successful load.
    pub fn load_diagnostics(&self) -> Vec<String> {
        self.state
            .lock()
            .ok()
            .and_then(|g| g.as_ref().map(|e| e.diagnostics.clone()))
            .unwrap_or_default()
    }

    fn engine(&self) -> Result<Arc<LoadedEngine>, TtsError> {
        let guard = self
            .state
            .lock()
            .map_err(|_| TtsError::inference("engine state lock poisoned"))?;
        guard
            .clone()
            .ok_or_else(|| TtsError::config("V1 TTS engine is not loaded; call load() first"))
    }
}

impl Default for V1TtsEngine {
    fn default() -> Self {
        Self::new()
    }
}

/// Resolve the reference text language tag: explicit `Language`, else
/// Japanese kana hints, else the language detector (Japanese only).
fn resolve_reference_language(reference: &soltts_contract::ReferenceAudio) -> Option<String> {
    match reference
        .language
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(lang) => Some(lang.to_string()),
        None => frontend_adapter::infer_reference_language(&reference.text),
    }
}

fn compute_base_dir(config: &Config) -> PathBuf {
    if config.resources_dir.is_absolute() {
        return PathBuf::new();
    }
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    if cwd.join(&config.resources_dir).exists() {
        return cwd;
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            if dir.join(&config.resources_dir).exists() {
                return dir.to_path_buf();
            }
        }
    }
    cwd
}

fn default_prompt_embeddings() -> (Vec<f32>, Vec<f32>) {
    (vec![0.0f32; 1024], vec![0.0f32; 512])
}

impl LoadedEngine {
    fn debug_log(&self, message: &str) {
        if self.config.debug_mode {
            eprintln!("[soltts-runtime] {message}");
        }
    }

    /// Resolve and validate an emotion expression. Returns `canonical=None` for
    /// blank/baseline input. Unknown labels and unusable directions are errors.
    fn resolve_emotion_request(
        &self,
        emotion_id: Option<&str>,
    ) -> Result<EmotionResolution, TtsError> {
        let Some(emotion_id) = emotion_id.map(str::trim).filter(|s| !s.is_empty()) else {
            return Ok(EmotionResolution {
                canonical: None,
                tau: None,
                multiplier: 1.0,
            });
        };
        let Some(emotion) = self.emotion.as_ref().filter(|e| e.is_loaded()) else {
            return Err(TtsError::validation(format!(
                "emotion control is not available: no emotion vectors loaded from '{}'",
                self.emotion_vector_path.display()
            )));
        };
        let resolved = emotion
            .resolve(Some(emotion_id))
            .map_err(TtsError::validation)?;
        let Some(canonical) = resolved.id else {
            return Ok(EmotionResolution {
                canonical: None,
                tau: None,
                multiplier: 1.0,
            });
        };
        let multiplier = emotion.default_alpha_multiplier(Some(&canonical));
        Ok(EmotionResolution {
            canonical: Some(canonical),
            tau: resolved.tau,
            multiplier,
        })
    }

    fn resolve_alpha(&self, emotion_alpha: Option<f32>, multiplier: f32) -> Result<f32, TtsError> {
        let alpha = match emotion_alpha {
            Some(a) => a,
            None => MAX_EMOTION_ALPHA.min(self.config.emotion_alpha * multiplier),
        };
        if !alpha.is_finite() {
            return Err(TtsError::validation(
                "emotion alpha must be a finite number",
            ));
        }
        if alpha < 0.0 {
            return Err(TtsError::validation("emotion alpha must be >= 0"));
        }
        if alpha > MAX_EMOTION_ALPHA {
            return Err(TtsError::validation(format!(
                "emotion alpha {alpha} exceeds the supported maximum {MAX_EMOTION_ALPHA}"
            )));
        }
        Ok(alpha)
    }

    fn resolve_effective_speed(
        &self,
        requested_speed: f32,
        current_emotion_id: Option<&str>,
        current_alpha: f32,
    ) -> f32 {
        if !self.config.use_emotion_prosody_presets || current_alpha <= 0.0 {
            return requested_speed;
        }
        let Some(id) = current_emotion_id else {
            return requested_speed;
        };
        let Ok(parsed) = parse_emotion_blend(id) else {
            return requested_speed;
        };
        if parsed.components.is_empty() {
            return requested_speed;
        }
        let mut weight_sum = 0.0f32;
        let mut factor_sum = 0.0f32;
        for comp in &parsed.components {
            weight_sum += comp.weight;
            factor_sum += comp.weight * recommended_speed_factor(&comp.id);
        }
        if weight_sum <= 0.0 {
            return requested_speed;
        }
        let target_factor = factor_sum / weight_sum;
        let scale = (current_alpha / 0.3).clamp(0.0, 1.2);
        let effective_factor = 1.0 + (target_factor - 1.0) * scale;
        (requested_speed * effective_factor).clamp(0.5, 2.0)
    }

    fn emotion_catalog(&self) -> Option<Vec<EmotionInfo>> {
        if !self.config.use_emotion_control {
            return None;
        }
        Some(match &self.emotion {
            Some(e) => e.catalog(),
            None => EmotionDirectionController::default().catalog(),
        })
    }

    /// Prepare the reference-side state (port of `PrepareReference`).
    ///
    /// Returns `Ok(false)` when the configuration has no avatar or no
    /// reference (logged warning, matching the legacy behavior); missing audio
    /// files and model failures are errors.
    fn prepare_reference(
        &self,
        avatar_id: Option<&str>,
        reference_id: Option<&str>,
        emotion_id: Option<&str>,
        emotion_alpha: Option<f32>,
        state: &mut PreparedState,
    ) -> Result<bool, TtsError> {
        let avatar_id = avatar_id
            .filter(|s| !s.is_empty())
            .unwrap_or(&self.config.default_avatar_id);
        let Some(avatar) = self.config.avatars.iter().find(|a| a.id == avatar_id) else {
            eprintln!(
                "[soltts-runtime] Warning: no reference audio configured for voice '{avatar_id}'. Add an entry under Avatars."
            );
            return Ok(false);
        };
        let Some(reference) = avatar.reference(reference_id) else {
            eprintln!(
                "[soltts-runtime] Warning: reference audio '{}' not found for voice '{avatar_id}'.",
                reference_id.unwrap_or("default")
            );
            return Ok(false);
        };
        let ref_path = reference.resolve_audio_path(&self.paths.avatars_dir, avatar_id);
        let ref_text = reference.text.clone();
        let resolved_ref_id = if reference.id.is_empty() {
            "default".to_string()
        } else {
            reference.id.clone()
        };
        let ref_language = resolve_reference_language(reference);

        if ref_path.as_os_str().is_empty() || !ref_path.is_file() {
            return Err(TtsError::resource_missing(
                format!(
                    "Reference audio file not found: {}. Check the Avatars configuration in config.json.",
                    ref_path.display()
                ),
                Some(ref_path),
            ));
        }

        let ref_audio_16k = crate::audio::read_wav(&ref_path, 16_000)?;
        let ref_audio_32k = crate::audio::read_wav(&ref_path, 32_000)?;
        let ssl_content = self
            .models
            .hubert_content(&ref_audio_16k)
            .map_err(|_| {
                TtsError::inference(
                    "Failed to extract SSL features from the reference audio. Ensure the hubert model files are complete and the audio is readable.",
                )
            })?;
        let sv_emb_base = self.models.speaker_embedding(&ref_audio_16k)?;

        // Emotion injection into speaker embedding space.
        let mut sv_emb = sv_emb_base.clone();
        let mut canonical_emotion: Option<String> = None;
        let mut effective_alpha = 0.0f32;
        if let Some(emotion_id) = emotion_id.map(str::trim).filter(|s| !s.is_empty()) {
            let resolved = self.resolve_emotion_request(Some(emotion_id))?;
            if let (Some(canonical), Some(tau)) = (resolved.canonical, resolved.tau) {
                if tau.len() != sv_emb_base.len() {
                    return Err(TtsError::validation(format!(
                        "Emotion '{canonical}' has τ dimension {} but the speaker embedding is {}-dimensional.",
                        tau.len(),
                        sv_emb_base.len()
                    )));
                }
                let alpha = self.resolve_alpha(emotion_alpha, resolved.multiplier)?;
                if alpha > 0.0 {
                    sv_emb = EmotionDirectionController::apply(&sv_emb_base, &tau, alpha)
                        .map_err(TtsError::validation)?;
                    canonical_emotion = Some(canonical);
                    effective_alpha = alpha;
                }
            }
        }

        let (ge, ge_advanced) = if self.models.prompt_encoder.is_some() {
            self.models.prompt_embedding(&ref_audio_32k, &sv_emb)?
        } else {
            default_prompt_embeddings()
        };

        let ref_result = frontend_adapter::process_reference_text(
            &self.frontend,
            &ref_text,
            ref_language.as_deref(),
        )?;
        let ref_phone_ids = ref_result.phone_ids.clone();
        if ref_phone_ids.is_empty() {
            return Err(TtsError::inference(
                "Failed to process reference audio text (G2P failure). Check the RefText configuration.",
            ));
        }
        let ref_bert_flat = if self.frontend.bert.is_some() {
            frontend_adapter::extract_mixed_bert(&self.frontend, &ref_result)?
        } else {
            vec![0.0f32; ref_phone_ids.len() * frontend_adapter::BERT_HIDDEN]
        };
        if ssl_content.is_empty() {
            return Err(TtsError::inference(
                "Failed to extract SSL features from the reference audio. Ensure the hubert model files are complete and the audio is readable.",
            ));
        }

        let mut prompt_cache = HashMap::new();
        prompt_cache.insert(
            (
                canonical_emotion.clone().unwrap_or_default(),
                alpha_key(effective_alpha),
            ),
            (ge.clone(), ge_advanced.clone()),
        );
        let cache = ReferenceCache {
            ref_audio_32k: ref_audio_32k.clone(),
            sv_emb_base,
            prompt_cache,
            valid: true,
        };

        state.current_avatar_id = Some(avatar_id.to_string());
        state.current_reference_id = Some(resolved_ref_id);
        state.current_emotion_id = canonical_emotion;
        state.current_emotion_alpha = effective_alpha;
        state.ref_audio_32k = ref_audio_32k;
        state.ref_phone_ids = ref_phone_ids;
        state.ref_bert_flat = ref_bert_flat;
        state.ssl_content = ssl_content;
        state.ge = ge;
        state.ge_advanced = ge_advanced;
        state.ref_cache = Some(cache);
        Ok(true)
    }

    /// Fast path when only emotion / alpha changed (port of
    /// `ApplyEmotionOnly`). Uses the per-reference prompt cache and clears it
    /// at 32 entries.
    fn apply_emotion_only(
        &self,
        state: &mut PreparedState,
        emotion_id: Option<&str>,
        emotion_alpha: Option<f32>,
    ) -> Result<(), TtsError> {
        let resolved = self.resolve_emotion_request(emotion_id)?;
        let (canonical, tau, effective_alpha) = match (resolved.canonical, resolved.tau) {
            (Some(canonical), Some(tau)) => {
                let alpha = self.resolve_alpha(emotion_alpha, resolved.multiplier)?;
                if alpha > 0.0 {
                    (Some(canonical), Some(tau), alpha)
                } else {
                    (None, None, 0.0)
                }
            }
            _ => (None, None, 0.0),
        };
        let cache_emotion = canonical.clone().unwrap_or_default();
        let key = (cache_emotion.clone(), alpha_key(effective_alpha));
        if let Some(cache) = state.ref_cache.as_ref() {
            if let Some((ge, ge_advanced)) = cache.prompt_cache.get(&key).cloned() {
                state.ge = ge;
                state.ge_advanced = ge_advanced;
                state.current_emotion_id = canonical;
                state.current_emotion_alpha = effective_alpha;
                return Ok(());
            }
        }

        let Some(cache) = state.ref_cache.as_ref() else {
            return Ok(());
        };
        let base_emb = cache.sv_emb_base.clone();
        let ref_audio = cache.ref_audio_32k.clone();
        let sv_emb = if effective_alpha > 0.0 {
            let tau = tau.ok_or_else(|| TtsError::inference("emotion tau missing"))?;
            if tau.len() != base_emb.len() {
                return Err(TtsError::validation(format!(
                    "Emotion '{}' has τ dimension {} but the speaker embedding is {}-dimensional.",
                    canonical.as_deref().unwrap_or(""),
                    tau.len(),
                    base_emb.len()
                )));
            }
            self.debug_log(&format!(
                "[Emotion] Injected {canonical_emotion}: α={effective_alpha:.3} (lightweight recompute)",
                canonical_emotion = cache_emotion
            ));
            EmotionDirectionController::apply(&base_emb, &tau, effective_alpha)
                .map_err(TtsError::validation)?
        } else {
            base_emb
        };
        let (ge, ge_advanced) = if self.models.prompt_encoder.is_some() {
            self.models.prompt_embedding(&ref_audio, &sv_emb)?
        } else {
            default_prompt_embeddings()
        };
        state.ge = ge.clone();
        state.ge_advanced = ge_advanced.clone();
        state.current_emotion_id = canonical;
        state.current_emotion_alpha = effective_alpha;
        if let Some(cache) = state.ref_cache.as_mut() {
            if cache.prompt_cache.len() >= EMOTION_PROMPT_CACHE_CAP {
                cache.prompt_cache.clear();
            }
            cache.prompt_cache.insert(key, (ge, ge_advanced));
        }
        Ok(())
    }

    /// Ensure the requested avatar/reference/emotion is prepared (port of
    /// `EnsureReferenceLoaded`). Unknown voice ids log a warning and keep the
    /// current voice, matching the legacy behavior.
    fn ensure_reference_loaded(
        &self,
        state: &mut PreparedState,
        avatar_id: Option<&str>,
        reference_id: Option<&str>,
        emotion_id: Option<&str>,
        emotion_alpha: Option<f32>,
    ) -> Result<(), TtsError> {
        let avatar_id = avatar_id
            .filter(|s| !s.is_empty())
            .unwrap_or(&self.config.default_avatar_id);

        // Resolve emotion first so unknown/unusable labels fail loudly.
        let resolved = self.resolve_emotion_request(emotion_id)?;
        let mut effective_emotion: Option<String> = None;
        let mut effective_alpha = 0.0f32;
        if let (Some(canonical), Some(_tau)) = (resolved.canonical.clone(), resolved.tau) {
            let alpha = self.resolve_alpha(emotion_alpha, resolved.multiplier)?;
            if alpha > 0.0 {
                effective_emotion = Some(canonical);
                effective_alpha = alpha;
            }
        }

        let Some(avatar) = self.config.avatars.iter().find(|a| a.id == avatar_id) else {
            eprintln!(
                "[soltts-runtime] Warning: voice '{avatar_id}' not found, keeping the current voice."
            );
            if state.ref_cache.is_none() {
                return Err(TtsError::validation(format!(
                    "voice '{avatar_id}' not found in configuration"
                )));
            }
            return Ok(());
        };
        let effective_ref_id = avatar
            .reference(reference_id)
            .map(|r| {
                if r.id.is_empty() {
                    "default".to_string()
                } else {
                    r.id.clone()
                }
            })
            .unwrap_or_else(|| "default".to_string());

        let same_emotion = match (&effective_emotion, &state.current_emotion_id) {
            (Some(a), Some(b)) => {
                a.eq_ignore_ascii_case(b) && effective_alpha == state.current_emotion_alpha
            }
            (None, None) => true,
            (None, Some(_)) => state.current_emotion_alpha == 0.0,
            (Some(_), None) => false,
        };
        let same_avatar_ref = state.current_avatar_id.as_deref() == Some(avatar_id)
            && state.current_reference_id.as_deref() == Some(effective_ref_id.as_str());

        if same_avatar_ref && same_emotion && state.ref_cache.is_some() {
            return Ok(());
        }

        if same_avatar_ref && state.ref_cache.as_ref().map(|c| c.valid).unwrap_or(false) {
            self.debug_log(&format!(
                "Switching emotion: {avatar_id}/{effective_ref_id} -> {}",
                effective_emotion.as_deref().unwrap_or("neutral")
            ));
            self.apply_emotion_only(
                state,
                effective_emotion.as_deref(),
                if effective_alpha > 0.0 {
                    Some(effective_alpha)
                } else {
                    None
                },
            )?;
            state.current_emotion_id = effective_emotion;
            state.current_emotion_alpha = effective_alpha;
            return Ok(());
        }

        self.debug_log(&format!(
            "Switching {}: {avatar_id}/{effective_ref_id}",
            if !same_emotion {
                "emotion/voice"
            } else {
                "voice"
            }
        ));
        let prepared = self.prepare_reference(
            Some(avatar_id),
            reference_id,
            effective_emotion.as_deref(),
            if effective_alpha > 0.0 {
                Some(effective_alpha)
            } else {
                None
            },
            state,
        )?;
        if prepared {
            state.current_avatar_id = Some(avatar_id.to_string());
            state.current_reference_id = Some(effective_ref_id);
            state.current_emotion_id = effective_emotion;
            state.current_emotion_alpha = effective_alpha;
        }
        Ok(())
    }

    fn apply_inference_defaults(&self, options: &TtsOptions) -> TtsOptions {
        let mut merged = options.clone();
        if merged.max_retries.is_none() {
            merged.max_retries = Some(self.config.inference.max_retries);
        }
        if merged.min_token_multiplier_chinese.is_none() {
            merged.min_token_multiplier_chinese =
                Some(self.config.inference.min_token_multiplier_chinese);
        }
        if merged.min_token_multiplier_japanese.is_none() {
            merged.min_token_multiplier_japanese =
                Some(self.config.inference.min_token_multiplier_japanese);
        }
        if merged.min_token_multiplier_english.is_none() {
            merged.min_token_multiplier_english =
                Some(self.config.inference.min_token_multiplier_english);
        }
        if merged.min_token_multiplier_other.is_none() {
            merged.min_token_multiplier_other =
                Some(self.config.inference.min_token_multiplier_other);
        }
        if merged.g2p_priority_mode.is_none() {
            merged.g2p_priority_mode = Some(self.config.g2p.priority_mode);
        }
        if merged.languages.is_none() {
            merged.languages = Some(self.config.g2p.languages.clone());
        }
        merged
    }

    fn process_frontend(
        &self,
        text: &str,
        options: &TtsOptions,
        global_lang_hint: Option<&str>,
    ) -> Result<(G2pResult, Vec<f32>), TtsError> {
        frontend_adapter::process_frontend(
            &self.frontend,
            text,
            options.g2p_priority_mode,
            global_lang_hint,
            options.languages.as_deref(),
        )
    }

    fn snapshot_context(
        &self,
        state: &PreparedState,
        options: &TtsOptions,
    ) -> Result<SynthesisContext, TtsError> {
        if state.ref_cache.is_none() {
            return Err(TtsError::resource_missing(
                "reference audio state",
                None::<PathBuf>,
            ));
        }
        let effective_speed = self.resolve_effective_speed(
            options.speed,
            state.current_emotion_id.as_deref(),
            state.current_emotion_alpha,
        );
        Ok(SynthesisContext {
            ref_audio_32k: state.ref_audio_32k.clone(),
            ref_phone_ids: state.ref_phone_ids.clone(),
            ref_bert_flat: state.ref_bert_flat.clone(),
            ssl_content: state.ssl_content.clone(),
            ge: state.ge.clone(),
            ge_advanced: state.ge_advanced.clone(),
            effective_speed,
        })
    }

    /// Full non-streaming synthesis (port of `PredictAsync`).
    fn synthesize_full(&self, text: &str, options: &TtsOptions) -> Result<TtsResult, TtsError> {
        // A short bounded result cache makes repeated WebUI previews and
        // retry-after-network-error requests replay the already synthesized
        // sentence without touching the decoder or vocoder. The key includes
        // every option that can change audio; cache misses fall through to the
        // normal model path and all errors remain model errors.
        let cache_key = synthesis_cache_key(text, options);
        if let Some(cached) = self
            .result_cache
            .lock()
            .ok()
            .and_then(|cache| cache.get(&cache_key).cloned())
        {
            self.debug_log("Synthesis result cache hit.");
            let generation_time_ms = cached.generation_time_ms;
            return Ok(cached.with_cache_provenance(true, generation_time_ms));
        }
        let options = self.apply_inference_defaults(options);
        let ctx = {
            let mut state = self
                .state
                .lock()
                .map_err(|_| TtsError::inference("engine state lock poisoned"))?;
            self.ensure_reference_loaded(
                &mut state,
                options.avatar_id.as_deref(),
                options.reference_id.as_deref(),
                options.emotion_id.as_deref(),
                options.emotion_alpha,
            )?;
            self.snapshot_context(&state, &options)?
        };

        let overall_mode = soltts_frontend::text_norm::detect_mode(text);
        let global_lang_hint = if overall_mode == soltts_frontend::text_norm::LanguageMode::Japanese
        {
            Some("ja".to_string())
        } else {
            None
        };
        let normalized = frontend_adapter::normalize_text(text);
        let sentences = frontend_adapter::split_sentences(&normalized);
        if sentences.is_empty() {
            return Ok(TtsResult::new(Vec::new(), 0));
        }

        let generation_started = Instant::now();

        let mut all_audio: Vec<f32> = Vec::new();
        let mut total_tokens = 0usize;

        for sentence in &sentences {
            let frontend_started = Instant::now();
            let (res, bert_feat) =
                self.process_frontend(sentence, &options, global_lang_hint.as_deref())?;
            let frontend_elapsed = frontend_started.elapsed();
            let t2s_started = Instant::now();
            let pred_semantic = self.models.run_t2s(
                &res.phone_ids,
                &bert_feat,
                &ctx.ref_phone_ids,
                &ctx.ref_bert_flat,
                &ctx.ssl_content,
                res.language_tags.as_deref(),
                &options,
            )?;
            let t2s_elapsed = t2s_started.elapsed();
            if pred_semantic.is_empty() {
                continue;
            }

            let vocoder_started = Instant::now();
            let audio = self.models.run_vocoder(
                &res.phone_ids,
                &pred_semantic,
                &ctx.ref_audio_32k,
                Some(&ctx.ge),
                Some(&ctx.ge_advanced),
                ctx.effective_speed,
            )?;
            let vocoder_elapsed = vocoder_started.elapsed();
            all_audio.extend_from_slice(&audio);
            total_tokens += pred_semantic.len();
            self.debug_log(&format!(
                "Synthesis stage timing: frontend/BERT {:.3}s, T2S {:.3}s, vocoder {:.3}s, {} semantic tokens, {} samples.",
                frontend_elapsed.as_secs_f64(),
                t2s_elapsed.as_secs_f64(),
                vocoder_elapsed.as_secs_f64(),
                pred_semantic.len(),
                audio.len()
            ));
        }
        self.debug_log(&format!(
            "Synthesized {} samples ({} tokens) in {:.2}s",
            all_audio.len(),
            total_tokens,
            generation_started.elapsed().as_secs_f32()
        ));
        let generation_time_ms = generation_started.elapsed().as_secs_f64() * 1000.0;
        let result = TtsResult::new(all_audio, total_tokens as u32)
            .with_cache_provenance(false, generation_time_ms);
        if let Ok(mut cache) = self.result_cache.lock() {
            if cache.len() >= RESULT_CACHE_CAP {
                cache.clear();
            }
            cache.insert(cache_key, result.clone());
        }
        Ok(result)
    }

    /// Streaming producer: runs sentence by sentence, decodes tokens, invokes
    /// the vocoder on retrigger thresholds / final chunks, and emits audio
    /// chunks through the bounded channel.
    fn run_stream_producer(
        &self,
        text: &str,
        options: &TtsOptions,
        tx: &mpsc::Sender<Result<AudioChunk, TtsError>>,
        cancel: &CancellationToken,
    ) -> Result<(), TtsError> {
        let cancelled = || cancel.is_cancelled() || tx.is_closed();
        if cancelled() {
            return Err(TtsError::Cancelled);
        }
        let options = self.apply_inference_defaults(options);
        let ctx = {
            let mut state = self
                .state
                .lock()
                .map_err(|_| TtsError::inference("engine state lock poisoned"))?;
            self.ensure_reference_loaded(
                &mut state,
                options.avatar_id.as_deref(),
                options.reference_id.as_deref(),
                options.emotion_id.as_deref(),
                options.emotion_alpha,
            )?;
            self.snapshot_context(&state, &options)?
        };

        let normalized = frontend_adapter::normalize_text(text);
        let sentences_text = frontend_adapter::split_sentences(&normalized);
        let overall_mode = soltts_frontend::text_norm::detect_mode(&normalized);
        let global_lang_hint = if overall_mode == soltts_frontend::text_norm::LanguageMode::Japanese
        {
            Some("ja".to_string())
        } else {
            None
        };

        for sentence in &sentences_text {
            if cancelled() {
                return Err(TtsError::Cancelled);
            }
            let (res, bert_feat) =
                self.process_frontend(sentence, &options, global_lang_hint.as_deref())?;
            if cancelled() {
                return Err(TtsError::Cancelled);
            }
            self.stream_one_sentence(&res, &bert_feat, &ctx, &options, tx, cancel)?;
        }
        Ok(())
    }

    fn stream_one_sentence(
        &self,
        res: &G2pResult,
        bert_feat: &[f32],
        ctx: &SynthesisContext,
        options: &TtsOptions,
        tx: &mpsc::Sender<Result<AudioChunk, TtsError>>,
        cancel: &CancellationToken,
    ) -> Result<(), TtsError> {
        let chunk_size = options.streaming_chunk_size.max(1) as usize;
        let cancel_check = || cancel.is_cancelled() || tx.is_closed();
        let last_audio_length = Cell::new(0usize);
        let next_vocoder_threshold = Cell::new(chunk_size);
        let retrigger_factor = if options.vocoder_retrigger_factor > 1.05 {
            options.vocoder_retrigger_factor
        } else {
            RETRIGGER_FALLBACK_FACTOR
        };

        let mut on_token_chunk = |tokens: &[i64], is_final: bool| -> Result<(), TtsError> {
            if cancel_check() {
                return Err(TtsError::Cancelled);
            }
            if is_final || tokens.len() >= next_vocoder_threshold.get() {
                let full_audio = self.models.run_vocoder(
                    &res.phone_ids,
                    tokens,
                    &ctx.ref_audio_32k,
                    Some(&ctx.ge),
                    Some(&ctx.ge_advanced),
                    ctx.effective_speed,
                )?;
                let current_total_len = full_audio.len();
                let already = last_audio_length.get();
                let new_samples_to_push = current_total_len.saturating_sub(already);
                if new_samples_to_push > 0 {
                    let tail_padding = if is_final {
                        FINAL_TAIL_PADDING_SAMPLES
                    } else {
                        0
                    };
                    let start = current_total_len - new_samples_to_push;
                    let mut samples = Vec::with_capacity(new_samples_to_push + tail_padding);
                    samples.extend_from_slice(&full_audio[start..current_total_len]);
                    samples.resize(new_samples_to_push + tail_padding, 0.0);
                    last_audio_length.set(current_total_len);
                    send_chunk_blocking(tx, samples, cancel)?;
                }
                let grown = ((next_vocoder_threshold.get() as f32) * retrigger_factor) as usize;
                next_vocoder_threshold.set(grown.max(tokens.len() + chunk_size));
            }
            Ok(())
        };

        let mut on_retry = || {
            // Watermark (`last_audio_length`) is intentionally preserved: audio
            // already sent cannot be recalled, and duplicates from the retry
            // are skipped before pushing.
            next_vocoder_threshold.set(chunk_size);
            self.debug_log("T2S retry triggered, watermark preserved.");
        };

        self.models.run_t2s_streaming_tokens(
            &res.phone_ids,
            bert_feat,
            &ctx.ref_phone_ids,
            &ctx.ref_bert_flat,
            &ctx.ssl_content,
            chunk_size,
            &mut on_token_chunk,
            &mut on_retry,
            res.language_tags.as_deref(),
            options,
            &cancel_check,
        )
    }
}

/// Send one audio chunk through the bounded channel. Waits for capacity while
/// checking cancellation / receiver closure so a slow consumer stalls the
/// producer (backpressure) instead of buffering unboundedly.
fn send_chunk_blocking(
    tx: &mpsc::Sender<Result<AudioChunk, TtsError>>,
    samples: Vec<f32>,
    cancel: &CancellationToken,
) -> Result<(), TtsError> {
    if samples.is_empty() {
        return Ok(());
    }
    let mut pending = Some(Result::Ok(AudioChunk::new(samples)));
    loop {
        if tx.is_closed() || cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        if let Some(item) = pending.take() {
            match tx.try_send(item) {
                Ok(()) => return Ok(()),
                Err(mpsc::error::TrySendError::Full(item)) => {
                    pending = Some(item);
                }
                Err(mpsc::error::TrySendError::Closed(_)) => return Err(TtsError::Cancelled),
            }
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// Final error delivery: wait briefly for channel capacity even if the external
/// cancellation token is set, so consumers polling the stream observe the
/// mandatory final `Err(TtsError::Cancelled)` item.
fn send_terminal_error(tx: &mpsc::Sender<Result<AudioChunk, TtsError>>, err: TtsError) {
    let mut pending = Some(Err(err));
    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        if tx.is_closed() {
            return;
        }
        if let Some(item) = pending.take() {
            match tx.try_send(item) {
                Ok(()) => return,
                Err(mpsc::error::TrySendError::Full(item)) => pending = Some(item),
                Err(mpsc::error::TrySendError::Closed(_)) => return,
            }
        }
        if Instant::now() >= deadline {
            return;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// Pull-based stream owning the bounded receiver and a child cancellation
/// token. Dropping the stream cancels the producer thread.
struct EngineAudioStream {
    rx: mpsc::Receiver<Result<AudioChunk, TtsError>>,
    cancel: CancellationToken,
}

impl Stream for EngineAudioStream {
    type Item = Result<AudioChunk, TtsError>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.rx.poll_recv(cx)
    }
}

impl Drop for EngineAudioStream {
    fn drop(&mut self) {
        self.cancel.cancel();
    }
}

#[async_trait]
impl TtsEngine for V1TtsEngine {
    fn audio_format(&self) -> AudioFormat {
        AudioFormat::DEFAULT
    }

    async fn load(&mut self, config: &Config) -> Result<(), TtsError> {
        if self.loaded.load(Ordering::Acquire) {
            return Err(TtsError::config(
                "V1 TTS engine is already loaded; create a new engine instance to reload",
            ));
        }
        let config_clone = config.clone();
        let ort_cfg = self.ort_config.clone().unwrap_or_default();
        let result = match tokio::runtime::Handle::try_current() {
            Ok(handle) => {
                let join = handle
                    .spawn_blocking(move || load_engine_blocking(config_clone, ort_cfg))
                    .await;
                match join {
                    Ok(res) => res,
                    Err(e) => Err(TtsError::inference(format!("engine load task failed: {e}"))),
                }
            }
            Err(_) => load_engine_blocking(config_clone, ort_cfg),
        };
        let engine = result?;
        {
            let mut guard = self
                .state
                .lock()
                .map_err(|_| TtsError::inference("engine state lock poisoned"))?;
            *guard = Some(Arc::new(engine));
        }
        self.loaded.store(true, Ordering::Release);
        Ok(())
    }

    fn emotion_catalog(&self) -> Option<Vec<EmotionInfo>> {
        match self.state.lock().ok().and_then(|g| g.clone()) {
            Some(engine) => engine.emotion_catalog(),
            None => None,
        }
    }

    fn avatar_catalog(&self) -> Vec<Avatar> {
        self.state
            .lock()
            .ok()
            .and_then(|g| g.as_ref().map(|e| e.config.avatars.clone()))
            .unwrap_or_default()
    }

    async fn synthesize(&self, text: &str, options: &TtsOptions) -> Result<TtsResult, TtsError> {
        if text.trim().is_empty() {
            return Err(TtsError::validation("text must not be empty"));
        }
        options.validate()?;
        let engine = self.engine()?;
        let text = text.to_string();
        let options = options.clone();
        match tokio::runtime::Handle::try_current() {
            Ok(handle) => {
                let join = handle
                    .spawn_blocking(move || engine.synthesize_full(&text, &options))
                    .await;
                match join {
                    Ok(res) => res,
                    Err(e) => Err(TtsError::inference(format!("synthesis task failed: {e}"))),
                }
            }
            Err(_) => engine.synthesize_full(&text, &options),
        }
    }

    fn synthesize_stream<'a>(
        &'a self,
        text: &'a str,
        options: &'a TtsOptions,
        control: StreamControl,
    ) -> Result<AudioStream<'a>, TtsError> {
        if text.trim().is_empty() {
            return Err(TtsError::validation("text must not be empty"));
        }
        options.validate()?;
        let engine = self.engine()?;
        if control.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        let capacity = control.max_buffered_chunks.max(1);
        let (tx, rx) = mpsc::channel::<Result<AudioChunk, TtsError>>(capacity);
        // Child token: canceling it does not cancel the caller's token.
        let child_cancel = control.cancellation.child_token();
        let producer_cancel = child_cancel.clone();
        let text_owned = text.to_string();
        let options_owned = options.clone();

        let spawn_result = std::thread::Builder::new()
            .name("soltts-stream".to_string())
            .spawn(move || {
                let result =
                    engine.run_stream_producer(&text_owned, &options_owned, &tx, &producer_cancel);
                match result {
                    Ok(()) => {}
                    Err(TtsError::Cancelled) => {
                        send_terminal_error(&tx, TtsError::Cancelled);
                    }
                    Err(e) => {
                        if producer_cancel.is_cancelled() || tx.is_closed() {
                            send_terminal_error(&tx, TtsError::Cancelled);
                        } else {
                            send_terminal_error(&tx, e);
                        }
                    }
                }
            });
        if let Err(e) = spawn_result {
            return Err(TtsError::inference(format!(
                "failed to spawn streaming producer thread: {e}"
            )));
        }

        let stream = EngineAudioStream {
            rx,
            cancel: child_cancel,
        };
        Ok(Box::pin(stream))
    }
}

/// Blocking part of [`TtsEngine::load`]: resolve paths, load ONNX models, load
/// frontend resources and prepare the default reference.
fn load_engine_blocking(
    config: Config,
    ort_cfg: OrtRuntimeConfig,
) -> Result<LoadedEngine, TtsError> {
    let base_dir = compute_base_dir(&config);
    let paths = config.resolve_paths(&base_dir);
    let model_dir = paths.v1_tts_dir();
    if !model_dir.is_dir() {
        return Err(TtsError::model_load(
            "v1",
            format!(
                "V1 TTS model directory not found: '{}'. Ensure resources/models_v1/tts exists and contains the selected voice model.",
                model_dir.display()
            ),
        ));
    }

    let mut diagnostics = Vec::new();
    let hubert_path = paths.hubert_path();
    let speaker_path = paths.speaker_encoder_path();
    let bert_path = paths.effective_bert_model_path();
    let outcome = inference::load_v1_models(
        &config,
        &model_dir,
        &hubert_path,
        &speaker_path,
        &bert_path,
        &ort_cfg,
    )?;
    diagnostics.extend(outcome.diagnostics);
    let models = Arc::new(outcome.models);

    // If the vocoder expects prompt embeddings but the prompt encoder is not
    // present, fail early with an explicit resource diagnostic rather than
    // feeding zero prompt embeddings into the vocoder.
    if models.vocoder.uses_ge && models.prompt_encoder.is_none() {
        return Err(TtsError::model_load(
            "prompt_encoder",
            format!(
                "vocoder '{}' requires ge/ge_advanced prompt embeddings but prompt_encoder.onnx is missing from '{}'",
                model_dir.join("vits.onnx").display(),
                model_dir.display()
            ),
        ));
    }

    let bert_session = models.bert.as_ref().map(|bert| {
        Arc::new(BertModelAdapter::new(
            Arc::clone(&models),
            bert.model_path.clone(),
        )) as Arc<dyn soltts_frontend::bert::BertSession>
    });
    let frontend = Frontend::load(&config, &paths, bert_session, &mut diagnostics)?;

    let emotion_vector_path = config.effective_emotion_vector_path(&base_dir);
    let emotion = if config.use_emotion_control {
        let controller = EmotionDirectionController::new(&emotion_vector_path);
        if controller.is_loaded() {
            diagnostics.push(format!(
                "[Emotion] Loaded {} emotion direction vectors (dim={}): {}",
                controller.loaded_ids().len(),
                controller.dim(),
                controller.loaded_ids().join(", ")
            ));
        } else {
            diagnostics.push(format!(
                "[Emotion] Warning: emotion direction vectors not found, emotion control disabled (path={})",
                emotion_vector_path.display()
            ));
        }
        Some(controller)
    } else {
        None
    };

    let engine = LoadedEngine {
        config,
        paths,
        emotion_vector_path,
        models,
        frontend,
        emotion,
        state: Mutex::new(PreparedState::default()),
        result_cache: Mutex::new(HashMap::new()),
        diagnostics,
    };

    // Prepare the default reference; missing avatar/reference is a warning
    // (matches legacy LoadAsync), while missing audio/model failures error.
    {
        let mut state = engine
            .state
            .lock()
            .map_err(|_| TtsError::inference("engine state lock poisoned"))?;
        engine.prepare_reference(None, None, None, None, &mut state)?;
    }
    Ok(engine)
}
