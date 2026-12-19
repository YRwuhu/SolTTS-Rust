//! Global configuration and derived resource paths.
//!
//! [`Config`] mirrors `config.template.yaml` and `SolTTS.Core/Config/TTSConfig.cs`.
//! File-level serialization uses the same PascalCase keys as the shipped YAML
//! and JSON templates; unknown keys are ignored for forward compatibility.
//!
//! Derived paths (models, dictionaries, avatars, emotion vectors) are exposed
//! through [`ResourcePaths`], obtained with [`Config::resolve_paths`]. Keeping
//! path derivation separate makes the configuration a pure value type and lets
//! callers choose the base directory used to resolve relative `ResourcesDir`
//! values (the .NET host resolves it against the application base directory).

use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::audio::AudioFormat;
use crate::avatar::Avatar;
use crate::emotion::MAX_EMOTION_ALPHA;
use crate::error::TtsError;

/// Default resource directory (relative to the caller-provided base directory).
pub const DEFAULT_RESOURCES_DIR: &str = "./resources";

/// Top-level SolTTS configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "PascalCase")]
pub struct Config {
    /// Root directory containing models, dictionaries, avatars and emotion vectors.
    pub resources_dir: PathBuf,

    /// Default voice id used when a request does not specify one.
    pub default_avatar_id: String,

    /// Configured voices. May be populated from the config file or scanned by a host.
    pub avatars: Vec<Avatar>,

    // --- ONNX Runtime performance and parallelism ---
    /// Intra-op threads. `0` means automatic.
    pub intra_op_num_threads: i32,
    /// Inter-op threads. `1` disables the inter-op pool; `0` lets ORT decide.
    pub inter_op_num_threads: i32,
    /// Graph optimization level: `0` disabled, `1` basic, `2` all.
    pub graph_optimization_level: i32,
    /// Allow ORT operator threads to spin-wait.
    pub intra_op_allow_spinning: bool,
    /// Use ORT parallel execution mode.
    pub parallel_execution: bool,
    /// Maximum sentences decoded in parallel for non-streaming synthesis (`1` = off).
    pub parallel_sentence_degree: i32,

    // --- Hardware acceleration ---
    /// Run the VITS vocoder on the ggml GPU plugin EP, falling back to CPU.
    pub use_vocoder_ggml: bool,
    /// Enable BERT feature caching.
    pub use_bert_cache: bool,
    /// Prefer `roberta_noloop.onnx` when present.
    pub use_bert_no_loop_model: bool,
    /// Run BERT on the ggml plugin EP (experimental).
    pub use_bert_ggml: bool,
    /// Prefer the Loop-fused decoder model when present.
    pub use_stage_decoder_loop_model: bool,
    /// Prefer the QKV-fused decoder model when present.
    pub use_fused_qkv_decoder: bool,
    /// Prefer native-KV-layout decoders when present.
    pub use_native_kv_layout: bool,
    /// Enable CoreML execution provider (macOS).
    #[serde(rename = "UseCoreML")]
    pub use_coreml: bool,
    /// CoreML flags (bitwise OR).
    #[serde(rename = "CoreMLFlags")]
    pub coreml_flags: u32,

    // --- Emotion control ---
    /// Enable the 19-label emotion direction vector injection.
    pub use_emotion_control: bool,
    /// Emotion vector directory, relative to `ResourcesDir` unless absolute.
    pub emotion_vector_path: PathBuf,
    /// Default emotion strength α (`0.0..=1.5`).
    pub emotion_alpha: f32,
    /// Apply the per-emotion speaking-rate preset nudge.
    pub use_emotion_prosody_presets: bool,

    // --- Engine pool ---
    /// Maximum concurrent synthesis requests.
    pub pool_capacity: i32,
    /// Share model sessions between pooled engines where safe.
    pub reuse_memory: bool,

    // --- Synthesis defaults ---
    /// Default speaking rate (`0.5..=2.0`).
    pub speed: f32,
    /// Default noise scale.
    pub noise_scale: f32,
    /// Default sampling temperature.
    pub temperature: f32,
    /// Default top-K sampling.
    pub top_k: i32,
    /// Whether the CLI enables streaming playback by default.
    pub streaming_mode: bool,
    /// Streaming token chunk size.
    pub streaming_chunk_size: i32,
    /// Number of streaming pre-buffer chunks.
    pub streaming_pre_buffer_chunks: i32,
    /// Streaming vocoder retrigger growth factor (`1.2..=4.0`).
    pub vocoder_retrigger_factor: f32,

    // --- Audio backend (CLI local playback) ---
    /// WASAPI exclusive mode (Windows).
    pub wasapi_exclusive_mode: bool,
    /// Playback ring buffer size in bytes.
    pub lock_free_buffer_size: usize,
    /// Use the optional native `sol_audio` Rust library.
    pub use_native_audio: bool,

    /// Verbose engine logging.
    pub debug_mode: bool,

    /// Inference quality-control settings.
    pub inference: InferenceConfig,

    /// G2P settings.
    #[serde(rename = "G2P")]
    pub g2p: G2pConfig,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            resources_dir: PathBuf::from(DEFAULT_RESOURCES_DIR),
            default_avatar_id: "atri".to_string(),
            avatars: Vec::new(),

            intra_op_num_threads: 0,
            inter_op_num_threads: 1,
            graph_optimization_level: 2,
            intra_op_allow_spinning: true,
            parallel_execution: false,
            parallel_sentence_degree: 3,

            use_vocoder_ggml: true,
            use_bert_cache: true,
            use_bert_no_loop_model: false,
            use_bert_ggml: false,
            use_stage_decoder_loop_model: false,
            use_fused_qkv_decoder: false,
            use_native_kv_layout: true,
            use_coreml: false,
            coreml_flags: 2,

            use_emotion_control: true,
            emotion_vector_path: PathBuf::from("emotion_vectors"),
            emotion_alpha: 0.3,
            use_emotion_prosody_presets: false,

            pool_capacity: 1,
            reuse_memory: true,

            speed: 1.0,
            noise_scale: 0.35,
            temperature: 1.0,
            top_k: 15,
            streaming_mode: true,
            streaming_chunk_size: 22,
            streaming_pre_buffer_chunks: 2,
            vocoder_retrigger_factor: 4.0,

            wasapi_exclusive_mode: false,
            lock_free_buffer_size: 2_097_152,
            use_native_audio: false,

            debug_mode: false,

            inference: InferenceConfig::default(),
            g2p: G2pConfig::default(),
        }
    }
}

impl Config {
    /// Load a configuration from a YAML (`.yaml`/`.yml`) or JSON file.
    ///
    /// The format is chosen by file extension; other extensions are parsed as
    /// JSON, matching the .NET loader. Parse and I/O failures are returned as
    /// [`TtsError::Config`] / [`TtsError::Io`] instead of silently falling back
    /// to defaults.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, TtsError> {
        let path = path.as_ref();
        let content = fs::read_to_string(path).map_err(|e| TtsError::io_at(path, e))?;
        let is_yaml = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.eq_ignore_ascii_case("yaml") || e.eq_ignore_ascii_case("yml"))
            .unwrap_or(false);
        if is_yaml {
            Self::from_yaml_str(&content).map_err(|e| {
                TtsError::config(format!("failed to parse YAML '{}': {e}", path.display()))
            })
        } else {
            Self::from_json_str(&content).map_err(|e| {
                TtsError::config(format!("failed to parse JSON '{}': {e}", path.display()))
            })
        }
    }

    /// Parse a configuration from a YAML string.
    pub fn from_yaml_str(yaml: &str) -> Result<Self, TtsError> {
        serde_yaml_ng::from_str(yaml).map_err(|e| TtsError::config(e.to_string()))
    }

    /// Parse a configuration from a JSON string.
    pub fn from_json_str(json: &str) -> Result<Self, TtsError> {
        serde_json::from_str(json).map_err(|e| TtsError::config(e.to_string()))
    }

    /// Serialize to YAML using the PascalCase key names of `config.template.yaml`.
    pub fn to_yaml_string(&self) -> Result<String, TtsError> {
        serde_yaml_ng::to_string(self).map_err(|e| TtsError::config(e.to_string()))
    }

    /// Serialize to pretty-printed JSON.
    pub fn to_json_string(&self) -> Result<String, TtsError> {
        serde_json::to_string_pretty(self).map_err(|e| TtsError::config(e.to_string()))
    }

    /// Save to a file, choosing YAML or JSON by extension.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), TtsError> {
        let path = path.as_ref();
        let is_yaml = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.eq_ignore_ascii_case("yaml") || e.eq_ignore_ascii_case("yml"))
            .unwrap_or(false);
        let content = if is_yaml {
            self.to_yaml_string()?
        } else {
            self.to_json_string()?
        };
        fs::write(path, content).map_err(|e| TtsError::io_at(path, e))
    }

    /// Validate option ranges and enumerations.
    ///
    /// This is opt-in: deserialization does not reject out-of-range values so
    /// hosts can load legacy files and apply their own migration policy.
    pub fn validate(&self) -> Result<(), TtsError> {
        let err = |msg: String| -> Result<(), TtsError> { Err(TtsError::config(msg)) };

        if self.resources_dir.as_os_str().is_empty() {
            return err("ResourcesDir must not be empty".to_string());
        }
        if !(0.5..=2.0).contains(&self.speed) || !self.speed.is_finite() {
            return err(format!("Speed must be in [0.5, 2.0], got {}", self.speed));
        }
        if !self.noise_scale.is_finite() || self.noise_scale < 0.0 {
            return err(format!(
                "NoiseScale must be a finite value >= 0, got {}",
                self.noise_scale
            ));
        }
        if !self.temperature.is_finite() || self.temperature <= 0.0 {
            return err(format!(
                "Temperature must be a finite value > 0, got {}",
                self.temperature
            ));
        }
        if self.top_k <= 0 {
            return err(format!("TopK must be > 0, got {}", self.top_k));
        }
        if !self.emotion_alpha.is_finite()
            || self.emotion_alpha < 0.0
            || self.emotion_alpha > MAX_EMOTION_ALPHA
        {
            return err(format!(
                "EmotionAlpha must be in [0, {MAX_EMOTION_ALPHA}], got {}",
                self.emotion_alpha
            ));
        }
        if self.streaming_chunk_size <= 0 {
            return err(format!(
                "StreamingChunkSize must be > 0, got {}",
                self.streaming_chunk_size
            ));
        }
        if self.streaming_pre_buffer_chunks < 0 {
            return err(format!(
                "StreamingPreBufferChunks must be >= 0, got {}",
                self.streaming_pre_buffer_chunks
            ));
        }
        if !self.vocoder_retrigger_factor.is_finite()
            || !(1.2..=4.0).contains(&self.vocoder_retrigger_factor)
        {
            return err(format!(
                "VocoderRetriggerFactor must be in [1.2, 4.0], got {}",
                self.vocoder_retrigger_factor
            ));
        }
        if self.pool_capacity < 1 {
            return err(format!(
                "PoolCapacity must be >= 1, got {}",
                self.pool_capacity
            ));
        }
        if self.parallel_sentence_degree < 1 {
            return err(format!(
                "ParallelSentenceDegree must be >= 1, got {}",
                self.parallel_sentence_degree
            ));
        }
        if self.intra_op_num_threads < 0 || self.inter_op_num_threads < 0 {
            return err(format!(
                "ONNX Runtime thread counts must be >= 0, got IntraOpNumThreads={}, InterOpNumThreads={}",
                self.intra_op_num_threads, self.inter_op_num_threads
            ));
        }
        if !(0..=2).contains(&self.graph_optimization_level) {
            return err(format!(
                "GraphOptimizationLevel must be 0, 1 or 2, got {}",
                self.graph_optimization_level
            ));
        }
        if !(0..=2).contains(&self.g2p.priority_mode) {
            return err(format!(
                "G2P.PriorityMode must be 0, 1 or 2, got {}",
                self.g2p.priority_mode
            ));
        }
        if self.g2p.languages.is_empty() || self.g2p.languages.len() > 2 {
            return err(format!(
                "G2P.Languages must contain one or two languages, got {:?}",
                self.g2p.languages
            ));
        }
        for lang in &self.g2p.languages {
            let valid = matches!(lang.to_ascii_lowercase().as_str(), "zh" | "en" | "ja");
            if !valid {
                return err(format!(
                    "G2P.Languages contains unsupported language '{lang}' (expected zh/en/ja)"
                ));
            }
        }
        Ok(())
    }

    /// Resolve derived filesystem paths relative to `base_dir`.
    ///
    /// If `ResourcesDir` is relative it is joined onto `base_dir`, matching the
    /// .NET behavior of resolving against the application base directory.
    pub fn resolve_paths(&self, base_dir: &Path) -> ResourcePaths {
        let resources_dir = if self.resources_dir.is_absolute() {
            self.resources_dir.clone()
        } else {
            base_dir.join(&self.resources_dir)
        };
        ResourcePaths::new(self, resources_dir)
    }

    /// The configured default avatar, falling back to the first configured
    /// avatar when `default_avatar_id` is not found.
    pub fn default_avatar(&self) -> Option<&Avatar> {
        self.avatars
            .iter()
            .find(|a| a.id == self.default_avatar_id)
            .or_else(|| self.avatars.first())
    }

    /// Look up an avatar by id.
    pub fn avatar(&self, avatar_id: &str) -> Option<&Avatar> {
        self.avatars.iter().find(|a| a.id == avatar_id)
    }

    /// The default output format (32 kHz mono f32le).
    pub const fn output_audio_format(&self) -> AudioFormat {
        AudioFormat::DEFAULT
    }
}

/// Inference quality-control settings (`Inference` section).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "PascalCase")]
pub struct InferenceConfig {
    /// Maximum retries after a failed sentence.
    pub max_retries: i32,
    /// Minimum token multiplier for Chinese.
    pub min_token_multiplier_chinese: f32,
    /// Minimum token multiplier for Japanese.
    pub min_token_multiplier_japanese: f32,
    /// Minimum token multiplier for English.
    pub min_token_multiplier_english: f32,
    /// Minimum token multiplier for punctuation/other.
    pub min_token_multiplier_other: f32,
}

impl Default for InferenceConfig {
    fn default() -> Self {
        Self {
            max_retries: 3,
            min_token_multiplier_chinese: 2.0,
            min_token_multiplier_japanese: 1.7,
            min_token_multiplier_english: 1.3,
            min_token_multiplier_other: 0.5,
        }
    }
}

/// G2P settings (`G2P` section).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "PascalCase")]
pub struct G2pConfig {
    /// Custom dictionary filename under `ResourcesDir/shared`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub custom_dict_path: Option<String>,
    /// English G2P priority: `0` dictionary first, `1` dictionary only, `2` model first.
    pub priority_mode: i32,
    /// Allowed languages (one or two of `zh`, `en`, `ja`).
    pub languages: Vec<String>,
}

impl Default for G2pConfig {
    fn default() -> Self {
        Self {
            custom_dict_path: Some("custom_dict.txt".to_string()),
            priority_mode: 0,
            languages: vec!["zh".to_string(), "ja".to_string()],
        }
    }
}

/// Derived resource paths for a [`Config`].
///
/// The layout mirrors `TTSConfig` in `SolTTS.Core/Config/TTSConfig.cs`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResourcePaths {
    pub resources_dir: PathBuf,
    pub shared_dir: PathBuf,
    pub dictionaries_dir: PathBuf,
    pub v1_extra_dir: PathBuf,
    pub models_v1_base_dir: PathBuf,
    pub avatars_dir: PathBuf,
    pub default_avatar_id: String,
    pub g2p_dir: PathBuf,
    pub g2p_dicts_dir: PathBuf,
    pub g2p_models_dir: PathBuf,
    pub emotion_vector_path: PathBuf,
    pub use_bert_no_loop_model: bool,
}

impl ResourcePaths {
    fn new(config: &Config, resources_dir: PathBuf) -> Self {
        let shared_dir = resources_dir.join("shared");
        let g2p_dir = shared_dir.join("g2p");
        let emotion_vector_path = if config.emotion_vector_path.is_absolute() {
            config.emotion_vector_path.clone()
        } else {
            resources_dir.join(&config.emotion_vector_path)
        };
        Self {
            shared_dir: shared_dir.clone(),
            dictionaries_dir: shared_dir.join("dictionaries"),
            v1_extra_dir: shared_dir.join("v1_extra"),
            models_v1_base_dir: resources_dir.join("models_v1"),
            avatars_dir: resources_dir.join("avatars"),
            default_avatar_id: config.default_avatar_id.clone(),
            g2p_dicts_dir: g2p_dir.join("dicts"),
            g2p_models_dir: g2p_dir.join("models"),
            g2p_dir,
            emotion_vector_path,
            use_bert_no_loop_model: config.use_bert_no_loop_model,
            resources_dir,
        }
    }

    /// `ResourcesDir/models_v1/{avatar_id}`.
    pub fn models_v1_dir_for(&self, avatar_id: &str) -> PathBuf {
        self.models_v1_base_dir.join(avatar_id)
    }

    /// Model directory for the configured default avatar.
    pub fn models_v1_dir(&self) -> PathBuf {
        self.models_v1_dir_for(&self.default_avatar_id)
    }

    /// V1 voice-specific VITS model directory.
    pub fn v1_tts_dir(&self) -> PathBuf {
        self.models_v1_dir()
    }

    /// `ResourcesDir/shared/v1_extra/hubert/chinese-hubert-base_full.onnx`.
    pub fn hubert_path(&self) -> PathBuf {
        self.v1_extra_dir
            .join("hubert")
            .join("chinese-hubert-base_full.onnx")
    }

    /// `ResourcesDir/shared/v1_extra/speaker_encoder.onnx`.
    pub fn speaker_encoder_path(&self) -> PathBuf {
        self.v1_extra_dir.join("speaker_encoder.onnx")
    }

    /// `ResourcesDir/shared/v1_extra/bert/roberta.onnx`.
    pub fn bert_model_path(&self) -> PathBuf {
        self.v1_extra_dir.join("bert").join("roberta.onnx")
    }

    /// BERT model actually in use: prefers `roberta_noloop.onnx` when
    /// `UseBertNoLoopModel` is enabled and the file exists.
    pub fn effective_bert_model_path(&self) -> PathBuf {
        let standard = self.bert_model_path();
        if !self.use_bert_no_loop_model {
            return standard;
        }
        let no_loop = self.v1_extra_dir.join("bert").join("roberta_noloop.onnx");
        if no_loop.exists() {
            no_loop
        } else {
            standard
        }
    }

    /// `ResourcesDir/shared/v1_extra/bert/tokenizer/tokenizer.json`.
    pub fn tokenizer_json_path(&self) -> PathBuf {
        self.v1_extra_dir
            .join("bert")
            .join("tokenizer")
            .join("tokenizer.json")
    }

    pub fn cmu_dict(&self) -> PathBuf {
        self.g2p_dicts_dir.join("english").join("cmudict.dict")
    }

    pub fn pinyin_dict(&self) -> PathBuf {
        self.g2p_dicts_dir
            .join("chinese")
            .join("mandarin_pinyin.dict")
    }

    pub fn chinese_g2p_dict(&self) -> PathBuf {
        self.g2p_dicts_dir
            .join("chinese")
            .join("opencpop-strict.txt")
    }

    pub fn polyphonic_json(&self) -> PathBuf {
        self.g2p_dicts_dir.join("chinese").join("polyphonic.json")
    }

    pub fn neural_g2p_model(&self) -> PathBuf {
        self.g2p_models_dir.join("checkpoint20.npz")
    }

    pub fn english_special_dict(&self) -> PathBuf {
        self.g2p_dicts_dir
            .join("english")
            .join("en_special_words.txt")
    }

    pub fn english_pos_tagger_dir(&self) -> PathBuf {
        self.g2p_models_dir
            .join("english")
            .join("taggers")
            .join("averaged_perceptron_tagger_eng")
    }

    pub fn english_word_segment_dir(&self) -> PathBuf {
        self.g2p_models_dir.join("english").join("wordsegment")
    }

    pub fn japanese_dict_dir(&self) -> PathBuf {
        self.g2p_dicts_dir
            .join("japanese")
            .join("open_jtalk_dic_utf_8-1.11")
    }

    pub fn jieba_dict_dir(&self) -> PathBuf {
        self.g2p_dicts_dir.join("chinese").join("jieba")
    }

    /// Full path to the emotion vector directory (without the base-dir fallback).
    pub fn emotion_vector_full_path(&self) -> &Path {
        &self.emotion_vector_path
    }

    /// Full path to the custom dictionary, or `None` when unset/empty.
    pub fn custom_dict_full_path(&self, custom_dict_path: Option<&str>) -> Option<PathBuf> {
        custom_dict_path
            .filter(|p| !p.is_empty())
            .map(|p| self.shared_dir.join(p))
    }
}

impl Config {
    /// Effective emotion vector directory: prefers `ResourcesDir/EmotionVectorPath`,
    /// then falls back to `base_dir/EmotionVectorPath` when that directory
    /// exists (matching the .NET `EffectiveEmotionVectorPath` behavior).
    pub fn effective_emotion_vector_path(&self, base_dir: &Path) -> PathBuf {
        let primary = if self.emotion_vector_path.is_absolute() {
            self.emotion_vector_path.clone()
        } else {
            let resources_dir = if self.resources_dir.is_absolute() {
                self.resources_dir.clone()
            } else {
                base_dir.join(&self.resources_dir)
            };
            resources_dir.join(&self.emotion_vector_path)
        };
        if primary.is_dir() {
            return primary;
        }
        let fallback = if self.emotion_vector_path.is_absolute() {
            self.emotion_vector_path.clone()
        } else {
            base_dir.join(&self.emotion_vector_path)
        };
        if fallback.is_dir() {
            fallback
        } else {
            primary
        }
    }

    /// Full path to the configured custom dictionary, or `None` when unset.
    pub fn custom_dict_full_path(&self, base_dir: &Path) -> Option<PathBuf> {
        self.resolve_paths(base_dir)
            .custom_dict_full_path(self.g2p.custom_dict_path.as_deref())
    }
}
