//! Text frontend adapter for the V1 engine.
//!
//! The repository provides `soltts-frontend` (G2P, normalization, tokenizer,
//! BERT alignment/cache). This module wires it into the runtime:
//!
//! * loads Chinese / English / Japanese G2P resources from the `ResourcePaths`
//!   layout and injects the native OpenJTalk label backend (see
//!   [`crate::openjtalk`]);
//! * provides the BERT ONNX session adapter (`BertSession`) backed by the real
//!   `roberta.onnx` model with fp16 output converted to f32;
//! * implements the legacy `TtsEngineV1` reference preparation / extraction
//!   rules: reference language auto-detection, temporary allowed-language
//!   override for reference text or per-request `languages`, segmented
//!   Chinese-only BERT extraction that merges features into a zero-initialized
//!   `phones * 1024` buffer, and fallback to zero features when no BERT model
//!   is loaded.
//!
//! # Integration points with `soltts-frontend`
//!
//! The runtime consumes the public API of `soltts-frontend` directly:
//! `ChineseG2p::load`, `EnglishG2p::load`, `JapaneseG2p::load` +
//! `JapaneseLabelBackend`, `MixedLanguageG2p::new` / `process_with_language`,
//! `BertFeatureExtractor` / `BertSession`, and `text_norm`. No public contract
//! changes are required on either crate.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use soltts_contract::{Config, ResourcePaths, TtsError};
use soltts_frontend::bert::{BertFeatureExtractor, BertInferenceRequest, BertOutput, BertSession};
use soltts_frontend::chinese::ChineseG2p;
use soltts_frontend::english::{EnglishG2p, EnglishG2pConfig};
use soltts_frontend::g2p::mixed::MixedLanguageG2p;
use soltts_frontend::g2p::{G2pResult, PhoneLanguage};
use soltts_frontend::japanese::JapaneseG2p;
use soltts_frontend::text_norm::{self, LanguageMode};

use crate::inference::V1Models;
use crate::openjtalk;

/// BERT feature width of the shipped RoBERTa model.
pub const BERT_HIDDEN: usize = 1024;

struct LoadedProcessors {
    chinese: ChineseG2p,
    english: EnglishG2p,
    japanese: Option<JapaneseG2p>,
}

fn load_processors(
    config: &Config,
    paths: &ResourcePaths,
    diagnostics: &mut Vec<String>,
) -> Result<LoadedProcessors, TtsError> {
    // Only pass the custom dictionary path when the file exists. The legacy
    // loaders silently ignore missing custom dictionaries, while the frontend
    // crate reports missing optional paths; keep the legacy tolerance and log.
    let custom_dict_requested = config
        .g2p
        .custom_dict_path
        .as_deref()
        .filter(|p| !p.is_empty())
        .map(|p| paths.shared_dir.join(p));
    let custom_dict_existing = custom_dict_requested.clone().filter(|p| p.is_file());
    if let Some(ref requested) = custom_dict_requested {
        if custom_dict_existing.is_none() {
            diagnostics.push(format!(
                "[G2P] custom dictionary '{}' not found; continuing without it",
                requested.display()
            ));
        }
    }

    let chinese = ChineseG2p::load(
        &paths.chinese_g2p_dict(),
        &paths.pinyin_dict(),
        custom_dict_existing.as_deref(),
        &paths.polyphonic_json(),
        &paths.jieba_dict_dir(),
    )?;

    let mut english_cfg = EnglishG2pConfig::new(paths.cmu_dict());
    let neural = paths.neural_g2p_model();
    if neural.is_file() {
        english_cfg.neural_g2p_model_path = Some(neural);
    }
    english_cfg.custom_dict_path = custom_dict_existing.clone();
    let pos_dir = paths.english_pos_tagger_dir();
    if pos_dir.is_dir() {
        english_cfg.pos_tagger_dir = Some(pos_dir);
    }
    let seg_dir = paths.english_word_segment_dir();
    if seg_dir.is_dir() {
        english_cfg.word_segment_dir = Some(seg_dir);
    }
    let special = paths.english_special_dict();
    if special.is_file() {
        english_cfg.special_dict_path = Some(special);
    }
    english_cfg.priority_mode = config.g2p.priority_mode;
    let english = EnglishG2p::load(&english_cfg)?;

    let jp_dict = paths.japanese_dict_dir();
    let japanese = if jp_dict.is_dir() {
        match openjtalk::load_japanese_g2p(&jp_dict, custom_dict_existing.as_deref()) {
            Ok(jp) => Some(jp),
            Err(e) => {
                diagnostics.push(format!(
                    "[JapaneseG2P] OpenJTalk backend unavailable ({e}); Japanese text will report missing resources"
                ));
                None
            }
        }
    } else {
        diagnostics.push(format!(
            "[TtsEngineV1] Warning: Japanese dictionary not found at: {}",
            jp_dict.display()
        ));
        None
    };

    Ok(LoadedProcessors {
        chinese,
        english,
        japanese,
    })
}

fn build_mixed(
    processors: LoadedProcessors,
    languages: &[String],
    debug: bool,
) -> MixedLanguageG2p {
    let mut mixed = MixedLanguageG2p::new(
        processors.chinese,
        processors.english,
        processors.japanese,
        Some(languages),
    );
    mixed.set_debug(debug);
    mixed
}

struct Reloader {
    config: Config,
    paths: ResourcePaths,
    cache: Mutex<HashMap<String, Arc<MixedLanguageG2p>>>,
}

/// Loaded G2P frontend and BERT feature extractor.
pub struct Frontend {
    pub mixed: MixedLanguageG2p,
    pub allowed_languages: Vec<String>,
    pub bert: Option<BertFeatureExtractor>,
    pub debug: bool,
    reloader: Reloader,
}

impl Frontend {
    /// Load all G2P resources from the resolved paths. Chinese and English are
    /// required (errors propagate); Japanese is optional and reports a warning
    /// when the dictionary directory or native OpenJTalk library is missing.
    pub fn load(
        config: &Config,
        paths: &ResourcePaths,
        bert_session: Option<Arc<dyn BertSession>>,
        diagnostics: &mut Vec<String>,
    ) -> Result<Self, TtsError> {
        let processors = load_processors(config, paths, diagnostics)?;
        let allowed = config.g2p.languages.clone();
        let mixed = build_mixed(processors, &allowed, config.debug_mode);

        let bert = if let Some(session) = bert_session {
            let tokenizer_path = paths.tokenizer_json_path();
            if tokenizer_path.is_file() {
                let mut extractor = BertFeatureExtractor::new(
                    &tokenizer_path,
                    Some(session),
                    config.use_bert_cache,
                )?;
                extractor.set_debug(config.debug_mode);
                Some(extractor)
            } else {
                diagnostics.push(format!(
                    "[BERT] tokenizer.json not found at '{}'; BERT features disabled",
                    tokenizer_path.display()
                ));
                None
            }
        } else {
            None
        };

        Ok(Self {
            mixed,
            allowed_languages: allowed,
            bert,
            debug: config.debug_mode,
            reloader: Reloader {
                config: config.clone(),
                paths: paths.clone(),
                cache: Mutex::new(HashMap::new()),
            },
        })
    }

    /// Obtain a mixed-language processor for an explicit allowed-language
    /// list, caching per language list. Used for per-request `Languages`
    /// overrides and reference-text language extension, mirroring the legacy
    /// engine's temporary `MixedLanguageG2P` creation.
    pub fn mixed_for_languages(
        &self,
        languages: &[String],
    ) -> Result<Arc<MixedLanguageG2p>, TtsError> {
        let key = language_key(languages);
        if let Ok(cache) = self.reloader.cache.lock() {
            if let Some(existing) = cache.get(&key) {
                return Ok(existing.clone());
            }
        }
        let mut ignored = Vec::new();
        let processors =
            load_processors(&self.reloader.config, &self.reloader.paths, &mut ignored)?;
        let mixed = Arc::new(build_mixed(
            processors,
            languages,
            self.reloader.config.debug_mode,
        ));
        if let Ok(mut cache) = self.reloader.cache.lock() {
            cache.insert(key, mixed.clone());
        }
        Ok(mixed)
    }
}

fn same_languages(a: &[String], b: &[String]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b.iter())
            .all(|(x, y)| x.eq_ignore_ascii_case(y))
}

fn language_key(languages: &[String]) -> String {
    let mut normalized: Vec<String> = languages
        .iter()
        .map(|s| s.trim().to_ascii_lowercase())
        .collect();
    normalized.sort();
    normalized.join(",")
}

/// Reference-language handling helpers ported from `TtsEngineV1`.
pub fn has_japanese_hints(text: &str) -> bool {
    text.chars().any(|c| {
        let cp = c as u32;
        (0x3040..=0x309F).contains(&cp)
            || (0x30A0..=0x30FF).contains(&cp)
            || cp == 0x30FC
            || c == '\u{300C}'
            || c == '\u{300D}'
            || c == '\u{30FB}'
            || c == '\u{3005}'
    })
}

pub fn has_kana(text: &str) -> bool {
    text.chars().any(|c| {
        let cp = c as u32;
        (0x3040..=0x309F).contains(&cp) || (0x30A0..=0x30FF).contains(&cp)
    })
}

/// Auto-detect the language of reference text when `Language` is unset.
pub fn infer_reference_language(text: &str) -> Option<String> {
    if has_japanese_hints(text) {
        return Some("ja".to_string());
    }
    if text_norm::detect_mode(text) == LanguageMode::Japanese {
        return Some("ja".to_string());
    }
    None
}

/// Normalize punctuation for user text (port of `TtsEngineV1.PredictAsync`).
pub fn normalize_text(text: &str) -> String {
    text_norm::normalize_punctuation(text)
}

/// Split text into sentences.
pub fn split_sentences(text: &str) -> Vec<String> {
    text_norm::split_sentences(text)
}

/// Detect the global language hint for sentence processing.
pub fn global_language_hint(text: &str) -> Option<String> {
    if text_norm::detect_mode(text) == LanguageMode::Japanese {
        Some("ja".to_string())
    } else {
        None
    }
}

/// Mixed G2P selection for a request: either the default configured processor
/// or a cached temporary processor with an extended language list.
enum MixedChoice {
    Default,
    Custom(Arc<MixedLanguageG2p>),
}

impl MixedChoice {
    fn process(
        &self,
        frontend: &Frontend,
        text: &str,
        explicit_language: Option<&str>,
        priority_mode: Option<i32>,
    ) -> Result<G2pResult, TtsError> {
        match self {
            MixedChoice::Default => {
                frontend
                    .mixed
                    .process_with_language(text, explicit_language, priority_mode)
            }
            MixedChoice::Custom(mixed) => {
                mixed.process_with_language(text, explicit_language, priority_mode)
            }
        }
    }
}

fn select_mixed(
    frontend: &Frontend,
    options_languages: Option<&[String]>,
) -> Result<MixedChoice, TtsError> {
    let Some(langs) = options_languages.filter(|l| !l.is_empty()) else {
        return Ok(MixedChoice::Default);
    };
    if same_languages(langs, &frontend.allowed_languages) {
        return Ok(MixedChoice::Default);
    }
    frontend.mixed_for_languages(langs).map(MixedChoice::Custom)
}

/// Process a sentence through the mixed-language G2P (`ProcessFrontendOptimal`)
/// and BERT extractor (`ExtractMixedBertOptimal`).
pub fn process_frontend(
    frontend: &Frontend,
    text: &str,
    priority_mode: Option<i32>,
    explicit_language: Option<&str>,
    options_languages: Option<&[String]>,
) -> Result<(G2pResult, Vec<f32>), TtsError> {
    let normalized = normalize_text(text);
    let choice = select_mixed(frontend, options_languages)?;
    let result = choice.process(frontend, &normalized, explicit_language, priority_mode)?;
    let bert = extract_mixed_bert(frontend, &result)?;
    Ok((result, bert))
}

/// Process reference text with the legacy language-extension rule:
/// * when `ref_language` is unset/empty and the text contains kana, Japanese is
///   allowed for this call;
/// * when `ref_language` is `ja`/`jp` or `en` and not in the configured
///   allowed-language list, a temporary processor including it is used;
/// * otherwise use the configured mixed G2P with the explicit language.
pub fn process_reference_text(
    frontend: &Frontend,
    text: &str,
    ref_language: Option<&str>,
) -> Result<G2pResult, TtsError> {
    let mut languages = frontend.allowed_languages.clone();
    let lower = ref_language.map(|s| s.to_ascii_lowercase());
    let mut explicit = ref_language;
    let mut need_temp = false;
    match lower.as_deref() {
        Some("ja") | Some("jp") => {
            if !languages
                .iter()
                .any(|l| l.eq_ignore_ascii_case("ja") || l.eq_ignore_ascii_case("jp"))
            {
                languages.push("ja".to_string());
                need_temp = true;
            }
        }
        Some("en") => {
            if !languages.iter().any(|l| l.eq_ignore_ascii_case("en")) {
                languages.push("en".to_string());
                need_temp = true;
            }
        }
        Some(_) => {}
        None => {
            if has_kana(text) {
                explicit = Some("ja");
                if !languages
                    .iter()
                    .any(|l| l.eq_ignore_ascii_case("ja") || l.eq_ignore_ascii_case("jp"))
                {
                    languages.push("ja".to_string());
                    need_temp = true;
                }
            }
        }
    }
    if need_temp {
        let mixed = frontend.mixed_for_languages(&languages)?;
        mixed.process_with_language(text, explicit, None)
    } else {
        frontend.mixed.process_with_language(text, explicit, None)
    }
}

/// Extract mixed-language BERT features (`ExtractMixedBertOptimal`).
pub fn extract_mixed_bert(frontend: &Frontend, result: &G2pResult) -> Result<Vec<f32>, TtsError> {
    let mut final_features = vec![0.0f32; result.phone_ids.len() * BERT_HIDDEN];
    let Some(bert) = frontend.bert.as_ref() else {
        return Ok(final_features);
    };
    let Some(segments) = result.segments.as_ref() else {
        return Ok(final_features);
    };
    for seg in segments {
        if seg.language != PhoneLanguage::Chinese
            || seg.text.trim().is_empty()
            || seg.word2ph.is_empty()
        {
            continue;
        }
        // Whitespace alignment fix (identical to the reference implementation):
        // remove whitespace characters from the segment text and the matching
        // word2ph entries.
        let chars: Vec<char> = seg.text.chars().collect();
        let mut clean_text = String::new();
        let mut clean_w2p: Vec<i32> = Vec::new();
        let mut char_idx = 0usize;
        for w in seg.word2ph.iter() {
            if char_idx >= chars.len() {
                break;
            }
            let c = chars[char_idx];
            if c.is_whitespace() {
                char_idx += 1;
                continue;
            }
            clean_text.push(c);
            clean_w2p.push(*w);
            char_idx += 1;
        }
        if clean_text.is_empty() || clean_w2p.is_empty() {
            continue;
        }
        match bert.extract(&clean_text, &clean_w2p) {
            Ok((feat, _stats)) => {
                if feat.hidden != BERT_HIDDEN {
                    if frontend.debug {
                        eprintln!(
                            "[TtsEngineV1] Mixed BERT extraction failed for segment: hidden dimension mismatch (expected {BERT_HIDDEN}, got {})",
                            feat.hidden
                        );
                    }
                    continue;
                }
                let rows = feat
                    .rows
                    .min(seg.phone_count)
                    .min(result.phone_ids.len().saturating_sub(seg.start_phone_index));
                if rows > 0 {
                    let dst = seg.start_phone_index * BERT_HIDDEN;
                    let len = rows * BERT_HIDDEN;
                    if dst + len <= final_features.len() && len <= feat.data.len() {
                        final_features[dst..dst + len].copy_from_slice(&feat.data[..len]);
                    }
                }
            }
            Err(e) => {
                if frontend.debug {
                    eprintln!("[TtsEngineV1] Mixed BERT extraction failed for segment: {e}");
                }
            }
        }
    }
    Ok(final_features)
}

/// Adapter carrying the BERT ONNX session through the `BertSession` trait.
pub struct BertModelAdapter {
    pub models: Arc<V1Models>,
    pub model_path: PathBuf,
}

impl BertModelAdapter {
    pub fn new(models: Arc<V1Models>, model_path: PathBuf) -> Self {
        Self { models, model_path }
    }
}

impl BertSession for BertModelAdapter {
    fn run(&self, request: &BertInferenceRequest) -> Result<BertOutput, TtsError> {
        let ids_len = request.input_ids.len();
        if ids_len == 0 {
            return Err(TtsError::inference("BERT input_ids must not be empty"));
        }
        if request.attention_mask.len() != ids_len {
            return Err(TtsError::inference(
                "BERT attention_mask length must match input_ids",
            ));
        }
        let ids = crate::ort_runtime::tensor_i64(request.input_ids.clone(), [1usize, ids_len])?;
        let mask =
            crate::ort_runtime::tensor_i64(request.attention_mask.clone(), [1usize, ids_len])?;
        let repeats =
            crate::ort_runtime::tensor_i64(request.repeats.clone(), [request.repeats.len()])?;
        self.models.run_bert(ids, mask, repeats, &self.model_path)
    }
}

/// Path helper used by the engine when no BERT model is present.
pub fn bert_model_path(paths: &ResourcePaths) -> PathBuf {
    paths.effective_bert_model_path()
}

/// Check whether a BERT model file exists at `path`.
pub fn bert_model_available(path: &Path) -> bool {
    path.is_file()
}
