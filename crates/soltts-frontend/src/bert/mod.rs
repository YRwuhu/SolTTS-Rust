//! BERT/Roberta feature extraction boundary, cache, and aligned repeat
//! computation ported from `RobertaFeatureExtractor.cs` and `BertFeatureCache.cs`.
//!
//! The ONNX session is owned by the runtime crate and injected through
//! [`BertSession`]; this crate owns tokenization, alignment (`repeats`),
//! caching and output conversion.

pub mod cache;
pub mod tokenizer;

pub use cache::BertFeatureCache;
pub use tokenizer::{BertTokenizer, Encoding};

use std::path::Path;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use soltts_contract::TtsError;

use crate::g2p::{G2pResult, PhoneLanguage};

/// Raw ONNX inference request produced by the frontend.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BertInferenceRequest {
    /// Token ids for a single sequence, shape `[1, ids.len()]`.
    pub input_ids: Vec<i64>,
    /// Attention mask (all ones), shape `[1, ids.len()]`.
    pub attention_mask: Vec<i64>,
    /// Content repeats (without `[CLS]`/`[SEP]`), shape `[len]`.
    pub repeats: Vec<i64>,
}

/// Output tensor of a BERT session: row-major `rows x hidden` f32 features.
#[derive(Debug, Clone, PartialEq)]
pub struct BertOutput {
    pub rows: usize,
    pub hidden: usize,
    pub data: Vec<f32>,
}

impl BertOutput {
    pub fn new(rows: usize, hidden: usize, data: Vec<f32>) -> Result<Self, TtsError> {
        if rows * hidden != data.len() {
            return Err(TtsError::inference(format!(
                "BERT output shape ({rows}, {hidden}) does not match {} values",
                data.len()
            )));
        }
        Ok(Self { rows, hidden, data })
    }

    /// Access a row as a slice.
    pub fn row(&self, index: usize) -> Option<&[f32]> {
        if index >= self.rows {
            return None;
        }
        let start = index * self.hidden;
        Some(&self.data[start..start + self.hidden])
    }
}

/// ONNX session adapter injected by the runtime crate.
pub trait BertSession: Send + Sync {
    /// Run the model once. Implementations must be safe for concurrent calls
    /// (ONNX Runtime sessions are).
    fn run(&self, request: &BertInferenceRequest) -> Result<BertOutput, TtsError>;
}

/// Diagnostics for a single extraction call.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BertExtractionStats {
    pub from_cache: bool,
    pub token_count: usize,
    pub repeats_len: usize,
}

/// Feature extractor with an optional injected session and FIFO cache.
pub struct BertFeatureExtractor {
    tokenizer: BertTokenizer,
    session: Option<Arc<dyn BertSession>>,
    cache: Option<BertFeatureCache>,
    use_cache: bool,
    debug: bool,
}

impl BertFeatureExtractor {
    /// Create an extractor with the shipped tokenizer JSON and an injected session.
    pub fn new(
        tokenizer_json_path: &Path,
        session: Option<Arc<dyn BertSession>>,
        use_cache: bool,
    ) -> Result<Self, TtsError> {
        let tokenizer = BertTokenizer::from_file(tokenizer_json_path)?;
        Ok(Self {
            tokenizer,
            session,
            cache: if use_cache {
                Some(BertFeatureCache::new(256))
            } else {
                None
            },
            use_cache,
            debug: false,
        })
    }

    pub fn set_debug(&mut self, debug: bool) {
        self.debug = debug;
    }

    pub fn debug(&self) -> bool {
        self.debug
    }

    pub fn has_session(&self) -> bool {
        self.session.is_some()
    }

    pub fn tokenizer(&self) -> &BertTokenizer {
        &self.tokenizer
    }

    pub fn cache(&self) -> Option<&BertFeatureCache> {
        self.cache.as_ref()
    }

    /// Build the ONNX request for `text` and `word2ph`.
    ///
    /// Rule (matches `RobertaFeatureExtractor.Extract`): `word2ph` is the
    /// phoneme count for each word; when a word is split into multiple tokens,
    /// the first token gets the count and the remaining subword tokens get 0.
    /// Special tokens (`[CLS]`/`[SEP]`) get 0 and are stripped from `repeats`.
    pub fn build_request(
        &self,
        text: &str,
        word2ph: &[i32],
    ) -> Result<BertInferenceRequest, TtsError> {
        let encoding = self.tokenizer.encode(text);
        let ids: Vec<i64> = encoding.ids.iter().map(|&id| id as i64).collect();
        let mask: Vec<i64> = vec![1; ids.len()];

        let mut full_repeats = vec![0i64; ids.len()];
        let words_len_matches = encoding.words.len() == ids.len();
        if words_len_matches {
            let mut last_word_idx: Option<u32> = None;
            for (i, word_opt) in encoding.words.iter().enumerate() {
                match word_opt {
                    Some(word_idx) if (*word_idx as usize) < word2ph.len() => {
                        if last_word_idx != Some(*word_idx) {
                            full_repeats[i] = word2ph[*word_idx as usize] as i64;
                            last_word_idx = Some(*word_idx);
                        } else {
                            full_repeats[i] = 0;
                        }
                    }
                    _ => {
                        full_repeats[i] = 0;
                    }
                }
            }
        } else {
            // Fallback: [CLS] w1 w2 ... [SEP]
            let content_len = ids.len().saturating_sub(2);
            for i in 0..content_len.min(word2ph.len()) {
                full_repeats[i + 1] = word2ph[i] as i64;
            }
        }

        let inference_repeats: Vec<i64> = if ids.len() > 2 {
            full_repeats[1..ids.len() - 1].to_vec()
        } else {
            Vec::new()
        };

        Ok(BertInferenceRequest {
            input_ids: ids,
            attention_mask: mask,
            repeats: inference_repeats,
        })
    }

    /// Extract features for `text` aligned by `word2ph`.
    ///
    /// Returns an error if no session was injected or the cache is disabled and
    /// no session exists; it never fabricates zero features.
    pub fn extract(
        &self,
        text: &str,
        word2ph: &[i32],
    ) -> Result<(BertOutput, BertExtractionStats), TtsError> {
        let cache_key = if self.use_cache {
            Some(BertFeatureCache::make_key(text, word2ph))
        } else {
            None
        };
        if let (Some(key), Some(cache)) = (&cache_key, &self.cache) {
            if let Some(cached) = cache.try_get(key) {
                return Ok((
                    cached.as_ref().clone(),
                    BertExtractionStats {
                        from_cache: true,
                        token_count: 0,
                        repeats_len: 0,
                    },
                ));
            }
        }

        let session = self.session.as_ref().ok_or_else(|| {
            TtsError::resource_missing("BERT ONNX session", None::<std::path::PathBuf>)
        })?;
        let request = self.build_request(text, word2ph)?;
        let stats = BertExtractionStats {
            from_cache: false,
            token_count: request.input_ids.len(),
            repeats_len: request.repeats.len(),
        };
        let output = session.run(&request)?;

        if let (Some(key), Some(cache)) = (cache_key, &self.cache) {
            cache.set(key, Arc::new(output.clone()));
        }
        Ok((output, stats))
    }

    /// Extract features for a Chinese-language segment using the legacy
    /// space-stripping alignment fix from `TtsEngineV1.ExtractMixedBertOptimal`.
    pub fn extract_segment(
        &self,
        segment_text: &str,
        word2ph: &[i32],
    ) -> Result<(BertOutput, BertExtractionStats), TtsError> {
        let chars: Vec<char> = segment_text.chars().collect();
        let mut clean_text = String::new();
        let mut clean_w2p: Vec<i32> = Vec::new();
        let mut char_idx = 0usize;
        for &w in word2ph.iter() {
            if char_idx >= chars.len() {
                break;
            }
            let c = chars[char_idx];
            if c.is_whitespace() {
                char_idx += 1;
                continue;
            }
            clean_text.push(c);
            clean_w2p.push(w);
            char_idx += 1;
        }
        if clean_text.is_empty() || clean_w2p.is_empty() {
            return Err(TtsError::validation(
                "BERT segment text/alignment is empty after whitespace cleanup",
            ));
        }
        self.extract(&clean_text, &clean_w2p)
    }

    /// Extract and merge features for all Chinese segments of a [`G2pResult`]
    /// into a flat buffer of `phone_count * hidden` floats, matching
    /// `ExtractMixedBertOptimal`.
    ///
    /// The caller supplies the hidden dimension (`1024` in the shipped model)
    /// or `None` to use the 1024-d default. Segments are processed only when
    /// `language == Chinese` and text/word2ph are non-empty.
    pub fn extract_for_g2p(
        &self,
        result: &G2pResult,
        hidden: Option<usize>,
    ) -> Result<Vec<f32>, TtsError> {
        let segments = result.segments.as_ref().ok_or_else(|| {
            TtsError::validation("G2P result has no language segments for BERT extraction")
        })?;
        const DEFAULT_HIDDEN: usize = 1024;
        let hidden_dim = hidden.unwrap_or(DEFAULT_HIDDEN);
        let mut final_features: Vec<f32> = vec![0.0; result.phone_ids.len() * hidden_dim];

        for seg in segments {
            if seg.language != PhoneLanguage::Chinese
                || seg.text.trim().is_empty()
                || seg.word2ph.is_empty()
            {
                continue;
            }
            let (feat, _stats) = self.extract_segment(&seg.text, &seg.word2ph)?;
            let seg_hidden = feat.hidden;
            if seg_hidden != hidden_dim {
                return Err(TtsError::inference(format!(
                    "BERT hidden dimension mismatch: expected {hidden_dim}, got {seg_hidden}"
                )));
            }
            let h = seg_hidden;
            let rows = feat
                .rows
                .min(seg.phone_count)
                .min(result.phone_ids.len().saturating_sub(seg.start_phone_index));
            if rows > 0 {
                let dst_start = seg.start_phone_index * h;
                let src_end = rows * h;
                if dst_start + src_end <= final_features.len() {
                    final_features[dst_start..dst_start + src_end]
                        .copy_from_slice(&feat.data[..src_end]);
                }
            }
        }
        Ok(final_features)
    }
}

/// Adapt any closure into a [`BertSession`] (convenience for tests and runtime adapters).
pub struct FnBertSession<F>(pub F);

impl<F> BertSession for FnBertSession<F>
where
    F: Fn(&BertInferenceRequest) -> Result<BertOutput, TtsError> + Send + Sync,
{
    fn run(&self, request: &BertInferenceRequest) -> Result<BertOutput, TtsError> {
        (self.0)(request)
    }
}
