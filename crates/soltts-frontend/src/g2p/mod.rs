//! Core G2P types, language tags, and inline tag parsing.

pub mod mixed;
pub mod tagged_text;

use serde::{Deserialize, Serialize};
use soltts_contract::TtsError;

/// Language associated with a phoneme or text segment.
///
/// Mirrors `PhoneLanguage` in the legacy .NET frontend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PhoneLanguage {
    Chinese,
    English,
    Japanese,
    Other,
}

impl PhoneLanguage {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Chinese => "zh",
            Self::English => "en",
            Self::Japanese => "ja",
            Self::Other => "other",
        }
    }
}

/// Language segment information used for segmented BERT processing.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LanguageSegment {
    /// Normalized text segment.
    pub text: String,
    /// Language type.
    pub language: PhoneLanguage,
    /// Starting index in the phoneme list.
    pub start_phone_index: usize,
    /// Number of phonemes.
    pub phone_count: usize,
    /// Word-to-phoneme alignment for this segment.
    pub word2ph: Vec<i32>,
}

/// Unified G2P output.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct G2pResult {
    pub normalized_text: String,
    pub phones: Vec<String>,
    pub phone_ids: Vec<i64>,
    pub word2ph: Vec<i32>,
    /// Language tag for each phoneme; same length as `phones`.
    pub language_tags: Option<Vec<PhoneLanguage>>,
    /// Language segments with text and position information.
    pub segments: Option<Vec<LanguageSegment>>,
}

impl G2pResult {
    /// Build a result with symbol ids computed from `phones`.
    pub fn from_phones(
        normalized_text: String,
        phones: Vec<String>,
        word2ph: Vec<i32>,
        language_tags: Option<Vec<PhoneLanguage>>,
        segments: Option<Vec<LanguageSegment>>,
    ) -> Self {
        let phone_ids = crate::symbols::get_ids(&phones);
        Self {
            normalized_text,
            phones,
            phone_ids,
            word2ph,
            language_tags,
            segments,
        }
    }
}

/// Common interface implemented by every G2P processor.
pub trait G2p {
    /// Convert text into phonemes. `priority_mode` overrides the processor default
    /// for English dictionary/neural ordering (`0` dictionary first, `1` dictionary only,
    /// `2` model first).
    fn process(&self, text: &str, priority_mode: Option<i32>) -> Result<G2pResult, TtsError>;
}
