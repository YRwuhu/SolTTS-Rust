//! # soltts-frontend
//!
//! Text normalization, multilingual G2P (Chinese / English / Japanese / mixed),
//! symbol inventory, and BERT/Roberta frontend for SolTTS.
//!
//! This crate preserves the observable input semantics of the legacy .NET
//! `SolTTS.Core/Frontend` implementation:
//!
//! * [`symbols`] — the exact positional 732-symbol phoneme inventory.
//! * [`text_norm`] — language detection, punctuation normalization, sentence
//!   splitting, and Chinese/English/Japanese text normalizers.
//! * [`chinese`] — jieba POS segmentation, pinyin dictionary, user dictionary,
//!   polyphone corrections, tone sandhi, erhua, and native phoneme mode.
//! * [`english`] — CMUdict / special / custom dictionary priority, NLTK POS
//!   tagger, compound word segmentation, neural G2P (pure-Rust NPZ GRU), and
//!   inline tag handling.
//! * [`japanese`] — OpenJTalk dictionary resource validation, custom dictionary,
//!   HTS label to phoneme mapping, FIFO cache, and an injectable label backend.
//! * [`g2p::mixed`] — mixed-language segmentation, routing, language whitelist,
//!   trailing punctuation, and minimum-length spacing.
//! * [`bert`] — WordPiece tokenizer compatible with the shipped
//!   `tokenizer.json`, BERT `repeats` alignment, FIFO feature cache, and an
//!   injectable ONNX session adapter (the runtime crate owns the session).

pub mod bert;
pub mod chinese;
pub mod english;
pub mod g2p;
pub mod japanese;
pub mod symbols;
pub mod text_norm;
mod util;

// Re-export the most commonly used types at the crate root.
pub use bert::{
    BertFeatureCache, BertFeatureExtractor, BertInferenceRequest, BertOutput, BertSession,
    BertTokenizer,
};
pub use chinese::ChineseG2p;
pub use english::{EnglishG2p, EnglishG2pConfig, EnglishNeuralG2p, NeuralG2p};
pub use g2p::mixed::MixedLanguageG2p;
pub use g2p::tagged_text::{self, TextSegment, TextSegmentType};
pub use g2p::{G2p, G2pResult, LanguageSegment, PhoneLanguage};
pub use japanese::{JapaneseG2p, JapaneseG2pConfig, JapaneseLabelBackend};
pub use text_norm::LanguageMode;

/// Error type used throughout the frontend (re-exported from the contract).
pub type FrontendError = soltts_contract::TtsError;
/// Result alias using [`FrontendError`].
pub type FrontendResult<T> = Result<T, FrontendError>;

/// Convenience facade that wires the default G2P processors from a resource root.
pub mod facade {
    use std::path::{Path, PathBuf};

    use soltts_contract::config::Config;
    use soltts_contract::{ResourcePaths, TtsError};

    use crate::chinese::ChineseG2p;
    use crate::english::{EnglishG2p, EnglishG2pConfig};
    use crate::g2p::mixed::MixedLanguageG2p;
    use crate::japanese::{JapaneseG2p, JapaneseG2pConfig};

    /// Components loaded from a [`ResourcePaths`] layout.
    pub struct FrontendResources {
        pub chinese: ChineseG2p,
        pub english: EnglishG2p,
        pub japanese: Option<JapaneseG2p>,
    }

    /// Load all G2P resources according to `config` resolved against `base_dir`.
    ///
    /// * Chinese/English dictionaries are required.
    /// * The Japanese dictionary directory is loaded when present (matching the
    ///   legacy optional loading), otherwise `japanese` is `None`.
    pub fn load_g2p_resources(
        config: &Config,
        base_dir: &Path,
    ) -> Result<FrontendResources, TtsError> {
        let paths: ResourcePaths = config.resolve_paths(base_dir);
        // A configured custom dictionary must exist; a missing file is reported
        // instead of silently changing pronunciation.
        let custom_dict = config
            .g2p
            .custom_dict_path
            .as_deref()
            .filter(|p| !p.is_empty())
            .map(|p| paths.shared_dir.join(p));

        let chinese = ChineseG2p::load(
            &paths.chinese_g2p_dict(),
            &paths.pinyin_dict(),
            custom_dict.as_deref(),
            &paths.polyphonic_json(),
            &paths.jieba_dict_dir(),
        )?;

        let mut english_cfg = EnglishG2pConfig::new(paths.cmu_dict());
        english_cfg.neural_g2p_model_path = Some(paths.neural_g2p_model());
        english_cfg.custom_dict_path = custom_dict.clone();
        english_cfg.pos_tagger_dir = Some(paths.english_pos_tagger_dir());
        english_cfg.word_segment_dir = Some(paths.english_word_segment_dir());
        english_cfg.special_dict_path = Some(paths.english_special_dict());
        english_cfg.priority_mode = config.g2p.priority_mode;
        let english = EnglishG2p::load(&english_cfg)?;

        let jp_dict = paths.japanese_dict_dir();
        let japanese = if jp_dict.is_dir() {
            let mut jp_cfg = JapaneseG2pConfig::new(jp_dict);
            jp_cfg.custom_dict_path = custom_dict;
            Some(JapaneseG2p::load(&jp_cfg)?)
        } else {
            None
        };

        Ok(FrontendResources {
            chinese,
            english,
            japanese,
        })
    }

    /// Build a mixed-language G2P from loaded resources and configured languages.
    pub fn build_mixed_g2p(resources: FrontendResources, languages: &[String]) -> MixedLanguageG2p {
        MixedLanguageG2p::new(
            resources.chinese,
            resources.english,
            resources.japanese,
            Some(languages),
        )
    }

    /// Convenience: load resources and build the mixed G2P in one step.
    pub fn load_mixed_g2p(config: &Config, base_dir: &Path) -> Result<MixedLanguageG2p, TtsError> {
        let resources = load_g2p_resources(config, base_dir)?;
        Ok(build_mixed_g2p(resources, &config.g2p.languages))
    }

    /// Resolve the default paths used by the shipped resource tree.
    pub fn default_resource_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("resources")
    }
}
