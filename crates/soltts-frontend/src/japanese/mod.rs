//! Japanese G2P boundary and dictionary resource loading.
//!
//! The legacy implementation calls `SharpOpenJTalk.Lang.OpenJTalkAPI.GetLabels`
//! to obtain HTS full-context labels, then maps the phoneme segments (between
//! `-` and `+`) to the shared symbol inventory. That native OpenJTalk binding is
//! not available to this crate, so the label extraction step is an explicit
//! injection boundary ([`JapaneseLabelBackend`]) supplied by the runtime crate.
//!
//! What lives here:
//! * OpenJTalk dictionary directory validation and diagnostic errors.
//! * Text normalization and custom dictionary handling (exact match).
//! * HTS label -> phoneme mapping, SP trimming, and the 512-entry FIFO cache.
//! * Deterministic rejection when no backend is injected, instead of silently
//!   producing a plausible but wrong reading.

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use soltts_contract::TtsError;

use crate::g2p::{G2p, G2pResult};
use crate::text_norm::japanese as japanese_text_norm;
use crate::util::{read_text_file, require_dir};

const MAX_CACHE_SIZE: usize = 512;

/// Files expected inside an OpenJTalk dictionary directory.
const REQUIRED_DICT_FILES: &[&str] = &[
    "char.bin",
    "matrix.bin",
    "sys.dic",
    "unk.dic",
    "left-id.def",
    "right-id.def",
    "pos-id.def",
    "rewrite.def",
];

/// Japanese phoneme -> shared symbol mapping (from `JapaneseG2P.PhonemeMapping`).
pub fn map_phoneme(raw: &str) -> Option<&'static str> {
    let mapped = match raw {
        "sil" => "SP",
        "pau" => ",",
        "cl" => "cl",
        "a" => "a",
        "i" => "i",
        "u" => "u",
        "e" => "e",
        "o" => "o",
        "A" => "a",
        "I" => "i",
        "U" => "u",
        "E" => "e",
        "O" => "o",
        "N" => "N",
        "n" => "n",
        "m" => "m",
        "ny" => "ny",
        "my" => "my",
        "k" => "k",
        "ky" => "ky",
        "g" => "g",
        "gy" => "gy",
        "s" => "s",
        "sh" => "sh",
        "z" => "z",
        "j" => "j",
        "t" => "t",
        "ts" => "ts",
        "ch" => "ch",
        "d" => "d",
        "dy" => "dy",
        "h" => "h",
        "hy" => "hy",
        "f" => "f",
        "b" => "b",
        "by" => "by",
        "p" => "p",
        "py" => "py",
        "r" => "r",
        "ry" => "ry",
        "w" => "w",
        "y" => "y",
        "v" => "v",
        _ => return None,
    };
    Some(mapped)
}

/// Extract raw phonemes from HTS labels (text between the first `-` and the
/// next `+`), then map them to the shared symbol inventory.
///
/// Unknown phonemes are skipped (and reported via the returned second vector),
/// matching the legacy behavior when `DebugMode` is enabled.
pub fn extract_phones_from_labels(labels: &[String]) -> (Vec<String>, Vec<String>) {
    let mut phones = Vec::with_capacity(labels.len());
    let mut unknown = Vec::new();
    for label in labels {
        if let Some(start) = label.find('-') {
            if let Some(end_rel) = label[start + 1..].find('+') {
                let end = start + 1 + end_rel;
                let raw = &label[start + 1..end];
                if let Some(mapped) = map_phoneme(raw) {
                    phones.push(mapped.to_string());
                } else {
                    unknown.push(raw.to_string());
                }
            }
        }
    }
    (phones, unknown)
}

/// Backend that turns normalized Japanese text into HTS full-context labels.
///
/// The runtime crate implements this by calling its OpenJTalk integration
/// (or another Japanese frontend) and returns the same label list that
/// `OpenJTalkAPI.GetLabels` returned. Implementations must be `Send + Sync`;
/// callers serialize calls through the processor's mutex to match OpenJTalk's
/// non-thread-safe API.
pub trait JapaneseLabelBackend: Send + Sync {
    fn get_labels(&self, text: &str) -> Result<Vec<String>, TtsError>;
}

/// Configuration for [`JapaneseG2p`].
#[derive(Debug, Clone)]
pub struct JapaneseG2pConfig {
    pub dict_dir: PathBuf,
    pub custom_dict_path: Option<PathBuf>,
}

impl JapaneseG2pConfig {
    pub fn new(dict_dir: impl Into<PathBuf>) -> Self {
        Self {
            dict_dir: dict_dir.into(),
            custom_dict_path: None,
        }
    }
}

struct CacheEntry {
    key: String,
    result: G2pResult,
}

/// Japanese G2P processor.
pub struct JapaneseG2p {
    dict_dir: PathBuf,
    custom_dict: HashMap<String, Vec<String>>,
    backend: Option<Box<dyn JapaneseLabelBackend>>,
    cache: Mutex<VecDeque<CacheEntry>>,
    cache_set: Mutex<HashSet<String>>,
    call_lock: Mutex<()>,
    debug: bool,
}

impl std::fmt::Debug for JapaneseG2p {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("JapaneseG2p")
            .field("dict_dir", &self.dict_dir)
            .field("has_backend", &self.backend.is_some())
            .field("custom_dict_entries", &self.custom_dict.len())
            .finish()
    }
}

impl JapaneseG2p {
    /// Validate and load the Japanese dictionary resources.
    ///
    /// The OpenJTalk dictionary directory must exist and contain the required
    /// binary/definition files; otherwise `ResourceMissing` is returned. A
    /// supplied custom dictionary path must exist.
    pub fn load(config: &JapaneseG2pConfig) -> Result<Self, TtsError> {
        require_dir(&config.dict_dir, "OpenJTalk dictionary directory")?;
        for file in REQUIRED_DICT_FILES {
            let path = config.dict_dir.join(file);
            if !path.is_file() {
                return Err(TtsError::resource_missing(
                    format!("OpenJTalk dictionary file '{file}'"),
                    Some(path),
                ));
            }
        }

        let mut custom_dict = HashMap::new();
        if let Some(path) = config
            .custom_dict_path
            .as_ref()
            .filter(|p| !p.as_os_str().is_empty())
        {
            custom_dict = load_custom_dict(path)?;
        }

        Ok(Self {
            dict_dir: config.dict_dir.clone(),
            custom_dict,
            backend: None,
            cache: Mutex::new(VecDeque::new()),
            cache_set: Mutex::new(HashSet::new()),
            call_lock: Mutex::new(()),
            debug: false,
        })
    }

    /// Inject the label extraction backend (typically backed by OpenJTalk).
    pub fn with_backend(mut self, backend: Box<dyn JapaneseLabelBackend>) -> Self {
        self.backend = Some(backend);
        self
    }

    pub fn set_debug(&mut self, debug: bool) {
        self.debug = debug;
    }

    pub fn debug(&self) -> bool {
        self.debug
    }

    pub fn dict_dir(&self) -> &Path {
        &self.dict_dir
    }

    pub fn has_backend(&self) -> bool {
        self.backend.is_some()
    }

    pub fn cache_len(&self) -> usize {
        self.cache.lock().map(|c| c.len()).unwrap_or(0)
    }

    fn cache_get(&self, key: &str) -> Option<G2pResult> {
        let cache = self.cache.lock().ok()?;
        cache
            .iter()
            .find(|entry| entry.key == key)
            .map(|entry| entry.result.clone())
    }

    fn cache_put(&self, key: String, result: G2pResult) {
        let mut cache = match self.cache.lock() {
            Ok(c) => c,
            Err(_) => return,
        };
        let mut set = match self.cache_set.lock() {
            Ok(s) => s,
            Err(_) => return,
        };
        if set.contains(&key) {
            return;
        }
        if cache.len() >= MAX_CACHE_SIZE {
            if let Some(old) = cache.pop_front() {
                set.remove(&old.key);
            }
        }
        set.insert(key.clone());
        cache.push_back(CacheEntry { key, result });
    }

    fn fallback_result(normalized: &str) -> G2pResult {
        G2pResult::from_phones(
            normalized.to_string(),
            vec!["SP".to_string()],
            vec![1],
            None,
            None,
        )
    }
}

impl G2p for JapaneseG2p {
    fn process(&self, text: &str, _priority_mode: Option<i32>) -> Result<G2pResult, TtsError> {
        if text.trim().is_empty() {
            return Ok(Self::fallback_result(""));
        }

        let normalized = japanese_text_norm::normalize(text);

        if let Some(cached) = self.cache_get(&normalized) {
            return Ok(cached);
        }

        // Custom dictionary exact match (legacy dictionary is case-insensitive).
        if let Some(custom_phones) = self.custom_dict.get(&normalized.to_lowercase()) {
            let result = G2pResult::from_phones(
                normalized.clone(),
                custom_phones.clone(),
                vec![1; custom_phones.len()],
                None,
                None,
            );
            return Ok(result);
        }

        let backend = match &self.backend {
            Some(b) => b,
            None => {
                return Err(TtsError::resource_missing(
                    "Japanese label backend (OpenJTalk)",
                    Some(self.dict_dir.clone()),
                ));
            }
        };

        // Serialize backend calls to match OpenJTalk's non-thread-safe API.
        let labels = {
            let _guard = self
                .call_lock
                .lock()
                .map_err(|_| TtsError::inference("Japanese G2P lock poisoned"))?;
            backend.get_labels(&normalized)?
        };

        if labels.is_empty() {
            return Ok(Self::fallback_result(&normalized));
        }

        let (mut phones, _unknown) = extract_phones_from_labels(&labels);
        if phones.is_empty() {
            phones.push("SP".to_string());
        }
        while phones.len() > 1 && phones[0] == "SP" {
            phones.remove(0);
        }
        while phones.len() > 1 && phones.last().map(|p| p == "SP").unwrap_or(false) {
            phones.pop();
        }
        if phones.is_empty() {
            phones.push("SP".to_string());
        }

        let word2ph = vec![1; phones.len()];
        let result = G2pResult::from_phones(normalized.clone(), phones, word2ph, None, None);

        self.cache_put(normalized, result.clone());
        Ok(result)
    }
}

fn load_custom_dict(path: &Path) -> Result<HashMap<String, Vec<String>>, TtsError> {
    let text = read_text_file(path, "Japanese custom dictionary")?;
    let mut map = HashMap::new();
    for line in text.lines() {
        if line.trim().is_empty() || line.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = line.split('\t').collect();
        if parts.len() >= 2 {
            let word = parts[0].trim().to_lowercase();
            let phones: Vec<String> = parts[1]
                .split(' ')
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .collect();
            map.insert(word, phones);
        }
    }
    Ok(map)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dict_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../resources/shared/g2p/dicts/japanese/open_jtalk_dic_utf_8-1.11")
    }

    struct StubBackend;
    impl JapaneseLabelBackend for StubBackend {
        fn get_labels(&self, _text: &str) -> Result<Vec<String>, TtsError> {
            Ok(vec![
                "xx^xx-sil+sil:0".to_string(),
                "xx^sil-k+o:0".to_string(),
                "sil^k-o+sil:0".to_string(),
                "xx^o-sil+sil:0".to_string(),
            ])
        }
    }

    #[test]
    fn rejects_missing_backend_instead_of_fabricating_phones() {
        let g2p = JapaneseG2p::load(&JapaneseG2pConfig::new(dict_dir())).unwrap();
        let err = g2p.process("こんにちは", None).unwrap_err();
        assert_eq!(err.kind(), soltts_contract::TtsErrorKind::ResourceMissing);
    }

    #[test]
    fn maps_labels_and_trims_sp() {
        let g2p = JapaneseG2p::load(&JapaneseG2pConfig::new(dict_dir()))
            .unwrap()
            .with_backend(Box::new(StubBackend));
        let res = g2p.process("こんにちは", None).unwrap();
        assert_eq!(res.phones, vec!["k", "o"]);
        assert_eq!(res.word2ph, vec![1, 1]);
    }

    #[test]
    fn empty_input_returns_sp() {
        let g2p = JapaneseG2p::load(&JapaneseG2pConfig::new(dict_dir())).unwrap();
        let res = g2p.process("", None).unwrap();
        assert_eq!(res.phones, vec!["SP"]);
    }

    #[test]
    fn backend_error_is_propagated() {
        struct Failing;
        impl JapaneseLabelBackend for Failing {
            fn get_labels(&self, _: &str) -> Result<Vec<String>, TtsError> {
                Err(TtsError::inference("openjtalk failed"))
            }
        }
        let g2p = JapaneseG2p::load(&JapaneseG2pConfig::new(dict_dir()))
            .unwrap()
            .with_backend(Box::new(Failing));
        let err = g2p.process("今日", None).unwrap_err();
        assert_eq!(err.kind(), soltts_contract::TtsErrorKind::Inference);
    }

    #[test]
    fn custom_dict_beats_backend() {
        let dir = std::env::temp_dir().join(format!("soltts_jp_custom_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let custom = dir.join("custom.txt");
        std::fs::write(&custom, "こんにちは\ta k i b a r a\n").unwrap();
        let mut cfg = JapaneseG2pConfig::new(dict_dir());
        cfg.custom_dict_path = Some(custom.clone());
        let g2p = JapaneseG2p::load(&cfg).unwrap();
        let res = g2p.process("こんにちは", None).unwrap();
        assert_eq!(res.phones, vec!["a", "k", "i", "b", "a", "r", "a"]);
        let _ = std::fs::remove_file(&custom);
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn dictionary_dir_validation_reports_missing_file() {
        let tmp =
            std::env::temp_dir().join(format!("soltts_jp_dict_missing_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&tmp);
        let err = JapaneseG2p::load(&JapaneseG2pConfig::new(&tmp)).unwrap_err();
        assert_eq!(err.kind(), soltts_contract::TtsErrorKind::ResourceMissing);
        let _ = std::fs::remove_dir(&tmp);
    }
}
