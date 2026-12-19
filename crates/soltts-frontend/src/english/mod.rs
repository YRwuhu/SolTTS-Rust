//! English G2P processor ported from `EnglishG2P.cs`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use regex::Regex;
use soltts_contract::TtsError;

use crate::g2p::{G2p, G2pResult};
use crate::symbols;
use crate::text_norm::english as english_text_norm;
use crate::util::{read_text_file, require_dir, require_file};

pub mod neural_g2p;
pub mod pos_tagger;
pub mod word_segmenter;

pub use neural_g2p::{EnglishNeuralG2p, NeuralG2p};
pub use pos_tagger::EnglishPosTagger;
pub use word_segmenter::EnglishWordSegmenter;

/// Path configuration for [`EnglishG2p::load`].
#[derive(Debug, Clone)]
pub struct EnglishG2pConfig {
    pub cmu_dict_path: PathBuf,
    pub neural_g2p_model_path: Option<PathBuf>,
    pub custom_dict_path: Option<PathBuf>,
    pub pos_tagger_dir: Option<PathBuf>,
    pub word_segment_dir: Option<PathBuf>,
    pub special_dict_path: Option<PathBuf>,
    pub priority_mode: i32,
}

impl EnglishG2pConfig {
    pub fn new(cmu_dict_path: impl Into<PathBuf>) -> Self {
        Self {
            cmu_dict_path: cmu_dict_path.into(),
            neural_g2p_model_path: None,
            custom_dict_path: None,
            pos_tagger_dir: None,
            word_segment_dir: None,
            special_dict_path: None,
            priority_mode: 0,
        }
    }
}

/// English G2P processor.
pub struct EnglishG2p {
    cmu_dict: HashMap<String, Vec<String>>,
    custom_dict: HashMap<String, Vec<String>>,
    special_dict: HashMap<String, Vec<String>>,
    manual_dict: HashMap<&'static str, Vec<&'static str>>,
    pos_tagger: Option<EnglishPosTagger>,
    word_segmenter: Option<EnglishWordSegmenter>,
    neural_g2p: Option<Box<dyn NeuralG2p>>,
    priority_mode: i32,
}

impl EnglishG2p {
    /// Load English resources. `cmu_dict_path` is required; optional paths are
    /// only loaded when supplied, and a supplied missing path is an error.
    pub fn load(config: &EnglishG2pConfig) -> Result<Self, TtsError> {
        require_file(&config.cmu_dict_path, "CMU pronunciation dictionary")?;
        let cmu_dict = load_cmu_dict(&config.cmu_dict_path)?;

        let path_opt = |p: &Option<PathBuf>| -> Option<PathBuf> {
            p.as_ref()
                .filter(|path| !path.as_os_str().is_empty())
                .cloned()
        };

        let custom_dict = match path_opt(&config.custom_dict_path) {
            Some(path) => {
                require_file(&path, "English custom dictionary")?;
                load_user_dict(&path, "English custom dictionary")?
            }
            None => HashMap::new(),
        };
        let special_dict = match path_opt(&config.special_dict_path) {
            Some(path) => {
                require_file(&path, "English special dictionary")?;
                load_user_dict(&path, "English special dictionary")?
            }
            None => HashMap::new(),
        };

        let pos_tagger = match path_opt(&config.pos_tagger_dir) {
            Some(dir) => {
                require_dir(&dir, "English POS tagger directory")?;
                Some(EnglishPosTagger::load(&dir)?)
            }
            None => None,
        };
        let word_segmenter = match path_opt(&config.word_segment_dir) {
            Some(dir) => {
                require_dir(&dir, "English word segmenter directory")?;
                Some(EnglishWordSegmenter::load(&dir)?)
            }
            None => None,
        };
        let neural_g2p: Option<Box<dyn NeuralG2p>> = match path_opt(&config.neural_g2p_model_path) {
            Some(path) => Some(Box::new(EnglishNeuralG2p::load(&path)?)),
            None => None,
        };

        Ok(Self {
            cmu_dict,
            custom_dict,
            special_dict,
            manual_dict: build_manual_dict(),
            pos_tagger,
            word_segmenter,
            neural_g2p,
            priority_mode: config.priority_mode,
        })
    }

    /// Replace the neural G2P implementation with an injected adapter.
    pub fn with_neural_g2p(mut self, neural: Box<dyn NeuralG2p>) -> Self {
        self.neural_g2p = Some(neural);
        self
    }

    pub fn has_pos_tagger(&self) -> bool {
        self.pos_tagger.is_some()
    }

    pub fn has_word_segmenter(&self) -> bool {
        self.word_segmenter.is_some()
    }

    pub fn has_neural_g2p(&self) -> bool {
        self.neural_g2p.is_some()
    }

    pub fn priority_mode(&self) -> i32 {
        self.priority_mode
    }

    fn query_word(
        &self,
        word: &str,
        tag: Option<&str>,
        priority_mode: i32,
    ) -> Result<Vec<String>, TtsError> {
        let lower = word.to_lowercase();

        if let Some(custom_phones) = self.custom_dict.get(&lower) {
            return Ok(custom_phones.clone());
        }
        if let Some(special_phones) = self.special_dict.get(&lower) {
            return Ok(special_phones.clone());
        }
        if priority_mode == 2 {
            if let Some(neural) = &self.neural_g2p {
                let model_phones = neural.predict(&lower)?;
                if !model_phones.is_empty() {
                    return Ok(model_phones);
                }
            }
        }

        // Advanced homograph handling (uses the configured property in the
        // legacy implementation, not the per-call override).
        if self.priority_mode != 2 {
            if let Some(tag) = tag {
                if let Some(phones) = self.homograph_phones(&lower, tag) {
                    return Ok(phones);
                }
            }
        }

        if lower == "a" {
            return Ok(vec!["AH0".to_string()]);
        }

        if let Some(phonemes) = self.cmu_dict.get(&lower) {
            let is_common_short_word = matches!(
                lower.as_str(),
                "i" | "a" | "o" | "an" | "am" | "is" | "it" | "in" | "on" | "or" | "at" | "to"
            );
            if phonemes.len() >= 2 || is_common_short_word {
                return Ok(phonemes.clone());
            }
        }

        if let Some(manual) = self.manual_dict.get(lower.as_str()) {
            return Ok(manual.iter().map(|s| s.to_string()).collect());
        }

        // CamelCase fallback.
        let split1 = camel_abbrev_re().replace_all(word, "$1 $2");
        let split2 = camel_acronym_re().replace_all(&split1, "$1 $2");
        if split2 != word {
            let parts: Vec<&str> = split2.split(' ').filter(|p| !p.is_empty()).collect();
            if parts.len() > 1 {
                let mut combined = Vec::new();
                for (j, part) in parts.iter().enumerate() {
                    let part_phones = self.query_word(part, None, priority_mode)?;
                    let ends_with_sp = part_phones.last().map(|p| p == "SP").unwrap_or(false);
                    let part_nonempty = !part_phones.is_empty();
                    combined.extend(part_phones);
                    if j < parts.len() - 1 && part_nonempty && !ends_with_sp {
                        combined.push("SP".to_string());
                    }
                }
                return Ok(combined);
            }
        }

        // Compound word segmentation.
        if let Some(segmenter) = &self.word_segmenter {
            let segments = segmenter.segment(&lower);
            if segments.len() > 1 {
                let mut combined = Vec::new();
                for segment in &segments {
                    let seg_phones = self.query_word(segment, None, priority_mode)?;
                    combined.extend(seg_phones.into_iter().filter(|p| p != "SP"));
                }
                if !combined.is_empty() {
                    return Ok(combined);
                }
            }
        }

        // Possessives.
        if lower.ends_with("'s") && lower.len() > 2 {
            let base = &lower[..lower.len() - 2];
            let mut base_pron = self.query_word(base, tag, priority_mode)?;
            if !base_pron.is_empty() {
                let last_ph = base_pron.last().cloned().unwrap_or_default();
                let starts_any =
                    |prefixes: &[&str]| -> bool { prefixes.iter().any(|s| last_ph.starts_with(s)) };
                if starts_any(&["S", "Z", "SH", "ZH", "CH", "JH"]) {
                    base_pron.push("AH0".to_string());
                    base_pron.push("Z".to_string());
                } else if starts_any(&["P", "T", "K", "F", "TH"]) {
                    base_pron.push("S".to_string());
                } else {
                    base_pron.push("Z".to_string());
                }
                return Ok(base_pron);
            }
        }

        // Neural G2P or spell-out.
        let mut oov_phones: Vec<String> = Vec::new();
        if priority_mode != 1 && priority_mode != 2 {
            if let Some(neural) = &self.neural_g2p {
                oov_phones = neural.predict(&lower)?;
            }
        }
        if oov_phones.is_empty() {
            for c in lower.chars() {
                let key = c.to_string();
                if let Some(letter_phones) = self.manual_dict.get(key.as_str()) {
                    oov_phones.extend(letter_phones.iter().map(|s| s.to_string()));
                }
            }
        }
        if oov_phones.is_empty() {
            oov_phones.push("SP".to_string());
        }
        Ok(oov_phones)
    }

    fn homograph_phones(&self, lower: &str, tag: &str) -> Option<Vec<String>> {
        let s = |vals: &[&str]| -> Vec<String> { vals.iter().map(|v| v.to_string()).collect() };
        match lower {
            "read" => Some(if tag == "VBD" || tag == "VBN" {
                s(&["R", "EH1", "D"])
            } else {
                s(&["R", "IY1", "D"])
            }),
            "lead" => Some(if tag == "NN" {
                s(&["L", "EH1", "D"])
            } else {
                s(&["L", "IY1", "D"])
            }),
            "live" => Some(if tag.starts_with("JJ") || tag.starts_with("RB") {
                s(&["L", "AY1", "V"])
            } else {
                s(&["L", "IH1", "V"])
            }),
            "record" | "records" => {
                let is_plural = lower.ends_with('s');
                let mut p = if tag.starts_with("VB") {
                    s(&["R", "IH0", "K", "AO1", "R", "D"])
                } else {
                    s(&["R", "EH1", "K", "ER0", "D"])
                };
                if is_plural {
                    p.push("Z".to_string());
                }
                Some(p)
            }
            "object" | "objects" => {
                let is_plural = lower.ends_with('s');
                let mut p = if tag.starts_with("VB") {
                    s(&["AH0", "B", "JH", "EH1", "K", "T"])
                } else {
                    s(&["AA1", "B", "JH", "EH0", "K", "T"])
                };
                if is_plural {
                    p.push("S".to_string());
                }
                Some(p)
            }
            "desert" | "deserts" => {
                let is_plural = lower.ends_with('s');
                let mut p = if tag.starts_with("VB") {
                    s(&["D", "IH0", "Z", "ER1", "T"])
                } else {
                    s(&["D", "EH1", "Z", "ER0", "T"])
                };
                if is_plural {
                    p.push("S".to_string());
                }
                Some(p)
            }
            "content" | "contents" => {
                let is_plural = lower.ends_with('s');
                let mut p = if tag.starts_with("JJ") || tag.starts_with("VB") {
                    s(&["K", "AH0", "N", "T", "EH1", "N", "T"])
                } else {
                    s(&["K", "AA1", "N", "T", "EH0", "N", "T"])
                };
                if is_plural {
                    p.push("S".to_string());
                }
                Some(p)
            }
            "present" | "presents" => {
                let is_verb = tag.starts_with("VB");
                let is_plural = lower.ends_with('s');
                let mut p = if is_verb {
                    s(&["P", "R", "IY0", "Z", "EH1", "N", "T"])
                } else {
                    s(&["P", "R", "EH1", "Z", "AH0", "N", "T"])
                };
                if is_plural {
                    p.push("S".to_string());
                }
                Some(p)
            }
            _ => None,
        }
    }
}

impl G2p for EnglishG2p {
    fn process(&self, text: &str, priority_mode: Option<i32>) -> Result<G2pResult, TtsError> {
        let effective_mode = priority_mode.unwrap_or(self.priority_mode);
        let normalized = english_text_norm::normalize(text);
        let words = split_english_tokens(&normalized);

        let alphabetic_words: Vec<String> = words
            .iter()
            .filter(|w| w.chars().any(|c| c.is_ascii_alphabetic()))
            .map(|w| w.trim().to_string())
            .filter(|w| !w.is_empty())
            .collect();
        let tags: Vec<String> = match &self.pos_tagger {
            Some(tagger) if !alphabetic_words.is_empty() => tagger.tag(&alphabetic_words),
            _ => Vec::new(),
        };

        let mut phones: Vec<String> = Vec::new();
        let mut word2ph: Vec<i32> = Vec::new();
        let mut alpha_idx = 0usize;

        for (i, word) in words.iter().enumerate() {
            if word.trim().is_empty() {
                continue;
            }
            let is_alpha = word.chars().any(|c| c.is_ascii_alphabetic());
            let current_tag = if is_alpha && alpha_idx < tags.len() {
                let t = tags[alpha_idx].clone();
                alpha_idx += 1;
                Some(t)
            } else {
                None
            };

            let q_res: Vec<String> = if symbols::is_punctuation(word) {
                vec![word.clone()]
            } else if !is_alpha {
                Vec::new()
            } else {
                self.query_word(word, current_tag.as_deref(), effective_mode)?
            };

            if !q_res.is_empty() {
                phones.extend(q_res.iter().cloned());
                let mut ph_count = q_res.len() as i32;
                if i < words.len() - 1 {
                    let next_word = words[i + 1].trim();
                    if !next_word.is_empty() && !next_punctuation_re().is_match(next_word) {
                        phones.push("SP".to_string());
                        ph_count += 1;
                    }
                }
                word2ph.push(ph_count);
            }
        }

        while phones.len() < 3 {
            phones.push("SP".to_string());
            word2ph.push(1);
        }

        Ok(G2pResult::from_phones(
            normalized, phones, word2ph, None, None,
        ))
    }
}

fn next_punctuation_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^[\.,!?;:\(\)\[\]]$").unwrap())
}

fn camel_abbrev_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"([a-z])([A-Z])").unwrap())
}

fn camel_acronym_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"([A-Z]+)([A-Z][a-z])").unwrap())
}

fn split_english_tokens(text: &str) -> Vec<String> {
    let mut result = Vec::new();
    let mut last = 0usize;
    let push_if_nonempty = |s: &str, out: &mut Vec<String>| {
        if !s.is_empty() {
            out.push(s.to_string());
        }
    };
    for c in text.char_indices() {
        let (idx, ch) = c;
        if ch.is_whitespace()
            || matches!(
                ch,
                ',' | '.' | '!' | '?' | ';' | ':' | '(' | ')' | '[' | ']'
            )
        {
            if idx > last {
                push_if_nonempty(&text[last..idx], &mut result);
            }
            push_if_nonempty(&text[idx..idx + ch.len_utf8()], &mut result);
            last = idx + ch.len_utf8();
        }
    }
    if last < text.len() {
        push_if_nonempty(&text[last..], &mut result);
    }
    result
}

fn load_cmu_dict(path: &Path) -> Result<HashMap<String, Vec<String>>, TtsError> {
    let text = read_text_file(path, "CMU pronunciation dictionary")?;
    let mut map = HashMap::new();
    for line in text.lines() {
        if line.starts_with(";;;") || line.trim().is_empty() {
            continue;
        }
        let parts: Vec<&str> = line
            .split(|c| c == ' ' || c == '\t')
            .filter(|s| !s.is_empty())
            .collect();
        if parts.len() < 2 {
            continue;
        }
        let mut word = parts[0];
        if let Some(paren) = word.find('(') {
            if paren > 0 {
                word = &word[..paren];
            }
        }
        let lower = word.to_lowercase();
        if matches!(lower.as_str(), "ae" | "ai" | "ar" | "ios" | "hud" | "os") {
            continue;
        }
        if map.contains_key(&lower) {
            continue;
        }
        map.insert(lower, parts[1..].iter().map(|s| s.to_string()).collect());
    }
    if map.is_empty() {
        return Err(TtsError::model_load(
            "CMU pronunciation dictionary",
            format!("no usable entries in '{}'", path.display()),
        ));
    }
    Ok(map)
}

fn load_user_dict(path: &Path, resource: &str) -> Result<HashMap<String, Vec<String>>, TtsError> {
    let text = read_text_file(path, resource)?;
    let mut map = HashMap::new();
    for line in text.lines() {
        if line.trim().is_empty() || line.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = line.split('\t').collect();
        if parts.len() >= 2 {
            let word = parts[0].trim().to_lowercase();
            let phonemes: Vec<String> = parts[1]
                .split(' ')
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .collect();
            map.insert(word, phonemes);
        }
    }
    Ok(map)
}

fn build_manual_dict() -> HashMap<&'static str, Vec<&'static str>> {
    let entries: &[(&'static str, &[&'static str])] = &[
        ("a", &["EY1"]),
        ("b", &["B", "IY1"]),
        ("c", &["S", "IY1"]),
        ("d", &["D", "IY1"]),
        ("e", &["IY1", "IY0", "SP"]),
        ("f", &["EH1", "F"]),
        ("g", &["JH", "IY1"]),
        ("h", &["EY1", "CH"]),
        ("i", &["AY1"]),
        ("j", &["JH", "EY1"]),
        ("k", &["K", "EY1"]),
        ("l", &["EH1", "L"]),
        ("m", &["EH1", "M"]),
        ("n", &["EH1", "N"]),
        ("o", &["OW1", "SP"]),
        ("p", &["P", "IY1"]),
        ("q", &["K", "Y", "Y", "UW1"]),
        ("r", &["AA1", "R"]),
        ("s", &["EH1", "S"]),
        ("t", &["T", "IY1"]),
        ("u", &["Y", "UW1"]),
        ("v", &["V", "IY1"]),
        ("w", &["D", "AH1", "B", "L", "Y", "UW1"]),
        ("x", &["EH1", "K", "S"]),
        ("y", &["W", "AY1"]),
        ("z", &["Z", "IY1", "SP"]),
    ];
    entries.iter().map(|(k, v)| (*k, v.to_vec())).collect()
}
