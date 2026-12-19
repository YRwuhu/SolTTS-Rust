//! Chinese G2P processor, port of `ChineseG2P.cs`.

pub mod jieba;
pub mod tone_lists;
pub mod tone_sandhi;

use std::collections::HashMap;
use std::path::Path;

use soltts_contract::TtsError;
use unicode_categories::UnicodeCategories;

use crate::g2p::{G2p, G2pResult};
use crate::symbols;
use crate::text_norm::chinese as chinese_text_norm;
use crate::util::{read_json_file, read_text_file, require_dir, require_file};

use jieba::JiebaSegmenter;
use tone_sandhi::ErhuaProcessor;

/// Chinese G2P backed by jieba POS segmentation, pinyin dictionary, polyphone
/// corrections, tone sandhi and erhua.
pub struct ChineseG2p {
    segmenter: JiebaSegmenter,
    pinyin_to_phonemes: HashMap<String, Vec<String>>,
    word_to_pinyin: HashMap<String, Vec<String>>,
    custom_word_to_pinyin: HashMap<String, Vec<String>>,
    polyphonic: HashMap<String, Vec<String>>,
    erhua: ErhuaProcessor,
}

impl ChineseG2p {
    /// Load the Chinese G2P resources.
    ///
    /// Missing core resources (vocab, pinyin dictionary, polyphonic JSON, jieba
    /// dictionary directory) return `ResourceMissing` instead of silently
    /// producing degraded phonemes.
    pub fn load(
        vocab_path: &Path,
        pinyin_dict_path: &Path,
        custom_dict_path: Option<&Path>,
        polyphonic_json_path: &Path,
        jieba_dict_dir: &Path,
    ) -> Result<Self, TtsError> {
        require_file(vocab_path, "opencpop vocabulary")?;
        require_file(pinyin_dict_path, "mandarin pinyin dictionary")?;
        require_file(polyphonic_json_path, "polyphonic dictionary")?;
        require_dir(jieba_dict_dir, "jieba dictionary directory")?;

        let segmenter = JiebaSegmenter::load(jieba_dict_dir)?;
        let pinyin_to_phonemes = load_vocab(vocab_path)?;
        let word_to_pinyin = load_pinyin_dict(pinyin_dict_path)?;
        let mut custom_word_to_pinyin = HashMap::new();
        if let Some(path) = custom_dict_path {
            if !path.as_os_str().is_empty() {
                require_file(path, "custom dictionary")?;
                custom_word_to_pinyin = load_custom_dict(path)?;
            }
        }
        let polyphonic = read_json_file(polyphonic_json_path, "polyphonic dictionary")?;

        Ok(Self {
            segmenter,
            pinyin_to_phonemes,
            word_to_pinyin,
            custom_word_to_pinyin,
            polyphonic,
            erhua: ErhuaProcessor::new(),
        })
    }

    /// Build from an already constructed segmenter (useful for tests and callers
    /// that share a segmenter).
    pub fn from_parts(
        segmenter: JiebaSegmenter,
        pinyin_to_phonemes: HashMap<String, Vec<String>>,
        word_to_pinyin: HashMap<String, Vec<String>>,
        custom_word_to_pinyin: HashMap<String, Vec<String>>,
        polyphonic: HashMap<String, Vec<String>>,
    ) -> Self {
        Self {
            segmenter,
            pinyin_to_phonemes,
            word_to_pinyin,
            custom_word_to_pinyin,
            polyphonic,
            erhua: ErhuaProcessor::new(),
        }
    }

    fn get_pinyin(&self, word: &str) -> Vec<String> {
        if let Some(custom) = self.custom_word_to_pinyin.get(word) {
            return custom.clone();
        }
        if let Some(dict) = self.word_to_pinyin.get(word) {
            return dict.clone();
        }
        let mut result = Vec::new();
        for ch in word.chars() {
            let s = ch.to_string();
            if let Some(custom) = self.custom_word_to_pinyin.get(&s) {
                if let Some(first) = custom.first() {
                    result.push(first.clone());
                } else {
                    result.push("SP".to_string());
                }
            } else if let Some(dict) = self.word_to_pinyin.get(&s) {
                if let Some(first) = dict.first() {
                    result.push(first.clone());
                } else {
                    result.push("SP".to_string());
                }
            } else {
                result.push("SP".to_string());
            }
        }
        result
    }

    fn correct_pronunciation(&self, word: &str, finals: &[String]) -> Vec<String> {
        if let Some(corrected) = self.polyphonic.get(word) {
            if corrected.len() == finals.len() {
                return corrected.clone();
            }
        }
        finals.to_vec()
    }

    fn split_pinyin(&self, pinyins: &[String]) -> (Vec<String>, Vec<String>) {
        let mut initials = Vec::with_capacity(pinyins.len());
        let mut finals = Vec::with_capacity(pinyins.len());
        for py in pinyins {
            if py == "SP" {
                initials.push(String::new());
                finals.push("SP".to_string());
                continue;
            }
            let last = py.chars().last();
            let tone = last.filter(|c| c.is_number_decimal_digit()).unwrap_or('5');
            let pure: String = if last.map(|c| c.is_number_decimal_digit()).unwrap_or(false) {
                py.chars().take(py.chars().count() - 1).collect()
            } else {
                py.clone()
            };
            if let Some(ps) = self.pinyin_to_phonemes.get(&pure) {
                if ps.len() > 1 {
                    initials.push(ps[0].clone());
                    finals.push(format!("{}{}", ps[1], tone));
                } else if let Some(first) = ps.first() {
                    initials.push(String::new());
                    finals.push(format!("{}{}", first, tone));
                } else {
                    initials.push(String::new());
                    finals.push(py.clone());
                }
            } else {
                initials.push(String::new());
                finals.push(py.clone());
            }
        }
        (initials, finals)
    }

    fn process_native(&self, text: &str) -> G2pResult {
        let content = text.trim_matches(|c| c == '{' || c == '}');
        let mut phones = Vec::new();
        let mut word2ph = Vec::new();
        let units: Vec<&str> = content
            .split("}{")
            .flat_map(|s| s.split(' '))
            .filter(|s| !s.is_empty())
            .collect();
        for unit in units {
            let last = unit.chars().last();
            let ends_digit = last.map(|c| c.is_number_decimal_digit()).unwrap_or(false);
            if ends_digit || self.pinyin_to_phonemes.contains_key(unit) {
                let tone = if ends_digit { last.unwrap() } else { '5' };
                let pure: String = if ends_digit {
                    unit.chars().take(unit.chars().count() - 1).collect()
                } else {
                    unit.to_string()
                };
                if let Some(ps) = self.pinyin_to_phonemes.get(&pure) {
                    if ps.len() >= 2 {
                        phones.push(ps[0].clone());
                        phones.push(format!("{}{}", ps[1], tone));
                        word2ph.push(2);
                    } else if let Some(first) = ps.first() {
                        phones.push(first.clone());
                        word2ph.push(1);
                    } else {
                        phones.push(unit.to_string());
                        word2ph.push(1);
                    }
                } else {
                    phones.push(unit.to_string());
                    word2ph.push(1);
                }
            } else {
                phones.push(unit.to_string());
                word2ph.push(1);
            }
        }
        G2pResult::from_phones(text.to_string(), phones, word2ph, None, None)
    }
}

impl G2p for ChineseG2p {
    fn process(&self, text: &str, _priority_mode: Option<i32>) -> Result<G2pResult, TtsError> {
        if text.starts_with('{') && text.ends_with('}') {
            return Ok(self.process_native(text));
        }

        let normalized = chinese_text_norm::normalize(text);
        let processed = normalized
            .replace('，', ",")
            .replace('。', ".")
            .replace('！', "!")
            .replace('？', "?");

        let raw_segments = self.segmenter.cut(&processed);
        let segments = tone_sandhi::pre_merge_for_modify(raw_segments);

        let mut final_phones: Vec<String> = Vec::new();
        let mut word2ph_list: Vec<i32> = Vec::new();

        for (word, pos) in segments {
            let is_punct = symbols::is_punctuation(&word)
                || (!word.is_empty()
                    && word.chars().all(|c| c.is_punctuation() || c.is_separator()));
            if is_punct {
                final_phones.push(if word == " " {
                    "SP".to_string()
                } else {
                    word.clone()
                });
                word2ph_list.push(1);
                continue;
            }

            let mut pinyins = self.get_pinyin(&word);
            if pinyins.is_empty() || pinyins[0] == "SP" {
                for _ in word.chars() {
                    final_phones.push("SP".to_string());
                    word2ph_list.push(1);
                }
                continue;
            }

            pinyins = self.correct_pronunciation(&word, &pinyins);
            pinyins = tone_sandhi::modify_tones(&word, &pos, pinyins);

            let (initials, finals) = self.split_pinyin(&pinyins);
            let (initials, finals) = self.erhua.merge_erhua(initials, finals, &word, &pos);

            for i in 0..finals.len() {
                let ini = &initials[i];
                let fin = &finals[i];
                let mut phone_count = 0;
                if !ini.is_empty() {
                    final_phones.push(ini.clone());
                    phone_count += 1;
                }
                if !fin.is_empty() {
                    final_phones.push(fin.clone());
                    phone_count += 1;
                }
                word2ph_list.push(phone_count);
            }
        }

        Ok(G2pResult::from_phones(
            normalized,
            final_phones,
            word2ph_list,
            None,
            None,
        ))
    }
}

fn load_vocab(path: &Path) -> Result<HashMap<String, Vec<String>>, TtsError> {
    let text = read_text_file(path, "opencpop vocabulary")?;
    let mut map = HashMap::new();
    for line in text.lines() {
        let parts: Vec<&str> = line.split('\t').collect();
        if parts.len() >= 2 {
            let phones: Vec<String> = parts[1]
                .split(' ')
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .collect();
            map.insert(parts[0].to_string(), phones);
        }
    }
    if map.is_empty() {
        return Err(TtsError::model_load(
            "opencpop_vocab",
            format!("no usable entries in '{}'", path.display()),
        ));
    }
    Ok(map)
}

fn load_pinyin_dict(path: &Path) -> Result<HashMap<String, Vec<String>>, TtsError> {
    let text = read_text_file(path, "mandarin pinyin dictionary")?;
    let mut map = HashMap::new();
    for line in text.lines() {
        let parts: Vec<&str> = line.split('\t').collect();
        if parts.len() >= 2 {
            let pinyins: Vec<String> = parts[1]
                .split(' ')
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .collect();
            map.insert(parts[0].to_string(), pinyins);
        }
    }
    if map.is_empty() {
        return Err(TtsError::model_load(
            "mandarin_pinyin_dict",
            format!("no usable entries in '{}'", path.display()),
        ));
    }
    Ok(map)
}

fn load_custom_dict(path: &Path) -> Result<HashMap<String, Vec<String>>, TtsError> {
    let text = read_text_file(path, "custom dictionary")?;
    let mut map = HashMap::new();
    for line in text.lines() {
        if line.trim().is_empty() || line.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = line.split('\t').collect();
        if parts.len() >= 2 {
            let pinyins: Vec<String> = parts[1]
                .split(' ')
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .collect();
            map.insert(parts[0].to_string(), pinyins);
        }
    }
    Ok(map)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn dict_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../resources/shared/g2p/dicts/chinese")
    }

    fn g2p() -> ChineseG2p {
        let dir = dict_dir();
        ChineseG2p::load(
            &dir.join("opencpop-strict.txt"),
            &dir.join("mandarin_pinyin.dict"),
            None,
            &dir.join("polyphonic.json"),
            &dir.join("jieba"),
        )
        .expect("load Chinese G2P resources")
    }

    fn pinyin_at(res: &G2pResult, char_idx: usize) -> String {
        let start: usize = res.word2ph[..char_idx].iter().map(|v| *v as usize).sum();
        let count = res.word2ph[char_idx] as usize;
        res.phones[start..start + count].concat()
    }

    #[test]
    fn basic_g2p_applies_third_tone_sandhi() {
        let res = g2p().process("你好", None).unwrap();
        assert!(res.phones.contains(&"n".to_string()));
        assert!(res.phones.contains(&"i2".to_string()));
        assert!(res.phones.contains(&"h".to_string()));
        assert!(res.phones.contains(&"ao3".to_string()));
    }

    #[test]
    fn yi_sandhi_in_digit_sequence() {
        let res = g2p().process("一二三", None).unwrap();
        assert_eq!(res.phones[1], "i2");
    }

    #[test]
    fn polyphonic_dictionary_correction() {
        let res = g2p().process("湖泊", None).unwrap();
        assert_eq!(pinyin_at(&res, 0), "hu2");
        assert_eq!(pinyin_at(&res, 1), "po1");
    }

    #[test]
    fn erhua_is_merged() {
        let res = g2p().process("小院儿", None).unwrap();
        assert!(res.phones.iter().any(|p| p.contains("er")));
    }

    #[test]
    fn native_mode_parses_pinyin_units() {
        let res = g2p().process("{ni3}{hao3}", None).unwrap();
        assert_eq!(res.phones, vec!["n", "i3", "h", "ao3"]);
    }
}
