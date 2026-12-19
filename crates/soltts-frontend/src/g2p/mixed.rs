//! Mixed-language G2P processor ported from `MixedLanguageG2P.cs`.
//!
//! Routes Chinese, English, Japanese, numbers and punctuation to the
//! appropriate processor, tracks per-phoneme language tags and segments for
//! segmented BERT extraction, enforces the allowed-language whitelist, and
//! applies the legacy trailing punctuation and minimum-length SP padding.

use std::collections::HashSet;

use soltts_contract::TtsError;
use unicode_categories::UnicodeCategories;

use crate::chinese::ChineseG2p;
use crate::english::EnglishG2p;
use crate::g2p::tagged_text::{self, TextSegmentType};
use crate::g2p::{G2p, G2pResult, LanguageSegment, PhoneLanguage};
use crate::japanese::JapaneseG2p;
use crate::symbols;
use crate::text_norm::english::normalize_symbols;

/// Minimum number of phonemes; shorter outputs are padded with leading `SP`.
pub const MIN_PHONES: usize = 6;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Language {
    Chinese,
    English,
    Japanese,
    Han,
    Numeric,
    Punctuation,
    Symbol,
    Other,
}

impl Language {
    #[allow(dead_code)]
    fn phone_language(self) -> Option<PhoneLanguage> {
        match self {
            Self::Chinese => Some(PhoneLanguage::Chinese),
            Self::English => Some(PhoneLanguage::English),
            Self::Japanese => Some(PhoneLanguage::Japanese),
            Self::Punctuation | Self::Symbol | Self::Other => Some(PhoneLanguage::Other),
            Self::Han | Self::Numeric => None,
        }
    }
}

/// Mixed-language G2P processor.
pub struct MixedLanguageG2p {
    chinese: ChineseG2p,
    english: EnglishG2p,
    japanese: Option<JapaneseG2p>,
    allowed_languages: HashSet<Language>,
    debug: bool,
}

impl MixedLanguageG2p {
    /// Create a processor with an allowed-language whitelist (legacy codes
    /// `zh`/`chs`, `en`, `ja`/`jp`). An empty/unparseable list falls back to
    /// `[zh, en]`, matching `MixedLanguageG2P.ParseLanguages`.
    pub fn new(
        chinese: ChineseG2p,
        english: EnglishG2p,
        japanese: Option<JapaneseG2p>,
        allowed_languages: Option<&[String]>,
    ) -> Self {
        let allowed = parse_languages(allowed_languages);
        Self {
            chinese,
            english,
            japanese,
            allowed_languages: allowed,
            debug: false,
        }
    }

    pub fn set_debug(&mut self, debug: bool) {
        self.debug = debug;
    }

    pub fn debug(&self) -> bool {
        self.debug
    }

    pub fn has_japanese(&self) -> bool {
        self.japanese.is_some()
    }

    /// Process text with an optional explicit language (`zh`, `en`, `ja`/`jp`)
    /// and priority mode.
    pub fn process_with_language(
        &self,
        text: &str,
        explicit_language: Option<&str>,
        priority_mode: Option<i32>,
    ) -> Result<G2pResult, TtsError> {
        let text_segments = tagged_text::parse(text);

        let is_explicit_japanese = is_japanese_language_code(explicit_language);
        let explicit_lower = explicit_language.map(|s| s.to_lowercase());
        let is_explicit_chinese = matches!(explicit_lower.as_deref(), Some("zh") | Some("chs"));
        let is_explicit_english = matches!(explicit_lower.as_deref(), Some("en"));

        let mut all_phones: Vec<String> = Vec::new();
        let mut all_word2ph: Vec<i32> = Vec::new();
        let mut language_tags: Vec<PhoneLanguage> = Vec::new();
        let mut segment_list: Vec<LanguageSegment> = Vec::new();
        let mut normalized_builder = String::new();
        let mut prev_lang: Option<Language> = None;

        for text_seg in text_segments {
            if text_seg.text.is_empty() {
                continue;
            }

            let mut sub_segments: Vec<(String, Language)> = Vec::new();

            if let Some(lang_code) = &text_seg.language {
                // Language explicitly forced; default English.
                let code = lang_code.to_lowercase();
                let lang = if is_japanese_language_code(Some(&code)) {
                    Language::Japanese
                } else if code == "zh" || code == "chs" {
                    Language::Chinese
                } else {
                    Language::English
                };
                sub_segments.push((text_seg.text.clone(), lang));
            } else if text_seg.kind == TextSegmentType::Native {
                let lang = if contains_digit(&text_seg.text) {
                    Language::Chinese
                } else if let Some(prev) = prev_lang {
                    prev
                } else {
                    Language::Chinese
                };
                sub_segments.push((text_seg.text.clone(), lang));
            } else {
                let normalized_seg = normalize_symbols(&text_seg.text);
                let preference = if is_explicit_japanese {
                    Some(Language::Japanese)
                } else if is_explicit_chinese {
                    Some(Language::Chinese)
                } else if is_explicit_english {
                    Some(Language::English)
                } else {
                    None
                };
                sub_segments.extend(self.split_by_language(&normalized_seg, preference)?);
            }

            for (segment, lang) in sub_segments {
                if segment.trim().is_empty() {
                    continue;
                }

                let result: G2pResult;
                let phone_lang: PhoneLanguage;

                match lang {
                    Language::Chinese => {
                        result = self.chinese.process(&segment, priority_mode)?;
                        phone_lang = PhoneLanguage::Chinese;
                        prev_lang = Some(Language::Chinese);
                    }
                    Language::English => {
                        if matches!(
                            prev_lang,
                            Some(Language::Chinese) | Some(Language::Japanese)
                        ) {
                            all_phones.push("SP".to_string());
                            all_word2ph.push(1);
                            language_tags.push(PhoneLanguage::Other);
                        }
                        result = self.english.process(&segment, priority_mode)?;
                        phone_lang = PhoneLanguage::English;
                        prev_lang = Some(Language::English);
                    }
                    Language::Japanese => {
                        let jp = match &self.japanese {
                            Some(jp) => jp,
                            None => {
                                // The legacy implementation silently fell back to
                                // Chinese here; that produces confidently wrong
                                // pronunciation, so report the missing resource.
                                return Err(TtsError::resource_missing(
                                    "Japanese G2P processor (open_jtalk_dic_utf_8-1.11)",
                                    None::<std::path::PathBuf>,
                                ));
                            }
                        };
                        if let Some(prev) = prev_lang {
                            if prev != Language::Japanese {
                                all_phones.push("SP".to_string());
                                all_word2ph.push(1);
                                language_tags.push(PhoneLanguage::Other);
                            }
                        }
                        result = jp.process(&segment, priority_mode)?;
                        phone_lang = PhoneLanguage::Japanese;
                        prev_lang = Some(Language::Japanese);
                    }
                    Language::Punctuation | Language::Symbol => {
                        let punc = segment.as_str();
                        let mapped: &str = match punc {
                            "，" | "、" | "；" | "：" => ",",
                            "。" => ".",
                            "！" | "？" | "!" | "?" | "." => punc,
                            "《" | "》" | "【" | "】" | "（" | "）" | "(" | ")" | "[" | "]" => {
                                " "
                            }
                            _ => punc,
                        };
                        if symbols::is_punctuation(mapped) {
                            all_phones.push(mapped.to_string());
                            all_word2ph.push(1);
                            language_tags.push(PhoneLanguage::Other);
                        }
                        normalized_builder.push_str(&segment);
                        continue;
                    }
                    Language::Other => {
                        if symbols::is_punctuation(&segment) {
                            all_phones.push(segment.clone());
                            all_word2ph.push(1);
                            language_tags.push(PhoneLanguage::Other);
                        }
                        normalized_builder.push_str(&segment);
                        continue;
                    }
                    Language::Han | Language::Numeric => {
                        // Should have been resolved by SplitByLanguage; treat as Chinese.
                        result = self.chinese.process(&segment, priority_mode)?;
                        phone_lang = PhoneLanguage::Chinese;
                        prev_lang = Some(Language::Chinese);
                    }
                }

                let start_idx = all_phones.len();
                all_phones.extend(result.phones.iter().cloned());
                all_word2ph.extend(result.word2ph.iter().copied());
                for _ in 0..result.phones.len() {
                    language_tags.push(phone_lang);
                }
                normalized_builder.push_str(&result.normalized_text);

                segment_list.push(LanguageSegment {
                    text: result.normalized_text.clone(),
                    language: phone_lang,
                    start_phone_index: start_idx,
                    phone_count: result.phones.len(),
                    word2ph: result.word2ph.clone(),
                });
            }
        }

        // Trailing punctuation keeps the model from truncating the last phoneme.
        if !all_phones.is_empty()
            && !all_phones
                .last()
                .map(|p| symbols::is_punctuation(p))
                .unwrap_or(false)
        {
            all_phones.push(".".to_string());
            all_word2ph.push(1);
            language_tags.push(PhoneLanguage::Other);
            normalized_builder.push('.');
        }

        // Pad very short inputs with leading SP phonemes.
        let mut padding_count = 0usize;
        while all_phones.len() < MIN_PHONES {
            all_phones.insert(0, "SP".to_string());
            all_word2ph.insert(0, 1);
            language_tags.insert(0, PhoneLanguage::Other);
            normalized_builder.insert(0, ' ');
            padding_count += 1;
        }
        if padding_count > 0 {
            for seg in &mut segment_list {
                seg.start_phone_index += padding_count;
            }
        }

        Ok(G2pResult::from_phones(
            normalized_builder,
            all_phones,
            all_word2ph,
            Some(language_tags),
            Some(segment_list),
        ))
    }

    fn split_by_language(
        &self,
        text: &str,
        preference: Option<Language>,
    ) -> Result<Vec<(String, Language)>, TtsError> {
        if text.is_empty() {
            return Ok(Vec::new());
        }

        let chars: Vec<char> = text.chars().collect();
        if chars.is_empty() {
            return Ok(Vec::new());
        }

        // 1. Initial script detection into contiguous runs.
        let mut segments: Vec<(String, Language)> = Vec::new();
        let mut current_lang = detect_char_language(chars[0]);
        let mut current = String::new();
        current.push(chars[0]);
        for &c in &chars[1..] {
            let lang = detect_char_language(c);
            if lang == current_lang {
                current.push(c);
            } else {
                segments.push((current, current_lang));
                current = String::new();
                current.push(c);
                current_lang = lang;
            }
        }
        segments.push((current, current_lang));

        // 2. Context correction.
        for i in 0..segments.len() {
            let lang = segments[i].1;
            if lang == Language::Han {
                let allow_ja = self.allowed_languages.contains(&Language::Japanese);
                let detected = if preference == Some(Language::Japanese) && allow_ja {
                    Language::Japanese
                } else {
                    // Han adjacent to a kana run is Japanese; otherwise Chinese.
                    let prev_is_ja = i > 0 && segments[i - 1].1 == Language::Japanese;
                    let next_is_ja =
                        i + 1 < segments.len() && segments[i + 1].1 == Language::Japanese;
                    if (prev_is_ja || next_is_ja) && allow_ja {
                        Language::Japanese
                    } else {
                        Language::Chinese
                    }
                };
                segments[i].1 = detected;
            } else if lang == Language::Numeric || lang == Language::Other {
                let (zh_count, en_count, ja_count) = self.count_language_weights(&segments);
                let dominant = if let Some(pref) = preference {
                    if self.allowed_languages.contains(&pref) {
                        pref
                    } else {
                        self.dominant_language(zh_count, en_count, ja_count)
                    }
                } else {
                    self.dominant_language(zh_count, en_count, ja_count)
                };

                let context = if lang == Language::Numeric {
                    let mut has_currency_prefix = false;
                    if i > 0 {
                        let prev_text = segments[i - 1].0.trim();
                        if matches!(prev_text, "$" | "£" | "€")
                            && self.allowed_languages.contains(&Language::English)
                        {
                            has_currency_prefix = true;
                        }
                    }
                    if has_currency_prefix {
                        Language::English
                    } else {
                        dominant
                    }
                } else {
                    let mut prev_candidate: Option<Language> = None;
                    let mut next_candidate: Option<Language> = None;
                    let mut skipped = 0usize;
                    let mut j = i as isize - 1;
                    while j >= 0 && skipped < 2 {
                        let mut l = segments[j as usize].1;
                        if l == Language::Han {
                            l = Language::Chinese;
                        }
                        if self.allowed_languages.contains(&l) {
                            prev_candidate = Some(l);
                            break;
                        }
                        skipped += 1;
                        j -= 1;
                    }
                    let mut skipped = 0usize;
                    let mut j = i + 1;
                    while j < segments.len() && skipped < 2 {
                        let mut l = segments[j].1;
                        if l == Language::Han {
                            l = Language::Chinese;
                        }
                        if self.allowed_languages.contains(&l) {
                            next_candidate = Some(l);
                            break;
                        }
                        skipped += 1;
                        j += 1;
                    }
                    match (prev_candidate, next_candidate) {
                        (Some(p), Some(n)) => {
                            if p == n {
                                p
                            } else {
                                dominant
                            }
                        }
                        (Some(p), None) => p,
                        (None, Some(n)) => n,
                        (None, None) => dominant,
                    }
                };
                segments[i].1 = context;
            }
        }

        // 3. Merge adjacent segments of the same language.
        let mut result: Vec<(String, Language)> = Vec::new();
        let mut iter = segments.into_iter();
        if let Some((mut current_text, mut current_lang)) = iter.next() {
            for (text, lang) in iter {
                if lang == current_lang {
                    current_text.push_str(&text);
                } else {
                    result.push((current_text, current_lang));
                    current_text = text;
                    current_lang = lang;
                }
            }
            result.push((current_text, current_lang));
        }

        // 4. Language restriction validation.
        let mut detected_langs: Vec<Language> = Vec::new();
        for (_, l) in &result {
            if matches!(
                l,
                Language::Chinese | Language::English | Language::Japanese
            ) && !detected_langs.contains(l)
            {
                detected_langs.push(*l);
            }
        }
        if detected_langs.len() > 2 {
            let names: Vec<&str> = detected_langs.iter().map(|l| language_name(*l)).collect();
            return Err(TtsError::validation(format!(
                "Input text contains too many languages ({}). Maximum 2 languages are allowed.",
                names.join(", ")
            )));
        }

        let is_explicit_japanese = preference == Some(Language::Japanese);
        let is_explicit_chinese = preference == Some(Language::Chinese);
        let is_explicit_english = preference == Some(Language::English);
        for l in &detected_langs {
            if !self.allowed_languages.contains(l) {
                let is_explicit = (*l == Language::Japanese && is_explicit_japanese)
                    || (*l == Language::Chinese && is_explicit_chinese)
                    || (*l == Language::English && is_explicit_english);
                if !is_explicit {
                    return Err(TtsError::validation(format!(
                        "Language '{}' is detected but not allowed in current configuration. Allowed: {}",
                        language_name(*l),
                        self.allowed_summary()
                    )));
                }
            }
        }

        Ok(result)
    }

    fn count_language_weights(&self, segments: &[(String, Language)]) -> (i64, i64, i64) {
        let mut zh_count = 0i64;
        let mut en_count = 0i64;
        let mut ja_count = 0i64;
        for (text, lang) in segments {
            match lang {
                Language::Chinese | Language::Han
                    if self.allowed_languages.contains(&Language::Chinese) =>
                {
                    zh_count += text.chars().count() as i64 * 3;
                }
                Language::English if self.allowed_languages.contains(&Language::English) => {
                    en_count += text.chars().filter(|c| !c.is_whitespace()).count() as i64;
                }
                Language::Japanese if self.allowed_languages.contains(&Language::Japanese) => {
                    ja_count += text.chars().count() as i64 * 3;
                }
                _ => {}
            }
        }
        (zh_count, en_count, ja_count)
    }

    fn dominant_language(&self, zh_count: i64, en_count: i64, ja_count: i64) -> Language {
        if ja_count > 0 && ja_count >= zh_count && ja_count >= en_count {
            Language::Japanese
        } else if zh_count >= en_count && zh_count > 0 {
            Language::Chinese
        } else if en_count > 0 {
            Language::English
        } else if self.allowed_languages.contains(&Language::English) {
            Language::English
        } else {
            // Deterministic fallback order (the legacy HashSet.First is
            // nondeterministic); prefer Chinese, then English, then Japanese.
            for lang in [Language::Chinese, Language::English, Language::Japanese] {
                if self.allowed_languages.contains(&lang) {
                    return lang;
                }
            }
            Language::Chinese
        }
    }

    fn allowed_summary(&self) -> String {
        let mut names = Vec::new();
        for lang in [Language::Chinese, Language::English, Language::Japanese] {
            if self.allowed_languages.contains(&lang) {
                names.push(language_name(lang));
            }
        }
        names.join(", ")
    }
}

impl G2p for MixedLanguageG2p {
    fn process(&self, text: &str, priority_mode: Option<i32>) -> Result<G2pResult, TtsError> {
        self.process_with_language(text, None, priority_mode)
    }
}

fn language_name(lang: Language) -> &'static str {
    match lang {
        Language::Chinese => "Chinese",
        Language::English => "English",
        Language::Japanese => "Japanese",
        Language::Han => "Han",
        Language::Numeric => "Numeric",
        Language::Punctuation => "Punctuation",
        Language::Symbol => "Symbol",
        Language::Other => "Other",
    }
}

fn parse_languages(langs: Option<&[String]>) -> HashSet<Language> {
    let mut result = HashSet::new();
    if let Some(list) = langs {
        for l in list {
            match l.to_lowercase().as_str() {
                "zh" | "chs" => {
                    result.insert(Language::Chinese);
                }
                "en" => {
                    result.insert(Language::English);
                }
                "ja" | "jp" => {
                    result.insert(Language::Japanese);
                }
                _ => {}
            }
        }
    }
    if result.is_empty() {
        result.insert(Language::Chinese);
        result.insert(Language::English);
    }
    result
}

fn is_japanese_language_code(lang_code: Option<&str>) -> bool {
    match lang_code {
        Some(code) => {
            let lower = code.to_lowercase();
            matches!(lower.as_str(), "jp" | "ja" | "jpn" | "japanese")
        }
        None => false,
    }
}

fn contains_digit(text: &str) -> bool {
    text.chars().any(|c| c.is_ascii_digit())
}

fn detect_char_language(c: char) -> Language {
    let cp = c as u32;
    if (0x3040..=0x309F).contains(&cp)
        || (0x30A0..=0x30FF).contains(&cp)
        || (0x31F0..=0x31FF).contains(&cp)
        || cp == 0x30FC
    {
        return Language::Japanese;
    }
    if (0x4E00..=0x9FFF).contains(&cp) || (0x3400..=0x4DBF).contains(&cp) {
        return Language::Han;
    }
    if c.is_number_decimal_digit() || c == '.' {
        return Language::Numeric;
    }
    if c.is_ascii_alphabetic() || matches!(c, '$' | '£' | '€' | '@' | '&') {
        return Language::English;
    }
    let s = c.to_string();
    if symbols::is_punctuation(&s) {
        if "，。！？；：, . ! ? ; : 、…".contains(c) {
            return Language::Punctuation;
        }
        return Language::Symbol;
    }
    Language::Other
}
