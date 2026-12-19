//! Language detection, sentence splitting, and language-specific text normalization.

pub mod chinese;
pub mod english;
pub mod japanese;

use serde::{Deserialize, Serialize};
use unicode_categories::UnicodeCategories;

/// Coarse language mode of an input string.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LanguageMode {
    Chinese,
    English,
    Mixed,
    Japanese,
}

/// Detect the language mode of text, matching `LanguageDetector.DetectMode`.
///
/// Any kana makes the whole input Japanese; otherwise Chinese + English letters
/// are mixed; digits/punctuation alone default to English.
pub fn detect_mode(text: &str) -> LanguageMode {
    if text.trim().is_empty() {
        return LanguageMode::English;
    }
    let mut has_chinese = false;
    let mut has_english = false;
    let mut has_japanese = false;
    for c in text.chars() {
        let cp = c as u32;
        if (0x3040..=0x309F).contains(&cp) || (0x30A0..=0x30FF).contains(&cp) {
            has_japanese = true;
        } else if (0x4E00..=0x9FFF).contains(&cp) || (0x3400..=0x4DBF).contains(&cp) {
            has_chinese = true;
        } else if c.is_ascii_alphabetic() {
            has_english = true;
        }
    }
    if has_japanese {
        LanguageMode::Japanese
    } else if has_chinese && has_english {
        LanguageMode::Mixed
    } else if has_chinese {
        LanguageMode::Chinese
    } else {
        LanguageMode::English
    }
}

/// Convert full-width punctuation to half-width, matching `LanguageDetector.NormalizePunctuation`.
pub fn normalize_punctuation(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        let mapped = match c {
            '\u{FF0C}' => ',',
            '\u{3002}' => '.',
            '\u{FF01}' => '!',
            '\u{FF1F}' => '?',
            '\u{FF1A}' => ':',
            '\u{FF1B}' => ';',
            '\u{201C}' | '\u{201D}' => '"',
            '\u{2018}' | '\u{2019}' => '\'',
            '\u{FF08}' => '(',
            '\u{FF09}' => ')',
            '\u{3010}' => '[',
            '\u{3011}' => ']',
            '\u{300A}' => '<',
            '\u{300B}' => '>',
            other => other,
        };
        out.push(mapped);
    }
    out
}

/// Split text into sentences on `。！？.!?\n\r`, ignoring punctuation inside `{...}`
/// and decimal points between digits. Mirrors `LanguageDetector.SplitSentences`.
pub fn split_sentences(text: &str) -> Vec<String> {
    if text.trim().is_empty() {
        return Vec::new();
    }
    let chars: Vec<char> = text.chars().collect();
    let mut sentences = Vec::new();
    let mut buf = String::new();
    let mut in_tag = false;
    for (i, &c) in chars.iter().enumerate() {
        if c == '{' {
            in_tag = true;
        } else if c == '}' {
            in_tag = false;
        }
        buf.push(c);
        let is_split = matches!(c, '。' | '！' | '？' | '.' | '!' | '?' | '\n' | '\r');
        if !in_tag && is_split {
            if c == '.' {
                let digit_before = i > 0 && chars[i - 1].is_number_decimal_digit();
                let digit_after = i + 1 < chars.len() && chars[i + 1].is_number_decimal_digit();
                if digit_before && digit_after {
                    continue;
                }
            }
            let trimmed = buf.trim();
            if !trimmed.is_empty() {
                sentences.push(trimmed.to_string());
            }
            buf.clear();
        }
    }
    let remaining = buf.trim();
    if !remaining.is_empty() {
        sentences.push(remaining.to_string());
    }
    sentences
}
