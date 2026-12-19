//! Parser for inline language tags and native phoneme blocks.
//!
//! Matches the legacy `TaggedTextParser` behavior:
//! * `{lang content}` switches the processing language (lang is 2-3 ASCII letters).
//! * `{ni3}` or `{n i3}` marks a native phoneme block.
//! * Nested tags are not interpreted: content inside a language tag is plain text.

use regex::Regex;
use std::sync::OnceLock;

/// Segment type produced by the parser.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextSegmentType {
    Normal,
    Native,
}

/// One parsed text segment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextSegment {
    pub text: String,
    pub language: Option<String>,
    pub kind: TextSegmentType,
}

fn unified_tag_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?s)\{([a-zA-Z]{2,3})\s+(.*?)\}").expect("valid unified tag regex")
    })
}

fn native_tag_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(\{[^{}\s]+\})").expect("valid native tag regex"))
}

/// Parse tagged text into segments.
pub fn parse(text: &str) -> Vec<TextSegment> {
    let mut result = Vec::new();
    if text.is_empty() {
        return result;
    }

    let mut last_idx = 0usize;
    for caps in unified_tag_regex().captures_iter(text) {
        let m = caps.get(0).unwrap();
        if m.start() > last_idx {
            process_native(&text[last_idx..m.start()], None, &mut result);
        }
        let lang = caps.get(1).unwrap().as_str().to_string();
        let content = caps.get(2).unwrap().as_str().to_string();
        result.push(TextSegment {
            text: content,
            language: Some(lang),
            kind: TextSegmentType::Normal,
        });
        last_idx = m.end();
    }

    if last_idx < text.len() {
        process_native(&text[last_idx..], None, &mut result);
    }
    result
}

fn process_native(text: &str, lang: Option<&str>, result: &mut Vec<TextSegment>) {
    if text.is_empty() {
        return;
    }
    let mut last_idx = 0usize;
    for caps in native_tag_regex().captures_iter(text) {
        let m = caps.get(0).unwrap();
        if m.start() > last_idx {
            result.push(TextSegment {
                text: text[last_idx..m.start()].to_string(),
                language: lang.map(str::to_string),
                kind: TextSegmentType::Normal,
            });
        }
        result.push(TextSegment {
            text: m.as_str().to_string(),
            language: lang.map(str::to_string),
            kind: TextSegmentType::Native,
        });
        last_idx = m.end();
    }
    if last_idx < text.len() {
        result.push(TextSegment {
            text: text[last_idx..].to_string(),
            language: lang.map(str::to_string),
            kind: TextSegmentType::Normal,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_language_and_native_tags() {
        let segs = parse("你好 {ni3}{hao3} world {en 123}");
        assert_eq!(segs.len(), 5);
        assert_eq!(segs[0].text, "你好 ");
        assert_eq!(segs[0].kind, TextSegmentType::Normal);
        assert_eq!(segs[1].text, "{ni3}");
        assert_eq!(segs[1].kind, TextSegmentType::Native);
        assert_eq!(segs[2].text, "{hao3}");
        assert_eq!(segs[2].kind, TextSegmentType::Native);
        assert_eq!(segs[3].text, " world ");
        assert_eq!(segs[3].kind, TextSegmentType::Normal);
        assert_eq!(segs[4].text, "123");
        assert_eq!(segs[4].language.as_deref(), Some("en"));
    }

    #[test]
    fn language_tag_keeps_inner_dots_intact() {
        let segs = parse("GPT{zh 5.3}-Codex");
        assert_eq!(segs.len(), 3);
        assert_eq!(segs[0].text, "GPT");
        assert_eq!(segs[1].text, "5.3");
        assert_eq!(segs[1].language.as_deref(), Some("zh"));
        assert_eq!(segs[2].text, "-Codex");
    }
}
