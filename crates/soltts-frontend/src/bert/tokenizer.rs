//! BERT/Roberta WordPiece tokenizer matching HuggingFace `tokenizers`
//! (`BertNormalizer` + `BertPreTokenizer` + `WordPiece` + `[CLS]/[SEP]`).
//!
//! Loads the shipped `tokenizer.json` directly so the Rust frontend produces the
//! same token ids and word-to-token mappings (`words`) that the legacy
//! `RobertaFeatureExtractor` used for `repeats`.

use std::collections::HashMap;
use std::path::Path;

use serde_json::Value;
use soltts_contract::TtsError;
use unicode_categories::UnicodeCategories;
use unicode_normalization_alignments::UnicodeNormalization;

use crate::util::{read_json_file, require_file};

/// Output of encoding one sequence with `add_special_tokens = true`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Encoding {
    pub ids: Vec<u32>,
    /// Per-token word index; `None` for special tokens (e.g. `[CLS]`, `[SEP]`).
    /// Mirrors HuggingFace `Encoding.Words` where special tokens are `u32::MAX`.
    pub words: Vec<Option<u32>>,
    pub tokens: Vec<String>,
}

/// WordPiece tokenizer configured like the shipped `tokenizer.json`.
pub struct BertTokenizer {
    vocab: HashMap<String, u32>,
    id_to_token: HashMap<u32, String>,
    unk_token: String,
    unk_id: u32,
    post_template: Vec<PostItem>,
    continuing_subword_prefix: String,
    max_input_chars_per_word: usize,
    clean_text: bool,
    handle_chinese_chars: bool,
    strip_accents: bool,
    lowercase: bool,
    added_tokens: Vec<AddedToken>,
}

#[derive(Debug, Clone, Copy)]
enum PostItem {
    Special(u32),
    Sequence,
}

#[derive(Debug, Clone)]
struct AddedToken {
    id: u32,
    content: String,
    #[allow(dead_code)]
    lstrip: bool,
    #[allow(dead_code)]
    rstrip: bool,
    single_word: bool,
    #[allow(dead_code)]
    normalized: bool,
}

fn is_bert_whitespace(c: char) -> bool {
    matches!(c, '\t' | '\n' | '\r') || c.is_whitespace()
}

fn is_bert_control(c: char) -> bool {
    match c {
        '\t' | '\n' | '\r' => false,
        // Matches HuggingFace `char::is_other()` (Cc, Cf, Cn, Co).
        _ => c.is_other(),
    }
}

fn is_chinese_char(c: char) -> bool {
    matches!(
        c as usize,
        0x4E00..=0x9FFF
            | 0x3400..=0x4DBF
            | 0x20000..=0x2A6DF
            | 0x2A700..=0x2B73F
            | 0x2B740..=0x2B81F
            | 0x2B920..=0x2CEAF
            | 0xF900..=0xFAFF
            | 0x2F800..=0x2FA1F
    )
}

fn is_bert_punc(c: char) -> bool {
    c.is_ascii_punctuation() || c.is_punctuation()
}

impl BertTokenizer {
    /// Load a HuggingFace `tokenizer.json` file.
    pub fn from_file(path: &Path) -> Result<Self, TtsError> {
        require_file(path, "BERT tokenizer.json")?;
        let json: Value = read_json_file(path, "BERT tokenizer.json")?;
        Self::from_json_value(&json, path)
    }

    fn from_json_value(json: &Value, path: &Path) -> Result<Self, TtsError> {
        let err = |msg: String| {
            TtsError::model_load("BERT tokenizer", format!("{}: {msg}", path.display()))
        };

        let model = json
            .get("model")
            .ok_or_else(|| err("missing 'model'".to_string()))?;
        let model_type = model
            .get("type")
            .and_then(|v| v.as_str())
            .ok_or_else(|| err("missing model.type".to_string()))?;
        if model_type != "WordPiece" {
            return Err(err(format!(
                "unsupported tokenizer model type '{model_type}' (expected WordPiece)"
            )));
        }

        let vocab_obj = model
            .get("vocab")
            .and_then(|v| v.as_object())
            .ok_or_else(|| err("missing model.vocab".to_string()))?;
        let mut vocab = HashMap::with_capacity(vocab_obj.len());
        let mut id_to_token: HashMap<u32, String> = HashMap::with_capacity(vocab_obj.len());
        for (token, id_val) in vocab_obj {
            let id = id_val
                .as_u64()
                .ok_or_else(|| err(format!("non-integer id for token '{token}'")))?
                as u32;
            vocab.insert(token.clone(), id);
            id_to_token.insert(id, token.clone());
        }
        if vocab.is_empty() {
            return Err(err("vocabulary is empty".to_string()));
        }

        let unk_token = model
            .get("unk_token")
            .and_then(|v| v.as_str())
            .unwrap_or("[UNK]")
            .to_string();
        let continuing_subword_prefix = model
            .get("continuing_subword_prefix")
            .and_then(|v| v.as_str())
            .unwrap_or("##")
            .to_string();
        let max_input_chars_per_word = model
            .get("max_input_chars_per_word")
            .and_then(|v| v.as_u64())
            .unwrap_or(100) as usize;

        let unk_id = *vocab
            .get(&unk_token)
            .ok_or_else(|| err(format!("unk_token '{unk_token}' not in vocabulary")))?;

        // Normalizer configuration.
        let clean_text;
        let handle_chinese_chars;
        let strip_accents_opt: Option<bool>;
        let lowercase;
        if let Some(normalizer) = json.get("normalizer").and_then(|v| v.as_object()) {
            match normalizer.get("type").and_then(|v| v.as_str()) {
                Some("BertNormalizer") => {
                    clean_text = normalizer
                        .get("clean_text")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(true);
                    handle_chinese_chars = normalizer
                        .get("handle_chinese_chars")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(true);
                    strip_accents_opt = normalizer.get("strip_accents").and_then(|v| v.as_bool());
                    lowercase = normalizer
                        .get("lowercase")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(true);
                }
                Some("Sequence") => {
                    // Shipped config uses BertNormalizer; reject other normalizers
                    // to avoid silently diverging token ids.
                    return Err(err(
                        "unsupported normalizer type 'Sequence' (expected BertNormalizer)"
                            .to_string(),
                    ));
                }
                other => {
                    return Err(err(format!(
                        "unsupported normalizer type {:?} (expected BertNormalizer)",
                        other
                    )));
                }
            }
        } else {
            return Err(err("missing normalizer".to_string()));
        }

        // Verify the pre-tokenizer is the BertPreTokenizer shape we implement.
        if let Some(pretok) = json.get("pre_tokenizer") {
            let pretok_type = pretok.get("type").and_then(|v| v.as_str());
            if pretok_type != Some("BertPreTokenizer") {
                return Err(err(format!(
                    "unsupported pre_tokenizer type {:?} (expected BertPreTokenizer)",
                    pretok_type
                )));
            }
        }

        // Parse the post-processor template so special tokens come from
        // tokenizer.json rather than being hardcoded.
        let mut post_template: Vec<PostItem> = Vec::new();
        if let Some(pp) = json.get("post_processor") {
            if !pp.is_null() {
                let pp_type = pp.get("type").and_then(|v| v.as_str()).unwrap_or("");
                if pp_type != "TemplateProcessing" {
                    return Err(err(format!(
                        "unsupported post_processor type '{pp_type}' (expected TemplateProcessing)"
                    )));
                }
                let mut special_ids: HashMap<String, u32> = HashMap::new();
                if let Some(st) = pp.get("special_tokens").and_then(|v| v.as_object()) {
                    for (key, val) in st {
                        let id = val
                            .get("ids")
                            .and_then(|v| v.as_array())
                            .and_then(|a| a.first())
                            .and_then(|v| v.as_u64())
                            .map(|v| v as u32)
                            .or_else(|| vocab.get(key).copied());
                        if let Some(id) = id {
                            special_ids.insert(key.clone(), id);
                        }
                    }
                }
                let single = pp
                    .get("single")
                    .and_then(|v| v.as_array())
                    .ok_or_else(|| err("missing post_processor.single".to_string()))?;
                for item in single {
                    if let Some(spec) = item.get("SpecialToken") {
                        let key = spec.get("id").and_then(|v| v.as_str()).unwrap_or("");
                        let id = special_ids
                            .get(key)
                            .copied()
                            .or_else(|| vocab.get(key).copied())
                            .ok_or_else(|| err(format!("unknown special token '{key}'")))?;
                        post_template.push(PostItem::Special(id));
                    } else if let Some(seq) = item.get("Sequence") {
                        let seq_id = seq.get("id").and_then(|v| v.as_str()).unwrap_or("");
                        if seq_id != "A" {
                            return Err(err(format!(
                                "unsupported TemplateProcessing sequence '{seq_id}'"
                            )));
                        }
                        post_template.push(PostItem::Sequence);
                    } else {
                        return Err(err("unsupported TemplateProcessing item".to_string()));
                    }
                }
            }
        }

        let mut added_tokens = Vec::new();
        if let Some(arr) = json.get("added_tokens").and_then(|v| v.as_array()) {
            for entry in arr {
                let id = entry.get("id").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
                let content = entry
                    .get("content")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                if content.is_empty() {
                    continue;
                }
                added_tokens.push(AddedToken {
                    id,
                    content,
                    lstrip: entry
                        .get("lstrip")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false),
                    rstrip: entry
                        .get("rstrip")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false),
                    single_word: entry
                        .get("single_word")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false),
                    normalized: entry
                        .get("normalized")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false),
                });
            }
        }
        // Longest first so overlapping added tokens match greedily.
        added_tokens.sort_by(|a, b| b.content.len().cmp(&a.content.len()));

        Ok(Self {
            vocab,
            id_to_token,
            unk_token,
            unk_id,
            post_template,
            continuing_subword_prefix,
            max_input_chars_per_word,
            clean_text,
            handle_chinese_chars,
            strip_accents: strip_accents_opt.unwrap_or(lowercase),
            lowercase,
            added_tokens,
        })
    }

    /// Encode text with the tokenizer's post-processor template (e.g. `[CLS]`/`[SEP]`).
    pub fn encode(&self, text: &str) -> Encoding {
        self.encode_with_special_tokens(text, true)
    }

    /// Encode text, optionally applying the post-processor template.
    pub fn encode_with_special_tokens(&self, text: &str, add_special_tokens: bool) -> Encoding {
        // 1. Added tokens are split out before normalization, matching
        // HuggingFace AddedVocabulary.
        let mut pieces: Vec<Piece> = Vec::new();
        self.extract_added_tokens(text, &mut pieces);

        let mut content_ids: Vec<u32> = Vec::new();
        let mut content_words: Vec<Option<u32>> = Vec::new();
        let mut content_tokens: Vec<String> = Vec::new();

        let mut word_idx = 0u32;
        for piece in pieces {
            match piece {
                Piece::Added { id, content } => {
                    // Added tokens are pre-tokenized splits and receive a word
                    // index, matching HuggingFace's AddedVocabulary behavior.
                    let this_word = word_idx;
                    word_idx += 1;
                    content_ids.push(id);
                    content_words.push(Some(this_word));
                    content_tokens.push(content);
                }
                Piece::Text(raw) => {
                    let normalized = self.normalize(&raw);
                    for pre_token in pre_tokenize(&normalized) {
                        let sub_tokens = self.wordpiece_tokenize(&pre_token);
                        let this_word = word_idx;
                        word_idx += 1;
                        for tok in sub_tokens {
                            let id = self.vocab.get(&tok).copied().unwrap_or(self.unk_id);
                            content_ids.push(id);
                            content_words.push(Some(this_word));
                            content_tokens.push(tok);
                        }
                    }
                }
            }
        }

        let mut ids: Vec<u32> = Vec::new();
        let mut words: Vec<Option<u32>> = Vec::new();
        let mut tokens: Vec<String> = Vec::new();
        if add_special_tokens && !self.post_template.is_empty() {
            for item in &self.post_template {
                match item {
                    PostItem::Special(id) => {
                        ids.push(*id);
                        words.push(None);
                        tokens.push(
                            self.id_to_token
                                .get(id)
                                .cloned()
                                .unwrap_or_else(|| format!("[special:{id}]")),
                        );
                    }
                    PostItem::Sequence => {
                        ids.extend(content_ids.iter().copied());
                        words.extend(content_words.iter().copied());
                        tokens.extend(content_tokens.iter().cloned());
                    }
                }
            }
        } else {
            ids = content_ids;
            words = content_words;
            tokens = content_tokens;
        }

        Encoding { ids, words, tokens }
    }

    fn extract_added_tokens(&self, text: &str, out: &mut Vec<Piece>) {
        // Fast path: locate all added tokens from left to right, preferring the
        // longest match at each position.
        let chars: Vec<char> = text.chars().collect();
        let mut i = 0usize;
        let mut text_start = 0usize;
        while i < chars.len() {
            let remaining: String = chars[i..].iter().collect();
            let mut matched: Option<&AddedToken> = None;
            for token in &self.added_tokens {
                if remaining.starts_with(&token.content) {
                    matched = Some(token);
                    break;
                }
            }
            if let Some(token) = matched {
                // Single-word boundary check: skip if adjacent alphanumeric
                // would make it part of a larger word.
                let token_chars = token.content.chars().count();
                let single_word_ok = if token.single_word {
                    let prev_ok = i == 0 || !chars[i - 1].is_alphanumeric();
                    let next_idx = i + token_chars;
                    let next_ok = next_idx >= chars.len() || !chars[next_idx].is_alphanumeric();
                    prev_ok && next_ok
                } else {
                    true
                };
                if single_word_ok {
                    if i > text_start {
                        let piece: String = chars[text_start..i].iter().collect();
                        out.push(Piece::Text(piece));
                    }
                    out.push(Piece::Added {
                        id: token.id,
                        content: token.content.clone(),
                    });
                    i += token_chars;
                    text_start = i;
                    continue;
                }
            }
            i += 1;
        }
        if text_start < chars.len() {
            let piece: String = chars[text_start..].iter().collect();
            out.push(Piece::Text(piece));
        }
    }

    fn normalize(&self, text: &str) -> String {
        let mut out = String::with_capacity(text.len());
        let mut chars: Vec<char> = text.chars().collect();
        if self.clean_text {
            chars = chars
                .into_iter()
                .filter(|c| !(*c as usize == 0 || *c as usize == 0xfffd || is_bert_control(*c)))
                .map(|c| if is_bert_whitespace(c) { ' ' } else { c })
                .collect();
        }
        if self.handle_chinese_chars {
            let mut expanded = Vec::with_capacity(chars.len());
            for c in chars {
                if is_chinese_char(c) {
                    expanded.push(' ');
                    expanded.push(c);
                    expanded.push(' ');
                } else {
                    expanded.push(c);
                }
            }
            chars = expanded;
        }
        if self.strip_accents {
            let nfd: String = chars
                .into_iter()
                .collect::<String>()
                .nfd()
                .map(|(c, _)| c)
                .collect();
            chars = nfd.chars().filter(|c| !c.is_mark_nonspacing()).collect();
        }
        if self.lowercase {
            // HF applies char-by-char lowercase (not full string lowercase, but
            // equivalent for the shipped vocab's character range).
            for c in chars {
                for lc in c.to_lowercase() {
                    out.push(lc);
                }
            }
        } else {
            for c in chars {
                out.push(c);
            }
        }
        out
    }

    fn wordpiece_tokenize(&self, word: &str) -> Vec<String> {
        let char_len = word.chars().count();
        if char_len > self.max_input_chars_per_word {
            return vec![self.unk_token.clone()];
        }
        let mut sub_tokens = Vec::new();
        let mut start = 0usize;
        let byte_len = word.len();
        while start < byte_len {
            let mut end = byte_len;
            let mut cur: Option<String> = None;
            while start < end {
                let substr = &word[start..end];
                let candidate = if start > 0 {
                    format!("{}{}", self.continuing_subword_prefix, substr)
                } else {
                    substr.to_string()
                };
                if self.vocab.contains_key(&candidate) {
                    cur = Some(candidate);
                    break;
                }
                // Step back one UTF-8 character.
                end -= substr.chars().last().map(|c| c.len_utf8()).unwrap_or(1);
            }
            match cur {
                Some(tok) => {
                    sub_tokens.push(tok);
                    start = end;
                }
                None => return vec![self.unk_token.clone()],
            }
        }
        sub_tokens
    }

    /// Vocabulary size (diagnostics).
    pub fn vocab_len(&self) -> usize {
        self.vocab.len()
    }
}

enum Piece {
    Text(String),
    Added { id: u32, content: String },
}

fn pre_tokenize(normalized: &str) -> Vec<String> {
    let mut result = Vec::new();
    let mut current = String::new();
    let flush = |current: &mut String, result: &mut Vec<String>| {
        if !current.is_empty() {
            result.push(std::mem::take(current));
        }
    };
    for c in normalized.chars() {
        if c.is_whitespace() {
            flush(&mut current, &mut result);
            continue;
        }
        if is_bert_punc(c) {
            flush(&mut current, &mut result);
            result.push(c.to_string());
            continue;
        }
        current.push(c);
    }
    flush(&mut current, &mut result);
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn tokenizer_json() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../resources/shared/v1_extra/bert/tokenizer/tokenizer.json")
    }

    #[test]
    fn loads_and_encodes_with_special_tokens() {
        let tok = BertTokenizer::from_file(&tokenizer_json()).unwrap();
        assert!(tok.vocab_len() > 20000);
        let enc = tok.encode("你好");
        assert_eq!(enc.ids.first().copied(), Some(101));
        assert_eq!(enc.ids.last().copied(), Some(102));
        // 你=872, 好=1962
        assert_eq!(enc.ids, vec![101, 872, 1962, 102]);
        assert_eq!(enc.words, vec![None, Some(0), Some(1), None]);
    }

    #[test]
    fn handles_wordpiece_subwords_and_punctuation() {
        let tok = BertTokenizer::from_file(&tokenizer_json()).unwrap();
        let enc = tok.encode("Hello， world!");
        // [CLS] hello ， world ! [SEP]
        assert_eq!(enc.tokens.first().map(|s| s.as_str()), Some("[CLS]"));
        assert!(enc.tokens.contains(&"hello".to_string()));
        assert!(enc.tokens.contains(&"world".to_string()));
        assert!(enc.tokens.contains(&"!".to_string()));
        assert!(enc.tokens.contains(&"，".to_string()));
        assert_eq!(enc.ids.len(), enc.words.len());
    }

    #[test]
    fn added_special_tokens_get_none_word() {
        let tok = BertTokenizer::from_file(&tokenizer_json()).unwrap();
        let enc = tok.encode("hello [MASK] world");
        let mask_pos = enc.tokens.iter().position(|t| t == "[MASK]").unwrap();
        assert_eq!(enc.ids[mask_pos], 103);
        assert!(enc.words[mask_pos].is_some());
        // Only the post-processor [CLS]/[SEP] tokens have no word index.
        assert_eq!(enc.words.first().copied(), Some(None));
        assert_eq!(enc.words.last().copied(), Some(None));
    }
}
