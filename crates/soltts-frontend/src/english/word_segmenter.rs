//! English compound word segmenter ported from `EnglishWordSegmenter.cs`.

use std::collections::HashMap;
use std::path::Path;

use soltts_contract::TtsError;

use crate::util::{read_text_file, require_file};

const TOTAL: f64 = 1_024_908_267_229.0;
const LIMIT: usize = 24;

/// Word segmentation model used for OOV compound splitting.
pub struct EnglishWordSegmenter {
    unigrams: HashMap<String, f64>,
    bigrams: HashMap<String, f64>,
}

impl EnglishWordSegmenter {
    /// Load `unigrams.txt` and `bigrams.txt` from `data_dir`.
    pub fn load(data_dir: &Path) -> Result<Self, TtsError> {
        let unigrams_path = data_dir.join("unigrams.txt");
        let bigrams_path = data_dir.join("bigrams.txt");
        require_file(&unigrams_path, "English word segmenter unigrams")?;
        require_file(&bigrams_path, "English word segmenter bigrams")?;
        let unigrams = load_counts(&unigrams_path)?;
        let bigrams = load_counts(&bigrams_path)?;
        if unigrams.is_empty() || bigrams.is_empty() {
            return Err(TtsError::model_load(
                "English word segmenter",
                format!("segmentation data in '{}' is empty", data_dir.display()),
            ));
        }
        Ok(Self { unigrams, bigrams })
    }

    /// Segment text into words, matching `EnglishWordSegmenter.Segment`.
    pub fn segment(&self, text: &str) -> Vec<String> {
        if text.is_empty() {
            return Vec::new();
        }
        let clean: String = text
            .to_lowercase()
            .chars()
            .filter(|c| c.is_alphanumeric())
            .collect();
        if clean.is_empty() {
            return vec![text.to_string()];
        }
        let mut memo: HashMap<(String, String), (f64, Vec<String>)> = HashMap::new();
        let (_, words) = self.search(&clean, "<s>", &mut memo);
        words
    }

    fn score(&self, word: &str, previous: Option<&str>) -> f64 {
        match previous {
            None | Some("<s>") => self.unigram_score(word),
            Some(prev) => {
                let bigram = format!("{} {}", prev, word);
                if let Some(&bigram_count) = self.bigrams.get(&bigram) {
                    if self.unigrams.contains_key(prev) {
                        return (bigram_count / TOTAL) / self.score(prev, None);
                    }
                }
                self.unigram_score(word)
            }
        }
    }

    fn unigram_score(&self, word: &str) -> f64 {
        if let Some(&count) = self.unigrams.get(word) {
            count / TOTAL
        } else {
            let len = word.chars().count() as i32;
            10.0 / (TOTAL * 10f64.powi(len))
        }
    }

    fn search(
        &self,
        text: &str,
        previous: &str,
        memo: &mut HashMap<(String, String), (f64, Vec<String>)>,
    ) -> (f64, Vec<String>) {
        if text.is_empty() {
            return (0.0, Vec::new());
        }
        let key = (text.to_string(), previous.to_string());
        if let Some(cached) = memo.get(&key) {
            return cached.clone();
        }
        let chars: Vec<char> = text.chars().collect();
        let mut max_score = f64::NEG_INFINITY;
        let mut best_words: Vec<String> = Vec::new();
        let limit = chars.len().min(LIMIT);
        for i in 1..=limit {
            let prefix: String = chars[..i].iter().collect();
            let suffix: String = chars[i..].iter().collect();
            let prefix_score = self.score(&prefix, Some(previous)).log10();
            let (suffix_score, suffix_words) = self.search(&suffix, &prefix, memo);
            let total_score = prefix_score + suffix_score;
            if total_score > max_score {
                max_score = total_score;
                let mut words = Vec::with_capacity(1 + suffix_words.len());
                words.push(prefix);
                words.extend(suffix_words);
                best_words = words;
            }
        }
        memo.insert(key, (max_score, best_words.clone()));
        (max_score, best_words)
    }
}

fn load_counts(path: &Path) -> Result<HashMap<String, f64>, TtsError> {
    let text = read_text_file(path, "word segmenter counts")?;
    let mut map = HashMap::new();
    for line in text.lines() {
        let parts: Vec<&str> = line.split('\t').collect();
        if parts.len() >= 2 {
            if let Ok(count) = parts[1].trim().parse::<f64>() {
                map.insert(parts[0].to_string(), count);
            }
        }
    }
    Ok(map)
}
