//! Averaged perceptron POS tagger ported from `EnglishPosTagger.cs`
//! (NLTK's averaged perceptron tagger data format).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

use serde_json::Value;
use soltts_contract::TtsError;
use unicode_categories::UnicodeCategories;

use crate::util::{read_json_file, require_file};

const START_TOKENS: [&str; 2] = ["-START-", "-START2-"];
const END_TOKENS: [&str; 2] = ["-END-", "-END2-"];

/// English POS tagger.
pub struct EnglishPosTagger {
    weights: HashMap<String, HashMap<String, f32>>,
    tag_dict: HashMap<String, String>,
    classes: Vec<String>,
    class_set: HashSet<String>,
}

impl EnglishPosTagger {
    /// Load the NLTK JSON model files from `model_dir`.
    pub fn load(model_dir: &Path) -> Result<Self, TtsError> {
        let weights_path = model_dir.join("averaged_perceptron_tagger_eng.weights.json");
        let tag_dict_path = model_dir.join("averaged_perceptron_tagger_eng.tagdict.json");
        let classes_path = model_dir.join("averaged_perceptron_tagger_eng.classes.json");
        require_file(&weights_path, "English POS tagger weights")?;
        require_file(&tag_dict_path, "English POS tagger tagdict")?;
        require_file(&classes_path, "English POS tagger classes")?;

        let weights_value: Value = read_json_file(&weights_path, "English POS tagger weights")?;
        let mut weights = HashMap::new();
        if let Some(obj) = weights_value.as_object() {
            for (feature, labels) in obj {
                let mut label_map = HashMap::new();
                if let Some(label_obj) = labels.as_object() {
                    for (label, value) in label_obj {
                        if let Some(v) = value.as_f64() {
                            label_map.insert(label.clone(), v as f32);
                        }
                    }
                }
                weights.insert(feature.clone(), label_map);
            }
        }

        let tag_dict_value: Value = read_json_file(&tag_dict_path, "English POS tagger tagdict")?;
        let mut tag_dict = HashMap::new();
        if let Some(obj) = tag_dict_value.as_object() {
            for (word, tag) in obj {
                if let Some(tag_str) = tag.as_str() {
                    tag_dict.insert(word.clone(), tag_str.to_string());
                }
            }
        }

        let classes_value: Value = read_json_file(&classes_path, "English POS tagger classes")?;
        let classes: Vec<String> = classes_value
            .as_array()
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(str::to_string))
                    .collect()
            })
            .unwrap_or_default();
        let class_set = classes.iter().cloned().collect();

        if weights.is_empty() && tag_dict.is_empty() && classes.is_empty() {
            return Err(TtsError::model_load(
                "English POS tagger",
                format!("POS model files in '{}' are empty", model_dir.display()),
            ));
        }

        Ok(Self {
            weights,
            tag_dict,
            classes,
            class_set,
        })
    }

    /// Tag a sequence of tokens, matching `EnglishPosTagger.Tag`.
    pub fn tag(&self, tokens: &[String]) -> Vec<String> {
        if tokens.is_empty() {
            return Vec::new();
        }
        let n = tokens.len();
        let mut tags = vec![String::new(); n];
        let mut prev = START_TOKENS[0].to_string();
        let mut prev2 = START_TOKENS[1].to_string();

        let mut context = Vec::with_capacity(n + 4);
        context.push(START_TOKENS[0].to_string());
        context.push(START_TOKENS[1].to_string());
        for token in tokens {
            context.push(self.normalize(token));
        }
        context.push(END_TOKENS[0].to_string());
        context.push(END_TOKENS[1].to_string());

        for i in 0..n {
            let word = &tokens[i];
            let tag = if let Some(dict_tag) = self.tag_dict.get(word) {
                dict_tag.clone()
            } else {
                let features = self.get_features(i, word, &context, &prev, &prev2);
                self.predict(&features)
            };
            tags[i] = tag.clone();
            prev2 = prev;
            prev = tag;
        }

        self.refine_tags(tokens, &mut tags);
        tags
    }

    fn refine_tags(&self, tokens: &[String], tags: &mut [String]) {
        const PAST_MARKERS: [&str; 5] = ["yesterday", "ago", "last", "previously", "before"];
        let has_past_marker = tokens.iter().any(|t| {
            let lower = t.to_lowercase();
            PAST_MARKERS.iter().any(|pm| lower.contains(pm))
        });
        if has_past_marker {
            for (i, token) in tokens.iter().enumerate() {
                if token.eq_ignore_ascii_case("read") && (tags[i] == "VBP" || tags[i] == "VB") {
                    tags[i] = "VBD".to_string();
                }
            }
        }
    }

    fn normalize(&self, word: &str) -> String {
        if word.is_empty() {
            return String::new();
        }
        let first = word.chars().next().unwrap();
        if word.contains('-') && first != '-' {
            return "!HYPHEN".to_string();
        }
        let chars: Vec<char> = word.chars().collect();
        if chars.len() == 4 && chars.iter().all(|c| c.is_number_decimal_digit()) {
            return "!YEAR".to_string();
        }
        if first.is_number_decimal_digit() {
            return "!DIGITS".to_string();
        }
        word.to_lowercase()
    }

    fn predict(&self, features: &BTreeMap<String, i32>) -> String {
        let mut scores: HashMap<&str, f64> = HashMap::new();
        for (feat, value) in features {
            if let Some(weights) = self.weights.get(feat) {
                for (label, weight) in weights {
                    let contrib = (*value as f64) * (*weight as f64);
                    *scores.entry(label.as_str()).or_insert(0.0) += contrib;
                }
            }
        }
        if scores.is_empty() {
            return self
                .classes
                .first()
                .cloned()
                .unwrap_or_else(|| "NN".to_string());
        }
        let mut entries: Vec<(&str, f64)> = scores.into_iter().collect();
        entries.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(b.0))
        });
        entries[0].0.to_string()
    }

    fn get_features(
        &self,
        i: usize,
        word: &str,
        context: &[String],
        prev: &str,
        prev2: &str,
    ) -> BTreeMap<String, i32> {
        let mut features: BTreeMap<String, i32> = BTreeMap::new();
        let idx = i + 2;
        let mut add = |parts: &[&str]| {
            let feat = parts.join(" ");
            *features.entry(feat).or_insert(0) += 1;
        };

        add(&["bias"]);
        let chars: Vec<char> = word.chars().collect();
        let suffix: String = if chars.len() >= 3 {
            chars[chars.len() - 3..].iter().collect()
        } else {
            word.to_string()
        };
        add(&["i suffix", &suffix]);
        let pref1: String = chars.first().map(|c| c.to_string()).unwrap_or_default();
        add(&["i pref1", &pref1]);
        add(&["i-1 tag", prev]);
        add(&["i-2 tag", prev2]);
        add(&["i tag+i-2 tag", prev, prev2]);
        add(&["i word", &context[idx]]);
        add(&["i-1 tag+i word", prev, &context[idx]]);
        add(&["i-1 word", &context[idx - 1]]);
        let prev1 = &context[idx - 1];
        let prev1_suffix: String = if prev1.chars().count() >= 3 {
            prev1.chars().skip(prev1.chars().count() - 3).collect()
        } else {
            prev1.clone()
        };
        add(&["i-1 suffix", &prev1_suffix]);
        add(&["i-2 word", &context[idx - 2]]);
        add(&["i+1 word", &context[idx + 1]]);
        let next1 = &context[idx + 1];
        let next1_suffix: String = if next1.chars().count() >= 3 {
            next1.chars().skip(next1.chars().count() - 3).collect()
        } else {
            next1.clone()
        };
        add(&["i+1 suffix", &next1_suffix]);
        add(&["i+2 word", &context[idx + 2]]);

        let _ = &self.class_set;
        features
    }
}
