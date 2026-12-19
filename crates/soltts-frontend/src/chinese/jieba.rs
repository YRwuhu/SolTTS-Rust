//! Jieba POS segmentation ported from `JiebaNet.Segmenter.PosSeg`
//! (v0.42.2) using the asset format shipped in `resources/shared/g2p/dicts/chinese/jieba`.
//!
//! The legacy Chinese G2P depends on Jieba's per-word POS tags for tone
//! sandhi, erhua and pre-merging, so this module ports the DAG + route
//! dynamic programming and the POS HMM Viterbi algorithm rather than using a
//! simplified max-match tokenizer.

use regex::Regex;
use serde_json::Value;
use soltts_contract::TtsError;
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::OnceLock;

use crate::util::{read_text_file, require_dir, require_file};

const MIN_PROB: f64 = -3.14e100;

struct TrieNode {
    children: HashMap<char, usize>,
    freq: i32,
}

struct WordDictionary {
    nodes: Vec<TrieNode>,
    total: f64,
}

impl WordDictionary {
    fn load(path: &Path) -> Result<Self, TtsError> {
        let text = read_text_file(path, "jieba main dictionary")?;
        let mut nodes = vec![TrieNode {
            children: HashMap::new(),
            freq: 0,
        }];
        let mut total = 0f64;
        for line in text.lines() {
            if line.trim().is_empty() {
                continue;
            }
            let tokens: Vec<&str> = line.split(' ').collect();
            if tokens.len() < 2 {
                continue;
            }
            let word = tokens[0];
            let freq: i32 = match tokens[1].trim().parse() {
                Ok(f) => f,
                Err(_) => continue,
            };
            let mut node_idx = 0usize;
            for ch in word.chars() {
                let next = if let Some(&idx) = nodes[node_idx].children.get(&ch) {
                    idx
                } else {
                    let idx = nodes.len();
                    nodes.push(TrieNode {
                        children: HashMap::new(),
                        freq: 0,
                    });
                    nodes[node_idx].children.insert(ch, idx);
                    idx
                };
                node_idx = next;
            }
            nodes[node_idx].freq = freq;
            total += freq as f64;
        }
        if nodes.len() == 1 || total <= 0.0 {
            return Err(TtsError::model_load(
                "jieba_dictionary",
                "main dictionary contains no usable entries",
            ));
        }
        Ok(Self { nodes, total })
    }

    #[allow(dead_code)]
    fn contains_prefix(&self, chars: &[char]) -> bool {
        let mut node_idx = 0usize;
        for &ch in chars {
            match self.nodes[node_idx].children.get(&ch) {
                Some(&next) => node_idx = next,
                None => return false,
            }
        }
        true
    }

    fn contains_word(&self, word: &str) -> bool {
        let mut node_idx = 0usize;
        for ch in word.chars() {
            match self.nodes[node_idx].children.get(&ch) {
                Some(&next) => node_idx = next,
                None => return false,
            }
        }
        self.nodes[node_idx].freq > 0
    }

    fn get_freq_or_default(&self, chars: &[char]) -> i32 {
        let mut node_idx = 0usize;
        for &ch in chars {
            match self.nodes[node_idx].children.get(&ch) {
                Some(&next) => node_idx = next,
                None => return 1,
            }
        }
        if self.nodes[node_idx].freq > 0 {
            self.nodes[node_idx].freq
        } else {
            1
        }
    }
}

struct PosViterbi {
    start_probs: HashMap<String, f64>,
    trans_probs: HashMap<String, Vec<(String, f64)>>,
    trans_order: HashMap<String, Vec<String>>,
    emit_probs: HashMap<String, HashMap<char, f64>>,
    state_tab: HashMap<char, Vec<String>>,
    all_states: Vec<String>,
}

impl PosViterbi {
    fn load(dir: &Path) -> Result<Self, TtsError> {
        let start_path = dir.join("pos_prob_start.json");
        let trans_path = dir.join("pos_prob_trans.json");
        let emit_path = dir.join("pos_prob_emit.json");
        let tab_path = dir.join("char_state_tab.json");
        for (path, name) in [
            (&start_path, "jieba pos_prob_start.json"),
            (&trans_path, "jieba pos_prob_trans.json"),
            (&emit_path, "jieba pos_prob_emit.json"),
            (&tab_path, "jieba char_state_tab.json"),
        ] {
            require_file(path, name)?;
        }

        let start_text = read_text_file(&start_path, "jieba pos_prob_start.json")?;
        let start_json: Value = serde_json::from_str(&start_text).map_err(|e| {
            TtsError::model_load(
                "jieba_pos_model",
                format!("failed to parse pos_prob_start.json: {e}"),
            )
        })?;
        let mut start_probs = HashMap::new();
        if let Some(obj) = start_json.as_object() {
            for (k, v) in obj {
                if let Some(p) = v.as_f64() {
                    start_probs.insert(k.clone(), p);
                }
            }
        }

        let trans_text = read_text_file(&trans_path, "jieba pos_prob_trans.json")?;
        let trans_json: Value = serde_json::from_str(&trans_text).map_err(|e| {
            TtsError::model_load(
                "jieba_pos_model",
                format!("failed to parse pos_prob_trans.json: {e}"),
            )
        })?;
        let mut trans_probs = HashMap::new();
        let mut trans_order = HashMap::new();
        let mut all_states = Vec::new();
        if let Some(obj) = trans_json.as_object() {
            for (state, targets) in obj {
                all_states.push(state.clone());
                let mut entries = Vec::new();
                let mut order = Vec::new();
                if let Some(target_obj) = targets.as_object() {
                    for (target, prob) in target_obj {
                        if let Some(p) = prob.as_f64() {
                            order.push(target.clone());
                            entries.push((target.clone(), p));
                        }
                    }
                }
                trans_order.insert(state.clone(), order);
                trans_probs.insert(state.clone(), entries);
            }
        }

        let emit_text = read_text_file(&emit_path, "jieba pos_prob_emit.json")?;
        let emit_json: Value = serde_json::from_str(&emit_text).map_err(|e| {
            TtsError::model_load(
                "jieba_pos_model",
                format!("failed to parse pos_prob_emit.json: {e}"),
            )
        })?;
        let mut emit_probs: HashMap<String, HashMap<char, f64>> = HashMap::new();
        if let Some(obj) = emit_json.as_object() {
            for (state, chars) in obj {
                let mut map = HashMap::new();
                if let Some(char_obj) = chars.as_object() {
                    for (ch_str, prob) in char_obj {
                        if let (Some(ch), Some(p)) = (ch_str.chars().next(), prob.as_f64()) {
                            map.insert(ch, p);
                        }
                    }
                }
                emit_probs.insert(state.clone(), map);
            }
        }

        let tab_text = read_text_file(&tab_path, "jieba char_state_tab.json")?;
        let tab_json: Value = serde_json::from_str(&tab_text).map_err(|e| {
            TtsError::model_load(
                "jieba_pos_model",
                format!("failed to parse char_state_tab.json: {e}"),
            )
        })?;
        let mut state_tab: HashMap<char, Vec<String>> = HashMap::new();
        if let Some(obj) = tab_json.as_object() {
            for (ch_str, states) in obj {
                if let Some(ch) = ch_str.chars().next() {
                    let list: Vec<String> = states
                        .as_array()
                        .map(|arr| {
                            arr.iter()
                                .filter_map(|v| v.as_str().map(str::to_string))
                                .collect()
                        })
                        .unwrap_or_default();
                    state_tab.insert(ch, list);
                }
            }
        }

        Ok(Self {
            start_probs,
            trans_probs,
            trans_order,
            emit_probs,
            state_tab,
            all_states,
        })
    }

    fn trans_get(&self, from: &str, to: &str) -> f64 {
        self.trans_probs
            .get(from)
            .and_then(|entries| entries.iter().find(|(t, _)| t == to))
            .map(|(_, p)| *p)
            .unwrap_or(f64::MIN)
    }

    fn emit(&self, state: &str, ch: char) -> f64 {
        self.emit_probs
            .get(state)
            .and_then(|m| m.get(&ch))
            .copied()
            .unwrap_or(MIN_PROB)
    }

    fn cut(&self, chars: &[char]) -> Vec<(String, String)> {
        if chars.is_empty() {
            return Vec::new();
        }
        let n = chars.len();
        let mut v: Vec<Vec<(String, f64)>> = Vec::with_capacity(n);
        let mut mem_keys: Vec<Vec<String>> = Vec::with_capacity(n);
        let mut mem_path: Vec<HashMap<String, String>> = Vec::with_capacity(n);

        let first_states: Vec<String> = self
            .state_tab
            .get(&chars[0])
            .cloned()
            .unwrap_or_else(|| self.all_states.clone());
        let mut v0 = Vec::with_capacity(first_states.len());
        let mut keys0 = Vec::with_capacity(first_states.len());
        let mut path0 = HashMap::new();
        for state in first_states {
            let start = self.start_probs.get(&state).copied().unwrap_or(0.0);
            let em = self.emit(&state, chars[0]);
            v0.push((state.clone(), start + em));
            keys0.push(state.clone());
            path0.insert(state, String::new());
        }
        v.push(v0);
        mem_keys.push(keys0);
        mem_path.push(path0);

        for i in 1..n {
            let prev_keys = &mem_keys[i - 1];
            let prev_v = &v[i - 1];
            let prev_states: Vec<&String> = prev_keys
                .iter()
                .filter(|k| {
                    self.trans_probs
                        .get(*k)
                        .map(|t| !t.is_empty())
                        .unwrap_or(false)
                })
                .collect();

            // Ordered union of outgoing targets from the previous active states.
            let mut cur_possible: Vec<String> = Vec::new();
            let mut cur_seen: HashSet<String> = HashSet::new();
            for state in &prev_states {
                if let Some(order) = self.trans_order.get(*state) {
                    for target in order {
                        if cur_seen.insert(target.clone()) {
                            cur_possible.push(target.clone());
                        }
                    }
                }
            }
            let allowed: HashSet<&String> = self
                .state_tab
                .get(&chars[i])
                .map(|list| list.iter().collect())
                .unwrap_or_else(|| self.all_states.iter().collect());
            let mut obs_states: Vec<String> = cur_possible
                .iter()
                .filter(|s| allowed.contains(*s))
                .cloned()
                .collect();
            if obs_states.is_empty() {
                if !cur_possible.is_empty() {
                    obs_states = cur_possible.clone();
                } else {
                    obs_states = self.all_states.clone();
                }
            }

            let mut vi = Vec::with_capacity(obs_states.len());
            let mut keys_i = Vec::with_capacity(obs_states.len());
            let mut path_i = HashMap::new();
            for y in obs_states {
                let emp = self.emit(&y, chars[i]);
                let mut prob = f64::MIN;
                let mut best_state = String::new();
                for y0 in &prev_states {
                    let tranp = self.trans_get(y0, &y);
                    let v_prev = prev_v
                        .iter()
                        .find(|(s, _)| s == *y0)
                        .map(|(_, p)| *p)
                        .unwrap_or(f64::MIN);
                    let cand = v_prev + tranp + emp;
                    if prob < cand || (prob == cand && best_state.as_str() < y0.as_str()) {
                        prob = cand;
                        best_state = (*y0).clone();
                    }
                }
                keys_i.push(y.clone());
                path_i.insert(y.clone(), best_state);
                vi.push((y, prob));
            }
            v.push(vi);
            mem_keys.push(keys_i);
            mem_path.push(path_i);
        }

        // Pick final state with the legacy tie-breaker (larger state name wins).
        let last_v = v.last().unwrap();
        let last_keys = mem_keys.last().unwrap();
        let mut end_prob = f64::MIN;
        let mut end_state = String::new();
        for y in last_keys {
            let p = last_v
                .iter()
                .find(|(s, _)| s == y)
                .map(|(_, v)| *v)
                .unwrap_or(f64::MIN);
            if end_prob < p || (end_prob == p && end_state.as_str() < y.as_str()) {
                end_prob = p;
                end_state = y.clone();
            }
        }

        let mut route = vec![String::new(); n];
        let mut cur_state = end_state;
        let mut idx = n as isize - 1;
        while idx >= 0 {
            route[idx as usize] = cur_state.clone();
            cur_state = mem_path[idx as usize]
                .get(&cur_state)
                .cloned()
                .unwrap_or_default();
            idx -= 1;
        }

        let mut tokens = Vec::new();
        let mut begin = 0usize;
        let mut next = 0usize;
        for (i, state) in route.iter().enumerate() {
            let mut parts = state.splitn(2, '-');
            let char_state = parts.next().and_then(|s| s.chars().next()).unwrap_or('S');
            let pos = parts.next().unwrap_or("x").to_string();
            if char_state == 'B' {
                begin = i;
            } else if char_state == 'E' {
                let word: String = chars[begin..=i].iter().collect();
                tokens.push((word, pos));
                next = i + 1;
            } else if char_state == 'S' {
                let word: String = chars[i..=i].iter().collect();
                tokens.push((word, pos));
                next = i + 1;
            }
        }
        if next < n {
            let word: String = chars[next..].iter().collect();
            let pos = route[next].splitn(2, '-').nth(1).unwrap_or("x").to_string();
            tokens.push((word, pos));
        }
        tokens
    }
}

/// Jieba POS segmenter matching `JiebaNet.Segmenter.PosSeg.PosSegmenter`.
pub struct JiebaSegmenter {
    dict: WordDictionary,
    word_tag: HashMap<String, String>,
    viterbi: PosViterbi,
}

fn regex_chinese_internal() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"[\u{4E00}-\u{9FD5}a-zA-Z0-9+#&\._%·\-]+").expect("valid jieba block regex")
    })
}
fn regex_skip_internal() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\r\n|\s").expect("valid jieba skip regex"))
}
fn regex_chinese_detail() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[\u{4E00}-\u{9FD5}]+").expect("valid jieba detail regex"))
}
fn regex_skip_detail() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[\.0-9]+|[a-zA-Z0-9]+").expect("valid jieba detail skip regex"))
}
fn regex_numbers() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[\.0-9]+").expect("valid jieba number regex"))
}
fn regex_english_words() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[a-zA-Z0-9]+").expect("valid jieba english regex"))
}

fn split_preserving(re: &Regex, text: &str) -> Vec<String> {
    let mut result = Vec::new();
    let mut last = 0usize;
    for m in re.find_iter(text) {
        if m.start() > last {
            result.push(text[last..m.start()].to_string());
        } else {
            // Preserve empty gaps like .NET Regex.Split.
            result.push(String::new());
        }
        result.push(m.as_str().to_string());
        last = m.end();
    }
    if last < text.len() {
        result.push(text[last..].to_string());
    } else {
        result.push(String::new());
    }
    result
}

impl JiebaSegmenter {
    /// Load the dictionary and POS HMM model from the jieba resource directory.
    pub fn load(jieba_dir: &Path) -> Result<Self, TtsError> {
        require_dir(jieba_dir, "jieba dictionary directory")?;
        let dict_path = jieba_dir.join("dict.txt");
        require_file(&dict_path, "jieba main dictionary")?;
        let dict = WordDictionary::load(&dict_path)?;

        let dict_text = read_text_file(&dict_path, "jieba main dictionary")?;
        let mut word_tag = HashMap::new();
        for line in dict_text.lines() {
            if line.trim().is_empty() {
                continue;
            }
            let tokens: Vec<&str> = line.split(' ').collect();
            if tokens.len() < 2 {
                continue;
            }
            let tag = tokens.get(2).copied().unwrap_or("x");
            word_tag.insert(tokens[0].to_string(), tag.to_string());
        }

        let viterbi = PosViterbi::load(jieba_dir)?;
        Ok(Self {
            dict,
            word_tag,
            viterbi,
        })
    }

    /// Segment text into `(word, pos)` pairs, matching `PosSegmenter.Cut(text, hmm=true)`.
    pub fn cut(&self, text: &str) -> Vec<(String, String)> {
        let mut tokens = Vec::new();
        for block in split_preserving(regex_chinese_internal(), text) {
            if block.is_empty() {
                continue;
            }
            if regex_chinese_internal().is_match(&block) {
                tokens.extend(self.cut_dag(&block));
            } else {
                for x in split_preserving(regex_skip_internal(), &block) {
                    if regex_skip_internal().is_match(&x) {
                        tokens.push((x, "x".to_string()));
                    } else {
                        let x_has_eng = regex_english_words().is_match(&x);
                        for ch in x.chars() {
                            let s = ch.to_string();
                            if regex_numbers().is_match(&s) {
                                tokens.push((s, "m".to_string()));
                            } else if x_has_eng {
                                tokens.push((s, "eng".to_string()));
                            } else {
                                tokens.push((s, "x".to_string()));
                            }
                        }
                    }
                }
            }
        }
        tokens
    }

    fn get_dag(&self, chars: &[char]) -> Vec<Vec<usize>> {
        let n = chars.len();
        let mut dag = vec![Vec::new(); n];
        for k in 0..n {
            let mut list = Vec::new();
            let mut node_idx = 0usize;
            let mut i = k;
            while i < n {
                match self.dict.nodes[node_idx].children.get(&chars[i]) {
                    Some(&next) => {
                        node_idx = next;
                        if self.dict.nodes[node_idx].freq > 0 {
                            list.push(i);
                        }
                        i += 1;
                    }
                    None => break,
                }
            }
            if list.is_empty() {
                list.push(k);
            }
            dag[k] = list;
        }
        dag
    }

    fn calc_route(&self, chars: &[char], dag: &[Vec<usize>]) -> Vec<(usize, f64)> {
        let n = chars.len();
        let mut route = vec![(0usize, 0f64); n + 1];
        let logtotal = self.dict.total.ln();
        for i in (0..n).rev() {
            let mut candidate = (-1isize, f64::MIN);
            for &x in &dag[i] {
                let freq = (self.dict.get_freq_or_default(&chars[i..=x]) as f64).ln() - logtotal
                    + route[x + 1].1;
                if candidate.1 < freq {
                    candidate = (x as isize, freq);
                }
            }
            route[i] = (candidate.0.max(0) as usize, candidate.1);
        }
        route
    }

    fn cut_dag(&self, sentence: &str) -> Vec<(String, String)> {
        let chars: Vec<char> = sentence.chars().collect();
        let dag = self.get_dag(&chars);
        let route = self.calc_route(&chars, &dag);
        let mut tokens = Vec::new();
        let mut buf = String::new();
        let mut x = 0usize;
        let n = chars.len();
        while x < n {
            let y = route[x].0 + 1;
            let w: String = chars[x..y].iter().collect();
            if y - x == 1 {
                buf.push_str(&w);
            } else {
                if !buf.is_empty() {
                    self.add_buffer_to_word_list(&mut tokens, &buf);
                    buf.clear();
                }
                let tag = self.word_tag.get(&w).cloned().unwrap_or_else(|| "x".into());
                tokens.push((w, tag));
            }
            x = y;
        }
        if !buf.is_empty() {
            self.add_buffer_to_word_list(&mut tokens, &buf);
        }
        tokens
    }

    fn add_buffer_to_word_list(&self, tokens: &mut Vec<(String, String)>, buf: &str) {
        if buf.chars().count() == 1 {
            let tag = self
                .word_tag
                .get(buf)
                .cloned()
                .unwrap_or_else(|| "x".into());
            tokens.push((buf.to_string(), tag));
        } else if !self.dict.contains_word(buf) {
            tokens.extend(self.cut_detail(buf));
        } else {
            for ch in buf.chars() {
                tokens.push((ch.to_string(), "x".to_string()));
            }
        }
    }

    fn cut_detail(&self, text: &str) -> Vec<(String, String)> {
        let mut tokens = Vec::new();
        for block in split_preserving(regex_chinese_detail(), text) {
            if block.is_empty() {
                continue;
            }
            if regex_chinese_detail().is_match(&block) {
                let chars: Vec<char> = block.chars().collect();
                tokens.extend(self.viterbi.cut(&chars));
            } else {
                for x in split_preserving(regex_skip_detail(), &block) {
                    if x.trim().is_empty() {
                        continue;
                    }
                    if regex_numbers().is_match(&x) {
                        tokens.push((x, "m".to_string()));
                    } else if regex_english_words().is_match(&x) {
                        tokens.push((x, "eng".to_string()));
                    } else {
                        tokens.push((x, "x".to_string()));
                    }
                }
            }
        }
        tokens
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn jieba_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../resources/shared/g2p/dicts/chinese/jieba")
    }

    #[test]
    fn segments_dictionary_words_with_pos() {
        let seg = JiebaSegmenter::load(&jieba_dir()).unwrap();
        let toks = seg.cut("你好");
        assert_eq!(toks.len(), 1);
        assert_eq!(toks[0].0, "你好");
        assert_eq!(toks[0].1, "l");

        let toks = seg.cut("湖泊");
        assert_eq!(toks.len(), 1);
        assert_eq!(toks[0].0, "湖泊");
        assert_eq!(toks[0].1, "ns");
    }
}
