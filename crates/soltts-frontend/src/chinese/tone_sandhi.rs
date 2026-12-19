//! Chinese tone sandhi processor (port of `ToneSandhi.cs` and
//! `ErhuaProcessor.cs`).

use std::collections::HashSet;
use std::sync::OnceLock;
use unicode_categories::UnicodeCategories;

use super::tone_lists::{MUST_NEURAL_TONE_WORDS, MUST_NOT_NEURAL_TONE_WORDS};

const PUNC: &str = "：，；。？！“”‘’':,;.?!";
const MODAL_PARTICLES: &str = "吧呢哈啊呐噻嘛吖嗨呐哦哒额滴哩哟喽啰耶喔诶";
const STRUCTURAL_PARTICLES: &str = "的地得";
const DIRECTIONAL_PREFIX: &str = "上下进出回过起开";
const MEASURE_NUMBERS: &str = "几有两半多各整每做是";

fn must_neural_tone_words() -> &'static HashSet<&'static str> {
    static SET: OnceLock<HashSet<&'static str>> = OnceLock::new();
    SET.get_or_init(|| MUST_NEURAL_TONE_WORDS.iter().copied().collect())
}

fn must_not_neural_tone_words() -> &'static HashSet<&'static str> {
    static SET: OnceLock<HashSet<&'static str>> = OnceLock::new();
    SET.get_or_init(|| MUST_NOT_NEURAL_TONE_WORDS.iter().copied().collect())
}

/// Apply all tone sandhi passes in the same order as the legacy processor:
/// `不` -> `一` -> neutral tone -> third-tone sandhi.
pub fn modify_tones(word: &str, pos: &str, finals: Vec<String>) -> Vec<String> {
    let mut finals = finals;
    finals = bu_sandhi(word, finals);
    finals = yi_sandhi(word, finals);
    finals = neural_sandhi(word, pos, finals);
    finals = three_sandhi(word, finals);
    finals
}

fn get_tone(pinyin: &str) -> char {
    pinyin
        .chars()
        .last()
        .filter(|c| c.is_number_decimal_digit())
        .unwrap_or(' ')
}

fn replace_tone(pinyin: &str, new_tone: char) -> String {
    if pinyin.is_empty() {
        return String::new();
    }
    let mut chars: Vec<char> = pinyin.chars().collect();
    if chars
        .last()
        .map(|c| c.is_number_decimal_digit())
        .unwrap_or(false)
    {
        chars.pop();
    }
    let mut out: String = chars.into_iter().collect();
    out.push(new_tone);
    out
}

fn bu_sandhi(word: &str, mut finals: Vec<String>) -> Vec<String> {
    let chars: Vec<char> = word.chars().collect();
    if chars.len() == 3 && chars[1] == '不' {
        if finals.len() > 1 {
            finals[1] = replace_tone(&finals[1], '5');
        }
    } else {
        for (i, &c) in chars.iter().enumerate() {
            if c == '不'
                && i + 1 < chars.len()
                && i + 1 < finals.len()
                && get_tone(&finals[i + 1]) == '4'
            {
                finals[i] = replace_tone(&finals[i], '2');
            }
        }
    }
    finals
}

fn yi_sandhi(word: &str, mut finals: Vec<String>) -> Vec<String> {
    let chars: Vec<char> = word.chars().collect();
    // 1. "一" in a digit sequence does not change tone.
    if word.contains('一')
        && chars
            .iter()
            .all(|c| c.is_number_decimal_digit() || *c == '一')
    {
        return finals;
    }
    // 2. "一" between reduplicated characters is neutral tone.
    if chars.len() == 3 && chars[1] == '一' && chars[0] == chars[2] {
        if finals.len() > 1 {
            finals[1] = replace_tone(&finals[1], '5');
        }
        return finals;
    }
    // 3. Ordinal "第一" does not change tone.
    if word.starts_with("第一") {
        if finals.len() > 1 {
            finals[1] = replace_tone(&finals[1], '1');
        }
        return finals;
    }

    for (i, &c) in chars.iter().enumerate() {
        if c == '一' && i + 1 < chars.len() && i + 1 < finals.len() {
            let next_tone = get_tone(&finals[i + 1]);
            if next_tone == '4' {
                finals[i] = replace_tone(&finals[i], '2');
            } else if next_tone != ' ' && !PUNC.contains(chars[i + 1]) {
                finals[i] = replace_tone(&finals[i], '4');
            }
        }
    }
    finals
}

fn neural_sandhi(word: &str, pos: &str, mut finals: Vec<String>) -> Vec<String> {
    let chars: Vec<char> = word.chars().collect();
    let n = chars.len();
    let last_two = if n >= 2 {
        chars[n - 2..].iter().collect::<String>()
    } else {
        String::new()
    };

    // 1. Reduplication.
    for i in 1..n {
        if chars[i] == chars[i - 1]
            && (pos.starts_with('n') || pos.starts_with('v') || pos.starts_with('a'))
            && !must_not_neural_tone_words().contains(word)
            && i < finals.len()
        {
            finals[i] = replace_tone(&finals[i], '5');
        }
    }

    // 2. Modal particles.
    if n >= 1 && MODAL_PARTICLES.contains(chars[n - 1]) {
        if finals.len() >= n {
            finals[n - 1] = replace_tone(&finals[n - 1], '5');
        }
    }
    // 3. Structural particles.
    else if n >= 1 && STRUCTURAL_PARTICLES.contains(chars[n - 1]) {
        if finals.len() >= n {
            finals[n - 1] = replace_tone(&finals[n - 1], '5');
        }
    }
    // 4. Aspect particles.
    else if n == 1 && "了着过".contains(chars[0]) && (pos == "ul" || pos == "uz" || pos == "ug")
    {
        if !finals.is_empty() {
            finals[0] = replace_tone(&finals[0], '5');
        }
    }
    // 5. Noun suffixes.
    else if n > 1
        && "们子".contains(chars[n - 1])
        && (pos == "r" || pos == "n")
        && !must_not_neural_tone_words().contains(word)
    {
        if finals.len() >= n {
            finals[n - 1] = replace_tone(&finals[n - 1], '5');
        }
    }
    // 6. Locative words.
    else if n > 1 && "上下里".contains(chars[n - 1]) && (pos == "s" || pos == "l" || pos == "f")
    {
        if finals.len() >= n {
            finals[n - 1] = replace_tone(&finals[n - 1], '5');
        }
    }
    // 7. Directional verbs.
    else if n > 1 && "来去".contains(chars[n - 1]) && DIRECTIONAL_PREFIX.contains(chars[n - 2])
    {
        if finals.len() >= n {
            finals[n - 1] = replace_tone(&finals[n - 1], '5');
        }
    }
    // 8. "个" as a measure word.
    else {
        let ge_idx = chars.iter().position(|&c| c == '个');
        let is_ge_measure = ge_idx
            .map(|idx| {
                (idx >= 1
                    && (chars[idx - 1].is_number_decimal_digit()
                        || MEASURE_NUMBERS.contains(chars[idx - 1])))
                    || word == "个"
            })
            .unwrap_or(false);
        if is_ge_measure {
            if let Some(idx) = ge_idx {
                if idx < finals.len() {
                    finals[idx] = replace_tone(&finals[idx], '5');
                }
            }
        } else if must_neural_tone_words().contains(word)
            || (n >= 2 && must_neural_tone_words().contains(last_two.as_str()))
        {
            if finals.len() >= n && n > 0 {
                finals[n - 1] = replace_tone(&finals[n - 1], '5');
            }
        }
    }

    finals
}

fn all_tone_three(finals: &[String]) -> bool {
    finals.iter().all(|f| get_tone(f) == '3')
}

fn three_sandhi(word: &str, mut finals: Vec<String>) -> Vec<String> {
    let n = word.chars().count();
    if n == 2 && finals.len() == 2 && all_tone_three(&finals) {
        finals[0] = replace_tone(&finals[0], '2');
    } else if n == 3 && finals.len() == 3 {
        if finals.len() != 3 {
            return finals;
        }
        if all_tone_three(&finals) {
            finals[0] = replace_tone(&finals[0], '2');
            finals[1] = replace_tone(&finals[1], '2');
        } else if get_tone(&finals[0]) == '3' && get_tone(&finals[1]) == '3' {
            finals[0] = replace_tone(&finals[0], '2');
        } else if get_tone(&finals[1]) == '3' && get_tone(&finals[2]) == '3' {
            finals[1] = replace_tone(&finals[1], '2');
        }
    } else if n == 4 {
        if finals.len() != 4 {
            return finals;
        }
        if get_tone(&finals[0]) == '3' && get_tone(&finals[1]) == '3' {
            finals[0] = replace_tone(&finals[0], '2');
        }
        if get_tone(&finals[2]) == '3' && get_tone(&finals[3]) == '3' {
            finals[2] = replace_tone(&finals[2], '2');
        }
    }
    finals
}

/// Sentence-level pre-merge used before pinyin/tone processing.
pub fn pre_merge_for_modify(segments: Vec<(String, String)>) -> Vec<(String, String)> {
    let segments = merge_bu(segments);
    let segments = merge_yi(segments);
    let segments = merge_reduplication(segments);
    let segments = merge_continuous_three_tones(segments);
    let segments = merge_er(segments);
    segments
}

fn merge_bu(segments: Vec<(String, String)>) -> Vec<(String, String)> {
    let mut result = Vec::new();
    let mut i = 0usize;
    while i < segments.len() {
        if segments[i].0 == "不" && i + 1 < segments.len() {
            result.push((
                format!("{}{}", segments[i].0, segments[i + 1].0),
                segments[i + 1].1.clone(),
            ));
            i += 2;
        } else {
            result.push(segments[i].clone());
            i += 1;
        }
    }
    result
}

fn merge_yi(segments: Vec<(String, String)>) -> Vec<(String, String)> {
    let mut result: Vec<(String, String)> = Vec::new();
    let mut i = 0usize;
    while i < segments.len() {
        if i > 0
            && segments[i].0 == "一"
            && i + 1 < segments.len()
            && segments[i - 1].0 == segments[i + 1].0
            && segments[i - 1].1.starts_with('v')
        {
            if let Some(last) = result.last_mut() {
                last.0 = format!("{}一{}", last.0, segments[i + 1].0);
            }
            i += 2;
        } else if segments[i].0 == "一" && i + 1 < segments.len() {
            result.push((
                format!("{}{}", segments[i].0, segments[i + 1].0),
                segments[i + 1].1.clone(),
            ));
            i += 1;
        } else {
            result.push(segments[i].clone());
            i += 1;
        }
    }
    result
}

fn merge_reduplication(segments: Vec<(String, String)>) -> Vec<(String, String)> {
    let mut result: Vec<(String, String)> = Vec::new();
    for seg in segments {
        if let Some(last) = result.last_mut() {
            if seg.0 == last.0 {
                last.0.push_str(&seg.0);
                continue;
            }
        }
        result.push(seg);
    }
    result
}

fn merge_continuous_three_tones(segments: Vec<(String, String)>) -> Vec<(String, String)> {
    segments
}

fn merge_er(segments: Vec<(String, String)>) -> Vec<(String, String)> {
    let mut result: Vec<(String, String)> = Vec::new();
    for seg in segments {
        if let Some(last) = result.last_mut() {
            if seg.0 == "儿" && last.0 != "#" {
                last.0.push_str(&seg.0);
                continue;
            }
        }
        result.push(seg);
    }
    result
}

/// Erhua (r-coloring) processor ported from `ErhuaProcessor.cs`.
pub struct ErhuaProcessor;

const MUST_ERHUA: &[&str] = &[
    "小院儿",
    "胡同儿",
    "范儿",
    "老汉儿",
    "撒欢儿",
    "寻老礼儿",
    "妥妥儿",
    "媳妇儿",
];
const NOT_ERHUA: &[&str] = &[
    "虐儿",
    "为儿",
    "护儿",
    "瞒儿",
    "救儿",
    "替儿",
    "有儿",
    "一儿",
    "我儿",
    "俺儿",
    "妻儿",
    "拐儿",
    "聋儿",
    "乞儿",
    "患儿",
    "幼儿",
    "孤儿",
    "婴儿",
    "婴幼儿",
    "连体儿",
    "脑瘫儿",
    "流浪儿",
    "体弱儿",
    "混血儿",
    "蜜雪儿",
    "舫儿",
    "祖儿",
    "美儿",
    "应采儿",
    "可儿",
    "侄儿",
    "孙儿",
    "侄孙儿",
    "女儿",
    "男儿",
    "红孩儿",
    "花儿",
    "虫儿",
    "马儿",
    "鸟儿",
    "猪儿",
    "猫儿",
    "狗儿",
    "少儿",
];

impl ErhuaProcessor {
    pub fn new() -> Self {
        Self
    }

    /// Apply the legacy erhua rules to split initials/finals and return updated lists.
    pub fn merge_erhua(
        &self,
        initials: Vec<String>,
        finals: Vec<String>,
        word: &str,
        pos: &str,
    ) -> (Vec<String>, Vec<String>) {
        let chars: Vec<char> = word.chars().collect();
        let word_len = chars.len();
        let mut finals = finals;

        // 1. Fix er1 to er2 when '儿' is word-final and pronounced er1.
        if !finals.is_empty()
            && word_len == finals.len()
            && chars[word_len - 1] == '儿'
            && finals[finals.len() - 1] == "er1"
        {
            let last = finals.len() - 1;
            finals[last] = "er2".to_string();
        }

        // 2. Check whether erhua processing should be skipped.
        let must = MUST_ERHUA.contains(&word);
        if !must && (NOT_ERHUA.contains(&word) || pos == "a" || pos == "j" || pos == "nr") {
            return (initials, finals);
        }

        // 3. Length validation.
        if finals.len() != word_len {
            return (initials, finals);
        }

        // 4. Apply the erhua merge logic.
        let mut new_initials = Vec::with_capacity(initials.len());
        let mut new_finals: Vec<String> = Vec::with_capacity(finals.len());
        for i in 0..finals.len() {
            let mut phn = finals[i].clone();
            if i == finals.len() - 1
                && chars[i] == '儿'
                && (phn == "er2" || phn == "er5")
                && word_len >= 2
                && !NOT_ERHUA.contains(&chars[word_len - 2..].iter().collect::<String>().as_str())
                && !new_finals.is_empty()
            {
                let tone = new_finals
                    .last()
                    .and_then(|f| f.chars().last())
                    .filter(|c| c.is_number_decimal_digit())
                    .unwrap_or('5');
                phn = format!("er{}", tone);
            }
            new_initials.push(initials[i].clone());
            new_finals.push(phn);
        }
        (new_initials, new_finals)
    }
}

impl Default for ErhuaProcessor {
    fn default() -> Self {
        Self::new()
    }
}
