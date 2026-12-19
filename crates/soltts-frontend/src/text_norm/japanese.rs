//! Japanese text normalization. Port of `JapaneseTextNormalizer.cs`.

use fancy_regex::Regex;
use std::sync::OnceLock;

const KANJI_VARIANT_MAP: &[(char, char)] = &[
    ('场', '場'),
    ('语', '語'),
    ('发', '発'),
    ('经', '経'),
    ('过', '過'),
    ('进', '進'),
    ('开', '開'),
    ('实', '実'),
    ('现', '現'),
    ('对', '対'),
    ('说', '説'),
    ('话', '話'),
    ('长', '長'),
    ('门', '門'),
    ('间', '間'),
    ('问', '問'),
    ('题', '題'),
    ('东', '東'),
    ('应', '応'),
    ('该', '該'),
];

fn consecutive_punctuation() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"([,./?!~…・。、！？：；〜～])\1+").unwrap())
}

/// Normalize Japanese text: symbol expansion, simplified-to-Japanese kanji
/// variant mapping, full-width punctuation conversion, and consecutive
/// punctuation collapsing.
pub fn normalize(text: &str) -> String {
    if text.trim().is_empty() {
        return text.to_string();
    }

    let mut out = text
        .replace('%', "パーセント")
        .replace('％', "パーセント")
        .replace('&', "アンド")
        .replace('＆', "アンド");

    let mut mapped = String::with_capacity(out.len());
    for c in out.chars() {
        if let Some((_, target)) = KANJI_VARIANT_MAP.iter().find(|(src, _)| *src == c) {
            mapped.push(*target);
        } else {
            let target = match c {
                '.' => '。',
                ',' => '、',
                '!' => '！',
                '?' => '？',
                ':' => '：',
                ';' => '；',
                other => other,
            };
            mapped.push(target);
        }
    }
    out = consecutive_punctuation()
        .try_replacen(&mapped, 0, "$1")
        .map(|c| c.into_owned())
        .unwrap_or(mapped);
    out
}

/// Punctuation post-replacement used during phoneme mapping.
pub fn post_replace_punctuation(phoneme: &str) -> String {
    match phoneme {
        "：" | "；" | "，" | "、" | "·" => ",",
        "。" => ".",
        "！" => "!",
        "？" => "?",
        "\n" => ".",
        "..." => "…",
        other => other,
    }
    .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_punctuation_and_symbols() {
        assert_eq!(
            normalize("こんにちは。这是、测试です！"),
            "こんにちは。这是、测试です！"
        );
        let half = normalize("こんにちは. 这是, 测试です!");
        assert!(half.contains('。') && half.contains('、') && half.contains('！'));
        assert!(!half.contains('.'));
        let pct = normalize("100%の確率");
        assert!(pct.contains("パーセント") && !pct.contains('%'));
        assert_eq!(
            normalize("なに！！！")
                .chars()
                .filter(|c| *c == '！')
                .count(),
            1
        );
    }

    #[test]
    fn post_replaces_punctuation() {
        assert_eq!(post_replace_punctuation("。"), ".");
        assert_eq!(post_replace_punctuation("、"), ",");
        assert_eq!(post_replace_punctuation("！"), "!");
        assert_eq!(post_replace_punctuation("？"), "?");
    }
}
