//! Chinese text normalization: percentages, years, dates, ordinals, decimals,
//! and plain integers. Port of `ChineseTextNormalizer.cs`.

use regex::Regex;
use std::sync::OnceLock;

const CHINESE_DIGITS: [&str; 10] = ["零", "一", "二", "三", "四", "五", "六", "七", "八", "九"];
const CHINESE_UNITS: [&str; 4] = ["", "十", "百", "千"];
const CHINESE_BIG_UNITS: [&str; 4] = ["", "万", "亿", "万亿"];

fn re_percentage() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(\d+(?:\.\d+)?)\s*[%％]").unwrap())
}
fn re_year() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(\d{4})年").unwrap())
}
fn re_month_day() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(\d{1,2})月(\d{1,2})日").unwrap())
}
fn re_ordinal() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"第(\d+)").unwrap())
}
fn re_decimal() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(\d+)\.(\d+)").unwrap())
}
fn re_integer() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\d+").unwrap())
}
fn re_redundant_zero() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new("零+").unwrap())
}

/// Fully normalize Chinese text (numbers -> Chinese readings).
pub fn normalize(text: &str) -> String {
    if text.is_empty() {
        return text.to_string();
    }
    let mut out = text.to_string();

    out = re_percentage()
        .replace_all(&out, |caps: &regex::Captures| {
            convert_percentage(caps.get(1).map(|m| m.as_str()).unwrap_or(""))
        })
        .into_owned();

    out = re_year()
        .replace_all(&out, |caps: &regex::Captures| {
            format!(
                "{}年",
                convert_year(caps.get(1).map(|m| m.as_str()).unwrap_or(""))
            )
        })
        .into_owned();

    out = re_month_day()
        .replace_all(&out, |caps: &regex::Captures| {
            let month = caps.get(1).map(|m| m.as_str()).unwrap_or("");
            let day = caps.get(2).map(|m| m.as_str()).unwrap_or("");
            format!("{}月{}日", convert_cardinal(month), convert_cardinal(day))
        })
        .into_owned();

    out = re_ordinal()
        .replace_all(&out, |caps: &regex::Captures| {
            format!(
                "第{}",
                convert_cardinal(caps.get(1).map(|m| m.as_str()).unwrap_or(""))
            )
        })
        .into_owned();

    out = re_decimal()
        .replace_all(&out, |caps: &regex::Captures| {
            let int_part = caps.get(1).map(|m| m.as_str()).unwrap_or("");
            let dec_part = caps.get(2).map(|m| m.as_str()).unwrap_or("");
            convert_decimal(int_part, dec_part)
        })
        .into_owned();

    out = re_integer()
        .replace_all(&out, |caps: &regex::Captures| {
            convert_cardinal(caps.get(0).map(|m| m.as_str()).unwrap_or(""))
        })
        .into_owned();

    out
}

/// Convert a plain integer to its Chinese cardinal reading.
pub fn convert_cardinal(num_str: &str) -> String {
    if num_str.is_empty() {
        return String::new();
    }
    let trimmed = num_str.trim_start_matches('0');
    if trimmed.is_empty() {
        return "零".to_string();
    }
    let num: i64 = match trimmed.parse() {
        Ok(n) => n,
        Err(_) => return num_str.to_string(),
    };
    if num == 0 {
        return "零".to_string();
    }
    if num < 0 {
        return format!("负{}", convert_cardinal(&(-num).to_string()));
    }

    let mut result = String::new();
    let mut value = num;
    let mut group_index = 0usize;
    while value > 0 {
        let group = (value % 10_000) as i32;
        if group > 0 {
            let group_str = convert_four_digits(group);
            result.insert_str(
                0,
                &format!("{}{}", group_str, CHINESE_BIG_UNITS[group_index]),
            );
        } else if !result.is_empty() && !result.starts_with('零') {
            result.insert_str(0, "零");
        }
        value /= 10_000;
        group_index += 1;
    }

    let mut final_str = re_redundant_zero().replace_all(&result, "零").into_owned();
    while final_str.ends_with('零') {
        final_str.pop();
    }
    if final_str.is_empty() {
        final_str = "零".to_string();
    }
    if final_str.starts_with("一十") && final_str.chars().count() <= 3 {
        final_str = final_str.chars().skip(1).collect();
    }
    final_str
}

fn convert_four_digits(mut num: i32) -> String {
    if num == 0 {
        return String::new();
    }
    let mut digits = [0i32; 4];
    for i in 0..4 {
        digits[3 - i] = num % 10;
        num /= 10;
    }
    let mut out = String::new();
    let mut need_zero = false;
    for i in 0..4 {
        if digits[i] != 0 {
            if need_zero {
                out.push('零');
            }
            out.push_str(CHINESE_DIGITS[digits[i] as usize]);
            out.push_str(CHINESE_UNITS[3 - i]);
            need_zero = false;
        } else if !out.is_empty() {
            need_zero = true;
        }
    }
    out
}

/// Convert a decimal (`int_part.dec_part`) to Chinese readings.
pub fn convert_decimal(int_part: &str, dec_part: &str) -> String {
    let mut out = convert_cardinal(int_part);
    out.push('点');
    for c in dec_part.chars() {
        if let Some(d) = c.to_digit(10) {
            out.push_str(CHINESE_DIGITS[d as usize]);
        }
    }
    out
}

/// Convert a year digit-by-digit.
pub fn convert_year(year_str: &str) -> String {
    let mut out = String::new();
    for c in year_str.chars() {
        if let Some(d) = c.to_digit(10) {
            out.push_str(CHINESE_DIGITS[d as usize]);
        }
    }
    out
}

/// Convert a percentage number string.
pub fn convert_percentage(num_str: &str) -> String {
    if num_str.contains('.') {
        let mut parts = num_str.split('.');
        let int_part = parts.next().unwrap_or("");
        let dec_part = parts.next().unwrap_or("");
        format!("百分之{}", convert_decimal(int_part, dec_part))
    } else {
        format!("百分之{}", convert_cardinal(num_str))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_numbers() {
        assert_eq!(normalize("50%"), "百分之五十");
        assert_eq!(normalize("2023年"), "二零二三年");
        assert_eq!(normalize("10月1日"), "十月一日");
        assert_eq!(normalize("第1名"), "第一名");
        assert_eq!(normalize("3.14"), "三点一四");
        assert_eq!(normalize("123"), "一百二十三");
        assert_eq!(normalize("5.3"), "五点三");
        assert_eq!(normalize("123456"), "一十二万三千四百五十六");
    }
}
