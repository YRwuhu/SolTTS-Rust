//! English text normalization: symbols, abbreviations, currency, phone
//! numbers, dimensions, Roman numerals, decades, scores, dates, times,
//! comma numbers, currencies, measurements, fractions, decimals, and
//! alphanumeric splitting. Port of `EnglishTextNormalizer.cs`.

use fancy_regex::{Captures, Regex};
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};
use unicode_categories::UnicodeCategories;
use unicode_normalization_alignments::UnicodeNormalization;

const ONES: [&str; 20] = [
    "",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
];
const TENS: [&str; 10] = [
    "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
];
const THOUSANDS: [&str; 5] = ["", "thousand", "million", "billion", "trillion"];

/// Measurement units in the exact insertion order used by the legacy
/// dictionary (ordered alternation matters for prefixes like `km`/`m`).
const MEASUREMENTS: &[(&str, &str, &str)] = &[
    ("km/h", "kilometer per hour", "kilometers per hour"),
    ("mph", "mile per hour", "miles per hour"),
    ("°C", "degree celsius", "degrees celsius"),
    ("°F", "degree fahrenheit", "degrees fahrenheit"),
    ("tbsp", "tablespoon", "tablespoons"),
    ("tsp", "teaspoon", "teaspoons"),
    ("km", "kilometer", "kilometers"),
    ("kg", "kilogram", "kilograms"),
    ("min", "minute", "minutes"),
    ("ft", "foot", "feet"),
    ("cm", "centimeter", "centimeters"),
    ("m", "meter", "meters"),
    ("L", "liter", "liters"),
    ("h", "hour", "hours"),
    ("s", "second", "seconds"),
];

const ABBREVIATIONS: &[(&str, &str)] = &[
    ("Mr.", "Mister"),
    ("Mrs.", "Missus"),
    ("Dr.", "Doctor"),
    ("Prof.", "Professor"),
    ("St.", "Street"),
    ("Co.", "Company"),
    ("Ltd.", "Limited"),
    ("e.g.", "for example"),
    ("i.e.", "that is"),
];

const ROMANS: &[(&str, &str)] = &[
    ("ii", "two"),
    ("iii", "three"),
    ("iv", "four"),
    ("v", "five"),
    ("vi", "six"),
    ("vii", "seven"),
    ("viii", "eight"),
    ("ix", "nine"),
    ("x", "ten"),
    ("xi", "eleven"),
    ("xii", "twelve"),
    ("xiii", "thirteen"),
    ("xiv", "fourteen"),
    ("xv", "fifteen"),
    ("xvi", "sixteen"),
    ("xvii", "seventeen"),
    ("xviii", "eighteen"),
    ("xix", "nineteen"),
];

const MONTH_NAMES: [&str; 12] = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
];

fn cached(name: &str, pattern: &str) -> &'static Regex {
    let _ = name;
    static CACHE: OnceLock<Mutex<HashMap<String, &'static Regex>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = cache.lock().unwrap();
    if let Some(re) = guard.get(pattern) {
        return re;
    }
    let compiled: &'static Regex = Box::leak(Box::new(
        Regex::new(pattern).expect("valid English normalizer regex"),
    ));
    guard.insert(pattern.to_string(), compiled);
    compiled
}

fn re_csharp() -> &'static Regex {
    cached("csharp", r"(?i)(?<![A-Za-z])C#(?![A-Za-z])")
}
fn re_fsharp() -> &'static Regex {
    cached("fsharp", r"(?i)(?<![A-Za-z])F#(?![A-Za-z])")
}
fn re_cplusplus() -> &'static Regex {
    cached("cpp", r"(?i)(?<![A-Za-z])C\+\+(?![A-Za-z])")
}
fn re_dotnet() -> &'static Regex {
    cached("dotnet", r"(?i)\.NET(?![A-Za-z])")
}
fn re_currency_suffix() -> &'static Regex {
    cached(
        "currency_suffix",
        r"(?i)([£$€])([\d,.]*\d)\s*(million|billion|thousand)\b",
    )
}
fn re_phone() -> &'static Regex {
    cached("phone", r"(\+?\d{1,3}-)?\b(\d{3})-(?:(\d{3})-)?(\d{4})\b")
}
fn re_dimensions() -> &'static Regex {
    cached(
        "dimensions",
        r"(?i)\b(\d+(?:\.\d+)?)\s*x\s*(\d+(?:\.\d+)?)(?:\s*x\s*(\d+(?:\.\d+)?))?\b",
    )
}
fn re_roman() -> &'static Regex {
    cached(
        "roman",
        r"(?i)\b(XIX|XVIII|XVII|XVI|XV|XIV|XIII|XII|XI|X|IX|VIII|VII|VI|V|IV|III|II)\b",
    )
}
fn re_decades() -> &'static Regex {
    cached("decades", r"\b((?:1[89]|20)\d0)s\b")
}
fn re_scores() -> &'static Regex {
    cached("scores", r"\b(\d{1,2})-(\d{1,2})\b")
}
fn re_dates() -> &'static Regex {
    cached("dates", r"\b(0?[1-9]|1[0-2])/([0-2]?\d|3[01])/(\d{2,4})\b")
}
fn re_times() -> &'static Regex {
    cached(
        "times",
        r"(?i)\b([01]?\d|2[0-3]):([0-5]\d)(?::([0-5]\d))?(\s*(?:a\.?m\.?|p\.?m\.?))?\b",
    )
}
fn re_comma_numbers() -> &'static Regex {
    cached("comma_numbers", r"(\d[\d,]+\d)")
}
fn re_currencies() -> &'static Regex {
    cached("currencies", r"([£$€])(\d*\.?\d+)|(\d*\.?\d+)\s*([£$€])")
}
fn re_measurements() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        let units = MEASUREMENTS
            .iter()
            .map(|(u, _, _)| *u)
            .collect::<Vec<_>>()
            .join("|");
        let pattern = format!(r"(?<!\w)(-?(?:\d+/\d+|\d+(?:\.\d+)?))\s*({units})\b");
        Regex::new(&pattern).expect("valid measurement regex")
    })
}
fn re_fractions() -> &'static Regex {
    cached("fractions", r"\b(\d+)/(\d+)\b")
}
fn re_decimals() -> &'static Regex {
    cached("decimals", r"(\d+\.\d+)")
}
fn re_alphanumeric() -> &'static Regex {
    cached("alphanumeric", r"\b([a-zA-Z]+[0-9]+|[0-9]+[a-zA-Z]+)\b")
}
fn re_alphanumeric_parts() -> &'static Regex {
    cached("alphanumeric_parts", r"[a-zA-Z]+|[0-9]+")
}
fn re_normalize_numbers() -> &'static Regex {
    cached("normalize_numbers", r"(?<!\w)-?\d+(?!\w)")
}
fn re_control_chars() -> &'static Regex {
    cached("control_chars", r"[\u0000-\u001F\u007F-\u009F]")
}
fn re_whitespace() -> &'static Regex {
    cached("whitespace", r"\s+")
}

/// Full English normalization, matching `EnglishTextNormalizer.Normalize`.
pub fn normalize(text: &str) -> String {
    if text.is_empty() {
        return text.to_string();
    }

    // 1. Remove diacritics: NFD, drop nonspacing marks, NFC.
    let decomposed: String = text.nfd().map(|(c, _)| c).collect();
    let stripped: String = decomposed
        .chars()
        .filter(|c| !c.is_mark_nonspacing())
        .collect();
    let mut out: String = stripped.nfc().map(|(c, _)| c).collect();

    // 2. Symbol normalization.
    out = normalize_symbols(&out);

    // 3. Advanced regex handling.
    out = expand_abbreviations(&out);
    out = expand_currency_suffix(&out);
    out = expand_phone_numbers(&out);
    out = expand_dimensions(&out);
    out = expand_roman_numerals(&out);
    out = expand_decades(&out);
    out = expand_scores(&out);
    out = expand_dates(&out);
    out = expand_times(&out);
    out = expand_comma_numbers(&out);
    out = expand_currencies(&out);
    out = expand_measurements(&out);
    out = expand_fractions(&out);
    out = expand_decimals(&out);
    out = expand_alphanumeric(&out);

    // 4. Numeric normalization fallback.
    out = normalize_numbers(&out);

    // Keep the original text; only clean invisible control characters.
    out = re_control_chars().replace_all(&out, " ").into_owned();
    out = re_whitespace().replace_all(&out, " ").into_owned();
    out.trim().to_string()
}

/// Normalize programming symbols and punctuation (`C#`, `C++`, `.NET`, `@`, `&`, `%`).
pub fn normalize_symbols(text: &str) -> String {
    if text.is_empty() {
        return text.to_string();
    }
    let mut out = text.to_string();
    out = re_csharp().replace_all(&out, "C sharp").into_owned();
    out = re_fsharp().replace_all(&out, "F sharp").into_owned();
    out = re_cplusplus().replace_all(&out, "C plus plus").into_owned();
    out = re_dotnet().replace_all(&out, "dot net").into_owned();
    out = out.replace('@', " at ");
    out = out.replace('&', " and ");
    out = out.replace('%', " percent ");
    out
}

/// Fallback normalization for remaining standalone numbers.
pub fn normalize_numbers(text: &str) -> String {
    if text.is_empty() {
        return text.to_string();
    }
    re_normalize_numbers()
        .replace_all(text, |caps: &Captures| {
            let value = caps.get(0).map(|m| m.as_str()).unwrap_or("");
            format!(" {} ", convert_full_number(value))
        })
        .into_owned()
}

fn expand_abbreviations(text: &str) -> String {
    let mut out = text.to_string();
    for (key, value) in ABBREVIATIONS {
        let escaped = regex::escape(key);
        let pattern = format!(r"(?i)\b{escaped}(?=[\s,.]|\b)");
        let re = cached("abbrev", &pattern);
        out = re.replace_all(&out, *value).into_owned();
    }
    out
}

fn expand_currency_suffix(text: &str) -> String {
    re_currency_suffix()
        .replace_all(text, |caps: &Captures| {
            let symbol = caps.get(1).map(|m| m.as_str()).unwrap_or("");
            let amount = caps
                .get(2)
                .map(|m| m.as_str().replace(',', ""))
                .unwrap_or_default();
            let suffix = caps.get(3).map(|m| m.as_str()).unwrap_or("");
            let major = match symbol {
                "$" => "dollars",
                "£" => "pounds",
                _ => "euros",
            };
            format!("{} {} {}", convert_number(&amount), suffix, major)
        })
        .into_owned()
}

fn expand_phone_numbers(text: &str) -> String {
    re_phone()
        .replace_all(text, |caps: &Captures| {
            let mut parts: Vec<String> = Vec::new();
            if let Some(country_match) = caps.get(1) {
                let country = country_match.as_str().trim_matches('-');
                if country.starts_with('+') {
                    parts.push("plus".to_string());
                }
                for c in country.trim_start_matches('+').chars() {
                    if c.is_ascii_digit() {
                        parts.push(convert_number(&c.to_string()));
                    }
                }
            }
            if let Some(g2) = caps.get(2) {
                for c in g2.as_str().chars() {
                    parts.push(convert_number(&c.to_string()));
                }
            }
            if let Some(g3) = caps.get(3) {
                for c in g3.as_str().chars() {
                    parts.push(convert_number(&c.to_string()));
                }
            }
            if let Some(g4) = caps.get(4) {
                for c in g4.as_str().chars() {
                    parts.push(convert_number(&c.to_string()));
                }
            }
            parts.join(" ")
        })
        .into_owned()
}

fn expand_dimensions(text: &str) -> String {
    re_dimensions()
        .replace_all(text, |caps: &Captures| {
            let p1 = convert_number(caps.get(1).map(|m| m.as_str()).unwrap_or(""));
            let p2 = convert_number(caps.get(2).map(|m| m.as_str()).unwrap_or(""));
            if let Some(g3) = caps.get(3) {
                format!("{} by {} by {}", p1, p2, convert_number(g3.as_str()))
            } else {
                format!("{} by {}", p1, p2)
            }
        })
        .into_owned()
}

fn expand_roman_numerals(text: &str) -> String {
    re_roman()
        .replace_all(text, |caps: &Captures| {
            let value = caps.get(0).map(|m| m.as_str()).unwrap_or("");
            let lower = value.to_ascii_lowercase();
            ROMANS
                .iter()
                .find(|(k, _)| *k == lower)
                .map(|(_, v)| (*v).to_string())
                .unwrap_or_else(|| value.to_string())
        })
        .into_owned()
}

fn expand_decades(text: &str) -> String {
    re_decades()
        .replace_all(text, |caps: &Captures| {
            let year_words = convert_year(caps.get(1).map(|m| m.as_str()).unwrap_or(""));
            if year_words.ends_with("ty") {
                format!("{}ies", &year_words[..year_words.len() - 1])
            } else {
                format!("{}s", year_words)
            }
        })
        .into_owned()
}

fn expand_scores(text: &str) -> String {
    re_scores()
        .replace_all(text, |caps: &Captures| {
            let a = convert_number(caps.get(1).map(|m| m.as_str()).unwrap_or(""));
            let b = convert_number(caps.get(2).map(|m| m.as_str()).unwrap_or(""));
            format!("{} to {}", a, b)
        })
        .into_owned()
}

fn expand_dates(text: &str) -> String {
    re_dates()
        .replace_all(text, |caps: &Captures| {
            let month_str = caps.get(1).map(|m| m.as_str()).unwrap_or("1");
            let day = caps.get(2).map(|m| m.as_str()).unwrap_or("1");
            let year = caps.get(3).map(|m| m.as_str()).unwrap_or("2000");
            let month: usize = month_str.parse().unwrap_or(1);
            let month_name = MONTH_NAMES[month.saturating_sub(1).min(11)];
            let day_ordinal = convert_ordinal(day);
            let mut year_num: i64 = year.parse().unwrap_or(2000);
            if year.len() == 2 {
                year_num += if year_num < 50 { 2000 } else { 1900 };
            }
            format!(
                "{} {}, {}",
                month_name,
                day_ordinal,
                convert_year(&year_num.to_string())
            )
        })
        .into_owned()
}

fn expand_times(text: &str) -> String {
    re_times()
        .replace_all(text, |caps: &Captures| {
            let h: i32 = caps
                .get(1)
                .and_then(|m| m.as_str().parse().ok())
                .unwrap_or(0);
            let min: i32 = caps
                .get(2)
                .and_then(|m| m.as_str().parse().ok())
                .unwrap_or(0);
            let ampm = caps
                .get(4)
                .map(|m| m.as_str().to_lowercase())
                .unwrap_or_default();

            let mut h_word = convert_number(&if h > 12 && !ampm.is_empty() {
                (h - 12).to_string()
            } else {
                h.to_string()
            });
            if h == 0 && !ampm.is_empty() {
                h_word = "twelve".to_string();
            }

            let mut m_word = String::new();
            if min > 0 {
                m_word = format!(
                    "{}{}",
                    if min < 10 { " oh " } else { " " },
                    convert_number(&min.to_string())
                );
            }

            let mut result = format!("{}{}", h_word, m_word);
            if let Some(g3) = caps.get(3) {
                result.push_str(&format!(" and {} seconds", convert_number(g3.as_str())));
            }
            if !ampm.is_empty() {
                result.push_str(if ampm.contains('p') { " pm" } else { " am" });
            }
            result
        })
        .into_owned()
}

fn expand_comma_numbers(text: &str) -> String {
    re_comma_numbers()
        .replace_all(text, |caps: &Captures| {
            caps.get(0)
                .map(|m| m.as_str().replace(',', ""))
                .unwrap_or_default()
        })
        .into_owned()
}

fn expand_currencies(text: &str) -> String {
    re_currencies()
        .replace_all(text, |caps: &Captures| {
            let symbol = caps
                .get(1)
                .or_else(|| caps.get(4))
                .map(|m| m.as_str())
                .unwrap_or("$");
            let amount_raw = caps
                .get(2)
                .or_else(|| caps.get(3))
                .map(|m| m.as_str())
                .unwrap_or("0");
            let mut amount = amount_raw.replace(',', "");
            if amount.starts_with('.') {
                amount = format!("0{}", amount);
            }
            let (major_s, major_p) = match symbol {
                "$" => ("dollar", "dollars"),
                "£" => ("pound", "pounds"),
                "€" => ("euro", "euros"),
                _ => ("", ""),
            };
            let (minor_s, minor_p) = match symbol {
                "$" => ("cent", "cents"),
                "£" => ("penny", "pence"),
                "€" => ("cent", "cents"),
                _ => ("", ""),
            };
            let mut parts = amount.split('.');
            let major_str = parts.next().unwrap_or("0");
            let major_val: i64 = major_str.parse().unwrap_or(0);
            let minor_val: i64 = parts
                .next()
                .map(|p| {
                    let padded = format!("{:0<2}", p);
                    padded[..2.min(padded.len())].parse().unwrap_or(0)
                })
                .unwrap_or(0);
            let mut result: Vec<String> = Vec::new();
            if major_val > 0 {
                result.push(format!(
                    "{} {}",
                    convert_number(&major_val.to_string()),
                    if major_val == 1 { major_s } else { major_p }
                ));
            }
            if minor_val > 0 {
                result.push(format!(
                    "{} {}",
                    convert_number(&minor_val.to_string()),
                    if minor_val == 1 { minor_s } else { minor_p }
                ));
            }
            let joined = result.join(" and ");
            if joined.is_empty() {
                format!("zero {}", major_p)
            } else {
                joined
            }
        })
        .into_owned()
}

fn expand_measurements(text: &str) -> String {
    re_measurements()
        .replace_all(text, |caps: &Captures| {
            let mut num_str = caps.get(1).map(|m| m.as_str()).unwrap_or("0").to_string();
            let unit = caps.get(2).map(|m| m.as_str()).unwrap_or("");
            let is_neg = num_str.starts_with('-');
            if is_neg {
                num_str = num_str[1..].to_string();
            }
            let (num_word, is_plural) = if num_str.contains('/') {
                (expand_single_fraction(&num_str), true)
            } else {
                let parsed: f64 = num_str.parse().unwrap_or(0.0);
                (convert_number(&num_str), parsed != 1.0)
            };
            let (singular, plural) = MEASUREMENTS
                .iter()
                .find(|(u, _, _)| *u == unit)
                .map(|(_, s, p)| (*s, *p))
                .unwrap_or(("", ""));
            let result = format!("{} {}", num_word, if is_plural { plural } else { singular });
            if is_neg {
                format!("minus {}", result)
            } else {
                result
            }
        })
        .into_owned()
}

fn expand_fractions(text: &str) -> String {
    re_fractions()
        .replace_all(text, |caps: &Captures| {
            expand_single_fraction(caps.get(0).map(|m| m.as_str()).unwrap_or(""))
        })
        .into_owned()
}

fn expand_single_fraction(frac: &str) -> String {
    let mut parts = frac.split('/');
    let n_str = parts.next().unwrap_or("0");
    let d_str = parts.next().unwrap_or("1");
    let n: i64 = n_str.parse().unwrap_or(0);
    let d: i64 = d_str.parse().unwrap_or(1);
    if d == 0 {
        return frac.to_string();
    }
    if n == 1 && d == 2 {
        return "one half".to_string();
    }
    if n == 1 && d == 4 {
        return "one quarter".to_string();
    }
    if n == 3 && d == 4 {
        return "three quarters".to_string();
    }
    format!("{} over {}", convert_number(n_str), convert_number(d_str))
}

fn expand_decimals(text: &str) -> String {
    re_decimals()
        .replace_all(text, |caps: &Captures| {
            let value = caps.get(0).map(|m| m.as_str()).unwrap_or("");
            let mut parts = value.split('.');
            let int_part = convert_number(parts.next().unwrap_or("0"));
            let mut dec_part = String::new();
            for c in parts.next().unwrap_or("").chars() {
                let digit = if c == '0' {
                    "zero"
                } else {
                    ONES[c.to_digit(10).unwrap_or(0) as usize]
                };
                dec_part.push(' ');
                dec_part.push_str(digit);
            }
            format!("{} point{}", int_part, dec_part)
        })
        .into_owned()
}

fn expand_alphanumeric(text: &str) -> String {
    re_alphanumeric()
        .replace_all(text, |caps: &Captures| {
            let value = caps.get(0).map(|m| m.as_str()).unwrap_or("");
            let parts: Vec<&str> = re_alphanumeric_parts()
                .find_iter(value)
                .filter_map(|m| m.ok())
                .map(|m| m.as_str())
                .collect();
            parts.join(" ")
        })
        .into_owned()
}

fn convert_number(num_str: &str) -> String {
    let num: i64 = match num_str.parse() {
        Ok(n) => n,
        Err(_) => return num_str.to_string(),
    };
    if num == 0 {
        return "zero".to_string();
    }
    if num < 0 {
        return format!("negative {}", convert_number(&(-num).to_string()));
    }
    let mut value = num;
    let mut group_index = 0usize;
    let mut result = String::new();
    while value > 0 {
        let group = (value % 1000) as i32;
        if group > 0 {
            let group_str = convert_three_digits(group);
            let unit = THOUSANDS.get(group_index).copied().unwrap_or("");
            let piece = if unit.is_empty() {
                group_str
            } else {
                format!("{} {}", group_str, unit)
            };
            result = if result.is_empty() {
                piece
            } else {
                format!("{} {}", piece, result)
            };
        }
        value /= 1000;
        group_index += 1;
    }
    result.trim().to_string()
}

fn convert_three_digits(mut n: i32) -> String {
    let mut res = String::new();
    if n >= 100 {
        res.push_str(ONES[(n / 100) as usize]);
        res.push_str(" hundred");
        n %= 100;
        if n > 0 {
            res.push(' ');
        }
    }
    if n >= 20 {
        res.push_str(TENS[(n / 10) as usize]);
        if n % 10 > 0 {
            res.push(' ');
            res.push_str(ONES[(n % 10) as usize]);
        }
    } else if n > 0 {
        res.push_str(ONES[n as usize]);
    }
    res.trim().to_string()
}

fn convert_full_number(num_str: &str) -> String {
    if let Some(rest) = num_str.strip_prefix('-') {
        format!("minus {}", convert_number_positive(rest))
    } else {
        convert_number_positive(num_str)
    }
}

fn convert_number_positive(num_str: &str) -> String {
    let num: i64 = match num_str.parse() {
        Ok(n) => n,
        Err(_) => return num_str.to_string(),
    };
    if (2000..2010).contains(&num) {
        return format!(
            "two thousand and {}",
            convert_number(&(num % 100).to_string())
        );
    }
    if (1100..2100).contains(&num) && num % 100 != 0 {
        return format!(
            "{} {}",
            convert_number(&(num / 100).to_string()),
            convert_number(&(num % 100).to_string())
        );
    }
    convert_number(num_str)
}

fn convert_year(year_str: &str) -> String {
    convert_number_positive(year_str)
}

fn convert_ordinal(num_str: &str) -> String {
    let num: i32 = match num_str.parse() {
        Ok(n) => n,
        Err(_) => return num_str.to_string(),
    };
    let num_word = convert_number(num_str);
    if (11..=13).contains(&(num % 100)) {
        return format!("{}th", num_word);
    }
    match num % 10 {
        1 => {
            if num_word.ends_with("one") {
                format!("{}first", &num_word[..num_word.len() - 3])
            } else {
                format!("{}st", num_word)
            }
        }
        2 => {
            if num_word.ends_with("two") {
                format!("{}second", &num_word[..num_word.len() - 3])
            } else {
                format!("{}nd", num_word)
            }
        }
        3 => {
            if num_word.ends_with("three") {
                format!("{}third", &num_word[..num_word.len() - 5])
            } else {
                format!("{}rd", num_word)
            }
        }
        _ => {
            if num_word.ends_with('y') {
                format!("{}ieth", &num_word[..num_word.len() - 1])
            } else if num_word.ends_with("eight") {
                format!("{}h", num_word)
            } else if num_word.ends_with("five") {
                format!("{}fth", &num_word[..num_word.len() - 2])
            } else if num_word.ends_with("nine") {
                format!("{}th", &num_word[..num_word.len() - 1])
            } else if num_word.ends_with("twelve") {
                format!("{}fth", &num_word[..num_word.len() - 2])
            } else {
                format!("{}th", num_word)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_currency_and_dates() {
        assert!(normalize("$5.20").contains("five dollars and twenty cents"));
        assert!(normalize("10/1/2023")
            .to_lowercase()
            .contains("october first, twenty twenty three"));
        assert_eq!(normalize("C# and C++"), "C sharp and C plus plus");
        assert_eq!(normalize("100%"), "one hundred percent");
        assert!(normalize("5km").contains("five kilometers"));
        assert!(normalize("3.14").contains("three point one four"));
        assert!(normalize("GPT4").contains("GPT four"));
    }
}
