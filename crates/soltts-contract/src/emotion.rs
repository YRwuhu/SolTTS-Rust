//! Canonical 19-label emotion catalog, aliases, blending and readiness.
//!
//! Mirrors `SolTTS.Core/Core/EmotionCatalog.cs` and `EmotionInfo` exactly so the
//! HTTP API, CLI and engines share one taxonomy. `calm` is the baseline and
//! never has a direction vector; requesting it means "no injection".

use std::collections::HashMap;
use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::error::TtsError;

/// Baseline emotion id. Never injects a vector.
pub const BASELINE_EMOTION: &str = "calm";

/// Maximum accepted emotion strength `α`.
pub const MAX_EMOTION_ALPHA: f32 = 1.5;

/// Static definition of a single emotion label.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct EmotionDefinition {
    pub id: &'static str,
    pub zh_name: &'static str,
    pub en_name: &'static str,
    pub is_baseline: bool,
}

/// All 19 definitions in display order.
pub const EMOTION_DEFINITIONS: [EmotionDefinition; 19] = [
    EmotionDefinition {
        id: "happy",
        zh_name: "高兴",
        en_name: "Happy",
        is_baseline: false,
    },
    EmotionDefinition {
        id: "calm",
        zh_name: "平静",
        en_name: "Calm",
        is_baseline: true,
    },
    EmotionDefinition {
        id: "disgust",
        zh_name: "厌恶",
        en_name: "Disgust",
        is_baseline: false,
    },
    EmotionDefinition {
        id: "shy",
        zh_name: "害羞",
        en_name: "Shy",
        is_baseline: false,
    },
    EmotionDefinition {
        id: "fearful",
        zh_name: "害怕",
        en_name: "Fearful",
        is_baseline: false,
    },
    EmotionDefinition {
        id: "angry",
        zh_name: "生气",
        en_name: "Angry",
        is_baseline: false,
    },
    EmotionDefinition {
        id: "serious",
        zh_name: "认真",
        en_name: "Serious",
        is_baseline: false,
    },
    EmotionDefinition {
        id: "nervous",
        zh_name: "紧张",
        en_name: "Nervous",
        is_baseline: false,
    },
    EmotionDefinition {
        id: "flustered",
        zh_name: "慌张",
        en_name: "Flustered",
        is_baseline: false,
    },
    EmotionDefinition {
        id: "confused",
        zh_name: "疑惑",
        en_name: "Confused",
        is_baseline: false,
    },
    EmotionDefinition {
        id: "excited",
        zh_name: "兴奋",
        en_name: "Excited",
        is_baseline: false,
    },
    EmotionDefinition {
        id: "helpless",
        zh_name: "无奈",
        en_name: "Helpless",
        is_baseline: false,
    },
    EmotionDefinition {
        id: "worried",
        zh_name: "担心",
        en_name: "Worried",
        is_baseline: false,
    },
    EmotionDefinition {
        id: "surprised",
        zh_name: "惊讶",
        en_name: "Surprised",
        is_baseline: false,
    },
    EmotionDefinition {
        id: "crying",
        zh_name: "哭泣",
        en_name: "Crying",
        is_baseline: false,
    },
    EmotionDefinition {
        id: "lovestruck",
        zh_name: "心动",
        en_name: "Lovestruck",
        is_baseline: false,
    },
    EmotionDefinition {
        id: "embarrassed",
        zh_name: "难为情",
        en_name: "Embarrassed",
        is_baseline: false,
    },
    EmotionDefinition {
        id: "confident",
        zh_name: "自信",
        en_name: "Confident",
        is_baseline: false,
    },
    EmotionDefinition {
        id: "playful",
        zh_name: "调皮",
        en_name: "Playful",
        is_baseline: false,
    },
];

/// How usable an emotion is at inference time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EmotionReadiness {
    /// Neutral baseline; always usable, no vector needed.
    Baseline,
    /// τ loaded, validated and passed the extraction quality gate.
    Ready,
    /// τ loaded but extraction reported low sample count / confidence.
    Experimental,
    /// No usable τ.
    Unavailable,
}

impl EmotionReadiness {
    /// Whether an emotion in this state can be requested at inference time.
    pub const fn is_usable(self) -> bool {
        matches!(self, Self::Baseline | Self::Ready | Self::Experimental)
    }
}

/// Public, serialisable view of one emotion for HTTP/UI/catalog callers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EmotionInfo {
    pub id: String,
    pub zh_name: String,
    pub en_name: String,
    pub is_baseline: bool,
    pub readiness: EmotionReadiness,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sample_count: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub consistency: Option<f64>,
    #[serde(default = "default_alpha_multiplier")]
    pub default_alpha_multiplier: f32,
}

fn default_alpha_multiplier() -> f32 {
    1.0
}

impl EmotionInfo {
    /// A catalog entry with default metadata for a static definition.
    pub fn from_definition(def: EmotionDefinition) -> Self {
        let (readiness, reason) = if def.is_baseline {
            (EmotionReadiness::Baseline, None)
        } else {
            (
                EmotionReadiness::Unavailable,
                Some("no direction vector loaded".to_string()),
            )
        };
        Self {
            id: def.id.to_string(),
            zh_name: def.zh_name.to_string(),
            en_name: def.en_name.to_string(),
            is_baseline: def.is_baseline,
            readiness,
            reason,
            sample_count: None,
            consistency: None,
            default_alpha_multiplier: 1.0,
        }
    }
}

/// One component of a parsed emotion expression.
#[derive(Debug, Clone, PartialEq)]
pub struct EmotionComponent {
    /// Canonical id.
    pub id: String,
    /// Positive weight.
    pub weight: f32,
}

/// Parse result for an emotion expression. An empty `components` list means
/// "baseline / no injection".
#[derive(Debug, Clone, PartialEq)]
pub struct ParsedEmotion {
    pub components: Vec<EmotionComponent>,
    /// Canonical expression (`happy`, `happy+shy`, `happy:0.6+shy:0.4`).
    pub canonical: String,
}

/// Look up a definition by canonical id (case-insensitive).
pub fn find_definition(id: &str) -> Option<&'static EmotionDefinition> {
    EMOTION_DEFINITIONS
        .iter()
        .find(|d| d.id.eq_ignore_ascii_case(id))
}

/// All directional (non-baseline) definitions.
pub fn directional_definitions() -> impl Iterator<Item = &'static EmotionDefinition> {
    EMOTION_DEFINITIONS.iter().filter(|d| !d.is_baseline)
}

/// Whether the value is a known id/alias.
pub fn is_known_emotion(value: &str) -> bool {
    normalize_emotion(value).is_some()
}

/// Whether the canonical id is the baseline.
pub fn is_baseline(id: &str) -> bool {
    id.eq_ignore_ascii_case(BASELINE_EMOTION)
}

fn alias_table() -> HashMap<&'static str, &'static str> {
    let mut map = HashMap::new();
    for def in EMOTION_DEFINITIONS.iter() {
        map.insert(def.id, def.id);
        map.insert(def.zh_name, def.id);
        map.insert(def.en_name, def.id);
    }
    // Legacy / external spellings kept for backward compatibility.
    for (alias, target) in [
        ("neutral", "calm"),
        ("none", "calm"),
        ("off", "calm"),
        ("sad", "crying"),
        ("sadness", "crying"),
        ("fear", "fearful"),
        ("surprise", "surprised"),
        ("playfulness", "playful"),
        ("joy", "happy"),
        ("disgusted", "disgust"),
        ("nervousness", "nervous"),
        ("confusion", "confused"),
        ("excitement", "excited"),
        ("helplessness", "helpless"),
        ("worry", "worried"),
        ("shyness", "shy"),
        ("embarrassment", "embarrassed"),
        ("love", "lovestruck"),
        ("calmness", "calm"),
    ] {
        map.insert(alias, target);
    }
    map
}

/// Map an id, Chinese name, English display name or legacy alias to the
/// canonical id. Case-insensitive; unknown values return `None`.
pub fn normalize_emotion(value: &str) -> Option<String> {
    let key = value.trim();
    if key.is_empty() {
        return None;
    }
    let table = alias_table();
    if let Some(mapped) = table.get(key) {
        return Some((*mapped).to_string());
    }
    let lower = key.to_lowercase();
    table
        .get(lower.as_str())
        .map(|mapped| (*mapped).to_string())
}

/// Normalize an emotion or return a [`TtsError::Validation`] with the
/// supported id list.
pub fn normalize_emotion_or_error(value: &str) -> Result<String, TtsError> {
    normalize_emotion(value).ok_or_else(|| {
        let supported = EMOTION_DEFINITIONS
            .iter()
            .map(|d| format!("{}({})", d.id, d.zh_name))
            .collect::<Vec<_>>()
            .join(", ");
        TtsError::validation(format!("unknown emotion '{value}'. Supported: {supported}"))
    })
}

/// Parse an emotion expression that may be a single label or a weighted blend.
///
/// Accepted forms:
/// - `happy`, `高兴`, `joy`
/// - `happy+shy`
/// - `happy:0.6,shy:0.4`, `高兴:0.7,害羞:0.3`
///
/// Baseline terms contribute zero vector and are dropped. A blank expression
/// or an expression consisting only of baseline terms returns empty
/// `components` (no injection). Unknown labels and invalid weights return
/// [`TtsError::Validation`].
pub fn parse_emotion_blend(value: &str) -> Result<ParsedEmotion, TtsError> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return Ok(ParsedEmotion {
            components: Vec::new(),
            canonical: String::new(),
        });
    }

    // Fast path: single label with no blend separators.
    if !trimmed.contains(['+', ',', ':']) {
        let id = normalize_emotion(trimmed)
            .ok_or_else(|| TtsError::validation(format!("unknown emotion '{value}'")))?;
        if is_baseline(&id) {
            return Ok(ParsedEmotion {
                components: Vec::new(),
                canonical: String::new(),
            });
        }
        return Ok(ParsedEmotion {
            components: vec![EmotionComponent {
                id: id.clone(),
                weight: 1.0,
            }],
            canonical: id,
        });
    }

    let tokens: Vec<&str> = trimmed
        .split(['+', ','])
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .collect();
    if tokens.is_empty() {
        return Err(TtsError::validation(format!("unknown emotion '{value}'")));
    }

    let mut merged: HashMap<String, f32> = HashMap::new();
    let mut order: Vec<String> = Vec::new();

    for tok in tokens {
        let (label_part, weight) = match tok.split_once(':') {
            Some((label, weight_str)) => {
                let label = label.trim();
                let weight_str = weight_str.trim();
                let weight: f32 = weight_str.parse().map_err(|_| {
                    TtsError::validation(format!(
                        "invalid weight '{weight_str}' in emotion blend '{value}' (must be > 0)"
                    ))
                })?;
                if !weight.is_finite() || weight <= 0.0 {
                    return Err(TtsError::validation(format!(
                        "invalid weight '{weight_str}' in emotion blend '{value}' (must be > 0)"
                    )));
                }
                (label, weight)
            }
            None => (tok, 1.0f32),
        };

        let id = normalize_emotion(label_part).ok_or_else(|| {
            TtsError::validation(format!("unknown emotion '{label_part}' in '{value}'"))
        })?;

        if is_baseline(&id) {
            continue;
        }

        if let Some(existing) = merged.get_mut(&id) {
            *existing += weight;
        } else {
            merged.insert(id.clone(), weight);
            order.push(id);
        }
    }

    if order.is_empty() {
        return Ok(ParsedEmotion {
            components: Vec::new(),
            canonical: String::new(),
        });
    }

    let components: Vec<EmotionComponent> = order
        .iter()
        .map(|id| EmotionComponent {
            id: id.clone(),
            weight: merged[id],
        })
        .collect();

    let canonical = if components.len() == 1 {
        components[0].id.clone()
    } else {
        components
            .iter()
            .map(|c| {
                if (c.weight - 1.0).abs() < 1e-4 {
                    c.id.clone()
                } else {
                    format!("{}:{}", c.id, format_weight(c.weight))
                }
            })
            .collect::<Vec<_>>()
            .join("+")
    };

    Ok(ParsedEmotion {
        components,
        canonical,
    })
}

fn format_weight(weight: f32) -> String {
    // Mirrors C# "0.###" formatting used by EmotionCatalog.
    let rounded = (weight * 1000.0).round() / 1000.0;
    let mut s = format!("{rounded:.3}");
    while s.ends_with('0') {
        s.pop();
    }
    if s.ends_with('.') {
        s.pop();
    }
    s
}

/// Recommended speaking-rate multiplier for an emotion.
pub fn recommended_speed_factor(canonical_id: &str) -> f32 {
    match canonical_id.to_lowercase().as_str() {
        "excited" | "flustered" => 1.06,
        "happy" | "playful" | "angry" => 1.03,
        "crying" | "helpless" | "worried" | "fearful" => 0.95,
        "shy" | "embarrassed" | "nervous" => 0.97,
        _ => 1.00,
    }
}

/// Validate an optional `emotion_alpha`.
///
/// When `None`, callers use the configured default. When `Some`, the value must
/// be finite and within `0..=1.5`.
pub fn validate_emotion_alpha(alpha: Option<f32>) -> Result<(), TtsError> {
    let Some(a) = alpha else {
        return Ok(());
    };
    if !a.is_finite() {
        return Err(TtsError::validation("emotionAlpha must be a finite number"));
    }
    if a < 0.0 {
        return Err(TtsError::validation("emotionAlpha must be >= 0"));
    }
    if a > MAX_EMOTION_ALPHA {
        return Err(TtsError::validation(format!(
            "emotionAlpha must be <= {MAX_EMOTION_ALPHA}"
        )));
    }
    Ok(())
}

/// Canonical emotion id as a typed value. Parsing accepts ids, Chinese names,
/// English display names and legacy aliases.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct EmotionId(String);

impl EmotionId {
    /// Parse an accepted spelling into a canonical id.
    pub fn parse(value: &str) -> Result<Self, TtsError> {
        normalize_emotion_or_error(value).map(Self)
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }

    pub fn is_baseline(&self) -> bool {
        is_baseline(&self.0)
    }
}

impl fmt::Display for EmotionId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl FromStr for EmotionId {
    type Err = TtsError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

impl Serialize for EmotionId {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.0)
    }
}

impl<'de> Deserialize<'de> for EmotionId {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = String::deserialize(deserializer)?;
        Self::parse(&raw).map_err(serde::de::Error::custom)
    }
}
