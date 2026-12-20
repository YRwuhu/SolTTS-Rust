//! JSON helpers for the ASP.NET-compatible wire format:
//!
//! * responses use camelCase keys (the legacy host configured
//!   `JsonNamingPolicy.CamelCase`), while the shared contract config types use
//!   PascalCase for config files;
//! * request bodies accept both camelCase and PascalCase keys
//!   case-insensitively, with the later occurrence winning on duplicates (the
//!   WebUI sends a camelCase snapshot with PascalCase overrides appended).

use serde_json::{Map, Value};

/// Recursively lowercase the first character of every object key, matching
/// `System.Text.Json`'s `JsonNamingPolicy.CamelCase` for the field names used
/// by SolTTS (`G2P` -> `g2P`, `UseCoreML` -> `useCoreML`, ...).
pub fn camelize_keys(value: Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut out = Map::new();
            for (key, val) in map {
                out.insert(lower_first(&key), camelize_keys(val));
            }
            Value::Object(out)
        }
        Value::Array(items) => Value::Array(items.into_iter().map(camelize_keys).collect()),
        other => other,
    }
}

fn lower_first(key: &str) -> String {
    let mut chars = key.chars();
    match chars.next() {
        Some(first) => {
            let mut out = String::with_capacity(key.len());
            out.extend(first.to_lowercase());
            out.push_str(chars.as_str());
            out
        }
        None => String::new(),
    }
}

fn canonical_key(key: &str, canonical: &[&str]) -> String {
    canonical
        .iter()
        .find(|candidate| candidate.eq_ignore_ascii_case(key))
        .map(|s| (*s).to_string())
        .unwrap_or_else(|| key.to_string())
}

fn canonicalize_object_keys(obj: &mut Map<String, Value>, canonical: &[&str]) {
    let entries = std::mem::take(obj);
    let mut out = Map::new();
    for (key, value) in entries {
        out.insert(canonical_key(&key, canonical), value);
    }
    *obj = out;
}

const CONFIG_KEYS: &[&str] = &[
    "ResourcesDir",
    "DefaultAvatarId",
    "Avatars",
    "IntraOpNumThreads",
    "InterOpNumThreads",
    "GraphOptimizationLevel",
    "IntraOpAllowSpinning",
    "ParallelExecution",
    "ParallelSentenceDegree",
    "UseVocoderGgml",
    "UseBertCache",
    "UseBertNoLoopModel",
    "UseBertGgml",
    "UseStageDecoderLoopModel",
    "UseFusedQkvDecoder",
    "UseNativeKvLayout",
    "UseCoreML",
    "CoreMLFlags",
    "UseEmotionControl",
    "EmotionVectorPath",
    "EmotionAlpha",
    "UseEmotionProsodyPresets",
    "PoolCapacity",
    "ReuseMemory",
    "Speed",
    "NoiseScale",
    "Temperature",
    "TopK",
    "StreamingMode",
    "StreamingChunkSize",
    "StreamingPreBufferChunks",
    "VocoderRetriggerFactor",
    "WasapiExclusiveMode",
    "LockFreeBufferSize",
    "UseNativeAudio",
    "DebugMode",
    "Inference",
    "G2P",
];

const INFERENCE_KEYS: &[&str] = &[
    "MaxRetries",
    "MinTokenMultiplierChinese",
    "MinTokenMultiplierJapanese",
    "MinTokenMultiplierEnglish",
    "MinTokenMultiplierOther",
];

const G2P_KEYS: &[&str] = &["CustomDictPath", "PriorityMode", "Languages"];

const AVATAR_KEYS: &[&str] = &[
    "Id",
    "Name",
    "Description",
    "DefaultReferenceId",
    "References",
];

const REFERENCE_KEYS: &[&str] = &["Id", "Name", "AudioPath", "Text", "Language"];

const TTS_REQUEST_KEYS: &[&str] = &[
    "text",
    "avatarId",
    "referenceId",
    "emotionId",
    "emotionAlpha",
    "speed",
    "noiseScale",
    "temperature",
    "topK",
    "streamingChunkSize",
    "g2pPriorityMode",
    "languages",
];

fn normalize_section(value: Value, keys: &[&str]) -> Value {
    match value {
        Value::Object(mut obj) => {
            canonicalize_object_keys(&mut obj, keys);
            Value::Object(obj)
        }
        other => other,
    }
}

fn normalize_avatar(value: Value) -> Value {
    match value {
        Value::Object(obj) => {
            let mut out = Map::new();
            for (key, val) in obj {
                if key.eq_ignore_ascii_case("references") {
                    out.insert("References".to_string(), normalize_references(val));
                } else {
                    out.insert(canonical_key(&key, AVATAR_KEYS), val);
                }
            }
            Value::Object(out)
        }
        other => other,
    }
}

fn normalize_avatars(value: Value) -> Value {
    match value {
        Value::Array(items) => Value::Array(items.into_iter().map(normalize_avatar).collect()),
        other => other,
    }
}

fn normalize_references(value: Value) -> Value {
    match value {
        Value::Array(items) => Value::Array(
            items
                .into_iter()
                .map(|item| normalize_reference_value(item))
                .collect(),
        ),
        other => other,
    }
}

/// Normalize a config JSON object (camelCase or PascalCase) into the
/// PascalCase shape expected by `soltts_contract::Config`.
pub fn normalize_config_value(value: Value) -> Value {
    match value {
        Value::Object(obj) => {
            let mut out = Map::new();
            for (key, val) in obj {
                if key.eq_ignore_ascii_case("avatars") {
                    out.insert("Avatars".to_string(), normalize_avatars(val));
                } else if key.eq_ignore_ascii_case("inference") {
                    out.insert(
                        "Inference".to_string(),
                        normalize_section(val, INFERENCE_KEYS),
                    );
                } else if key.eq_ignore_ascii_case("g2p") {
                    out.insert("G2P".to_string(), normalize_section(val, G2P_KEYS));
                } else {
                    out.insert(canonical_key(&key, CONFIG_KEYS), val);
                }
            }
            Value::Object(out)
        }
        other => other,
    }
}

/// Normalize an avatar JSON object (camelCase or PascalCase) into the
/// PascalCase shape expected by `soltts_contract::Avatar`.
pub fn normalize_avatar_value(value: Value) -> Value {
    normalize_avatar(value)
}

/// Normalize a reference-audio JSON object into the PascalCase shape expected
/// by `soltts_contract::ReferenceAudio`.
pub fn normalize_reference_value(value: Value) -> Value {
    match value {
        Value::Object(mut obj) => {
            canonicalize_object_keys(&mut obj, REFERENCE_KEYS);
            Value::Object(obj)
        }
        other => other,
    }
}

/// Normalize a `TtsRequest` JSON object into the camelCase shape expected by
/// `soltts_contract::TtsRequest`.
pub fn normalize_tts_request_value(value: Value) -> Value {
    match value {
        Value::Object(mut obj) => {
            canonicalize_object_keys(&mut obj, TTS_REQUEST_KEYS);
            Value::Object(obj)
        }
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn camelizes_known_keys() {
        let value = json!({"ResourcesDir": "r", "G2P": {"Languages": ["zh"]}, "UseCoreML": true});
        let camel = camelize_keys(value);
        assert_eq!(camel["resourcesDir"], "r");
        assert_eq!(camel["g2P"]["languages"][0], "zh");
        assert_eq!(camel["useCoreML"], true);
    }

    #[test]
    fn later_case_duplicate_wins_in_nested_sections() {
        let raw = json!({
            "resourcesDir": "old",
            "ResourcesDir": "new",
            "g2P": {"languages": ["zh"], "priorityMode": 0},
            "G2P": {"Languages": ["en"], "PriorityMode": 2}
        });
        let normalized = normalize_config_value(raw);
        assert_eq!(normalized["ResourcesDir"], "new");
        assert_eq!(normalized["G2P"]["Languages"][0], "en");
        assert_eq!(normalized["G2P"]["PriorityMode"], 2);
    }

    #[test]
    fn avatar_references_normalize_from_camel_case() {
        let raw = json!({
            "id": "sol",
            "name": "Sol",
            "defaultReferenceId": "default",
            "references": [{"audioPath": "a.wav", "text": "hi", "language": "en"}]
        });
        let normalized = normalize_avatar_value(raw);
        let avatar: soltts_contract::Avatar = serde_json::from_value(normalized).unwrap();
        assert_eq!(avatar.id, "sol");
        assert_eq!(avatar.references[0].audio_path, "a.wav");
    }

    #[test]
    fn tts_request_normalizes_camel_and_pascal_keys() {
        let raw = json!({"Text": "hi", "avatarId": "atri", "EmotionId": "happy"});
        let normalized = normalize_tts_request_value(raw);
        assert_eq!(normalized["text"], "hi");
        assert_eq!(normalized["avatarId"], "atri");
        assert_eq!(normalized["emotionId"], "happy");
    }
}
