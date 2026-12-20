//! HTTP-boundary validation mirroring `TtsRequestValidator` / `EmotionCatalog`.

use soltts_contract::{
    parse_emotion_blend, validate_emotion_alpha, Config, EmotionInfo, EmotionReadiness, TtsError,
    EMOTION_DEFINITIONS,
};

/// Return the inner message of a `TtsError::Validation`, or the Display string.
pub fn inner_validation_message(err: &TtsError) -> String {
    match err {
        TtsError::Validation(message) => message.clone(),
        other => other.to_string(),
    }
}

/// Human-readable error message mirroring the legacy exception text.
pub fn tts_error_message_public(err: &TtsError) -> String {
    crate::error::tts_error_message(err)
}

/// Validate an optional emotion request against the active config and catalog.
/// Returns the canonical emotion expression (`None` for baseline/omitted), or
/// the user-facing error message used by the legacy validator.
pub fn validate_emotion(
    config: &Config,
    catalog: Option<&[EmotionInfo]>,
    emotion_id: Option<&str>,
    emotion_alpha: Option<f32>,
) -> Result<Option<String>, String> {
    validate_emotion_alpha(emotion_alpha).map_err(|err| inner_validation_message(&err))?;

    let Some(raw_id) = emotion_id else {
        return Ok(None);
    };
    if raw_id.trim().is_empty() {
        return Ok(None);
    }

    let parsed = match parse_emotion_blend(raw_id) {
        Ok(parsed) => parsed,
        Err(err) => {
            let supported = EMOTION_DEFINITIONS
                .iter()
                .map(|def| format!("{}({})", def.id, def.zh_name))
                .collect::<Vec<_>>()
                .join(", ");
            return Err(format!(
                "{}. Supported ids: {supported}",
                inner_validation_message(&err)
            ));
        }
    };

    if parsed.components.is_empty() {
        return Ok(None);
    }

    let Some(catalog) = catalog else {
        return Err(
            "Emotion control is not available. Enable UseEmotionControl and load the configured emotion vectors."
                .to_string(),
        );
    };

    if !config.use_emotion_control {
        return Err(
            "Emotion control is disabled (UseEmotionControl=false); enable it or omit emotionId."
                .to_string(),
        );
    }

    for component in &parsed.components {
        let info = catalog
            .iter()
            .find(|entry| entry.id.eq_ignore_ascii_case(&component.id));
        let unavailable = match info {
            None => true,
            Some(entry) => entry.readiness == EmotionReadiness::Unavailable,
        };
        if unavailable {
            let zh_name = info.map(|entry| entry.zh_name.as_str()).unwrap_or("");
            let reason = info
                .and_then(|entry| entry.reason.as_deref())
                .filter(|reason| !reason.is_empty())
                .unwrap_or("no direction vector is loaded");
            return Err(format!(
                "Emotion '{}' ({zh_name}) is not usable: {reason}",
                component.id
            ));
        }
    }

    Ok(Some(parsed.canonical))
}

/// Catalog snapshot as the legacy SDK exposes it: `None` when emotion control
/// is disabled in config (matching `SolTtsSdk.GetEmotionCatalog`).
pub fn effective_emotion_catalog(
    config: &Config,
    engine_catalog: Option<Vec<EmotionInfo>>,
) -> Option<Vec<EmotionInfo>> {
    if !config.use_emotion_control {
        return None;
    }
    engine_catalog
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config_with_emotion(enabled: bool) -> Config {
        let mut config = Config::default();
        config.use_emotion_control = enabled;
        config
    }

    fn catalog_with(readiness: EmotionReadiness) -> Vec<EmotionInfo> {
        EMOTION_DEFINITIONS
            .iter()
            .map(|def| EmotionInfo {
                id: def.id.to_string(),
                zh_name: def.zh_name.to_string(),
                en_name: def.en_name.to_string(),
                is_baseline: def.is_baseline,
                readiness: if def.is_baseline {
                    EmotionReadiness::Baseline
                } else {
                    readiness
                },
                reason: if def.is_baseline || readiness != EmotionReadiness::Unavailable {
                    None
                } else {
                    Some("no direction vector loaded".to_string())
                },
                sample_count: None,
                consistency: None,
                default_alpha_multiplier: 1.0,
            })
            .collect()
    }

    #[test]
    fn baseline_and_blank_are_no_injection() {
        let config = config_with_emotion(true);
        let catalog = catalog_with(EmotionReadiness::Ready);
        assert_eq!(
            validate_emotion(&config, Some(&catalog), None, None).unwrap(),
            None
        );
        assert_eq!(
            validate_emotion(&config, Some(&catalog), Some("  "), None).unwrap(),
            None
        );
        assert_eq!(
            validate_emotion(&config, Some(&catalog), Some("calm"), None).unwrap(),
            None
        );
        assert_eq!(
            validate_emotion(&config, Some(&catalog), Some("neutral"), None).unwrap(),
            None
        );
    }

    #[test]
    fn canonical_blend_is_returned() {
        let config = config_with_emotion(true);
        let catalog = catalog_with(EmotionReadiness::Ready);
        assert_eq!(
            validate_emotion(&config, Some(&catalog), Some("高兴:0.6,害羞:0.4"), None).unwrap(),
            Some("happy:0.6+shy:0.4".to_string())
        );
    }

    #[test]
    fn unknown_emotion_lists_supported_ids() {
        let config = config_with_emotion(true);
        let catalog = catalog_with(EmotionReadiness::Ready);
        let err = validate_emotion(&config, Some(&catalog), Some("nope"), None).unwrap_err();
        assert!(err.starts_with("unknown emotion 'nope'. Supported ids: happy(高兴), calm(平静)"));
    }

    #[test]
    fn alpha_range_errors_match_legacy_text() {
        let config = config_with_emotion(true);
        let catalog = catalog_with(EmotionReadiness::Ready);
        assert_eq!(
            validate_emotion(&config, Some(&catalog), Some("happy"), Some(-0.1)).unwrap_err(),
            "emotionAlpha must be >= 0"
        );
        assert_eq!(
            validate_emotion(&config, Some(&catalog), Some("happy"), Some(1.6)).unwrap_err(),
            "emotionAlpha must be <= 1.5"
        );
    }

    #[test]
    fn disabled_or_missing_catalog_reports_not_available() {
        let config = config_with_emotion(true);
        assert_eq!(
            validate_emotion(&config, None, Some("happy"), None).unwrap_err(),
            "Emotion control is not available. Enable UseEmotionControl and load the configured emotion vectors."
        );
    }

    #[test]
    fn unavailable_component_reports_reason() {
        let config = config_with_emotion(true);
        let catalog = catalog_with(EmotionReadiness::Unavailable);
        assert_eq!(
            validate_emotion(&config, Some(&catalog), Some("happy"), None).unwrap_err(),
            "Emotion 'happy' (高兴) is not usable: no direction vector loaded"
        );
    }
}
