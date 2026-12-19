//! Configuration discovery, loading, and CLI override application.

use std::path::{Path, PathBuf};

use soltts_contract::Config;

use crate::error::CliError;

/// Loaded configuration plus provenance for diagnostics and `/reload`.
pub struct LoadedConfig {
    pub config: Config,
    /// Path the configuration was loaded from, when a file exists.
    pub path: Option<PathBuf>,
    /// Optional user-facing note (created default / built-in defaults used).
    pub note: Option<String>,
}

/// Load configuration following the legacy discovery order:
/// 1. explicit `-c` path (created with defaults if missing, matching
///    `TTSConfig.LoadOrCreate`),
/// 2. `config.yaml` then `config.json` in the current directory,
/// 3. `config.yaml` then `config.json` next to the executable,
/// 4. built-in [`Config::default`] when none exists.
pub fn load_config(
    explicit: Option<&Path>,
    debug_override: bool,
    langs_override: Option<&[String]>,
) -> Result<LoadedConfig, CliError> {
    let mut note = None;
    let (mut config, path) = if let Some(path) = explicit {
        let path = path.to_path_buf();
        if path.exists() {
            let config = Config::from_file(&path).map_err(CliError::from_tts)?;
            (config, Some(path))
        } else {
            let config = Config::default();
            if let Some(parent) = path.parent() {
                if !parent.as_os_str().is_empty() && !parent.exists() {
                    return Err(CliError::config(format!(
                        "cannot create default config at '{}': parent directory does not exist",
                        path.display()
                    )));
                }
            }
            config.save(&path).map_err(|err| {
                CliError::config(format!(
                    "failed to create default config at '{}': {err}",
                    path.display()
                ))
            })?;
            note = Some(format!(
                "Config file not found at '{}'. Created default config.",
                path.display()
            ));
            (config, Some(path))
        }
    } else {
        match find_default_config() {
            Some(path) => {
                let config = Config::from_file(&path).map_err(CliError::from_tts)?;
                (config, Some(path))
            }
            None => {
                note = Some(
                    "No config.yaml/config.json found; using built-in default configuration."
                        .to_string(),
                );
                (Config::default(), None)
            }
        }
    };

    if debug_override {
        config.debug_mode = true;
    }
    if let Some(langs) = langs_override {
        config.g2p.languages = langs.to_vec();
    }

    config.validate().map_err(|err| {
        CliError::config(match path {
            Some(ref p) => format!("{}: {err}", p.display()),
            None => err.to_string(),
        })
    })?;

    Ok(LoadedConfig { config, path, note })
}

fn find_default_config() -> Option<PathBuf> {
    let mut candidates = Vec::new();
    for name in ["config.yaml", "config.json"] {
        candidates.push(PathBuf::from(name));
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            for name in ["config.yaml", "config.json"] {
                candidates.push(dir.join(name));
            }
        }
    }
    candidates.into_iter().find(|p| p.is_file())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(name: &str) -> PathBuf {
        let mut path = std::env::temp_dir();
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        path.push(format!("soltts-cli-config-{stamp}-{name}"));
        std::fs::create_dir_all(&path).unwrap();
        path
    }

    #[test]
    fn explicit_missing_config_is_created_and_valid() {
        let dir = temp_dir("create");
        let path = dir.join("new-config.yaml");
        let loaded = load_config(Some(&path), false, None).unwrap();
        assert!(path.is_file(), "default config should be created");
        assert!(loaded
            .note
            .as_deref()
            .unwrap()
            .to_lowercase()
            .contains("created"));
        assert_eq!(loaded.config.default_avatar_id, "atri");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn explicit_yaml_is_loaded_and_overridden() {
        let dir = temp_dir("yaml");
        let path = dir.join("config.yaml");
        std::fs::write(
            &path,
            "ResourcesDir: ./res\nDefaultAvatarId: custom\nSpeed: 1.25\nG2P:\n  PriorityMode: 1\n  Languages: [zh, en]\n",
        )
        .unwrap();
        let loaded = load_config(Some(&path), true, Some(&["ja".to_string()])).unwrap();
        assert!(loaded.config.debug_mode);
        assert_eq!(loaded.config.default_avatar_id, "custom");
        assert_eq!(loaded.config.speed, 1.25);
        assert_eq!(loaded.config.g2p.languages, vec!["ja"]);
        assert_eq!(loaded.config.g2p.priority_mode, 1);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn invalid_config_value_is_rejected() {
        let dir = temp_dir("invalid");
        let path = dir.join("config.yaml");
        std::fs::write(&path, "Speed: 9.0\n").unwrap();
        let err = load_config(Some(&path), false, None).err().unwrap();
        assert_eq!(err.exit_code(), 2);
        assert!(err.message.contains("Speed"));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn malformed_config_is_reported_as_config_error() {
        let dir = temp_dir("malformed");
        let path = dir.join("config.yaml");
        std::fs::write(&path, "ResourcesDir: [unterminated\n").unwrap();
        let err = load_config(Some(&path), false, None).err().unwrap();
        assert_eq!(err.exit_code(), 2);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn missing_parent_directory_is_rejected() {
        let dir = temp_dir("parent");
        let path = dir.join("missing-subdir").join("config.yaml");
        let err = load_config(Some(&path), false, None).err().unwrap();
        assert_eq!(err.exit_code(), 2);
        let _ = std::fs::remove_dir_all(dir);
    }
}
