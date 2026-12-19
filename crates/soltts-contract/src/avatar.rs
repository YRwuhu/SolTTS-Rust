//! Avatar (voice) and reference audio definitions.
//!
//! Mirrors `SolTTS.Core/Core/Avatar.cs` so `config.template.yaml` and JSON
//! payloads round-trip with the same field names and defaults.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

/// A reference audio clip and its transcript, used for voice cloning/style.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, rename_all = "PascalCase")]
pub struct ReferenceAudio {
    /// Unique id within the avatar.
    pub id: String,
    /// Display name.
    pub name: Option<String>,
    /// Audio path. Relative paths resolve against
    /// `{ResourcesDir}/avatars/{avatar_id}/references/`.
    pub audio_path: String,
    /// Transcript corresponding to the audio.
    pub text: String,
    /// Optional language tag (`zh`/`en`/`ja`).
    pub language: Option<String>,
}

impl Default for ReferenceAudio {
    fn default() -> Self {
        Self {
            id: "default".to_string(),
            name: None,
            audio_path: String::new(),
            text: String::new(),
            language: None,
        }
    }
}

impl ReferenceAudio {
    /// Resolve the full audio path using the same precedence as the .NET SDK:
    /// 1. absolute path is returned as-is;
    /// 2. an existing path relative to the current directory is used as-is;
    /// 3. otherwise `{avatars_dir}/{avatar_id}/references/{audio_path}`.
    pub fn resolve_audio_path(&self, avatars_dir: &Path, avatar_id: &str) -> PathBuf {
        if self.audio_path.is_empty() {
            return PathBuf::new();
        }

        let candidate = Path::new(&self.audio_path);
        if candidate.is_absolute() {
            return candidate.to_path_buf();
        }
        if candidate.exists() {
            return std::fs::canonicalize(candidate).unwrap_or_else(|_| candidate.to_path_buf());
        }
        avatars_dir
            .join(avatar_id)
            .join("references")
            .join(candidate)
    }
}

/// A configured voice/character.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, rename_all = "PascalCase")]
pub struct Avatar {
    /// Unique voice identifier.
    pub id: String,
    /// Display name.
    pub name: String,
    /// Optional description.
    pub description: Option<String>,
    /// Default/fallback reference id.
    pub default_reference_id: String,
    /// All available references.
    pub references: Vec<ReferenceAudio>,
}

impl Default for Avatar {
    fn default() -> Self {
        Self {
            id: String::new(),
            name: String::new(),
            description: None,
            default_reference_id: "default".to_string(),
            references: Vec::new(),
        }
    }
}

impl Avatar {
    /// The default reference: the one whose id matches `default_reference_id`,
    /// otherwise the first reference. `None` if there are no references.
    pub fn default_reference(&self) -> Option<&ReferenceAudio> {
        self.references
            .iter()
            .find(|r| r.id == self.default_reference_id)
            .or_else(|| self.references.first())
    }

    /// Resolve a requested reference id; falls back to [`Self::default_reference`]
    /// when the id is absent or unknown (matching .NET `Avatar.GetReference`).
    pub fn reference(&self, reference_id: Option<&str>) -> Option<&ReferenceAudio> {
        match reference_id {
            Some(id) if !id.is_empty() => self
                .references
                .iter()
                .find(|r| r.id == id)
                .or_else(|| self.default_reference()),
            _ => self.default_reference(),
        }
    }
}
