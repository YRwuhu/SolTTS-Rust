//! Small filesystem helpers with consistent `TtsError` diagnostics.

use std::fs;
use std::path::Path;

use soltts_contract::TtsError;

/// Ensure a required file exists, otherwise return `ResourceMissing`.
pub fn require_file(path: &Path, resource: &str) -> Result<(), TtsError> {
    if !path.is_file() {
        return Err(TtsError::resource_missing(resource, Some(path)));
    }
    Ok(())
}

/// Ensure a required directory exists, otherwise return `ResourceMissing`.
pub fn require_dir(path: &Path, resource: &str) -> Result<(), TtsError> {
    if !path.is_dir() {
        return Err(TtsError::resource_missing(resource, Some(path)));
    }
    Ok(())
}

/// Read a UTF-8 text file, stripping a leading UTF-8 BOM if present.
pub fn read_text_file(path: &Path, resource: &str) -> Result<String, TtsError> {
    require_file(path, resource)?;
    let bytes = fs::read(path).map_err(|e| TtsError::io_at(path, e))?;
    let bytes = bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(&bytes);
    String::from_utf8(bytes.to_vec()).map_err(|e| {
        TtsError::model_load(
            resource,
            format!("file '{}' is not valid UTF-8: {e}", path.display()),
        )
    })
}

/// Read a JSON file and deserialize it, mapping failures to `ModelLoad`.
pub fn read_json_file<T: serde::de::DeserializeOwned>(
    path: &Path,
    resource: &str,
) -> Result<T, TtsError> {
    let text = read_text_file(path, resource)?;
    serde_json::from_str(&text).map_err(|e| {
        TtsError::model_load(
            resource,
            format!("failed to parse '{}': {e}", path.display()),
        )
    })
}
