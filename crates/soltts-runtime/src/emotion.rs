//! Emotion direction vector controller (port of `EmotionDirectionController.cs`).
//!
//! The controller loads a manifest (format version 2) and strictly validates
//! each unit direction vector (`tau_<id>.f32`, 20480 little-endian f32 values,
//! finite and unit length). Legacy directories without a manifest are accepted
//! when `tau_<id>.f32` files exist. Injection formula:
//!
//! `x_new = x_base + alpha * ||x_base|| * tau_hat`.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde_json::Value;
use soltts_contract::{
    find_definition, is_baseline, normalize_emotion, parse_emotion_blend, EmotionInfo,
    EmotionReadiness, EMOTION_DEFINITIONS,
};

/// Expected speaker-embedding dimension produced by `speaker_encoder.onnx`.
pub const EXPECTED_DIM: usize = 20480;
/// Below this raw L2 norm a vector is treated as degenerate/empty.
const MIN_RAW_NORM: f64 = 1e-6;

/// Result of resolving an emotion request.
#[derive(Debug, Clone)]
pub struct ResolvedEmotion {
    /// Canonical single id or blend expression; `None` for baseline/empty.
    pub id: Option<String>,
    /// Unit-normalized direction vector; `None` for baseline/empty.
    pub tau: Option<Vec<f32>>,
}

/// Emotion direction vector controller.
#[derive(Debug, Clone, Default)]
pub struct EmotionDirectionController {
    directory: PathBuf,
    tau: HashMap<String, Vec<f32>>,
    info: HashMap<String, EmotionInfo>,
    default_alpha_multipliers: HashMap<String, f32>,
    load_errors: Vec<String>,
    dim: usize,
    source: Option<String>,
    method: Option<String>,
}

impl EmotionDirectionController {
    /// Create and load a controller from `dir` (directory containing
    /// `manifest.json` and `tau_<id>.f32` files). Missing directories leave the
    /// controller unloaded; normal synthesis continues unaffected.
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        let mut c = Self {
            directory: dir.into(),
            ..Self::default()
        };
        c.reload();
        c
    }

    pub fn directory(&self) -> &Path {
        &self.directory
    }

    /// Whether at least one direction vector was loaded.
    pub fn is_loaded(&self) -> bool {
        !self.tau.is_empty()
    }

    /// Loaded vector dimension (0 when nothing loaded).
    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn source(&self) -> Option<&str> {
        self.source.as_deref()
    }

    pub fn method(&self) -> Option<&str> {
        self.method.as_deref()
    }

    pub fn load_errors(&self) -> &[String] {
        &self.load_errors
    }

    /// Ids of loaded direction vectors (canonical).
    pub fn loaded_ids(&self) -> Vec<String> {
        let mut ids: Vec<String> = self.tau.keys().cloned().collect();
        ids.sort();
        ids
    }

    /// Re-read the manifest and vectors from disk.
    pub fn reload(&mut self) {
        self.tau.clear();
        self.info.clear();
        self.default_alpha_multipliers.clear();
        self.load_errors.clear();
        self.dim = 0;
        self.source = None;
        self.method = None;

        for def in EMOTION_DEFINITIONS.iter() {
            self.info.insert(
                def.id.to_string(),
                EmotionInfo {
                    id: def.id.to_string(),
                    zh_name: def.zh_name.to_string(),
                    en_name: def.en_name.to_string(),
                    is_baseline: def.is_baseline,
                    readiness: if def.is_baseline {
                        EmotionReadiness::Baseline
                    } else {
                        EmotionReadiness::Unavailable
                    },
                    reason: if def.is_baseline {
                        None
                    } else {
                        Some("no direction vector loaded".to_string())
                    },
                    sample_count: None,
                    consistency: None,
                    default_alpha_multiplier: 1.0,
                },
            );
        }

        if !self.directory.is_dir() {
            self.load_errors.push(format!(
                "emotion vector directory not found: {}",
                self.directory.display()
            ));
            return;
        }

        let manifest_path = self.directory.join("manifest.json");
        let mut manifest_loaded = false;
        if manifest_path.is_file() {
            match fs::read_to_string(&manifest_path)
                .map_err(|e| format!("manifest parse failed: {e}"))
                .and_then(|text| {
                    serde_json::from_str::<Value>(&text)
                        .map_err(|e| format!("manifest parse failed: {e}"))
                }) {
                Ok(root) => {
                    self.source = root
                        .get("source_dataset")
                        .and_then(Value::as_str)
                        .map(str::to_string);
                    self.method = root
                        .get("method")
                        .and_then(Value::as_str)
                        .map(str::to_string);
                    if let Some(dim) = root.get("dim").and_then(Value::as_i64) {
                        if dim != EXPECTED_DIM as i64 {
                            self.load_errors
                                .push(format!("manifest dim {dim} != expected {EXPECTED_DIM}"));
                        }
                    }
                    match root.get("emotions").and_then(Value::as_object) {
                        Some(emotions) => {
                            for (name, entry) in emotions {
                                self.load_one(name, entry);
                                manifest_loaded = true;
                            }
                        }
                        None => self
                            .load_errors
                            .push("manifest has no 'emotions' object".to_string()),
                    }
                }
                Err(e) => self.load_errors.push(e),
            }
        } else {
            for def in EMOTION_DEFINITIONS.iter().filter(|d| !d.is_baseline) {
                let legacy = self.directory.join(format!("tau_{}.f32", def.id));
                if legacy.is_file() {
                    match self.try_read_vector(&legacy) {
                        Ok(_) => {
                            self.load_one(def.id, &Value::Null);
                            manifest_loaded = true;
                        }
                        Err(error) => self.load_errors.push(format!("{}: {error}", def.id)),
                    }
                }
            }
            if !manifest_loaded {
                self.load_errors.push(format!(
                    "manifest.json not found in {}",
                    self.directory.display()
                ));
            }
        }

        if !manifest_loaded && self.load_errors.is_empty() {
            self.load_errors
                .push("no emotion vectors found".to_string());
        }
    }

    fn load_one(&mut self, raw_id: &str, entry: &Value) {
        let Some(id) = normalize_emotion(raw_id) else {
            self.load_errors.push(format!(
                "manifest lists unknown emotion '{raw_id}' (ignored)"
            ));
            return;
        };
        if is_baseline(&id) {
            self.load_errors.push(format!(
                "manifest lists a vector for baseline '{id}' (ignored: baseline is never injected)"
            ));
            return;
        }

        let mut file_name = format!("tau_{id}.f32");
        if entry.is_object() {
            if let Some(declared) = entry.get("file").and_then(Value::as_str) {
                if !declared.trim().is_empty() {
                    if declared.contains('/') || declared.contains('\\') || declared.contains("..")
                    {
                        self.load_errors
                            .push(format!("{id}: illegal file name '{declared}'"));
                        self.mark_unavailable(&id, "illegal file name in manifest");
                        return;
                    }
                    file_name = declared.to_string();
                }
            }
        }

        let path = self.directory.join(&file_name);
        let vec = match self.try_read_vector(&path) {
            Ok(v) => v,
            Err(error) => {
                self.load_errors.push(format!("{id}: {error}"));
                self.mark_unavailable(&id, &error);
                return;
            }
        };

        let mut samples: Option<i32> = None;
        let mut consistency: Option<f64> = None;
        let mut quality: Option<String> = None;
        let mut quality_reason: Option<String> = None;
        let mut default_alpha_multiplier = 1.0f32;
        if entry.is_object() {
            if let Some(n) = entry.get("n_samples").and_then(Value::as_i64) {
                samples = Some(n as i32);
            } else if let Some(n) = entry.get("samples").and_then(Value::as_i64) {
                samples = Some(n as i32);
            }
            if let Some(c) = entry.get("consistency").and_then(Value::as_f64) {
                consistency = Some(c);
            }
            quality = entry
                .get("quality")
                .and_then(Value::as_str)
                .map(str::to_string);
            quality_reason = entry
                .get("quality_reason")
                .and_then(Value::as_str)
                .map(str::to_string);
            if let Some(multiplier) = entry.get("default_alpha_multiplier") {
                match multiplier.as_f64() {
                    Some(v) if v.is_finite() && (0.0..=5.0).contains(&v) => {
                        default_alpha_multiplier = v as f32;
                    }
                    _ => self
                        .load_errors
                        .push(format!("{id}: invalid default_alpha_multiplier; using 1.0")),
                }
            }
        }

        self.tau.insert(id.clone(), vec);
        self.default_alpha_multipliers
            .insert(id.clone(), default_alpha_multiplier);

        let mut readiness = EmotionReadiness::Ready;
        let mut reason: Option<String> = None;
        if quality
            .as_deref()
            .map(|q| q.eq_ignore_ascii_case("experimental"))
            .unwrap_or(false)
        {
            readiness = EmotionReadiness::Experimental;
            reason = Some(
                quality_reason
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or_else(|| "low sample count or low direction consistency".to_string()),
            );
        } else if quality
            .as_deref()
            .map(|q| q.eq_ignore_ascii_case("unavailable"))
            .unwrap_or(false)
        {
            readiness = EmotionReadiness::Unavailable;
            reason = Some(
                quality_reason
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or_else(|| "marked unavailable by extraction".to_string()),
            );
        } else if let Some(samples) = samples {
            if samples < 20 {
                readiness = EmotionReadiness::Experimental;
                reason = Some(format!("only {samples} samples"));
            } else if let Some(consistency) = consistency {
                if consistency < 0.35 {
                    readiness = EmotionReadiness::Experimental;
                    reason = Some(format!(
                        "low direction consistency ({})",
                        format_fixed_trim(consistency, 3)
                    ));
                }
            }
        } else if let Some(consistency) = consistency {
            if consistency < 0.35 {
                readiness = EmotionReadiness::Experimental;
                reason = Some(format!(
                    "low direction consistency ({})",
                    format_fixed_trim(consistency, 3)
                ));
            }
        }

        let def = find_definition(&id);
        let info = EmotionInfo {
            id: id.clone(),
            zh_name: def.map(|d| d.zh_name).unwrap_or_default().to_string(),
            en_name: def.map(|d| d.en_name).unwrap_or_default().to_string(),
            is_baseline: false,
            readiness,
            reason,
            sample_count: samples,
            consistency,
            default_alpha_multiplier,
        };
        self.info.insert(id, info);
    }

    fn mark_unavailable(&mut self, id: &str, reason: &str) {
        let def = find_definition(id);
        self.info.insert(
            id.to_string(),
            EmotionInfo {
                id: id.to_string(),
                zh_name: def.map(|d| d.zh_name).unwrap_or_default().to_string(),
                en_name: def.map(|d| d.en_name).unwrap_or_default().to_string(),
                is_baseline: false,
                readiness: EmotionReadiness::Unavailable,
                reason: Some(reason.to_string()),
                sample_count: None,
                consistency: None,
                default_alpha_multiplier: 1.0,
            },
        );
    }

    fn try_read_vector(&mut self, path: &Path) -> Result<Vec<f32>, String> {
        if !path.is_file() {
            let name = path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("tau file");
            return Err(format!("file not found: {name}"));
        }
        let bytes = fs::read(path).map_err(|e| format!("read failed: {e}"))?;
        if bytes.is_empty() {
            return Err("empty file".to_string());
        }
        if bytes.len() % 4 != 0 {
            return Err(format!("size {} is not a multiple of 4", bytes.len()));
        }
        let count = bytes.len() / 4;
        if count != EXPECTED_DIM {
            return Err(format!("dimension {count} != {EXPECTED_DIM}"));
        }
        let mut arr = Vec::with_capacity(count);
        let mut sum = 0.0f64;
        for chunk in bytes.chunks_exact(4) {
            let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            if !v.is_finite() {
                return Err("vector contains NaN or Infinity".to_string());
            }
            sum += (v as f64) * (v as f64);
            arr.push(v);
        }
        let norm = sum.sqrt();
        if norm < 1e-12 {
            return Err("vector is all zeros".to_string());
        }
        if (norm - 1.0).abs() > 1e-3 {
            return Err(format!(
                "vector is not unit-normalized (norm={})",
                format_fixed_trim(norm, 6)
            ));
        }
        if self.dim == 0 {
            self.dim = count;
        }
        Ok(arr)
    }

    /// Snapshot of all 19 emotion labels with their current readiness.
    pub fn catalog(&self) -> Vec<EmotionInfo> {
        EMOTION_DEFINITIONS
            .iter()
            .map(|def| {
                self.info
                    .get(def.id)
                    .cloned()
                    .unwrap_or_else(|| EmotionInfo {
                        id: def.id.to_string(),
                        zh_name: def.zh_name.to_string(),
                        en_name: def.en_name.to_string(),
                        is_baseline: def.is_baseline,
                        readiness: if def.is_baseline {
                            EmotionReadiness::Baseline
                        } else {
                            EmotionReadiness::Unavailable
                        },
                        reason: if def.is_baseline {
                            None
                        } else {
                            Some("not loaded".to_string())
                        },
                        sample_count: None,
                        consistency: None,
                        default_alpha_multiplier: 1.0,
                    })
            })
            .collect()
    }

    /// Normalized tau for an emotion id/alias (None if absent).
    pub fn get_tau(&self, emotion: &str) -> Option<&Vec<f32>> {
        let id = normalize_emotion(emotion)?;
        self.tau.get(&id)
    }

    /// Look up readiness metadata for any accepted spelling.
    pub fn describe(&self, emotion: &str) -> Option<EmotionInfo> {
        let id = normalize_emotion(emotion)?;
        self.info.get(&id).cloned()
    }

    /// Weight-averaged default alpha multiplier for a single label or blend.
    pub fn default_alpha_multiplier(&self, emotion: Option<&str>) -> f32 {
        let Some(emotion) = emotion else {
            return 1.0;
        };
        let Ok(parsed) = parse_emotion_blend(emotion) else {
            return 1.0;
        };
        if parsed.components.is_empty() {
            return 1.0;
        }
        let mut weight_sum = 0.0f32;
        let mut multiplier_sum = 0.0f32;
        for comp in &parsed.components {
            weight_sum += comp.weight;
            multiplier_sum += comp.weight
                * self
                    .default_alpha_multipliers
                    .get(&comp.id)
                    .copied()
                    .unwrap_or(1.0);
        }
        if weight_sum > 0.0 {
            multiplier_sum / weight_sum
        } else {
            1.0
        }
    }

    /// Resolve a single label or weighted blend to a unit direction vector.
    pub fn resolve(&self, emotion: Option<&str>) -> Result<ResolvedEmotion, String> {
        let Some(emotion) = emotion else {
            return Ok(ResolvedEmotion {
                id: None,
                tau: None,
            });
        };
        if emotion.trim().is_empty() {
            return Ok(ResolvedEmotion {
                id: None,
                tau: None,
            });
        }

        let parsed = parse_emotion_blend(emotion).map_err(|e| validation_message(&e))?;
        if parsed.components.is_empty() {
            return Ok(ResolvedEmotion {
                id: None,
                tau: None,
            });
        }

        if parsed.components.len() == 1 {
            let id = &parsed.components[0].id;
            if let Some(tau) = self.tau.get(id) {
                return Ok(ResolvedEmotion {
                    id: Some(id.clone()),
                    tau: Some(tau.clone()),
                });
            }
            let (zh, reason) = self.describe_reason(id);
            let mut msg = format!("emotion '{id}' ({zh}) has no usable direction vector");
            if let Some(r) = reason {
                if !r.is_empty() {
                    msg.push_str(": ");
                    msg.push_str(&r);
                }
            }
            return Err(msg);
        }

        let mut blended = vec![0.0f32; EXPECTED_DIM];
        for comp in &parsed.components {
            let Some(tau) = self.tau.get(&comp.id) else {
                let (zh, reason) = self.describe_reason(&comp.id);
                let mut msg = format!(
                    "emotion '{}' ({zh}) in blend '{emotion}' has no usable direction vector",
                    comp.id
                );
                if let Some(r) = reason {
                    if !r.is_empty() {
                        msg.push_str(": ");
                        msg.push_str(&r);
                    }
                }
                return Err(msg);
            };
            for k in 0..EXPECTED_DIM {
                blended[k] += comp.weight * tau[k];
            }
        }
        let mut sum_sq = 0.0f64;
        for v in &blended {
            sum_sq += (*v as f64) * (*v as f64);
        }
        let norm = sum_sq.sqrt();
        if norm < MIN_RAW_NORM {
            return Err(format!(
                "emotion blend '{emotion}' cancels out to a zero vector"
            ));
        }
        let inv = (1.0 / norm) as f32;
        for v in &mut blended {
            *v *= inv;
        }
        Ok(ResolvedEmotion {
            id: Some(parsed.canonical),
            tau: Some(blended),
        })
    }

    fn describe_reason(&self, id: &str) -> (String, Option<String>) {
        let zh = find_definition(id)
            .map(|d| d.zh_name.to_string())
            .unwrap_or_default();
        let reason = self.info.get(id).and_then(|i| i.reason.clone());
        (zh, reason)
    }

    /// Injection formula: `x_new = x_base + alpha * ||x_base|| * tau_hat`.
    pub fn apply(x_base: &[f32], tau: &[f32], alpha: f32) -> Result<Vec<f32>, String> {
        if !alpha.is_finite() {
            return Err("emotion alpha must be a finite number".to_string());
        }
        if alpha < 0.0 {
            return Err("emotion alpha must be >= 0".to_string());
        }
        if tau.len() != x_base.len() {
            return Err(format!(
                "tau dimension {} does not match speaker embedding {}",
                tau.len(),
                x_base.len()
            ));
        }
        if alpha == 0.0 {
            return Ok(x_base.to_vec());
        }
        let mut sum = 0.0f64;
        for v in x_base {
            sum += (*v as f64) * (*v as f64);
        }
        let scale = alpha * (sum.sqrt() as f32);
        let mut result = Vec::with_capacity(x_base.len());
        for i in 0..x_base.len() {
            result.push(x_base[i] + scale * tau[i]);
        }
        Ok(result)
    }

    /// Readiness snapshot used by `TtsEngine::emotion_catalog`.
    pub fn catalog_opt(&self) -> Option<Vec<EmotionInfo>> {
        Some(self.catalog())
    }
}

fn validation_message(err: &soltts_contract::TtsError) -> String {
    match err {
        soltts_contract::TtsError::Validation(msg) => msg.clone(),
        other => other.to_string(),
    }
}

fn format_fixed_trim(v: f64, decimals: usize) -> String {
    let mut s = format!("{v:.decimals$}");
    if s.contains('.') {
        while s.ends_with('0') {
            s.pop();
        }
        if s.ends_with('.') {
            s.pop();
        }
    }
    s
}

/// Validate an explicit emotion alpha (`0.0..=1.5`).
pub fn validate_alpha(alpha: f32) -> Result<f32, String> {
    if !alpha.is_finite() {
        return Err("emotion alpha must be a finite number".to_string());
    }
    if alpha < 0.0 {
        return Err("emotion alpha must be >= 0".to_string());
    }
    if alpha > soltts_contract::MAX_EMOTION_ALPHA {
        return Err(format!(
            "emotion alpha {alpha} exceeds the supported maximum {}",
            soltts_contract::MAX_EMOTION_ALPHA
        ));
    }
    Ok(alpha)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn temp_dir(name: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!(
            "soltts-rt-test-{name}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&p).unwrap();
        p
    }

    fn write_vec(dir: &Path, name: &str, vec: &[f32]) {
        let mut f = fs::File::create(dir.join(name)).unwrap();
        let bytes: Vec<u8> = vec.iter().flat_map(|v| v.to_le_bytes()).collect();
        f.write_all(&bytes).unwrap();
    }

    fn unit_axis(axis: usize) -> Vec<f32> {
        let mut v = vec![0.0f32; EXPECTED_DIM];
        v[axis] = 1.0;
        v
    }

    #[test]
    fn missing_dir_is_unloaded() {
        let c = EmotionDirectionController::new(temp_dir("missing").join("nope"));
        assert!(!c.is_loaded());
        assert_eq!(c.catalog().len(), 19);
        assert!(!c.load_errors().is_empty());
    }

    #[test]
    fn manifest_blend_and_multipliers() {
        let dir = temp_dir("blend");
        write_vec(&dir, "tau_happy.f32", &unit_axis(0));
        write_vec(&dir, "tau_shy.f32", &unit_axis(1));
        fs::write(
            dir.join("manifest.json"),
            r#"{"dim":20480,"emotions":{"happy":{"file":"tau_happy.f32","default_alpha_multiplier":1.2,"quality":"ready","n_samples":100},"shy":{"file":"tau_shy.f32","default_alpha_multiplier":0.9,"quality":"experimental","quality_reason":"low sample count"}}}"#,
        )
        .unwrap();
        let c = EmotionDirectionController::new(&dir);
        assert!(c.is_loaded());
        assert_eq!(c.catalog().len(), 19);
        assert_eq!(
            c.describe("高兴").unwrap().readiness,
            EmotionReadiness::Ready
        );
        assert_eq!(
            c.describe("害羞").unwrap().readiness,
            EmotionReadiness::Experimental
        );
        assert!((c.default_alpha_multiplier(Some("happy")) - 1.2).abs() < 1e-4);
        assert!((c.default_alpha_multiplier(Some("happy:3,shy:1")) - 1.125).abs() < 1e-4);
        assert_eq!(c.default_alpha_multiplier(Some("calm")), 1.0);

        let r = c.resolve(Some("happy:3,shy:4")).unwrap();
        assert_eq!(r.id.as_deref(), Some("happy:3+shy:4"));
        let tau = r.tau.unwrap();
        assert!((tau[0] - 0.6).abs() < 1e-4);
        assert!((tau[1] - 0.8).abs() < 1e-4);
        assert_eq!(c.resolve(Some("calm")).unwrap().id, None);
        assert!(c.resolve(Some("none")).unwrap().id.is_none());
        assert!(c.resolve(Some("bogus")).is_err());
        assert!(c.resolve(Some("lovestruck")).is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn validates_vectors_strictly() {
        let dir = temp_dir("strict");
        write_vec(&dir, "tau_happy.f32", &[0.0f32; 3]);
        fs::write(
            dir.join("manifest.json"),
            r#"{"dim":20480,"emotions":{"happy":{"file":"tau_happy.f32"}}}"#,
        )
        .unwrap();
        let c = EmotionDirectionController::new(&dir);
        assert!(!c.is_loaded());
        assert!(c.load_errors().iter().any(|e| e.contains("dimension")));
        let _ = fs::remove_dir_all(&dir);

        let dir2 = temp_dir("traversal");
        write_vec(&dir2, "tau_happy.f32", &unit_axis(0));
        fs::write(
            dir2.join("manifest.json"),
            r#"{"dim":20480,"emotions":{"happy":{"file":"../../evil.f32"}}}"#,
        )
        .unwrap();
        let c2 = EmotionDirectionController::new(&dir2);
        assert!(!c2.is_loaded());
        assert!(c2
            .load_errors()
            .iter()
            .any(|e| e.contains("illegal file name")));
        let _ = fs::remove_dir_all(&dir2);
    }

    #[test]
    fn apply_injection() {
        let x = [3.0f32, 4.0];
        let tau = [1.0f32, 0.0];
        let y = EmotionDirectionController::apply(&x, &tau, 0.2).unwrap();
        assert!((y[0] - 4.0).abs() < 1e-5);
        assert!((y[1] - 4.0).abs() < 1e-5);
        assert_eq!(EmotionDirectionController::apply(&x, &tau, 0.0).unwrap(), x);
        assert!(EmotionDirectionController::apply(&x, &tau, -0.1).is_err());
        assert!(EmotionDirectionController::apply(&x, &tau, f32::NAN).is_err());
    }

    #[test]
    fn legacy_directory_without_manifest() {
        let dir = temp_dir("legacy");
        write_vec(&dir, "tau_happy.f32", &unit_axis(5));
        let c = EmotionDirectionController::new(&dir);
        assert!(c.is_loaded());
        assert!(c.resolve(Some("happy")).unwrap().tau.is_some());
        // Legacy loading succeeds without the manifest error (the C# reference
        // only reports "manifest.json not found" when no legacy vector loaded).
        assert!(!c
            .load_errors()
            .iter()
            .any(|e| e.contains("manifest.json not found")));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn shipped_emotion_vectors_load() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../resources/emotion_vectors");
        if !dir.join("manifest.json").is_file() {
            return;
        }
        let c = EmotionDirectionController::new(&dir);
        assert!(c.is_loaded(), "errors: {:?}", c.load_errors());
        assert_eq!(c.dim(), EXPECTED_DIM);
        assert_eq!(c.catalog().len(), 19);
        assert_eq!(
            c.describe("happy").unwrap().readiness,
            EmotionReadiness::Ready
        );
        assert_eq!(
            c.describe("disgust").unwrap().readiness,
            EmotionReadiness::Experimental
        );
        let r = c.resolve(Some("happy:0.6,shy:0.4")).unwrap();
        assert!(r.tau.is_some());
        let tau = r.tau.unwrap();
        let norm = tau
            .iter()
            .map(|v| (*v as f64) * (*v as f64))
            .sum::<f64>()
            .sqrt();
        assert!((norm - 1.0).abs() < 1e-4);
    }

    #[test]
    fn all_errors_are_recorded_for_missing_entries() {
        let dir = temp_dir("partial");
        write_vec(&dir, "tau_happy.f32", &unit_axis(0));
        fs::write(
            dir.join("manifest.json"),
            r#"{"dim":20480,"emotions":{"happy":{"file":"tau_happy.f32"},"angry":{"file":"tau_angry.f32"},"calm":{"file":"tau_calm.f32"}}}"#,
        )
        .unwrap();
        let c = EmotionDirectionController::new(&dir);
        assert!(c.is_loaded());
        assert!(c.get_tau("happy").is_some());
        assert!(c.get_tau("angry").is_none());
        assert!(c.load_errors().iter().any(|e| e.contains("angry")));
        assert!(c.load_errors().iter().any(|e| e.contains("baseline")));
        assert_eq!(
            c.describe("angry").unwrap().readiness,
            EmotionReadiness::Unavailable
        );
        let _ = fs::remove_dir_all(&dir);
    }
}
