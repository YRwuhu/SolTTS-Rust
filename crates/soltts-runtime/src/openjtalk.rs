//! Japanese OpenJTalk label extraction backend for [`soltts_frontend`].
//!
//! The frontend crate owns Japanese text normalization, custom dictionary,
//! HTS-label-to-phoneme mapping and caching; this module provides the native
//! `openjtalk-lang` label extractor (`Open_JTalk_*` C ABI) injected through
//! `JapaneseLabelBackend`.
//!
//! Library discovery order:
//!
//! 1. `SOLTTS_OPENJTALK_LIBRARY` environment variable,
//! 2. `openjtalk-lang.dll` (or `libopenjtalk-lang.so`/`.dylib`) next to the
//!    executable,
//! 3. repository artifacts (`artifacts/experience_publish_*`,
//!    `artifacts/package_sync_*`, `SolTTS.CLI/bin/*/net10.0/runtimes/*/native`).
//!
//! When the library is unavailable, loading a Japanese G2P backend returns a
//! clear diagnostic; `TtsEngineV1`-style optional Japanese support continues
//! without crashing, and Japanese-only requests report the missing resource.

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use soltts_contract::TtsError;
use soltts_frontend::japanese::JapaneseLabelBackend;

#[cfg(target_os = "windows")]
fn platform_openjtalk_name() -> &'static str {
    "openjtalk-lang.dll"
}

#[cfg(target_os = "macos")]
fn platform_openjtalk_name() -> &'static str {
    "libopenjtalk-lang.dylib"
}

#[cfg(all(unix, not(target_os = "macos")))]
fn platform_openjtalk_name() -> &'static str {
    "libopenjtalk-lang.so"
}

fn candidate_roots() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        let mut dir = exe.parent();
        for _ in 0..5 {
            if let Some(d) = dir {
                roots.push(d.to_path_buf());
                dir = d.parent();
            } else {
                break;
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        roots.push(cwd.clone());
        roots.push(cwd.join("artifacts"));
    }
    roots.push(PathBuf::from(env!("CARGO_MANIFEST_DIR")));
    roots.push(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join(".."),
    );
    roots
}

/// Resolve the `openjtalk-lang` dynamic library path.
pub fn resolve_openjtalk_library() -> Option<PathBuf> {
    if let Ok(value) = std::env::var("SOLTTS_OPENJTALK_LIBRARY") {
        if !value.trim().is_empty() {
            let p = PathBuf::from(value);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    let name = platform_openjtalk_name();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            for rel in [
                PathBuf::from(name),
                PathBuf::from("runtimes")
                    .join("win-x64")
                    .join("native")
                    .join(name),
                PathBuf::from("runtimes")
                    .join("linux-x64")
                    .join("native")
                    .join(name),
                PathBuf::from("runtimes")
                    .join("osx-x64")
                    .join("native")
                    .join(name),
                PathBuf::from("runtimes")
                    .join("win-x86")
                    .join("native")
                    .join(name),
            ] {
                let p = dir.join(rel);
                if p.is_file() {
                    return Some(p);
                }
            }
        }
    }
    let mut roots = candidate_roots();
    roots.sort();
    roots.dedup();
    for root in roots {
        for sub in [
            "artifacts",
            "SolTTS.CLI/bin/Release/net10.0",
            "SolTTS.CLI/bin/Debug/net10.0",
        ] {
            let base = root.join(sub);
            if !base.is_dir() {
                continue;
            }
            if let Ok(entries) = std::fs::read_dir(&base) {
                let mut dirs: Vec<PathBuf> = entries
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| p.is_dir())
                    .collect();
                dirs.sort();
                for dir in dirs {
                    let direct = dir.join(name);
                    if direct.is_file() {
                        return Some(direct);
                    }
                    let nested = dir
                        .join("runtimes")
                        .join(if cfg!(target_os = "windows") {
                            if cfg!(target_pointer_width = "64") {
                                "win-x64"
                            } else {
                                "win-x86"
                            }
                        } else if cfg!(target_os = "macos") {
                            if cfg!(target_arch = "aarch64") {
                                "osx-arm64"
                            } else {
                                "osx-x64"
                            }
                        } else if cfg!(target_arch = "aarch64") {
                            "linux-arm64"
                        } else {
                            "linux-x64"
                        })
                        .join("native")
                        .join(name);
                    if nested.is_file() {
                        return Some(nested);
                    }
                }
            }
        }
    }
    None
}

/// Raw OpenJTalk C ABI bindings (resolved once per process).
struct OpenJTalkBindings {
    _lib: libloading::Library,
    initialize: unsafe extern "C" fn() -> *mut c_void,
    load: unsafe extern "C" fn(*mut c_void, *const u16, *const u16) -> c_int,
    extract:
        unsafe extern "C" fn(*mut c_void, *const u16, *mut *mut *const c_char, *mut c_int) -> c_int,
    clear: unsafe extern "C" fn(*mut *mut c_void),
}

// The library handle is only used behind a mutex; raw OpenJTalk calls are
// serialized by the backend's Mutex.
unsafe impl Send for OpenJTalkBindings {}
unsafe impl Sync for OpenJTalkBindings {}

impl OpenJTalkBindings {
    fn load_library() -> Result<Self, TtsError> {
        let path = resolve_openjtalk_library().ok_or_else(|| {
            TtsError::resource_missing(
                format!("OpenJTalk native library '{}'", platform_openjtalk_name()),
                None::<PathBuf>,
            )
        })?;
        // SAFETY: the dynamic library is trusted local resource; symbols are
        // validated below.
        let lib = unsafe { libloading::Library::new(&path) }.map_err(|e| {
            TtsError::model_load(
                "openjtalk-lang",
                format!("failed to load '{}': {e}", path.display()),
            )
        })?;
        unsafe {
            let initialize = *lib
                .get::<unsafe extern "C" fn() -> *mut c_void>(b"Open_JTalk_initialize\0")
                .map_err(|e| {
                    TtsError::model_load(
                        "openjtalk-lang",
                        format!("missing symbol Open_JTalk_initialize: {e}"),
                    )
                })?;
            let load = *lib
                .get::<unsafe extern "C" fn(*mut c_void, *const u16, *const u16) -> c_int>(
                    b"Open_JTalk_load_u16\0",
                )
                .map_err(|e| {
                    TtsError::model_load(
                        "openjtalk-lang",
                        format!("missing symbol Open_JTalk_load_u16: {e}"),
                    )
                })?;
            let extract = *lib
                .get::<unsafe extern "C" fn(
                    *mut c_void,
                    *const u16,
                    *mut *mut *const c_char,
                    *mut c_int,
                ) -> c_int>(b"Open_JTalk_extract_label_u16\0")
                .map_err(|e| {
                    TtsError::model_load(
                        "openjtalk-lang",
                        format!("missing symbol Open_JTalk_extract_label_u16: {e}"),
                    )
                })?;
            let clear = *lib
                .get::<unsafe extern "C" fn(*mut *mut c_void)>(b"Open_JTalk_clear\0")
                .map_err(|e| {
                    TtsError::model_load(
                        "openjtalk-lang",
                        format!("missing symbol Open_JTalk_clear: {e}"),
                    )
                })?;
            Ok(Self {
                _lib: lib,
                initialize,
                load,
                extract,
                clear,
            })
        }
    }
}

fn to_wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

unsafe fn read_label(ptr: *const c_char) -> String {
    if ptr.is_null() {
        return String::new();
    }
    // SAFETY: the native library returns NUL-terminated UTF-8 C strings.
    CStr::from_ptr(ptr).to_string_lossy().into_owned()
}

struct OpenJTalkHandle {
    bindings: std::sync::Arc<OpenJTalkBindings>,
    handle: *mut c_void,
}

unsafe impl Send for OpenJTalkHandle {}

impl Drop for OpenJTalkHandle {
    fn drop(&mut self) {
        let mut handle = self.handle;
        unsafe {
            (self.bindings.clear)(&mut handle);
        }
    }
}

/// Native OpenJTalk label backend.
pub struct OpenJTalkBackend {
    inner: Mutex<OpenJTalkHandle>,
}

impl OpenJTalkBackend {
    /// Initialize OpenJTalk with the given dictionary directory.
    pub fn new(dict_dir: &Path) -> Result<Self, TtsError> {
        if !dict_dir.is_dir() {
            return Err(TtsError::resource_missing(
                "OpenJTalk dictionary directory",
                Some(dict_dir),
            ));
        }
        let bindings = std::sync::Arc::new(OpenJTalkBindings::load_library()?);
        let dict_str = dict_dir.to_string_lossy().to_string();
        let init = bindings.initialize;
        let load = bindings.load;
        // SAFETY: FFI call with valid C strings; handle is owned by us.
        let handle = unsafe { init() };
        if handle.is_null() {
            return Err(TtsError::model_load(
                "openjtalk-lang",
                "Open_JTalk_initialize returned a null handle".to_string(),
            ));
        }
        let dict_wide = to_wide(&dict_str);
        let user_dict: Vec<u16> = vec![0];
        let ok = unsafe { load(handle, dict_wide.as_ptr(), user_dict.as_ptr()) };
        if ok == 0 {
            let mut handle = handle;
            unsafe { (bindings.clear)(&mut handle) };
            return Err(TtsError::model_load(
                "openjtalk-lang",
                format!(
                    "Open_JTalk_load_u16 failed for dictionary '{}'",
                    dict_dir.display()
                ),
            ));
        }
        Ok(Self {
            inner: Mutex::new(OpenJTalkHandle { bindings, handle }),
        })
    }
}

impl JapaneseLabelBackend for OpenJTalkBackend {
    fn get_labels(&self, text: &str) -> Result<Vec<String>, TtsError> {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Ok(Vec::new());
        }
        let guard = self
            .inner
            .lock()
            .map_err(|_| TtsError::inference("OpenJTalk backend lock poisoned"))?;
        let wide = to_wide(trimmed);
        let mut labels: *mut *const c_char = std::ptr::null_mut();
        let mut count: c_int = 0;
        let ok = unsafe {
            (guard.bindings.extract)(guard.handle, wide.as_ptr(), &mut labels, &mut count)
        };
        if ok == 0 || labels.is_null() || count <= 0 {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(count as usize);
        unsafe {
            for i in 0..count as usize {
                let ptr = *labels.add(i);
                out.push(read_label(ptr));
            }
        }
        Ok(out)
    }
}

/// Build the Japanese G2P processor with the native backend injected.
pub fn load_japanese_g2p(
    dict_dir: &Path,
    custom_dict_path: Option<&Path>,
) -> Result<soltts_frontend::japanese::JapaneseG2p, TtsError> {
    let mut cfg = soltts_frontend::japanese::JapaneseG2pConfig::new(dict_dir);
    cfg.custom_dict_path = custom_dict_path.map(|p| p.to_path_buf());
    let g2p = soltts_frontend::japanese::JapaneseG2p::load(&cfg)?;
    let backend = OpenJTalkBackend::new(dict_dir)?;
    Ok(g2p.with_backend(Box::new(backend)))
}

/// Diagnostic helper for error paths that mention the OpenJTalk library.
pub fn openjtalk_library_path() -> Option<PathBuf> {
    resolve_openjtalk_library()
}

// Silence unused-import warnings on non-Windows builds while keeping CString
// available for future error formatting.
#[allow(dead_code)]
fn _unused_cstring_marker(s: &str) -> Option<CString> {
    CString::new(s).ok()
}
