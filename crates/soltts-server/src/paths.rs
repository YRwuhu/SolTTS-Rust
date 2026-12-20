//! Filesystem path helpers shared by the HTTP handlers.

use std::path::{Component, Path, PathBuf};

/// Make `path` absolute against the current directory and lexically normalize
/// `.`/`..` components without touching the filesystem (no symlink resolution,
/// and no Windows `\\?\` verbatim prefix).
pub fn absolute_normalized(path: &Path) -> PathBuf {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join(path)
    };
    lexical_normalize(&abs)
}

/// Lexically normalize a path: collapse `.`, `..` and duplicate separators.
pub fn lexical_normalize(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                // Only pop a normal component; never climb above a root/prefix.
                let can_pop = matches!(out.components().next_back(), Some(Component::Normal(_)));
                if can_pop {
                    out.pop();
                } else if !out.has_root() {
                    out.push("..");
                }
            }
            other => out.push(other.as_os_str()),
        }
    }
    if out.as_os_str().is_empty() {
        out.push(".");
    }
    out
}

/// True when `id` is a single safe path component (used before joining
/// user-controlled avatar ids onto resource directories).
pub fn is_safe_segment(id: &str) -> bool {
    !id.is_empty()
        && id != "."
        && id != ".."
        && !id.contains(['/', '\\', '\0'])
        && Path::new(id).components().count() == 1
}

/// Desktop directory used as the default location for the file browser.
pub fn default_browse_dir() -> PathBuf {
    if cfg!(windows) {
        if let Ok(profile) = std::env::var("USERPROFILE") {
            let desktop = Path::new(&profile).join("Desktop");
            if desktop.is_dir() {
                return desktop;
            }
        }
        PathBuf::from("C:\\")
    } else {
        PathBuf::from("/")
    }
}

/// Root fallback used when the requested/default browse directory is missing.
pub fn root_fallback_dir() -> PathBuf {
    if cfg!(windows) {
        PathBuf::from("C:\\")
    } else {
        PathBuf::from("/")
    }
}

/// Ready drive roots (Windows) or `/` on Unix.
pub fn list_drives() -> Vec<String> {
    if cfg!(windows) {
        let mut drives = Vec::new();
        for letter in b'A'..=b'Z' {
            let root = format!("{}:\\", letter as char);
            if Path::new(&root).exists() {
                drives.push(root);
            }
        }
        drives
    } else {
        vec!["/".to_string()]
    }
}

/// Case-insensitive `*`/`?` wildcard matcher matching `DirectoryInfo.GetFiles(pattern)`
/// for the simple single-segment patterns used by the UI (`*.ckpt`, `*.wav`, ...).
pub fn wildcard_match(pattern: &str, name: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let n: Vec<char> = name.chars().collect();
    let mut dp = vec![vec![false; n.len() + 1]; p.len() + 1];
    dp[0][0] = true;
    for i in 1..=p.len() {
        if p[i - 1] == '*' {
            dp[i][0] = dp[i - 1][0];
        }
    }
    for i in 1..=p.len() {
        for j in 1..=n.len() {
            dp[i][j] = match p[i - 1] {
                '*' => dp[i - 1][j] || dp[i][j - 1],
                '?' => dp[i - 1][j - 1],
                c => dp[i - 1][j - 1] && c.eq_ignore_ascii_case(&n[j - 1]),
            };
        }
    }
    dp[p.len()][n.len()]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_parent_components() {
        let p = lexical_normalize(Path::new("/a/b/../c/./d"));
        assert_eq!(p, PathBuf::from("/a/c/d"));
    }

    #[test]
    fn rejects_traversal_segments() {
        assert!(is_safe_segment("atri"));
        assert!(!is_safe_segment(".."));
        assert!(!is_safe_segment("a/b"));
        assert!(!is_safe_segment("a\\b"));
        assert!(!is_safe_segment(""));
    }

    #[test]
    fn wildcard_matches_common_patterns() {
        assert!(wildcard_match("*.ckpt", "model.CKPT"));
        assert!(wildcard_match("*.pth", "voice.pth"));
        assert!(!wildcard_match("*.wav", "voice.pth"));
        assert!(wildcard_match("a?c", "abc"));
        assert!(wildcard_match("*", "anything"));
    }
}
