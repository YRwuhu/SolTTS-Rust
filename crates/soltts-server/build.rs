//! Embed the application icon and version metadata into the Windows binary.

fn main() {
    let manifest_dir = std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR is set");
    let icon = std::path::Path::new(&manifest_dir)
        .join("..")
        .join("..")
        .join("images")
        .join("soltts.ico");
    println!("cargo:rerun-if-changed={}", icon.display());

    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    if !icon.is_file() {
        println!("cargo:warning=SolTTS icon not found at {}", icon.display());
        return;
    }

    let icon = std::fs::canonicalize(&icon).unwrap_or(icon);
    let icon_rc = icon.display().to_string().replace('\\', "\\\\");

    let version = std::env::var("CARGO_PKG_VERSION").unwrap_or_else(|_| "0.1.0".to_string());
    let (major, minor, patch) = parse_version(&version);
    let out_dir = std::env::var("OUT_DIR").expect("OUT_DIR is set");
    let rc_path = std::path::Path::new(&out_dir).join("soltts-server.rc");
    let rc = format!(
        "1 ICON \"{}\"\n\
         1 VERSIONINFO\n\
         FILEVERSION {major},{minor},{patch},0\n\
         PRODUCTVERSION {major},{minor},{patch},0\n\
         FILEOS 0x40004\n\
         FILETYPE 0x1\n\
         BEGIN\n\
         BLOCK \"StringFileInfo\"\n\
         BEGIN\n\
         BLOCK \"040904B0\"\n\
         BEGIN\n\
         VALUE \"CompanyName\", \"SolTTS\"\n\
         VALUE \"FileDescription\", \"SolTTS HTTP server and WebUI\"\n\
         VALUE \"FileVersion\", \"{version}\"\n\
         VALUE \"InternalName\", \"soltts-server\"\n\
         VALUE \"OriginalFilename\", \"soltts-server.exe\"\n\
         VALUE \"ProductName\", \"SolTTS\"\n\
         VALUE \"ProductVersion\", \"{version}\"\n\
         END\n\
         END\n\
         BLOCK \"VarFileInfo\"\n\
         BEGIN\n\
         VALUE \"Translation\", 0x0409, 0x04B0\n\
         END\n\
         END\n",
        icon_rc
    );
    std::fs::write(&rc_path, rc).expect("write resource script");
    embed_resource::compile(&rc_path, embed_resource::NONE)
        .manifest_optional()
        .expect("compile Windows resources");
}

fn parse_version(version: &str) -> (u16, u16, u16) {
    let mut parts = version.split('.').map(|p| p.parse::<u16>().unwrap_or(0));
    (
        parts.next().unwrap_or(0),
        parts.next().unwrap_or(0),
        parts.next().unwrap_or(0),
    )
}
