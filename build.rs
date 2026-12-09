//! Embeds every file of the Python worker package into the binary, so
//! ModelCraft ships as a single executable.

use std::fmt::Write;
use std::path::Path;

fn main() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("python");
    let pkg = root.join("modelcraft_worker");
    println!("cargo:rerun-if-changed={}", pkg.display());

    let mut files: Vec<_> = std::fs::read_dir(&pkg)
        .expect("python/modelcraft_worker must exist")
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|e| e == "py"))
        .collect();
    files.sort();

    let mut code = String::from("pub const WORKER_FILES: &[(&str, &str)] = &[\n");
    for path in &files {
        println!("cargo:rerun-if-changed={}", path.display());
        let name = path.file_name().unwrap().to_string_lossy();
        writeln!(code, "    (\"modelcraft_worker/{name}\", include_str!({:?})),", path.display().to_string()).unwrap();
    }
    code.push_str("];\n");
    let out = Path::new(&std::env::var("OUT_DIR").unwrap()).join("worker_files.rs");
    std::fs::write(out, code).unwrap();

    embed_windows_resources();
}

/// Gives ModelCraft.exe its icon in Explorer. Only possible when building on
/// Windows (the resource compiler comes with the Windows SDK).
#[cfg(windows)]
fn embed_windows_resources() {
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    println!("cargo:rerun-if-changed=assets/icon.ico");
    let mut res = winresource::WindowsResource::new();
    res.set_icon("assets/icon.ico").set("ProductName", "ModelCraft").set("FileDescription", "ModelCraft");
    if let Err(e) = res.compile() {
        println!("cargo:warning=could not embed the Windows icon: {e}");
    }
}

#[cfg(not(windows))]
fn embed_windows_resources() {}
