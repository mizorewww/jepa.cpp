use std::env;
use std::path::{Path, PathBuf};

fn has_jepa_lib(dir: &Path) -> bool {
    [
        "libjepa.dylib",
        "libjepa.so",
        "jepa.dll",
        "jepa.lib",
        "libjepa.a",
    ]
    .iter()
    .any(|name| dir.join(name).exists())
}

fn main() {
    println!("cargo:rerun-if-env-changed=JEPA_LIB_DIR");

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let repo_root = manifest_dir.join("../..");
    let default_build = repo_root.join("build");

    let lib_dir = if let Ok(dir) = env::var("JEPA_LIB_DIR") {
        let p = PathBuf::from(&dir);
        if p.is_absolute() || p.exists() {
            p
        } else {
            let from_repo = repo_root.join(&p);
            if from_repo.exists() {
                from_repo
            } else {
                p
            }
        }
    } else {
        [
            default_build.clone(),
            default_build.join("src"),
            default_build.join("Release"),
            default_build.join("Debug"),
        ]
        .into_iter()
        .find(|d| has_jepa_lib(d))
        .unwrap_or(default_build)
    };

    let lib_dir = lib_dir.canonicalize().unwrap_or(lib_dir);
    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    println!("cargo:rustc-link-lib=jepa");

    if matches!(
        env::var("CARGO_CFG_TARGET_OS").as_deref(),
        Ok("macos" | "linux")
    ) {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib_dir.display());
    }
}
