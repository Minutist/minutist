use std::{env, fs, path::PathBuf, process::Command};

/// Embed a short git commit SHA so dev builds are identifiable (matching a crash
/// report or the title-bar build to an exact commit). Resolution order:
///   1. `MINUTIST_GIT_SHA` env — set by the Windows build path, whose mirrored
///      source tree excludes `.git` (see `scripts/build-windows-app.ps1`).
///   2. `git rev-parse --short HEAD` — works for local/WSL builds with a `.git`.
///   3. `"unknown"` — never fails the build.
fn git_sha() -> String {
    if let Ok(sha) = std::env::var("MINUTIST_GIT_SHA") {
        let sha = sha.trim();
        if !sha.is_empty() {
            return sha.to_string();
        }
    }
    Command::new("git")
        .args(["rev-parse", "--short", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown".to_string())
}

/// Stage the transcribe.cpp shared runtime (libtranscribe + libggml) into
/// `<profile>/transcribe-libs/` beside the executable, and add the rpaths that let
/// it be found. Requires `DEP_TRANSCRIBE_RUNTIME_DIR` from `transcribe-cpp-sys`.
#[cfg(unix)]
fn stage_transcribe_runtime() {
    use std::os::unix::fs::symlink;

    let runtime_dir = PathBuf::from(
        env::var_os("DEP_TRANSCRIBE_RUNTIME_DIR")
            .expect("transcribe-cpp-sys did not emit runtime_dir (shared posture required)"),
    );
    let macos = env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos");
    let lib_ext = if macos { ".dylib" } else { ".so" };
    let rpaths: &[&str] = if macos {
        &[
            "@executable_path/../Frameworks",
            "@executable_path/transcribe-libs",
        ]
    } else {
        &["$ORIGIN/transcribe-libs"]
    };

    // OUT_DIR is <target>/<profile>/build/<pkg>-<hash>/out; the profile dir holds the executable.
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("cargo sets OUT_DIR"));
    let dest = out_dir
        .ancestors()
        .nth(3)
        .expect("OUT_DIR has no profile dir")
        .join("transcribe-libs");
    fs::create_dir_all(&dest).expect("create transcribe-libs dir");

    let mut staged_names = Vec::new();
    let mut staged_core = false;
    for entry in fs::read_dir(&runtime_dir).expect("read transcribe runtime dir") {
        let entry = entry.expect("read runtime dir entry");
        let file_name = entry.file_name();
        if !is_runtime_lib(&file_name, lib_ext) {
            continue;
        }
        staged_core |= file_name.to_string_lossy().starts_with("libtranscribe");
        let src = entry.path();
        let dst = dest.join(&file_name);
        // Replace a copy or link left by an earlier build.
        let _ = fs::remove_file(&dst);
        // CMake installs versioned libraries as relative symlink chains; keep them as links.
        let relative_link = entry
            .file_type()
            .expect("runtime entry file type")
            .is_symlink()
            .then(|| fs::read_link(&src).expect("read runtime symlink"))
            .filter(|target| target.is_relative());
        match relative_link {
            Some(target) => symlink(target, &dst).expect("link runtime library"),
            None => {
                fs::copy(&src, &dst).expect("copy runtime library");
            }
        }
        staged_names.push(file_name);
    }
    assert!(
        staged_core,
        "no libtranscribe{lib_ext} in {}",
        runtime_dir.display()
    );

    // Prune only runtime libraries from earlier builds that this runtime no longer provides.
    for entry in fs::read_dir(&dest).expect("read transcribe-libs dir") {
        let entry = entry.expect("read transcribe-libs entry");
        let name = entry.file_name();
        if is_runtime_lib(&name, lib_ext) && !staged_names.contains(&name) {
            fs::remove_file(entry.path()).expect("remove stale runtime library");
        }
    }

    for rpath in rpaths {
        println!("cargo:rustc-link-arg-bins=-Wl,-rpath,{rpath}");
    }
}

#[cfg(unix)]
fn is_runtime_lib(name: &std::ffi::OsStr, lib_ext: &str) -> bool {
    let name = name.to_string_lossy();
    (name.starts_with("libtranscribe") || name.starts_with("libggml")) && name.contains(lib_ext)
}

#[cfg(not(unix))]
fn stage_transcribe_runtime() {}

fn main() {
    println!("cargo:rustc-env=MINUTIST_GIT_SHA={}", git_sha());
    // Rerun on env override or HEAD moves (logs/HEAD is appended on every commit/checkout).
    println!("cargo:rerun-if-env-changed=MINUTIST_GIT_SHA");
    println!("cargo:rerun-if-changed=../.git/logs/HEAD");
    println!("cargo:rerun-if-changed=../.git/HEAD");
    tauri_build::build();
    if env::var("CARGO_CFG_TARGET_FAMILY").as_deref() == Ok("unix") {
        stage_transcribe_runtime();
    }
}
