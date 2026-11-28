// =============================================================================
// File: build.rs
// Description: Selects the explicit original entry for the optional approved static GNU deployment profile.
// Example: original-static-entry is built with crt-static and relocation-model=static.
// =============================================================================

/// Where the companion UI executable comes from, decided here and handed to the compiler as
/// `TENTA_UI_EMBED_PATH` (a file; empty when nothing is embedded).
///
/// In order: `TENTA_NO_UI=1` embeds nothing; `TENTA_UI_EMBED=<file>` embeds that prebuilt
/// executable; otherwise the UI project's crate is built with its own cargo, in its own target
/// directory under `OUT_DIR` (never this workspace's, so no lock is shared and no UI dependency
/// enters this workspace's lock file). The crate is `TENTA_UI_SRC` or `ui/tenta-ui` of this
/// repository, found from this manifest's directory. Any failure is a `cargo:warning` and an empty
/// embed: the engine builds, and `tenta serve` then prints `tenta ui not started: ...`.
fn embed_ui() {
    use std::path::{Path, PathBuf};
    use std::process::Command;
    for variable in ["TENTA_NO_UI", "TENTA_UI_EMBED", "TENTA_UI_SRC"] {
        println!("cargo:rerun-if-env-changed={variable}");
    }
    let out = PathBuf::from(std::env::var_os("OUT_DIR").expect("cargo sets OUT_DIR"));
    // One fixed file name, always: the census tests that list every file rustc read into this
    // binary exempt exactly this name, being build output and not source (`EMBEDDED_UI_FILE`).
    let embedded = out.join("embedded-ui.bin");
    let nothing = out.join("no-ui");
    let _written = std::fs::write(&nothing, b"");
    let publish = |path: &Path| {
        if let Err(error) = std::fs::copy(path, &embedded) {
            panic!("cannot stage {} for embedding: {error}", path.display());
        }
        println!("cargo:rustc-env=TENTA_UI_EMBED_PATH={}", embedded.display());
    };
    let skip = |why: &str| {
        println!("cargo:warning=tenta is built WITHOUT the embedded UI: {why}");
        publish(&nothing);
    };
    // A lint or check pass (clippy sets a workspace wrapper) compiles this crate to look at it, not
    // to ship it; building another project inside it would only make it slow and noisy.
    let linting = std::env::var_os("RUSTC_WORKSPACE_WRAPPER").is_some_and(|v| !v.is_empty())
        || std::env::var_os("CLIPPY_ARGS").is_some();
    if linting || std::env::var("TENTA_NO_UI").is_ok_and(|v| !v.is_empty() && v != "0") {
        publish(&nothing);
        return;
    }
    if let Some(prebuilt) = std::env::var_os("TENTA_UI_EMBED").filter(|v| !v.is_empty()) {
        let prebuilt = PathBuf::from(prebuilt);
        if !prebuilt.is_absolute() || !prebuilt.is_file() {
            panic!(
                "TENTA_UI_EMBED={} is not an absolute path to an existing file",
                prebuilt.display()
            );
        }
        println!("cargo:rerun-if-changed={}", prebuilt.display());
        publish(&prebuilt);
        return;
    }
    let manifest_dir = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").expect("manifest dir"));
    let repository = manifest_dir.join("../../..");
    let source = match std::env::var_os("TENTA_UI_SRC").filter(|v| !v.is_empty()) {
        Some(given) => PathBuf::from(given),
        None => repository.join("ui/tenta-ui"),
    };
    let source = if source.is_file() {
        source.parent().map(Path::to_path_buf).unwrap_or(source)
    } else {
        source
    };
    let manifest = source.join("Cargo.toml");
    if !manifest.is_file() {
        skip(&format!(
            "no UI crate at {} (set TENTA_UI_SRC to the tenta-ui crate directory, or \
             TENTA_UI_EMBED to a built tenta-ui, or TENTA_NO_UI=1 to silence this)",
            source.display()
        ));
        return;
    }
    // What the UI's own build reads: its sources, its web assets (the shared styles and sprite and
    // the fonts live under `web`), and the crate and workspace manifests and lock file
    // (`ui/tenta-ui/{src,web,Cargo.toml}`, `ui/Cargo.toml`, `ui/Cargo.lock`).
    for relative in ["src", "web", "Cargo.toml", "../Cargo.toml", "../Cargo.lock"] {
        println!("cargo:rerun-if-changed={}", source.join(relative).display());
    }
    let profile = std::env::var("PROFILE").unwrap_or_else(|_| "release".to_owned());
    let target = std::env::var("TARGET").unwrap_or_default();
    let host = std::env::var("HOST").unwrap_or_default();
    let target_dir = out.join("ui-target");
    let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let mut command = Command::new(cargo);
    command
        .args(["build", "--locked", "--manifest-path"])
        .arg(&manifest)
        .arg("--bin")
        .arg("tenta-ui");
    if profile == "release" {
        command.arg("--release");
    }
    let cross = !target.is_empty() && target != host;
    if cross {
        command.args(["--target", &target]);
    }
    // The outer cargo's per-package environment must not steer the inner one: its rustflags in
    // particular would change how a different project is compiled.
    for (key, _) in std::env::vars_os() {
        let key_text = key.to_string_lossy();
        let keep = matches!(
            key_text.as_ref(),
            "CARGO" | "CARGO_HOME" | "CARGO_NET_OFFLINE" | "CARGO_NET_GIT_FETCH_WITH_CLI"
        );
        if (key_text.starts_with("CARGO_") && !keep)
            || key_text.starts_with("RUSTFLAGS")
            || matches!(
                key_text.as_ref(),
                "TARGET" | "HOST" | "OUT_DIR" | "PROFILE" | "OPT_LEVEL" | "DEBUG" | "NUM_JOBS"
            )
        {
            command.env_remove(&key);
        }
    }
    command.env("CARGO_TARGET_DIR", &target_dir);
    match command.output() {
        Ok(output) if output.status.success() => {}
        Ok(output) => {
            let tail: Vec<String> = String::from_utf8_lossy(&output.stderr)
                .lines()
                .rev()
                .take(6)
                .map(str::to_owned)
                .collect();
            skip(&format!(
                "building the UI failed ({}): {}",
                output.status,
                tail.into_iter().rev().collect::<Vec<_>>().join(" | ")
            ));
            return;
        }
        Err(error) => {
            skip(&format!(
                "cargo could not be started for the UI build: {error}"
            ));
            return;
        }
    }
    let directory = if profile == "release" {
        "release"
    } else {
        "debug"
    };
    let mut built = target_dir.clone();
    if cross {
        built.push(&target);
    }
    built.push(directory);
    // The executable's name on the system the UI was built *for* (a cross build's host may
    // differ): Windows names it with its suffix.
    let windows = std::env::var("CARGO_CFG_TARGET_OS").is_ok_and(|os| os == "windows");
    built.push(if windows { "tenta-ui.exe" } else { "tenta-ui" });
    if built.is_file() {
        publish(&built);
    } else {
        skip(&format!("the UI build produced no {}", built.display()));
    }
}

fn main() {
    println!("cargo:rerun-if-env-changed=CARGO_ENCODED_RUSTFLAGS");
    embed_ui();
    // Windows (MSVC) gives the main thread 1 MiB where Linux gives it 8: the drafter's load overflowed it ("thread 'main' has overflowed
    // its stack" right after `tenta drafter_plan=`). 64 MiB of reserve, committed only as it is touched; no other target changes.
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows")
        && std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc")
    {
        println!("cargo:rustc-link-arg-bins=/STACK:67108864");
    }
    if std::env::var_os("CARGO_FEATURE_ORIGINAL_STATIC_ENTRY").is_none() {
        return;
    }
    if std::env::var("TARGET").ok().as_deref() != Some("x86_64-unknown-linux-gnu") {
        return;
    }
    let features = std::env::var("CARGO_CFG_TARGET_FEATURE").unwrap_or_default();
    let flags = std::env::var("CARGO_ENCODED_RUSTFLAGS").unwrap_or_default();
    let arguments: Vec<&str> = flags.split('\u{1f}').collect();
    let static_relocation = arguments.contains(&"-Crelocation-model=static")
        || arguments
            .windows(2)
            .any(|pair| pair == ["-C", "relocation-model=static"]);
    if !features.split(',').any(|feature| feature == "crt-static") || !static_relocation {
        panic!("original-static-entry requires the approved crt-static/static relocation profile");
    }
    println!("cargo:rustc-link-arg-bin=tenta=-no-pie");
    println!("cargo:rustc-link-arg-bin=tenta=-Wl,-e,tf_original_process_entry");
    println!("cargo:rustc-link-arg-bin=tenta=-Wl,-u,tf_original_process_entry");
}
