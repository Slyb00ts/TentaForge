// =============================================================================
// File: ui_companion.rs
// Description: Launches the separate `tenta-ui` binary beside `tenta serve` as a companion
//              process that reaches the engine over HTTP only, and guarantees it is reaped.
// Example: let _ui = ui_companion::launch(&options, address, credential, &models);
// =============================================================================

//! The engine holds no UI source and links no UI crate. `tenta serve` only finds a `tenta-ui`
//! executable (given, beside itself, or the finished copy `build.rs` embedded as bytes, which it
//! extracts to a per-user cache first), starts it with the serve address, the models' names and paths as arguments and the
//! credential as an environment variable (never on argv), and kills it when serving ends. Serving
//! never fails because of the UI: every problem here is one printed line.

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};

/// The default address the UI listens on.
pub(crate) const DEFAULT_UI_BIND: &str = "127.0.0.1:8090";
/// The environment variable the credential travels in.
pub(crate) const ENGINE_KEY_ENV: &str = "TENTA_ENGINE_KEY";
/// The UI executable's name without what the system adds to an executable's name.
const UI_BIN_STEM: &str = "tenta-ui";

/// The file name looked for beside the running `tenta` (`tenta-ui.exe` on Windows).
fn ui_bin_name() -> String {
    format!("{UI_BIN_STEM}{}", std::env::consts::EXE_SUFFIX)
}

/// What the operator asked of the UI on the command line.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct UiOptions {
    pub bin: Option<PathBuf>,
    pub bind: Option<String>,
    pub disabled: bool,
}

/// Where the UI binary comes from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Found {
    /// A file on disk: the flag or the neighbour of this executable.
    Path(PathBuf),
    /// The copy embedded in this binary (`build.rs`), to be extracted first.
    Embedded,
}

/// The first of: the flag, `tenta-ui` beside the executable, the embedded copy.
/// `exists` is the file check and `has_embedded` whether this build carries a copy, passed in so
/// the order can be tested without a file system.
pub(crate) fn discover(
    flag: Option<&Path>,
    executable_dir: Option<&Path>,
    exists: &dyn Fn(&Path) -> bool,
    has_embedded: bool,
) -> Option<Found> {
    if let Some(path) = flag {
        return Some(Found::Path(path.to_path_buf()));
    }
    if let Some(beside) = executable_dir.map(|dir| dir.join(ui_bin_name()))
        && exists(&beside)
    {
        return Some(Found::Path(beside));
    }
    has_embedded.then_some(Found::Embedded)
}

/// The UI executable `build.rs` embedded, or nothing when the build found no UI project (or was
/// told `TENTA_NO_UI=1`): the embedded file is then empty.
fn embedded_bytes() -> Option<&'static [u8]> {
    static EMBEDDED: &[u8] = include_bytes!(env!("TENTA_UI_EMBED_PATH"));
    (!EMBEDDED.is_empty()).then_some(EMBEDDED)
}

/// The per-user directory extracted executables live in: `$XDG_CACHE_HOME/tentaforge/bin`, else
/// `~/.tentaforge/bin`, else the system's per-user data directory (`%LOCALAPPDATA%` on Windows,
/// where a stock session sets neither of the first two) with `tentaforge\bin`.
pub(crate) fn cache_dir(
    xdg: Option<OsString>,
    home: Option<OsString>,
    local_data: Option<OsString>,
) -> Option<PathBuf> {
    if let Some(xdg) = xdg.filter(|value| !value.is_empty()) {
        return Some(PathBuf::from(xdg).join("tentaforge").join("bin"));
    }
    if let Some(home) = home.filter(|value| !value.is_empty()) {
        return Some(PathBuf::from(home).join(".tentaforge").join("bin"));
    }
    local_data
        .filter(|value| !value.is_empty())
        .map(|local| PathBuf::from(local).join("tentaforge").join("bin"))
}

fn digest(bytes: &[u8]) -> [u8; 32] {
    tenta_serving::sha256_of(bytes)
}

/// `tenta-ui-<first 16 hex digits of the content's SHA-256>`, with the system's suffix of an
/// executable (`.exe` on Windows, where a file without it is not started as one).
pub(crate) fn payload_name(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut name = String::from(UI_BIN_STEM);
    name.push('-');
    for byte in &digest(bytes)[..8] {
        let _ = write!(name, "{byte:02x}");
    }
    name.push_str(std::env::consts::EXE_SUFFIX);
    name
}

/// The hexadecimal SHA-256 of `bytes`.
fn hex_digest(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    digest(bytes).iter().fold(String::new(), |mut text, byte| {
        let _ = write!(text, "{byte:02x}");
        text
    })
}

/// Writes `bytes` into `dir` under their content-hash name and returns the path.
///
/// The file is written under a temporary name, given mode 0755, passed to `finalize` (which may
/// rewrite it: ad-hoc code signing does), hashed **as finalized**, and renamed into place together
/// with a sidecar `<name>.sha256` holding that hash. An existing file is reused only when its
/// content hashes to what the sidecar recorded; anything else (a truncated, edited or missing file
/// or sidecar) is replaced. The name is the hash of the embedded bytes, so a different build never
/// reuses another build's file.
pub(crate) fn extract(
    bytes: &[u8],
    dir: &Path,
    finalize: &dyn Fn(&Path),
) -> std::io::Result<PathBuf> {
    let name = payload_name(bytes);
    let target = dir.join(&name);
    let sidecar = dir.join(format!("{name}.sha256"));
    if let (Ok(existing), Ok(recorded)) =
        (std::fs::read(&target), std::fs::read_to_string(&sidecar))
        && recorded.trim() == hex_digest(&existing)
    {
        return Ok(target);
    }
    std::fs::create_dir_all(dir)?;
    let temporary = dir.join(format!(".{name}.tmp-{}", std::process::id()));
    let temporary_sidecar = dir.join(format!(".{name}.sha256.tmp-{}", std::process::id()));
    let written = std::fs::write(&temporary, bytes).and_then(|()| {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&temporary, std::fs::Permissions::from_mode(0o755))?;
        }
        finalize(&temporary);
        let finished = std::fs::read(&temporary)?;
        std::fs::write(&temporary_sidecar, hex_digest(&finished))?;
        std::fs::rename(&temporary, &target)?;
        std::fs::rename(&temporary_sidecar, &sidecar)
    });
    if written.is_err() {
        let _removed = std::fs::remove_file(&temporary);
        let _removed = std::fs::remove_file(&temporary_sidecar);
    }
    written?;
    Ok(target)
}

/// Whether an extracted executable should be ad-hoc signed: macOS on aarch64 with `codesign` on
/// the path.
pub(crate) fn wants_adhoc_signature(os: &str, arch: &str, has_codesign: bool) -> bool {
    has_codesign && os == "macos" && arch == "aarch64"
}

/// Extracts the embedded executable, signing it where the platform needs that. Every failure is
/// one returned message; none stops serving.
fn extract_embedded(bytes: &[u8]) -> Result<PathBuf, String> {
    let dir = cache_dir(
        std::env::var_os("XDG_CACHE_HOME"),
        std::env::var_os("HOME"),
        std::env::var_os("LOCALAPPDATA"),
    )
    .ok_or("no cache directory ($XDG_CACHE_HOME, $HOME and %LOCALAPPDATA% are all unset)")?;
    let has_codesign = Path::new("/usr/bin/codesign").is_file();
    let sign = |path: &Path| {
        if !wants_adhoc_signature(std::env::consts::OS, std::env::consts::ARCH, has_codesign) {
            return;
        }
        let signed = Command::new("/usr/bin/codesign")
            .args(["--force", "--sign", "-"])
            .arg(path)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
        if !matches!(signed, Ok(status) if status.success()) {
            println!("tenta ui note: ad-hoc codesign of the extracted tenta-ui failed; continuing");
        }
    };
    extract(bytes, &dir, &sign).map_err(|error| {
        format!(
            "the embedded tenta-ui could not be extracted into {}: {error}",
            dir.display()
        )
    })
}

/// The companion's arguments, as data.
pub(crate) fn arguments(
    bind: &str,
    engine: &str,
    parent_pid: u32,
    models: &[(String, PathBuf)],
) -> Vec<OsString> {
    let mut words: Vec<OsString> = vec![
        "--listen".into(),
        bind.into(),
        "--engine".into(),
        engine.into(),
        "--parent-pid".into(),
        parent_pid.to_string().into(),
    ];
    for (name, path) in models {
        words.push("--engine-model".into());
        let mut pair = OsString::from(format!("{name}="));
        pair.push(path);
        words.push(pair);
    }
    words
}

/// Kills and reaps the companion when dropped: normal exit, error exit and unwinding.
pub(crate) struct UiGuard {
    child: Option<Child>,
}

impl UiGuard {
    #[cfg(all(test, unix))]
    pub(crate) fn pid(&self) -> Option<u32> {
        self.child.as_ref().map(Child::id)
    }
}

impl Drop for UiGuard {
    fn drop(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _killed = child.kill();
            let _reaped = child.wait();
        }
    }
}

/// Starts `binary` with `arguments`, the credential in the environment only.
pub(crate) fn spawn(
    binary: &Path,
    arguments: &[OsString],
    credential: &str,
) -> std::io::Result<UiGuard> {
    let child = Command::new(binary)
        .args(arguments)
        .env(ENGINE_KEY_ENV, credential)
        .stdin(Stdio::null())
        .spawn()?;
    Ok(UiGuard { child: Some(child) })
}

/// Finds, starts and announces the UI. Never fails serving: the result is a guard that holds the
/// child, or nothing.
pub(crate) fn launch(
    options: &UiOptions,
    engine: &str,
    credential: &str,
    models: &[(String, PathBuf)],
) -> Option<UiGuard> {
    if options.disabled {
        return None;
    }
    let executable_dir = std::env::current_exe()
        .ok()
        .and_then(|path| path.parent().map(Path::to_path_buf));
    let embedded = embedded_bytes();
    let binary = match discover(
        options.bin.as_deref(),
        executable_dir.as_deref(),
        &|path| path.is_file(),
        embedded.is_some(),
    ) {
        Some(Found::Path(path)) => Some(path),
        Some(Found::Embedded) => match embedded.map(extract_embedded) {
            Some(Ok(path)) => Some(path),
            Some(Err(message)) => {
                println!("tenta ui not started: {message}");
                return None;
            }
            None => None,
        },
        None => None,
    };
    let Some(binary) = binary else {
        println!(
            "tenta ui not started: no tenta-ui binary found (put it next to tenta, or pass \
             --ui-bin PATH, or --no-ui)"
        );
        return None;
    };
    let bind = options.bind.as_deref().unwrap_or(DEFAULT_UI_BIND);
    let words = arguments(bind, engine, std::process::id(), models);
    match spawn(&binary, &words, credential) {
        Ok(guard) => {
            let pid = guard.child.as_ref().map_or(0, Child::id);
            if crate::console::compact() {
                println!("UI  http://{bind}/");
            } else {
                println!("tenta ui address=http://{bind}/ pid={pid}");
            }
            Some(guard)
        }
        Err(error) => {
            println!(
                "tenta ui not started: {} could not be run: {error}",
                binary.display()
            );
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn discovery_prefers_the_flag_then_the_executable_dir_then_the_embedded() {
        let exists = |_: &Path| true;
        let dir = Path::new("/opt/tenta");
        let path = |text: &str| Some(Found::Path(PathBuf::from(text)));
        assert_eq!(
            discover(Some(Path::new("/a/ui")), Some(dir), &exists, true),
            path("/a/ui")
        );
        assert_eq!(
            discover(None, Some(dir), &exists, true),
            Some(Found::Path(
                dir.join(format!("tenta-ui{}", std::env::consts::EXE_SUFFIX))
            ))
        );
        // Nothing beside the executable: the embedded copy, when the build has one.
        assert_eq!(
            discover(None, Some(dir), &|_| false, true),
            Some(Found::Embedded)
        );
        assert_eq!(discover(None, None, &exists, true), Some(Found::Embedded));
        assert_eq!(discover(None, Some(dir), &|_| false, false), None);
    }

    #[test]
    fn the_embedded_copy_is_never_an_empty_file() {
        assert!(embedded_bytes().is_none_or(|bytes| !bytes.is_empty()));
    }

    #[test]
    fn the_cache_directory_is_xdg_then_home_then_the_systems_data_directory() {
        assert_eq!(
            cache_dir(Some("/x".into()), Some("/h".into()), Some("/l".into())),
            Some(PathBuf::from("/x/tentaforge/bin"))
        );
        assert_eq!(
            cache_dir(Some("".into()), Some("/h".into()), Some("/l".into())),
            Some(PathBuf::from("/h/.tentaforge/bin"))
        );
        // a stock Windows session: neither of the first two
        assert_eq!(
            cache_dir(None, Some("".into()), Some("/l".into())),
            Some(PathBuf::from("/l/tentaforge/bin"))
        );
        assert_eq!(cache_dir(None, None, None), None);
    }

    #[test]
    fn signing_is_wanted_on_macos_aarch64_with_codesign_only() {
        assert!(wants_adhoc_signature("macos", "aarch64", true));
        assert!(!wants_adhoc_signature("macos", "aarch64", false));
        assert!(!wants_adhoc_signature("macos", "x86_64", true));
        assert!(!wants_adhoc_signature("linux", "aarch64", true));
    }

    #[test]
    fn extraction_names_by_hash_reuses_a_good_file_and_replaces_a_bad_one() {
        let dir = std::env::temp_dir().join(format!("tenta-extract-{}", std::process::id()));
        let _cleared = std::fs::remove_dir_all(&dir);
        let payload = b"#!/bin/sh\necho stand-in\n";
        let name = payload_name(payload);
        // the name is the stem, the hash and the system's suffix of an executable
        let suffix = std::env::consts::EXE_SUFFIX;
        assert!(
            name.starts_with("tenta-ui-")
                && name.ends_with(suffix)
                && name.len() == "tenta-ui-".len() + 16 + suffix.len(),
            "{name}"
        );
        assert_ne!(name, payload_name(b"other"));
        let nothing = |_: &Path| {};

        let path = extract(payload, &dir, &nothing).expect("extracted");
        assert_eq!(path, dir.join(&name));
        assert_eq!(std::fs::read(&path).expect("read"), payload);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&path).expect("meta").permissions().mode();
            assert_eq!(mode & 0o777, 0o755);
        }
        // The file and its sidecar are all that is left behind.
        assert_eq!(std::fs::read_dir(&dir).expect("dir").count(), 2);

        // A good file is reused: its modification time is untouched by a second call.
        let before = std::fs::metadata(&path)
            .expect("meta")
            .modified()
            .expect("mtime");
        std::thread::sleep(std::time::Duration::from_millis(20));
        extract(payload, &dir, &nothing).expect("reused");
        assert_eq!(
            before,
            std::fs::metadata(&path)
                .expect("meta")
                .modified()
                .expect("mtime")
        );

        // Same length, wrong content: never trusted, replaced.
        let mut tampered = payload.to_vec();
        tampered[0] = b'X';
        std::fs::write(&path, &tampered).expect("tamper");
        extract(payload, &dir, &nothing).expect("re-extracted");
        assert_eq!(std::fs::read(&path).expect("read"), payload);
        // Wrong length too.
        std::fs::write(&path, b"short").expect("truncate");
        extract(payload, &dir, &nothing).expect("re-extracted");
        assert_eq!(std::fs::read(&path).expect("read"), payload);
        // A missing sidecar is a file nobody vouches for.
        std::fs::remove_file(dir.join(format!("{name}.sha256"))).expect("remove sidecar");
        std::fs::write(&path, b"unvouched").expect("overwrite");
        extract(payload, &dir, &nothing).expect("re-extracted");
        assert_eq!(std::fs::read(&path).expect("read"), payload);
        let _cleared = std::fs::remove_dir_all(&dir);
    }

    /// Ad-hoc signing rewrites the file, so the reuse check has to be against the file **as
    /// signed**: a finalized file is reused, not re-extracted and re-signed on every start.
    #[test]
    fn a_finalized_file_is_reused_as_finalized() {
        let dir = std::env::temp_dir().join(format!("tenta-finalize-{}", std::process::id()));
        let _cleared = std::fs::remove_dir_all(&dir);
        let payload = b"payload";
        let calls = std::cell::Cell::new(0);
        let sign = |path: &Path| {
            calls.set(calls.get() + 1);
            let mut bytes = std::fs::read(path).expect("read");
            bytes.extend_from_slice(b"-signed");
            std::fs::write(path, bytes).expect("write");
        };
        let path = extract(payload, &dir, &sign).expect("extracted");
        assert_eq!(std::fs::read(&path).expect("read"), b"payload-signed");
        extract(payload, &dir, &sign).expect("reused");
        assert_eq!(calls.get(), 1, "signed once, then reused");
        let _cleared = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn arguments_carry_no_credential_and_one_engine_model_per_model() {
        let models = vec![
            ("qwen27".to_owned(), PathBuf::from("/m/q.gguf")),
            ("det".to_owned(), PathBuf::from("/m/d.onnx")),
        ];
        let words: Vec<String> = arguments("127.0.0.1:8090", "127.0.0.1:9000", 42, &models)
            .into_iter()
            .map(|word| word.to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            words,
            [
                "--listen",
                "127.0.0.1:8090",
                "--engine",
                "127.0.0.1:9000",
                "--parent-pid",
                "42",
                "--engine-model",
                "qwen27=/m/q.gguf",
                "--engine-model",
                "det=/m/d.onnx"
            ]
        );
    }

    #[test]
    fn no_ui_launches_nothing() {
        let options = UiOptions {
            disabled: true,
            ..UiOptions::default()
        };
        assert!(launch(&options, "127.0.0.1:1", "secret", &[]).is_none());
    }

    #[test]
    #[cfg(unix)]
    fn the_credential_travels_in_the_environment_only() {
        let out = std::env::temp_dir().join(format!("tenta-ui-env-{}", std::process::id()));
        let script = format!(
            "printf '%s|%s' \"$TENTA_ENGINE_KEY\" \"$*\" > '{}'",
            out.display()
        );
        let args: Vec<OsString> = vec!["-c".into(), script.into(), "sh".into(), "--listen".into()];
        let guard = spawn(Path::new("/bin/sh"), &args, "s3cret").expect("spawned");
        for _ in 0..200 {
            if out.exists() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        drop(guard);
        let written = std::fs::read_to_string(&out).expect("the stand-in wrote");
        let _removed = std::fs::remove_file(&out);
        assert_eq!(written, "s3cret|--listen");
    }

    #[test]
    #[cfg(unix)]
    fn dropping_the_guard_kills_and_reaps_the_child() {
        let args: Vec<OsString> = vec!["30".into()];
        let guard = spawn(Path::new("/bin/sleep"), &args, "k").expect("spawned");
        let pid = guard.pid().expect("a pid");
        drop(guard);
        // A reaped process no longer exists: signal 0 reports ESRCH.
        let alive = Command::new("kill")
            .args(["-0", &pid.to_string()])
            .stderr(Stdio::null())
            .status()
            .expect("kill runs")
            .success();
        assert!(!alive, "pid {pid} outlived its guard");
    }
}
