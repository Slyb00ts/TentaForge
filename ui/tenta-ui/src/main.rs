use std::net::TcpListener;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use tenta_ui::engine::EngineClient;
use tenta_ui::metrics::Hub;
use tenta_ui::server::{App, serve};
use tenta_ui::store::Store;
use tenta_ui::supervisor::Supervisor;

const USAGE: &str = "tenta-ui [--listen 127.0.0.1:8090] [--tenta-bin PATH] [--models-dir DIR]... [--db PATH] [--ui-key KEY]
         [--engine HOST:PORT [--engine-key KEY] [--engine-model NAME=PATH]...] [--parent-pid PID]

  --tenta-bin   the TentaForge `tenta` binary. With it the UI loads and unloads models by starting and stopping
                `tenta serve` itself. Also read from TENTA_BIN, then PATH and ~/.tentaforge/bin/tenta.
  --models-dir  where model files (.gguf, .onnx) live; repeatable. Default: TENTA_MODELS or ~/models.
  --engine      attach to an engine somebody else started instead (no model loading from the UI).
  --engine-model  a model the attached engine serves (the engine does not say where its file is).
  --parent-pid  exit when this process disappears (set by `tenta serve`, which starts the UI as its companion).
  --ui-key      require this key on every API call (mandatory when listening beyond loopback).";

static STOP: AtomicBool = AtomicBool::new(false);

extern "C" fn on_signal(_: libc::c_int) {
    STOP.store(true, Ordering::SeqCst);
}

fn main() {
    let mut listen = "127.0.0.1:8090".to_owned();
    let mut db: Option<String> = None;
    let mut tenta_bin: Option<PathBuf> = std::env::var_os("TENTA_BIN").map(PathBuf::from);
    let mut engine: Option<String> = None;
    let mut dirs: Vec<PathBuf> = Vec::new();
    let mut attached: Vec<(String, PathBuf)> = Vec::new();
    let mut parent_pid: Option<i32> = None;
    let (mut engine_key, mut ui_key) = (std::env::var("TENTA_ENGINE_KEY").ok(), std::env::var("TENTA_UI_KEY").ok());
    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        let mut value = || args.next().unwrap_or_else(|| fail(&format!("{flag} needs a value")));
        match flag.as_str() {
            "--listen" => listen = value(),
            "--tenta-bin" => tenta_bin = Some(PathBuf::from(value())),
            "--models-dir" => dirs.push(PathBuf::from(value())),
            "--engine" => engine = Some(value()),
            "--engine-model" => {
                let spec = value();
                let (name, path) = spec.split_once('=').unwrap_or_else(|| fail("--engine-model needs NAME=PATH"));
                let path = PathBuf::from(path);
                attached.push((name.to_owned(), path.canonicalize().unwrap_or(path)));
            }
            "--parent-pid" => parent_pid = Some(value().parse().unwrap_or_else(|_| fail("--parent-pid needs a number"))),
            "--db" => db = Some(value()),
            "--engine-key" => engine_key = Some(value()),
            "--ui-key" => ui_key = Some(value()),
            "-h" | "--help" => return println!("{USAGE}"),
            other => fail(&format!("unknown argument {other}\n{USAGE}")),
        }
    }
    // A page that can start engines and drive them must not be reachable from the network by accident.
    let loopback = listen.starts_with("127.") || listen.starts_with("localhost") || listen.starts_with("[::1]");
    if !loopback && ui_key.is_none() {
        fail("listening beyond loopback requires --ui-key");
    }
    if tenta_bin.is_none() && engine.is_none() {
        tenta_bin = discover_tenta();
    }
    if let Some(bin) = &tenta_bin
        && !bin.is_file() {
            fail(&format!("--tenta-bin {} is not a file", bin.display()));
        }
    let db = db.unwrap_or_else(|| {
        db_path(std::env::var_os("HOME"), std::env::var_os("LOCALAPPDATA"))
            .unwrap_or_else(|| fail("no place for the database: set HOME (or LOCALAPPDATA on Windows), or pass --db"))
            .to_string_lossy()
            .into_owned()
    });
    if let Some(parent) = std::path::Path::new(&db).parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).unwrap_or_else(|e| fail(&format!("cannot create {}: {e}", parent.display())));
    }
    let store = Store::open(&db).unwrap_or_else(|e| fail(&format!("cannot open {db}: {e}")));
    if dirs.is_empty() {
        // The directories chosen in the UI win over the default, and the flag wins over both.
        let saved: Vec<PathBuf> = store.setting("models_dirs").ok().flatten().and_then(|s| serde_json::from_str::<Vec<String>>(&s).ok()).map(|v| v.into_iter().map(PathBuf::from).collect()).unwrap_or_default();
        dirs = if !saved.is_empty() { saved } else { default_models_dir().into_iter().collect() };
        // Where the attached engine's own files live is always worth listing.
        for (_, path) in &attached {
            if let Some(parent) = path.parent().map(PathBuf::from).filter(|p| !dirs.contains(p) && !dirs.iter().any(|d| p.starts_with(d))) {
                dirs.push(parent);
            }
        }
    }
    let hub = Hub::new();
    hub.spawn_background();
    let external = engine.map(|address| EngineClient::new(address, engine_key));
    let engines = Supervisor::new(tenta_bin.clone(), Arc::clone(&hub), external);
    engines.set_attached(attached);
    engines.refresh_devices();
    engines.spawn_background();

    // Engines are children of this process and hold the card: stop them when the UI is asked to stop.
    unsafe {
        libc::signal(libc::SIGINT, on_signal as *const () as usize);
        libc::signal(libc::SIGTERM, on_signal as *const () as usize);
    }
    // A companion of `tenta serve` must not outlive it, however it died: `tenta serve` kills it when
    // serving ends, and a parent killed outright (Task Manager, a crash) is noticed here, on Unix by
    // probing `kill(pid, 0)` and on Windows by waiting on the parent's process handle. Without this a
    // dead server's UI keeps its port and the next server's UI cannot listen.
    #[cfg(windows)]
    if let Some(pid) = parent_pid {
        wait_for_the_parent_then_exit(pid);
    }
    #[cfg(not(any(unix, windows)))]
    let _ = parent_pid;
    #[cfg(unix)]
    if let Some(pid) = parent_pid {
        // A companion of `tenta serve` must not outlive it, however it died.
        std::thread::spawn(move || {
            loop {
                std::thread::sleep(Duration::from_secs(1));
                if unsafe { libc::kill(pid, 0) } != 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH) {
                    eprintln!("tenta-ui: the engine process {pid} is gone, exiting");
                    std::process::exit(0);
                }
            }
        });
    }
    let watcher = Arc::clone(&engines);
    std::thread::spawn(move || {
        while !STOP.load(Ordering::SeqCst) {
            std::thread::sleep(Duration::from_millis(100));
        }
        eprintln!("tenta-ui: stopping engines…");
        watcher.shutdown();
        std::process::exit(0);
    });

    // **Always a key** (the merge review's H3): a page of another site that rebinds its name to
    // this address holds none. A key the operator did not name is minted here and handed to the
    // browser in a `SameSite=Strict` cookie by the index page, on loopback only.
    let key_in_cookie = ui_key.is_none() && loopback;
    let ui_key = ui_key.unwrap_or_else(|| tenta_ui::server::random_hex(32));
    let app = Arc::new(App::new(store, hub, engines, dirs.clone(), ui_key, key_in_cookie, listen.clone()));
    let listener = TcpListener::bind(&listen).unwrap_or_else(|e| fail(&format!("cannot listen on {listen}: {e}")));
    println!("TentaForge UI  http://{listen}/");
    println!("  engine  {}", match (&tenta_bin, &app.engines.external()) {
        (Some(bin), _) => format!("managed ({})", bin.display()),
        (None, Some(e)) => format!("external {}", e.address),
        _ => "none: pass --tenta-bin to load models from the UI".to_owned(),
    });
    println!("  models  {}", dirs.iter().map(|d| d.display().to_string()).collect::<Vec<_>>().join(", "));
    println!("  db      {db}");
    if let Err(e) = serve(listener, app) {
        fail(&format!("server stopped: {e}"));
    }
}

/// **Exits this process once process `pid` has ended** (Windows): a thread opens the parent with
/// `SYNCHRONIZE` and waits on its handle, which is signalled when the process ends however it ends.
/// A parent that cannot be opened (already gone, or a number of no process) ends the UI at once.
#[cfg(windows)]
fn wait_for_the_parent_then_exit(pid: i32) {
    use std::ffi::c_void;
    const SYNCHRONIZE: u32 = 0x0010_0000;
    const INFINITE: u32 = u32::MAX;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn OpenProcess(access: u32, inherit: i32, pid: u32) -> *mut c_void;
        fn WaitForSingleObject(handle: *mut c_void, milliseconds: u32) -> u32;
    }
    let Ok(pid) = u32::try_from(pid) else {
        fail(&format!("--parent-pid {pid} names no process"));
    };
    // SAFETY: `OpenProcess` takes plain values and answers a handle or null.
    let handle = unsafe { OpenProcess(SYNCHRONIZE, 0, pid) } as usize;
    if handle == 0 {
        eprintln!("tenta-ui: the engine process {pid} is gone, exiting");
        std::process::exit(0);
    }
    std::thread::spawn(move || {
        // SAFETY: the handle was opened above with `SYNCHRONIZE` and is never closed, so it is live for
        // the wait; the wait ends when the process does.
        unsafe { WaitForSingleObject(handle as *mut c_void, INFINITE) };
        eprintln!("tenta-ui: the engine process {pid} is gone, exiting");
        std::process::exit(0);
    });
}

fn discover_tenta() -> Option<PathBuf> {
    tenta_candidates(std::env::var_os("PATH"), std::env::var_os("HOME"), std::env::var_os("LOCALAPPDATA"))
        .into_iter()
        .find(|p| p.is_file())
}

/// The engine's file name on this system (`tenta.exe` on Windows).
fn tenta_file_name() -> String {
    format!("tenta{}", std::env::consts::EXE_SUFFIX)
}

/// **Where the engine may be, in the order it is looked for**: each directory of `PATH`, then
/// `~/.tentaforge/bin`, then, on Windows, the live version `scripts/install/install.ps1` installed
/// under its default prefix (`%LOCALAPPDATA%\Programs\TentaForge`). That installer puts only a
/// launcher (`bin\tenta.cmd`) on `PATH`; the engine itself is `versions\<version>\tenta.exe`, the
/// version named by the prefix's `install-receipt.json`.
fn tenta_candidates(
    path: Option<std::ffi::OsString>,
    home: Option<std::ffi::OsString>,
    local_data: Option<std::ffi::OsString>,
) -> Vec<PathBuf> {
    let name = tenta_file_name();
    let mut found: Vec<PathBuf> = path.iter().flat_map(std::env::split_paths).map(|d| d.join(&name)).collect();
    if let Some(home) = home.filter(|h| !h.is_empty()) {
        found.push(PathBuf::from(home).join(".tentaforge").join("bin").join(&name));
    }
    if cfg!(windows)
        && let Some(local) = local_data.filter(|l| !l.is_empty())
        && let Some(installed) = installed_by_receipt(&PathBuf::from(local).join("Programs").join("TentaForge"))
    {
        found.push(installed);
    }
    found
}

/// `<prefix>\versions\<version>\tenta.exe` for the version `install.ps1`'s receipt in `prefix`
/// names; `None` without a readable receipt. Windows PowerShell 5.1 writes the receipt as UTF-8
/// with a byte-order mark, which the reader skips.
fn installed_by_receipt(prefix: &std::path::Path) -> Option<PathBuf> {
    let text = std::fs::read_to_string(prefix.join("install-receipt.json")).ok()?;
    let receipt: serde_json::Value = serde_json::from_str(text.trim_start_matches('\u{feff}')).ok()?;
    let version = receipt.get("version")?.as_str().filter(|v| is_version_name(v))?;
    Some(prefix.join("versions").join(version).join(tenta_file_name()))
}

/// A version as a directory name: dot-separated parts of letters, digits and `-` (`0.4.0`,
/// `0.5.0-rc1`), so a receipt cannot name a path outside `versions`.
fn is_version_name(version: &str) -> bool {
    version.split('.').all(|part| !part.is_empty() && part.chars().all(|c| c.is_ascii_alphanumeric() || c == '-'))
}

fn default_models_dir() -> Option<PathBuf> {
    if let Some(d) = std::env::var_os("TENTA_MODELS") {
        return Some(PathBuf::from(d));
    }
    std::env::var_os("HOME").map(|h| PathBuf::from(h).join("models")).filter(|p| p.is_dir())
}

/// **The database's place, never the current directory**: `~/.tentaforge/ui.db` where `HOME` is
/// set (as before), else `%LOCALAPPDATA%\tentaforge\ui.db` (Windows outside a Unix shell, the
/// place `tenta serve` extracts this UI to); `None` with neither, and the UI stops and names them.
fn db_path(home: Option<std::ffi::OsString>, local_data: Option<std::ffi::OsString>) -> Option<PathBuf> {
    if let Some(home) = home.filter(|h| !h.is_empty()) {
        return Some(PathBuf::from(home).join(".tentaforge").join("ui.db"));
    }
    local_data.filter(|l| !l.is_empty()).map(|local| PathBuf::from(local).join("tentaforge").join("ui.db"))
}

fn fail(message: &str) -> ! {
    eprintln!("tenta-ui: {message}");
    std::process::exit(2)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsString;

    fn os(text: &str) -> Option<OsString> {
        Some(OsString::from(text))
    }

    /// **The database is under HOME, else LOCALAPPDATA, and never the current directory.**
    ///
    /// **Mutations (run):** HOME read after LOCALAPPDATA: the first case answers the local
    /// directory. An empty HOME taken as set: the third case answers `.tentaforge\ui.db`, a
    /// relative path. The old fallback to `tenta-ui.db` restored: the `None` cases answer a path.
    #[test]
    fn the_database_follows_home_then_local_data_and_never_the_current_directory() {
        let both = db_path(os("home"), os("local"));
        assert_eq!(both, Some(PathBuf::from("home").join(".tentaforge").join("ui.db")));
        let local = db_path(None, os("local"));
        assert_eq!(local, Some(PathBuf::from("local").join("tentaforge").join("ui.db")));
        let empty_home = db_path(os(""), os("local"));
        assert_eq!(empty_home, Some(PathBuf::from("local").join("tentaforge").join("ui.db")));
        assert_eq!(db_path(None, None), None);
        assert_eq!(db_path(os(""), os("")), None);
    }

    /// **The engine is looked for by its system's file name, on PATH, in ~/.tentaforge/bin and,
    /// on Windows, where install.ps1 put the live version.**
    ///
    /// **Mutations (run):** the name without `EXE_SUFFIX`: on Windows every candidate ends in
    /// `tenta`, not `tenta.exe`. The receipt's byte-order mark not skipped: the receipt written
    /// as Windows PowerShell 5.1 writes it is not read and the installed engine is not a
    /// candidate. The receipt's version not checked: `..` names a path outside `versions`.
    #[test]
    fn the_engine_is_found_by_its_systems_name_and_the_installers_place() {
        let name = format!("tenta{}", std::env::consts::EXE_SUFFIX);
        let path = std::env::join_paths([PathBuf::from("first"), PathBuf::from("second")]).expect("a PATH");
        let found = tenta_candidates(Some(path), os("home"), None);
        assert_eq!(
            found,
            vec![
                PathBuf::from("first").join(&name),
                PathBuf::from("second").join(&name),
                PathBuf::from("home").join(".tentaforge").join("bin").join(&name),
            ]
        );
        assert!(tenta_candidates(None, os(""), None).is_empty(), "an empty HOME names nothing");

        let root = std::env::temp_dir().join(format!("tenta-ui-receipt-{}", std::process::id()));
        let prefix = root.join("Programs").join("TentaForge");
        std::fs::create_dir_all(&prefix).expect("a prefix");
        // as install.ps1 writes it under Windows PowerShell 5.1: UTF-8 with a byte-order mark
        std::fs::write(prefix.join("install-receipt.json"), "\u{feff}{\"version\": \"0.4.0\", \"target\": \"x86_64-pc-windows-msvc\"}")
            .expect("a receipt");
        let installed = prefix.join("versions").join("0.4.0").join(&name);
        assert_eq!(installed_by_receipt(&prefix), Some(installed.clone()));
        let with_receipt = tenta_candidates(None, None, Some(root.clone().into_os_string()));
        if cfg!(windows) {
            assert_eq!(with_receipt, vec![installed]);
        } else {
            assert!(with_receipt.is_empty(), "the Windows installer's place is Windows' alone");
        }
        for bad in ["..", "0..4", "../x", r"0.4.0\..", ""] {
            std::fs::write(prefix.join("install-receipt.json"), format!("{{\"version\": {bad:?}}}")).expect("a receipt");
            assert_eq!(installed_by_receipt(&prefix), None, "version {bad:?}");
        }
        std::fs::remove_file(prefix.join("install-receipt.json")).expect("removed");
        assert_eq!(installed_by_receipt(&prefix), None, "no receipt, no candidate");
        std::fs::remove_dir_all(&root).expect("cleaned");
    }
}
