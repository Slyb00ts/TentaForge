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
    let mut db = default_db();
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
            "--db" => db = value(),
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
    // Parent liveness is probed with `kill(pid, 0)`, which Windows lacks: there the companion ends
    // with its console or by `tenta serve` terminating it.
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

fn discover_tenta() -> Option<PathBuf> {
    if let Some(path) = std::env::var_os("PATH")
        && let Some(found) = std::env::split_paths(&path).map(|d| d.join("tenta")).find(|p| p.is_file()) {
            return Some(found);
        }
    let home = std::env::var_os("HOME").map(PathBuf::from)?;
    Some(home.join(".tentaforge/bin/tenta")).filter(|p| p.is_file())
}

fn default_models_dir() -> Option<PathBuf> {
    if let Some(d) = std::env::var_os("TENTA_MODELS") {
        return Some(PathBuf::from(d));
    }
    std::env::var_os("HOME").map(|h| PathBuf::from(h).join("models")).filter(|p| p.is_dir())
}

fn default_db() -> String {
    match std::env::var("HOME") {
        Ok(home) => format!("{home}/.tentaforge/ui.db"),
        Err(_) => "tenta-ui.db".to_owned(),
    }
}

fn fail(message: &str) -> ! {
    eprintln!("tenta-ui: {message}");
    std::process::exit(2)
}
