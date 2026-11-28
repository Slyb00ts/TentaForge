// =============================================================================
// File: server.rs
// Description: The UI's HTTP surface: static assets, a JSON API over SQLite, the live-metrics SSE
//              stream, engine and model control, and the chat endpoint that relays the engine's
//              token stream to the browser.
// Example: serve(TcpListener::bind("127.0.0.1:8090")?, Arc::new(app))?;
// =============================================================================

use std::io::{self, BufReader};
use std::net::{TcpListener, TcpStream};
use std::ops::ControlFlow;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::RecvTimeoutError;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::{Value, json};

use crate::artifacts;
use crate::downloads::Downloads;
use crate::engine::{EngineError, StreamEnd, parse_delta};
use crate::http::{HttpError, Request, Sse, read_request, respond, respond_artifact, respond_error, respond_json, respond_with};
use crate::metrics::{Hub, Stats, Turn};
use crate::models::Library;
use crate::store::{RequestRecord, Store, now_ms};
use crate::supervisor::{BACKENDS, LaunchParams, ModelSpec, Supervisor};
use crate::tools;

const MAX_CONNECTIONS: usize = 256;
const HISTORY_LIMIT: i64 = 200;
/// How many times an answer may go back to the engine with tool results before it is cut off.
const MAX_TOOL_ROUNDS: usize = 4;

pub struct App {
    pub store: Store,
    pub hub: Arc<Hub>,
    pub engines: Arc<Supervisor>,
    pub library: Library,
    /// The model catalogue and its downloads (TF-P02-137): the UI drives `tenta models …`.
    pub downloads: Downloads,
    pub model_dirs: Mutex<Vec<PathBuf>>,
    /// Every `/ui/api` call must carry it: the bearer header, `?key=`, or the `tenta_ui` cookie the
    /// index page sets. Always present: minted at startup when the operator names none, so a page of
    /// another site that reaches this port through DNS rebinding holds no key.
    pub ui_key: String,
    /// Whether the index page hands the key to the browser in a `SameSite=Strict` cookie without a
    /// `?key=`: only for a minted key on a loopback listener, whose page only this machine reaches.
    pub key_in_cookie: bool,
    /// The address this UI listens on; with the loopback names it is the `Host` a request may name.
    pub listen: String,
    /// One-artifact tokens (`/ui/artifact/<id>?t=`), so a sandboxed preview never holds the UI key.
    artifact_tokens: Mutex<Vec<(String, i64, Instant)>>,
}

impl App {
    #[allow(clippy::too_many_arguments)]
    pub fn new(store: Store, hub: Arc<Hub>, engines: Arc<Supervisor>, model_dirs: Vec<PathBuf>, ui_key: String, key_in_cookie: bool, listen: String) -> Self {
        let downloads = Downloads::new(engines.tenta_bin().map(std::path::Path::to_path_buf));
        Self { store, hub, engines, library: Library::default(), downloads, model_dirs: Mutex::new(model_dirs), ui_key, key_in_cookie, listen, artifact_tokens: Mutex::new(Vec::new()) }
    }

    /// A token that opens artifact `id` alone, for ten minutes.
    fn artifact_token(&self, id: i64) -> String {
        let token = random_hex(16);
        let mut tokens = self.artifact_tokens.lock().unwrap_or_else(|p| p.into_inner());
        tokens.retain(|(_, _, minted)| minted.elapsed() < ARTIFACT_TOKEN_LIFE);
        if tokens.len() >= 256 {
            tokens.remove(0);
        }
        tokens.push((token.clone(), id, Instant::now()));
        token
    }

    fn artifact_token_opens(&self, token: &str, id: i64) -> bool {
        let tokens = self.artifact_tokens.lock().unwrap_or_else(|p| p.into_inner());
        tokens.iter().any(|(held, opens, minted)| *opens == id && minted.elapsed() < ARTIFACT_TOKEN_LIFE && constant_time_eq(held, token))
    }
}

const ARTIFACT_TOKEN_LIFE: Duration = Duration::from_secs(600);

/// `bytes` random bytes as lower-case hex, from the operating system's generator.
pub fn random_hex(bytes: usize) -> String {
    let mut buffer = vec![0_u8; bytes];
    system_random(&mut buffer).expect("the operating system's random source");
    buffer.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// **Fills `buffer` from the operating system's generator**: `/dev/urandom` on Unix.
#[cfg(unix)]
fn system_random(buffer: &mut [u8]) -> io::Result<()> {
    use std::io::Read;
    std::fs::File::open("/dev/urandom")?.read_exact(buffer)
}

/// **Fills `buffer` from the operating system's generator**: `ProcessPrng` of
/// `bcryptprimitives.dll` on Windows, the generator Rust's own standard library draws from there.
#[cfg(windows)]
fn system_random(buffer: &mut [u8]) -> io::Result<()> {
    #[link(name = "bcryptprimitives", kind = "raw-dylib")]
    unsafe extern "system" {
        fn ProcessPrng(data: *mut u8, length: usize) -> i32;
    }
    // SAFETY: `ProcessPrng` writes exactly `length` bytes at `data`, which is the whole of the
    // live, exclusively borrowed `buffer`.
    if unsafe { ProcessPrng(buffer.as_mut_ptr(), buffer.len()) } != 0 {
        Ok(())
    } else {
        Err(io::Error::other("ProcessPrng answered FALSE"))
    }
}

macro_rules! asset {
    ($path:literal, $kind:literal, $file:literal) => {
        ($path, $kind, include_bytes!($file) as &[u8])
    };
}

const ASSETS: &[(&str, &str, &[u8])] = &[
    asset!("/", "text/html; charset=utf-8", "../web/index.html"),
    asset!("/app.css", "text/css; charset=utf-8", "../web/app.css"),
    asset!("/js/main.js", "text/javascript; charset=utf-8", "../web/js/main.js"),
    asset!("/js/core.js", "text/javascript; charset=utf-8", "../web/js/core.js"),
    asset!("/js/chat.js", "text/javascript; charset=utf-8", "../web/js/chat.js"),
    asset!("/js/dashboard.js", "text/javascript; charset=utf-8", "../web/js/dashboard.js"),
    asset!("/js/pool.js", "text/javascript; charset=utf-8", "../web/js/pool.js"),
    asset!("/js/timechart.js", "text/javascript; charset=utf-8", "../web/js/timechart.js"),
    asset!("/js/models.js", "text/javascript; charset=utf-8", "../web/js/models.js"),
    asset!("/js/catalog.js", "text/javascript; charset=utf-8", "../web/js/catalog.js"),
    asset!("/js/requests.js", "text/javascript; charset=utf-8", "../web/js/requests.js"),
    asset!("/js/settings.js", "text/javascript; charset=utf-8", "../web/js/settings.js"),
    asset!("/js/palette.js", "text/javascript; charset=utf-8", "../web/js/palette.js"),
    asset!("/styles.css", "text/css; charset=utf-8", "../web/shared/styles.css"),
    asset!("/forge.css", "text/css; charset=utf-8", "../web/shared/forge.css"),
    asset!("/sprite.js", "text/javascript; charset=utf-8", "../web/shared/sprite.js"),
    asset!("/fonts/fonts.css", "text/css; charset=utf-8", "../web/fonts/fonts.css"),
    asset!("/fonts/manrope-latin.woff2", "font/woff2", "../web/fonts/manrope-latin.woff2"),
    asset!("/fonts/manrope-latin-ext.woff2", "font/woff2", "../web/fonts/manrope-latin-ext.woff2"),
    asset!("/fonts/jetbrains-mono-latin.woff2", "font/woff2", "../web/fonts/jetbrains-mono-latin.woff2"),
    asset!("/fonts/jetbrains-mono-latin-ext.woff2", "font/woff2", "../web/fonts/jetbrains-mono-latin-ext.woff2"),
    asset!("/fonts/OFL-manrope.txt", "text/plain; charset=utf-8", "../web/fonts/OFL-manrope.txt"),
    asset!("/fonts/OFL-jetbrainsmono.txt", "text/plain; charset=utf-8", "../web/fonts/OFL-jetbrainsmono.txt"),
];

pub fn serve(listener: TcpListener, app: Arc<App>) -> io::Result<()> {
    static OPEN: AtomicUsize = AtomicUsize::new(0);
    for stream in listener.incoming() {
        let Ok(stream) = stream else { continue };
        if OPEN.fetch_add(1, Ordering::AcqRel) >= MAX_CONNECTIONS {
            OPEN.fetch_sub(1, Ordering::AcqRel);
            let mut stream = stream;
            let _ = respond_error(&mut stream, 503, "too many connections");
            continue;
        }
        let app = Arc::clone(&app);
        std::thread::Builder::new().name("ui-conn".into()).spawn(move || {
            handle(&app, stream);
            OPEN.fetch_sub(1, Ordering::AcqRel);
        })?;
    }
    Ok(())
}

fn constant_time_eq(a: &str, b: &str) -> bool {
    a.len() == b.len() && a.bytes().zip(b.bytes()).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

fn authorized(app: &App, req: &Request) -> bool {
    let key = &app.ui_key;
    let bearer = req.header("authorization").and_then(|v| v.strip_prefix("Bearer "));
    let cookie = req.header("cookie").and_then(|cookies| cookies.split(';').find_map(|c| c.trim().strip_prefix("tenta_ui=")).map(str::to_owned));
    let given = bearer.map(str::to_owned).or_else(|| req.query_param("key")).or(cookie);
    given.is_some_and(|g| constant_time_eq(&g, key))
}

/// **The `Host` a request names must be this UI's own** — the listen address, or a loopback name
/// with its port — on every request, `GET` included. A page of another site that rebinds its own
/// name to 127.0.0.1 reaches this port with its own name in `Host`, and is refused before any
/// asset, cookie or API answer.
fn host_allowed(app: &App, req: &Request) -> bool {
    let Some(host) = req.header("host") else { return false };
    let port = app.listen.rsplit_once(':').map_or("", |(_, port)| port);
    host == app.listen || ["127.0.0.1", "localhost", "[::1]"].iter().any(|name| host == format!("{name}:{port}"))
}

/// A browser always sends `Origin` on a cross-site write; one that does not match the `Host` it
/// reached is somebody else's page talking to localhost.
fn same_origin(req: &Request) -> bool {
    match (req.header("origin"), req.header("host")) {
        (Some(origin), Some(host)) => origin.split("//").nth(1) == Some(host),
        (Some(_), None) => false,
        (None, _) => true,
    }
}

pub fn handle(app: &App, stream: TcpStream) {
    stream.set_nodelay(true).ok();
    stream.set_read_timeout(Some(Duration::from_secs(15))).ok();
    stream.set_write_timeout(Some(Duration::from_secs(30))).ok();
    let Ok(read_half) = stream.try_clone() else { return };
    let mut write = stream;
    let req = match read_request(&mut BufReader::new(read_half)) {
        Ok(req) => req,
        Err(HttpError::TooLarge) => return drop(respond_error(&mut write, 413, "request too large")),
        Err(HttpError::LengthRequired) => return drop(respond_error(&mut write, 411, "Content-Length required")),
        Err(HttpError::Bad(m)) => return drop(respond_error(&mut write, 400, m)),
        Err(HttpError::Io(_)) => return,
    };
    let _ = route(app, &req, write);
}

fn segments(path: &str) -> Vec<&str> {
    path.trim_matches('/').split('/').filter(|s| !s.is_empty()).collect()
}

fn scan_dirs(app: &App) -> Vec<PathBuf> {
    let mut dirs = app.model_dirs.lock().map(|d| d.clone()).unwrap_or_default();
    // what the catalogue downloaded is a model folder too
    if let Some(cache) = crate::downloads::existing(app.downloads.cache_root()).filter(|cache| !dirs.contains(cache)) {
        dirs.push(cache);
    }
    dirs
}

fn route(app: &App, req: &Request, mut w: TcpStream) -> io::Result<()> {
    let method = req.method.as_str();
    if !host_allowed(app, req) {
        return respond_error(&mut w, 421, "this UI answers only its own host name");
    }
    if method == "GET" && !req.path.starts_with("/ui/") {
        return match ASSETS.iter().find(|(path, _, _)| *path == req.path) {
            // The index hands the browser the key in a cookie no script and no other site reads:
            // when the operator's key came in `?key=`, or for a minted key on loopback.
            Some((path, kind, body)) if *path == "/" && (app.key_in_cookie || req.query_param("key").is_some_and(|k| constant_time_eq(&k, &app.ui_key))) => {
                let cookie = format!("Set-Cookie: tenta_ui={}; HttpOnly; SameSite=Strict; Path=/\r\n", app.ui_key);
                respond_with(&mut w, 200, kind, body, "no-store", &cookie)
            }
            Some((_, kind, body)) => respond(&mut w, 200, kind, body, "no-cache"),
            None => respond_error(&mut w, 404, "not found"),
        };
    }
    if let (true, ["ui", "artifact", id]) = (method == "GET", &segments(&req.path)[..]) {
        // A preview opens with its own one-artifact token, never the UI key (which a sandboxed
        // frame's scripts could read from its own address).
        let opens = id.parse::<i64>().ok().filter(|id| req.query_param("t").is_some_and(|t| app.artifact_token_opens(&t, *id)));
        if opens.is_none() {
            return respond_error(&mut w, 401, "artifact token required");
        }
        return match opens.map(|id| app.store.artifact(id)) {
            Some(Ok(Some((kind, content)))) => respond_artifact(&mut w, if kind == "svg" { "image/svg+xml; charset=utf-8" } else { "text/html; charset=utf-8" }, content.as_bytes()),
            Some(Err(e)) => respond_error(&mut w, 500, &e.to_string()),
            _ => respond_error(&mut w, 404, "no such artifact"),
        };
    }
    if !req.path.starts_with("/ui/api/") {
        return respond_error(&mut w, 404, "not found");
    }
    if method != "GET" && !same_origin(req) {
        return respond_error(&mut w, 403, "cross-origin write refused");
    }
    // A write is JSON, which no plain cross-site form can send without a preflight.
    if method != "GET" && !req.header("content-type").is_some_and(|kind| kind.split(';').next().is_some_and(|kind| kind.trim().eq_ignore_ascii_case("application/json"))) {
        return respond_error(&mut w, 415, "a write carries Content-Type: application/json");
    }
    if !authorized(app, req) {
        return respond_error(&mut w, 401, "API key required");
    }
    let seg = segments(&req.path);
    let db_error = |w: &mut TcpStream, e: rusqlite::Error| respond_error(w, 500, &format!("store: {e}"));
    match (method, &seg[2..]) {
        ("GET", ["health"]) => respond_json(&mut w, 200, &json!({ "managed": app.engines.is_managed(), "loaded": app.engines.loaded_names() })),
        ("GET", ["snapshot"]) => respond_json(&mut w, 200, &app.hub.snapshot()),
        ("GET", ["events"]) => events(app, w),
        ("POST", ["chat"]) => chat(app, req, w),
        ("GET", ["models"]) => respond_json(&mut w, 200, &models(app)),
        ("PUT", ["models", "dirs"]) => {
            let body = req.json().unwrap_or(Value::Null);
            let dirs: Vec<PathBuf> = body["dirs"].as_array().map(|a| a.iter().filter_map(|d| d.as_str()).map(PathBuf::from).collect()).unwrap_or_default();
            if dirs.iter().any(|d| !d.is_dir()) {
                return respond_error(&mut w, 400, "every models directory must exist");
            }
            let stored = json!(dirs.iter().map(|d| d.to_string_lossy()).collect::<Vec<_>>());
            if let Err(e) = app.store.set_setting("models_dirs", &stored.to_string()) {
                return db_error(&mut w, e);
            }
            *app.model_dirs.lock().unwrap_or_else(|p| p.into_inner()) = dirs;
            respond_json(&mut w, 200, &models(app))
        }
        ("GET", ["catalog"]) => match app.downloads.catalog() {
            Ok(entries) => respond_json(&mut w, 200, &json!({ "available": true, "cache": app.downloads.cache_root().map(|p| p.to_string_lossy().into_owned()), "entries": entries })),
            Err(e) if !app.downloads.available() => respond_json(&mut w, 200, &json!({ "available": false, "error": e, "entries": [] })),
            Err(e) => respond_error(&mut w, 502, &e),
        },
        ("POST", ["catalog", "pull"]) => {
            let body = req.json().unwrap_or(Value::Null);
            match app.downloads.start(body["id"].as_str().unwrap_or_default()) {
                Ok(job) => respond_json(&mut w, 202, &json!({ "job": job })),
                Err(e) => respond_error(&mut w, 409, &e),
            }
        }
        ("GET", ["catalog", "jobs", id]) => match app.downloads.job(id) {
            Some(job) => respond_json(&mut w, 200, &job.snapshot()),
            None => respond_error(&mut w, 404, "no such download"),
        },
        ("GET", ["catalog", "jobs", id, "events"]) => match app.downloads.job(id) {
            Some(job) => job_events(&job, w),
            None => respond_error(&mut w, 404, "no such download"),
        },
        ("POST", ["catalog", "jobs", id, "cancel"]) => match app.downloads.cancel(id) {
            Ok(()) => respond_json(&mut w, 200, &json!({ "ok": true })),
            Err(e) => respond_error(&mut w, 404, &e),
        },
        ("DELETE", ["catalog", id]) => match app.downloads.remove(id) {
            Ok(()) => respond_json(&mut w, 200, &json!({ "ok": true })),
            Err(e) => respond_error(&mut w, 409, &e),
        },
        ("GET", ["engine"]) => respond_json(&mut w, 200, &app.engines.snapshot()),
        ("GET", ["artifact-token", id]) => match id.parse::<i64>() {
            Ok(id) => respond_json(&mut w, 200, &json!({ "token": app.artifact_token(id) })),
            Err(_) => respond_error(&mut w, 400, "an artifact id is a number"),
        },
        ("GET", ["engine", "log"]) => {
            let n = req.query_param("n").and_then(|n| n.parse().ok()).unwrap_or(200usize).min(600);
            respond_json(&mut w, 200, &json!(app.engines.log(&req.query_param("backend").unwrap_or_default(), n)))
        }
        ("POST", ["engine", "refresh"]) => {
            app.engines.refresh_devices();
            respond_json(&mut w, 202, &json!({ "ok": true }))
        }
        ("POST", ["engine", "load"]) => engine_load(app, req, w),
        ("POST", ["engine", "unload"]) => {
            let name = req.json().ok().and_then(|b| b["name"].as_str().map(str::to_owned)).unwrap_or_default();
            match app.engines.unload(&name) {
                Ok(()) => respond_json(&mut w, 202, &app.engines.snapshot()),
                Err(e) => respond_error(&mut w, 409, &e),
            }
        }
        ("POST", ["engine", "stop"]) => {
            let backend = req.json().ok().and_then(|b| b["backend"].as_str().map(str::to_owned)).unwrap_or_default();
            match app.engines.stop(&backend) {
                Ok(()) => respond_json(&mut w, 202, &app.engines.snapshot()),
                Err(e) => respond_error(&mut w, 409, &e),
            }
        }
        ("GET", ["conversations"]) => match app.store.list_conversations() {
            Ok(list) => respond_json(&mut w, 200, &json!(list)),
            Err(e) => db_error(&mut w, e),
        },
        ("POST", ["conversations"]) => {
            let body = req.json().unwrap_or(Value::Null);
            let title = body["title"].as_str().unwrap_or("New chat");
            match app.store.create_conversation(title, body["model"].as_str().unwrap_or("")) {
                Ok(id) => respond_json(&mut w, 201, &json!({ "id": id })),
                Err(e) => db_error(&mut w, e),
            }
        }
        (_, ["conversations", id]) | (_, ["conversations", id, _]) => {
            let Ok(id) = id.parse::<i64>() else { return respond_error(&mut w, 400, "bad id") };
            let sub = seg.get(4).copied();
            match (method, sub) {
                ("GET", None) => match app.store.conversation(id) {
                    Ok(Some(c)) => respond_json(&mut w, 200, &c),
                    Ok(None) => respond_error(&mut w, 404, "no such conversation"),
                    Err(e) => db_error(&mut w, e),
                },
                ("GET", Some("messages")) => {
                    let before = req.query_param("before").and_then(|b| b.parse().ok());
                    let limit = req.query_param("limit").and_then(|l| l.parse::<i64>().ok()).unwrap_or(HISTORY_LIMIT).clamp(1, 500);
                    match app.store.messages(id, before, limit) {
                        Ok(list) => respond_json(&mut w, 200, &json!(list)),
                        Err(e) => db_error(&mut w, e),
                    }
                }
                ("GET", Some("stats")) => match app.store.conversation_stats(id) {
                    Ok(Some(stats)) => respond_json(&mut w, 200, &stats),
                    Ok(None) => respond_error(&mut w, 404, "no such conversation"),
                    Err(e) => db_error(&mut w, e),
                },
                ("GET", Some("artifacts")) => match app.store.conversation_artifacts(id) {
                    Ok(list) => respond_json(&mut w, 200, &json!(list)),
                    Err(e) => db_error(&mut w, e),
                },
                ("GET", Some("export")) => match export_markdown(app, id) {
                    Some(text) => respond(&mut w, 200, "text/markdown; charset=utf-8", text.as_bytes(), "no-store"),
                    None => respond_error(&mut w, 404, "no such conversation"),
                },
                ("PATCH", None) => {
                    let body = req.json().unwrap_or(Value::Null);
                    match app.store.update_conversation(id, body["title"].as_str(), body["pinned"].as_bool()) {
                        Ok(true) => respond_json(&mut w, 200, &json!({ "ok": true })),
                        Ok(false) => respond_error(&mut w, 404, "no such conversation"),
                        Err(e) => db_error(&mut w, e),
                    }
                }
                ("DELETE", None) => match app.store.delete_conversation(id) {
                    Ok(true) => respond(&mut w, 204, "application/json", b"", "no-store"),
                    Ok(false) => respond_error(&mut w, 404, "no such conversation"),
                    Err(e) => db_error(&mut w, e),
                },
                _ => respond_error(&mut w, 405, "method not allowed"),
            }
        }
        ("GET", ["search"]) => match app.store.search(&req.query_param("q").unwrap_or_default(), 30) {
            Ok(found) => respond_json(&mut w, 200, &found),
            Err(e) => db_error(&mut w, e),
        },
        ("GET", ["requests"]) => match app.store.list_requests(100) {
            Ok(list) => respond_json(&mut w, 200, &json!(list)),
            Err(e) => db_error(&mut w, e),
        },
        ("GET", ["requests", id]) => match app.store.request(id) {
            Ok(Some(r)) => respond_json(&mut w, 200, &r),
            Ok(None) => respond_error(&mut w, 404, "no such request"),
            Err(e) => db_error(&mut w, e),
        },
        ("GET", ["settings"]) => match app.store.settings() {
            Ok(s) => respond_json(&mut w, 200, &s),
            Err(e) => db_error(&mut w, e),
        },
        ("PUT", ["settings"]) => {
            let Ok(Value::Object(map)) = req.json() else { return respond_error(&mut w, 400, "object expected") };
            for (key, value) in map {
                if let Err(e) = app.store.set_setting(&key, &value.to_string()) {
                    return db_error(&mut w, e);
                }
            }
            respond_json(&mut w, 200, &json!({ "ok": true }))
        }
        ("DELETE", ["data"]) => match app.store.clear_history() {
            Ok(()) => respond_json(&mut w, 200, &json!({ "ok": true })),
            Err(e) => db_error(&mut w, e),
        },
        _ => respond_error(&mut w, 404, "not found"),
    }
}

/// The library, each file annotated with what the engine currently does with it.
fn models(app: &App) -> Value {
    let engine = app.engines.snapshot();
    let files = app.library.scan(&scan_dirs(app));
    let list: Vec<Value> = files
        .iter()
        .map(|f| {
            let mut v = f.to_json();
            let loaded = engine["slots"].as_array().into_iter().flatten().find_map(|s| {
                s["models"].as_array()?.iter().find(|m| m["path"] == v["path"]).map(|m| json!({ "backend": s["backend"], "state": s["state"], "ready": m["ready"], "name": m["name"] }))
            });
            v["loaded"] = loaded.unwrap_or(Value::Null);
            v
        })
        .collect();
    json!({ "dirs": scan_dirs(app).iter().map(|d| d.to_string_lossy().into_owned()).collect::<Vec<_>>(), "models": list })
}

fn default_backend(app: &App, kind: crate::models::Kind) -> &'static str {
    if kind != crate::models::Kind::Chat {
        return "cpu";
    }
    let engine = app.engines.snapshot();
    let usable = |b: &str| engine["backends"].as_array().into_iter().flatten().any(|d| d["backend"] == b && d["available"] == true);
    BACKENDS.iter().copied().filter(|b| *b != "cpu").find(|b| usable(b)).unwrap_or(if cfg!(target_os = "macos") { "apple-gpu" } else { "amd" })
}

fn engine_load(app: &App, req: &Request, mut w: TcpStream) -> io::Result<()> {
    let Ok(body) = req.json() else { return respond_error(&mut w, 400, "JSON body expected") };
    let Some(path) = body["path"].as_str().map(PathBuf::from) else { return respond_error(&mut w, 400, "path is required") };
    // Only a file inside one of the model directories, resolved, links included.
    let inside = path.canonicalize().ok().is_some_and(|file| scan_dirs(app).iter().filter_map(|dir| dir.canonicalize().ok()).any(|dir| file.starts_with(dir)));
    if !inside {
        return respond_error(&mut w, 400, "the model file must be inside one of the model directories");
    }
    if let Some(name) = body["name"].as_str().filter(|n| !n.is_empty())
        && !served_name_is_plain(name)
    {
        return respond_error(&mut w, 400, "a served name is 1 to 128 of [A-Za-z0-9._-]");
    }
    let Some(file) = app.library.describe(path) else { return respond_error(&mut w, 400, "not a .gguf or .onnx file") };
    if let Some(error) = &file.error {
        return respond_error(&mut w, 400, &format!("{} is not a loadable model: {error}", file.path.display()));
    }
    let kind = body["kind"].as_str().and_then(crate::models::Kind::parse).filter(|_| file.format == "gguf").unwrap_or(file.kind);
    let backend = body["backend"].as_str().map(str::to_owned).unwrap_or_else(|| default_backend(app, kind).to_owned());
    let p = &body["params"];
    let int = |key: &str| p[key].as_u64().and_then(|n| u32::try_from(n).ok());
    let text = |key: &str| p[key].as_str().filter(|s| !s.is_empty()).map(str::to_owned);
    let params = LaunchParams {
        positions: int("positions"),
        max_output_tokens: int("max_output_tokens"),
        precision: text("precision"),
        kv_cache: text("kv_cache"),
        devices: text("devices"),
    };
    let spec = ModelSpec {
        name: body["name"].as_str().filter(|n| !n.is_empty()).map(str::to_owned).unwrap_or_else(|| file.serve_name.clone()),
        kind: body["kind"].as_str().and_then(crate::models::Kind::parse).filter(|_| file.format == "gguf").unwrap_or(file.kind),
        thinks: file.info.as_ref().is_some_and(|i| i.template_thinks),
        context_length: file.info.as_ref().and_then(|i| i.context_length),
        path: file.path,
    };
    match app.engines.load(&backend, spec, params) {
        Ok(()) => respond_json(&mut w, 202, &app.engines.snapshot()),
        Err(e) => respond_error(&mut w, 409, &e),
    }
}

/// A served name the engine's command line takes as one word: no `=`, `@`, separator or space.
fn served_name_is_plain(name: &str) -> bool {
    (1..=128).contains(&name.len()) && name.bytes().all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b)) && !name.starts_with('-')
}

fn export_markdown(app: &App, id: i64) -> Option<String> {
    let conversation = app.store.conversation(id).ok()??;
    let mut out = format!("# {}\n\n", conversation["title"].as_str().unwrap_or("Conversation"));
    for m in app.store.messages(id, None, 10_000).ok()? {
        out.push_str(&format!("## {}\n\n{}\n\n", if m["role"] == "user" { "You" } else { "Assistant" }, m["content"].as_str().unwrap_or("")));
    }
    Some(out)
}

/// The metrics stream: one `snapshot` on connect (with the recent series), then `tick` at 4 Hz,
/// `req` events at the moments a request changes phase, `engine` when the engine changes state and
/// `log` for each line the engine prints.
fn events(app: &App, w: TcpStream) -> io::Result<()> {
    let receiver = app.hub.subscribe();
    let mut sse = Sse::start(w)?;
    sse.event("snapshot", &app.hub.snapshot().to_string())?;
    sse.event("engine", &app.engines.snapshot().to_string())?;
    loop {
        match receiver.recv_timeout(Duration::from_secs(15)) {
            Ok(frame) => sse.raw(&frame)?,
            Err(RecvTimeoutError::Timeout) => sse.ping()?,
            Err(RecvTimeoutError::Disconnected) => return Ok(()),
        }
    }
}

/// One download's progress as Server-Sent Events: a `job` event whenever its state changes, the last one when it is done.
fn job_events(job: &crate::downloads::Job, w: TcpStream) -> io::Result<()> {
    let mut sse = Sse::start(w)?;
    let mut last = String::new();
    let mut quiet = 0;
    loop {
        let snapshot = job.snapshot();
        let text = snapshot.to_string();
        if text != last {
            sse.event("job", &text)?;
            last = text;
            quiet = 0;
        } else {
            quiet += 1;
            if quiet % 25 == 0 {
                sse.ping()?;
            }
        }
        if job.is_done() {
            return Ok(());
        }
        std::thread::sleep(Duration::from_millis(400));
    }
}

static REQUEST_COUNTER: AtomicU64 = AtomicU64::new(0);

const PASS_THROUGH: &[&str] = &["temperature", "top_p", "top_k", "max_tokens", "seed", "reasoning_effort", "repetition_penalty"];

fn derive_title(text: &str) -> String {
    let line = text.lines().find(|l| !l.trim().is_empty()).unwrap_or("New chat").trim();
    let mut title: String = line.chars().take(60).collect();
    if line.chars().count() > 60 {
        title.push('…');
    }
    title
}

/// Relays one chat turn: stores the user message, streams the engine's tokens to the browser as
/// `delta` events the moment they arrive, then stores the answer with the numbers measured on the way.
fn chat(app: &App, req: &Request, w: TcpStream) -> io::Result<()> {
    let mut w = w;
    let body = match req.json() {
        Ok(body) => body,
        Err(_) => return respond_error(&mut w, 400, "JSON body expected"),
    };
    let Some(content) = body["content"].as_str().map(str::trim).filter(|c| !c.is_empty()) else {
        return respond_error(&mut w, 400, "content is required");
    };
    let existing = match body["conversation_id"].as_i64() {
        Some(id) => match app.store.conversation(id) {
            Ok(Some(c)) => Some(c),
            Ok(None) => return respond_error(&mut w, 404, "no such conversation"),
            Err(e) => return respond_error(&mut w, 500, &e.to_string()),
        },
        None => None,
    };
    // Where the request goes is decided before anything is stored: a turn that cannot be answered is not recorded.
    let wanted = body["model"].as_str().map(str::to_owned).or_else(|| existing.as_ref().and_then(|c| c["model"].as_str().filter(|m| !m.is_empty()).map(str::to_owned)));
    let resolved = match wanted.as_deref() {
        Some(m) => app.engines.resolve_chat(Some(m)).or_else(|_| app.engines.resolve_chat(None)),
        None => app.engines.resolve_chat(None),
    };
    let (engine, model) = match resolved {
        Ok(r) => r,
        Err(e) => return respond_json(&mut w, 409, &json!({ "error": e.to_string(), "kind": "no_model" })),
    };
    let conversation_id = match &existing {
        Some(c) => c["id"].as_i64().unwrap_or(0),
        None => match app.store.create_conversation(&derive_title(content), &model) {
            Ok(id) => id,
            Err(e) => return respond_error(&mut w, 500, &e.to_string()),
        },
    };
    if let Err(e) = app.store.add_message(conversation_id, "user", content, "", "ok", None, None) {
        return respond_error(&mut w, 500, &e.to_string());
    }

    let mut messages = Vec::new();
    if let Some(system) = existing.as_ref().and_then(|c| c["system_prompt"].as_str()).filter(|s| !s.is_empty()) {
        messages.push(json!({ "role": "system", "content": system }));
    }
    for m in app.store.messages(conversation_id, None, HISTORY_LIMIT).unwrap_or_default() {
        if m["content"].as_str().is_some_and(|c| !c.is_empty()) {
            messages.push(json!({ "role": m["role"], "content": m["content"] }));
        }
    }
    let mut engine_body = json!({ "model": model, "messages": messages, "stream": true });
    for key in PASS_THROUGH {
        if !body["params"][key].is_null() {
            engine_body[key] = body["params"][key].clone();
        }
    }
    // Tools are offered only when the page asks for them; the answer then loops through the tools below.
    let tools_on = body["tools"].as_bool().unwrap_or(false);
    if tools_on {
        engine_body["tools"] = tools::definitions();
    }

    let started_at = now_ms();
    let request_id = format!("req_{:x}{:03x}", started_at, REQUEST_COUNTER.fetch_add(1, Ordering::Relaxed) & 0xfff);
    let mut sse = Sse::start(w)?;
    sse.event("meta", &json!({ "conversation_id": conversation_id, "request_id": request_id, "model": model }).to_string())?;

    // The starting context is the last exact size the engine reported for this conversation plus an
    // estimate for what was added since (about 3 characters per token); while the turn runs the
    // engine's `/v1/stats` entry for its request replaces it with the exact count.
    let history = app.store.messages(conversation_id, None, HISTORY_LIMIT).unwrap_or_default();
    let mut base = 0u64;
    let mut since_chars = 0usize;
    for m in history.iter().rev() {
        let text_len = m["content"].as_str().map_or(0, |c| c.chars().count());
        if let (Some(p), Some(o)) = (m["stats"]["prompt_tokens"].as_u64(), m["stats"]["output_tokens"].as_u64()) {
            base = p + o;
            break;
        }
        since_chars += text_len;
    }
    let title = existing.as_ref().and_then(|c| c["title"].as_str()).map_or_else(|| derive_title(content), str::to_owned);
    let mut active = app.hub.begin(Turn {
        conversation_id,
        title,
        request_id: request_id.clone(),
        base_context: base + (since_chars as u64).div_ceil(3),
    });
    let began = Instant::now();
    let (mut answer, mut thinking) = (String::new(), String::new());
    let mut first_at: Option<Instant> = None;
    let (mut chunks, mut usage_prompt, mut usage_out, mut usage_cached) = (0u64, None, None, None);
    let mut browser_gone = false;
    let (mut usage_done, mut round_out) = (0u64, 0u64);

    let mut tool_rounds = 0usize;
    let outcome = loop {
        let mut calls: Vec<(String, String, String)> = Vec::new();
        let round = engine.chat_stream(&engine_body, |chunk| {
            let delta = parse_delta(chunk);
            if let Some(request) = &delta.request {
                active.engine_request(request);
            }
            usage_prompt = delta.prompt_tokens.or(usage_prompt);
            if let Some(n) = delta.completion_tokens {
                // Each round reports its own output; the answer's total is their sum.
                usage_out = Some(usage_done + n);
                round_out = n;
            }
            usage_cached = delta.cached_tokens.or(usage_cached);
            calls.extend(delta.tool_calls.iter().cloned());
            if delta.content.is_empty() && delta.reasoning.is_empty() {
                return ControlFlow::Continue(());
            }
            first_at.get_or_insert_with(|| {
                let at = Instant::now();
                active.first_token(at.duration_since(began).as_secs_f64() * 1000.0);
                at
            });
            active.token();
            chunks += 1;
            for (kind, text) in [("reasoning", &delta.reasoning), ("content", &delta.content)] {
                if text.is_empty() {
                    continue;
                }
                if kind == "content" { answer.push_str(text) } else { thinking.push_str(text) }
                if sse.event("delta", &json!({ "kind": kind, "text": text }).to_string()).is_err() {
                    browser_gone = true; // dropping the engine socket is the cancel
                    return ControlFlow::Break(());
                }
            }
            ControlFlow::Continue(())
        });
        usage_done += round_out;
        round_out = 0;
        if !(tools_on && matches!(round, Ok(StreamEnd::Done)) && !calls.is_empty() && !browser_gone && tool_rounds < MAX_TOOL_ROUNDS) {
            break round;
        }
        tool_rounds += 1;
        // The model asked for tools: run them, show what came back, and ask again with the results.
        let call_json: Vec<Value> = calls.iter().map(|(id, name, args)| json!({ "id": id, "type": "function", "function": { "name": name, "arguments": args } })).collect();
        let mut turn = vec![json!({ "role": "assistant", "content": null, "tool_calls": call_json })];
        for (id, name, args) in &calls {
            let result = tools::run(name, args);
            let block = format!("\n```json\n// tool result: {name}\n{result}\n```\n");
            answer.push_str(&block);
            if sse.event("delta", &json!({ "kind": "content", "text": block }).to_string()).is_err() {
                browser_gone = true;
            }
            turn.push(json!({ "role": "tool", "tool_call_id": id, "name": name, "content": result }));
        }
        if browser_gone {
            break Ok(StreamEnd::Cancelled);
        }
        if let Some(list) = engine_body["messages"].as_array_mut() {
            list.extend(turn);
        }
    };

    let total_ms = began.elapsed().as_secs_f64() * 1000.0;
    let ttft_ms = first_at.map(|at| at.duration_since(began).as_secs_f64() * 1000.0).unwrap_or(0.0);
    let decode_ms = first_at.map(|at| at.elapsed().as_secs_f64() * 1000.0).unwrap_or(0.0);
    let output_tokens = usage_out.unwrap_or(chunks);
    let stats = Stats { prompt_tokens: usage_prompt.unwrap_or(0), output_tokens, ttft_ms, decode_ms };
    let (status, error) = match &outcome {
        Ok(StreamEnd::Done) => ("ok", None),
        Ok(StreamEnd::Cancelled) => ("cancelled", None),
        Err(e) => ("error", Some(e.to_string())),
    };
    let stats_json = json!({ "decode_tps": stats.decode_tps(), "prefill_tps": stats.prefill_tps(), "ttft_ms": ttft_ms, "decode_ms": decode_ms, "total_ms": total_ms,
        "output_tokens": output_tokens, "prompt_tokens": usage_prompt, "cached_tokens": usage_cached });

    let mut message_id = None;
    let mut artifacts_found = Vec::new();
    if !answer.is_empty() || !thinking.is_empty() {
        message_id = app.store.add_message(conversation_id, "assistant", &answer, &thinking, status, Some(&request_id), Some(&stats_json)).ok();
        if let Some(mid) = message_id.filter(|_| status == "ok") {
            for found in artifacts::extract(&answer) {
                if let Ok(a) = app.store.add_artifact(conversation_id, mid, found.kind, &found.content) {
                    artifacts_found.push(a);
                }
            }
        }
    }
    let _ = app.store.record_request(&RequestRecord {
        id: &request_id,
        started_at,
        conversation_id,
        model: &model,
        status,
        ttft_ms,
        decode_ms,
        total_ms,
        prompt_tokens: stats.prompt_tokens,
        cached_tokens: usage_cached,
        output_tokens,
        input_json: &engine_body.to_string(),
        output_text: &answer,
        error: error.as_deref(),
    });
    match &outcome {
        Ok(StreamEnd::Done) => active.finish(&stats),
        Err(e) => {
            app.hub.note_error(&e.to_string());
            drop(active);
        }
        Ok(StreamEnd::Cancelled) => drop(active),
    }
    if browser_gone {
        return Ok(());
    }
    match outcome {
        Err(EngineError::Connect(m)) => sse.event("error", &json!({ "kind": "engine_unreachable", "message": m }).to_string()),
        Err(EngineError::Status(code, m)) => sse.event("error", &json!({ "kind": "engine_refused", "status": code, "message": m }).to_string()),
        Err(EngineError::Stream(m)) => sse.event("error", &json!({ "kind": "stream", "message": m }).to_string()),
        Ok(_) => sse.event("done", &json!({ "message_id": message_id, "request_id": request_id, "status": status, "stats": stats_json, "artifacts": artifacts_found }).to_string()),
    }
}

#[cfg(test)]
mod random_tests {
    use super::{random_hex, system_random};

    /// **A key is the system generator's bytes, on every system this builds for.**
    ///
    /// **Mutations (run):** a body that answers `Ok` without writing: the buffer stays zero and
    /// both draws are equal. A body that writes a constant: the two draws are equal.
    #[test]
    fn a_key_is_drawn_from_the_system_generator() {
        let mut buffer = [0_u8; 4096];
        system_random(&mut buffer).expect("the system generator");
        assert!(buffer.iter().any(|&byte| byte != 0), "the generator wrote the buffer");
        let (first, second) = (random_hex(32), random_hex(32));
        assert_eq!(first.len(), 64);
        assert!(first.bytes().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c)), "{first}");
        assert_ne!(first, second, "two draws differ");
    }
}
