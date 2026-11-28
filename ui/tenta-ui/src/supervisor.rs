// =============================================================================
// File: supervisor.rs
// Description: Starts, reloads and stops `tenta serve` processes, so the UI can load models.
// Example: supervisor.load("apple-gpu", spec, LaunchParams::default())?;
// =============================================================================

//! TentaForge loads its models when the process starts and has no load/unload call, and it must
//! stay that way: the engine is independent of this UI. Loading a model from the UI therefore means
//! supervising the engine's own command line: build `tenta … serve …`, start it, read what it prints
//! (the same lines an operator reads), mark the model ready when the engine says so, and stop it by
//! signal. One process per backend ("slot"); changing a slot's models restarts that slot.
//!
//! The figures a model card shows (bytes on the card, KV pool, tiers, the drafter, the composition)
//! come from one source in both modes: the engine's `GET /v1/stats`, which answers the values its
//! start-up lines were printed from. What the supervisor reads from the engine's output is only what
//! no report carries: readiness, the credential it mints, refusals and the log. Nothing is invented
//! where the engine is silent.

use std::collections::{HashMap, VecDeque};
use std::io::{BufRead, BufReader};
use std::net::TcpListener;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use serde_json::{Value, json};

use crate::engine::EngineClient;
use crate::metrics::Hub;
use crate::models::Kind;

const LOG_LINES: usize = 600;
/// The backends this build can start, per platform: the Apple GPU only on macOS, AMD elsewhere.
#[cfg(target_os = "macos")]
pub const BACKENDS: &[&str] = &["apple-gpu", "cpu"];
#[cfg(not(target_os = "macos"))]
pub const BACKENDS: &[&str] = &["amd", "cpu"];

#[derive(Debug, Clone)]
pub struct ModelSpec {
    pub name: String,
    pub path: PathBuf,
    pub kind: Kind,
    /// The model separates reasoning from its answer (`<think>` in its chat template).
    pub thinks: bool,
    pub context_length: Option<u64>,
}

#[derive(Debug, Clone, Default)]
pub struct LaunchParams {
    // No seat count: `tenta serve` derives how many requests it holds in flight from memory and
    // refuses `--seats` (TF-P02-026); the stats route reports the derived count.
    pub positions: Option<u32>,
    pub max_output_tokens: Option<u32>,
    /// `auto | exact | fp8`
    pub precision: Option<String>,
    /// `f16 | fp8`
    pub kv_cache: Option<String>,
    /// AMD cards, e.g. `0,1`
    pub devices: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum State {
    Starting,
    Ready,
    Stopping,
    Stopped,
    Failed,
}

impl State {
    fn as_str(self) -> &'static str {
        match self {
            State::Starting => "starting",
            State::Ready => "ready",
            State::Stopping => "stopping",
            State::Stopped => "stopped",
            State::Failed => "failed",
        }
    }
}

/// What the engine's output says of one model: only whether it is ready. Its figures are its
/// `/v1/stats` entry's ([`stats_figures`]).
#[derive(Debug, Clone, Default)]
struct Loaded {
    ready: bool,
}

/// **The figures the UI shows for one served model, read from its `/v1/stats` entry alone**: the
/// window, slots and pool, and what the engine's start-up lines said (`start`: placement, drafter,
/// composition). Both the supervised and the attached slot are built with this, so the two modes
/// render the same figures from the same report. A figure the report does not carry is `null`,
/// never zero: before the first report lists the model, `figures` is `"loading"` and every figure is
/// unknown; once it does, `figures` is `"reported"`.
pub fn stats_figures(model: &Value) -> Value {
    let placement = &model["start"]["placement"];
    let bytes = |key: &str| placement[key].as_u64();
    let window = model["kv"]["window_tokens"].as_u64();
    json!({ "figures": if model.is_object() { "reported" } else { "loading" },
            "context_window": window, "served_window": window, "seats": model["seats"]["total"], "kv_blocks": model["kv"]["blocks_total"],
            "weights": bytes("weights"), "weights_on_card": bytes("weights_on_card"), "weights_in_host": bytes("weights_in_host"),
            "weights_on_disk": bytes("weights_on_disk"), "cache_bytes": bytes("cache_bytes"), "cache_on_card": bytes("cache_on_card"), "on_card_total": bytes("on_card_total"),
            "placement_reported": placement.is_object(), "drafter": model["start"]["drafter"], "drafter_attached": model["drafter_attached"],
            "composition": model["start"]["composition"] })
}

/// The `/v1/stats` entry of the model called `name`, if the report lists it.
fn stats_entry<'a>(stats: Option<&'a Value>, name: &str) -> Option<&'a Value> {
    stats?["models"].as_array()?.iter().find(|m| m["name"] == name)
}

/// `base` with every field of `figures` written over it.
fn with_figures(mut base: Value, figures: Value) -> Value {
    if let (Some(base), Value::Object(figures)) = (base.as_object_mut(), figures) {
        base.extend(figures);
    }
    base
}

struct Proc {
    pid: u32,
    exited: Arc<AtomicBool>,
}

struct Slot {
    epoch: u64,
    state: State,
    specs: Vec<ModelSpec>,
    params: LaunchParams,
    address: String,
    credential: Option<String>,
    listening: bool,
    loaded: HashMap<String, Loaded>,
    /// The engine's newest `/v1/stats`: the only source of the models' figures.
    stats: Option<Value>,
    precision: Option<String>,
    log: VecDeque<String>,
    error: Option<String>,
    last_tenta_error: Option<String>,
    args: Vec<String>,
    proc: Option<Proc>,
    stopping: bool,
    started: Option<Instant>,
    cpu_percent: Option<f64>,
    rss_mb: Option<f64>,
}

impl Slot {
    fn fresh() -> Self {
        Slot {
            epoch: 0, state: State::Stopped, specs: vec![], params: LaunchParams::default(), address: String::new(), credential: None, listening: false,
            loaded: HashMap::new(), stats: None, precision: None, log: VecDeque::new(), error: None, last_tenta_error: None, args: vec![], proc: None, stopping: false,
            started: None, cpu_percent: None, rss_mb: None,
        }
    }
}

#[derive(Debug, Clone, Default)]
struct Device {
    available: bool,
    total: u64,
    free: u64,
    note: String,
}

pub struct Supervisor {
    tenta_bin: Option<PathBuf>,
    hub: Arc<Hub>,
    slots: Mutex<HashMap<String, Slot>>,
    devices: Mutex<HashMap<String, Device>>,
    external: Option<EngineClient>,
    generation: AtomicU64,
    /// Backends whose engine answered 404 to `/v1/stats` (built before the route existed).
    no_stats: Mutex<std::collections::HashSet<String>>,
    /// Models the attached (external) engine was started with, as `(name, path)`: the engine itself
    /// does not say where its files are.
    attached: Mutex<Vec<(String, PathBuf)>>,
    /// The attached engine's newest `/v1/stats`, or `None` while it cannot be reached.
    external_stats: Mutex<Option<Value>>,
    /// The attached engine's process, found by the socket it listens on (Linux, a local engine):
    /// its pid and the newest CPU and resident-memory sample.
    attached_proc: Mutex<Option<ProcSample>>,
    started: Instant,
}

/// One process's pid and its newest CPU (percent) and resident memory (MiB) sample.
#[derive(Debug, Clone, Copy, Default)]
struct ProcSample {
    pid: u32,
    cpu_percent: Option<f64>,
    rss_mb: Option<f64>,
}

/// `(cpu %, rss MiB)` of `pid` from `ps`, `None` once the process is gone.
fn sample_process(pid: u32) -> Option<(Option<f64>, Option<f64>)> {
    let stat = run("ps", &["-o", "%cpu=,rss=", "-p", &pid.to_string()])?;
    let mut parts = stat.split_whitespace();
    let (cpu, rss) = (parts.next().and_then(|v| v.parse::<f64>().ok()), parts.next().and_then(|v| v.parse::<f64>().ok()));
    Some((cpu, rss.map(|kb| kb / 1024.0)))
}

/// **The pid of the local process listening on `address`'s TCP port** (Linux): the socket inodes in
/// LISTEN state on that port from `/proc/net/tcp` and `tcp6`, then the process whose open files
/// hold one. `None` for an engine on another host, another user's process, or another platform:
/// the page then says the attached engine reports no process.
pub fn pid_listening_on(address: &str) -> Option<u32> {
    if !cfg!(target_os = "linux") {
        return None;
    }
    let (host, port) = address.rsplit_once(':')?;
    let port: u16 = port.parse().ok()?;
    let host = host.trim_matches(['[', ']']);
    if !["127.0.0.1", "localhost", "::1", "0.0.0.0", "::"].contains(&host) && !host.starts_with("127.") {
        return None;
    }
    let mut inodes = Vec::new();
    for table in ["/proc/net/tcp", "/proc/net/tcp6"] {
        for line in std::fs::read_to_string(table).unwrap_or_default().lines().skip(1) {
            let f: Vec<&str> = line.split_whitespace().collect();
            let local_port = f.get(1).and_then(|a| a.rsplit_once(':')).and_then(|(_, p)| u16::from_str_radix(p, 16).ok());
            if f.len() > 9 && f[3] == "0A" && local_port == Some(port) {
                inodes.push(format!("socket:[{}]", f[9]));
            }
        }
    }
    if inodes.is_empty() {
        return None;
    }
    for entry in std::fs::read_dir("/proc").ok()?.flatten() {
        let Ok(pid) = entry.file_name().to_string_lossy().parse::<u32>() else { continue };
        let Ok(fds) = std::fs::read_dir(entry.path().join("fd")) else { continue };
        for fd in fds.flatten() {
            if std::fs::read_link(fd.path()).is_ok_and(|target| inodes.iter().any(|i| target.as_os_str() == i.as_str())) {
                return Some(pid);
            }
        }
    }
    None
}

/// Why a chat request cannot be sent anywhere yet, in words for the person who pressed Send.
#[derive(Debug)]
pub enum Unavailable {
    NoModel,
    Loading(String),
    Failed(String),
    Unknown(String),
}

impl std::fmt::Display for Unavailable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Unavailable::NoModel => write!(f, "No chat model is loaded. Open Models and load one."),
            Unavailable::Loading(m) => write!(f, "Model {m} is still loading."),
            Unavailable::Failed(m) => write!(f, "The engine for {m} failed to start. Open Models for the details."),
            Unavailable::Unknown(m) => write!(f, "Model {m} is not loaded."),
        }
    }
}

fn fields(line: &str) -> HashMap<&str, &str> {
    line.split_whitespace().filter_map(|t| t.split_once('=')).collect()
}

fn num(map: &HashMap<&str, &str>, key: &str) -> u64 {
    map.get(key).and_then(|v| v.parse().ok()).unwrap_or(0)
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

fn free_port() -> std::io::Result<u16> {
    Ok(TcpListener::bind("127.0.0.1:0")?.local_addr()?.port())
}

fn run(program: &str, args: &[&str]) -> Option<String> {
    let out = Command::new(program).args(args).stdin(Stdio::null()).output().ok()?;
    out.status.success().then(|| String::from_utf8_lossy(&out.stdout).into_owned())
}

fn wait_for(flag: &AtomicBool, limit: Duration) -> bool {
    let end = Instant::now() + limit;
    while Instant::now() < end {
        if flag.load(Ordering::Acquire) {
            return true;
        }
        std::thread::sleep(Duration::from_millis(40));
    }
    flag.load(Ordering::Acquire)
}

/// SIGTERM first, so the engine can release the card; SIGKILL only if it does not leave.
fn terminate(proc: &Proc) {
    let pid = proc.pid.to_string();
    run("kill", &["-TERM", &pid]);
    if !wait_for(&proc.exited, Duration::from_secs(10)) {
        run("kill", &["-KILL", &pid]);
        wait_for(&proc.exited, Duration::from_secs(3));
    }
}

impl Supervisor {
    pub fn new(tenta_bin: Option<PathBuf>, hub: Arc<Hub>, external: Option<EngineClient>) -> Arc<Self> {
        Arc::new(Self { tenta_bin, hub, slots: Mutex::new(HashMap::new()), devices: Mutex::new(HashMap::new()), external, generation: AtomicU64::new(0), no_stats: Mutex::new(Default::default()), attached: Mutex::new(Vec::new()), external_stats: Mutex::new(None), attached_proc: Mutex::new(None), started: Instant::now() })
    }

    /// Tells the supervisor which models the attached engine serves (`NAME=PATH` from the launcher).
    pub fn set_attached(&self, models: Vec<(String, PathBuf)>) {
        *lock(&self.attached) = models;
    }

    /// The engine binary this UI starts engines with (and downloads models with), when it has one.
    pub fn tenta_bin(&self) -> Option<&std::path::Path> {
        self.tenta_bin.as_deref()
    }

    pub fn is_managed(&self) -> bool {
        self.tenta_bin.is_some()
    }

    pub fn external(&self) -> Option<&EngineClient> {
        self.external.as_ref()
    }

    /// Probes every backend once (`tenta placement --backend X`): is it usable here, and how much memory does it have.
    pub fn refresh_devices(self: &Arc<Self>) {
        let Some(bin) = self.tenta_bin.clone() else { return };
        let this = Arc::clone(self);
        std::thread::Builder::new()
            .name("ui-devices".into())
            .spawn(move || {
                for backend in BACKENDS {
                    let out = Command::new(&bin).args(["placement", "--backend", backend]).stdin(Stdio::null()).output();
                    let device = match out {
                        Ok(o) if o.status.success() => {
                            let text = String::from_utf8_lossy(&o.stdout).into_owned();
                            let f = fields(text.lines().find(|l| l.contains("probe=device")).unwrap_or(""));
                            Device { available: true, total: num(&f, "device_total"), free: num(&f, "device_free"), note: String::new() }
                        }
                        Ok(o) => Device { available: false, note: String::from_utf8_lossy(&o.stderr).lines().next().unwrap_or("not available").chars().take(160).collect(), ..Default::default() },
                        Err(e) => Device { available: false, note: e.to_string(), ..Default::default() },
                    };
                    lock(&this.devices).insert((*backend).to_owned(), device);
                }
                this.publish();
            })
            .ok();
    }

    /// Reads one supervised engine's `/v1/stats` into its slot, publishing when its models' figures
    /// changed; answers the report's models, each named with its backend. `None` when the engine did
    /// not answer (or has no route, which is remembered and never asked again).
    fn poll_slot(&self, backend: &str) -> Option<Vec<Value>> {
        if lock(&self.no_stats).contains(backend) {
            return None;
        }
        let client = lock(&self.slots).get(backend).filter(|s| s.state == State::Ready && s.credential.is_some()).map(|s| EngineClient::new(s.address.clone(), s.credential.clone()))?;
        match client.stats() {
            Ok(v) => {
                let models = v["models"].as_array().cloned().unwrap_or_default().into_iter().map(|mut m| { m["backend"] = json!(backend); m }).collect();
                let changed = match lock(&self.slots).get_mut(backend) {
                    Some(slot) => {
                        let changed = slot.stats.as_ref().map(|s| s["models"].to_string()) != Some(v["models"].to_string());
                        slot.stats = Some(v);
                        changed
                    }
                    None => false,
                };
                if changed {
                    self.publish();
                }
                Some(models)
            }
            Err(crate::engine::EngineError::Status(404, _)) => {
                lock(&self.no_stats).insert(backend.to_owned());
                None
            }
            Err(_) => None,
        }
    }

    /// **A slot that has just turned ready is asked for its figures at once**, on its own thread, so
    /// the page does not wait for the poller's next round to learn the weights and the drafter; it
    /// asks again until the first answer arrives (an engine still warming up may not answer yet).
    fn poll_now(self: &Arc<Self>, backend: &str) {
        let this = Arc::clone(self);
        let backend = backend.to_owned();
        std::thread::Builder::new()
            .name("ui-stats-ready".into())
            .spawn(move || {
                for _ in 0..40 {
                    let ready = lock(&this.slots).get(&backend).is_some_and(|s| s.state == State::Ready);
                    if !ready || lock(&this.slots).get(&backend).is_some_and(|s| s.stats.is_some()) || this.poll_slot(&backend).is_some() {
                        return;
                    }
                    std::thread::sleep(Duration::from_millis(100));
                }
            })
            .ok();
    }

    /// Polls each ready engine's `/v1/stats` four times a second and hands the newest to the metrics
    /// hub. An engine without the route (404) is left alone.
    fn spawn_stats_poller(self: &Arc<Self>) {
        let this = Arc::clone(self);
        std::thread::Builder::new()
            .name("ui-engine-stats".into())
            .spawn(move || loop {
                std::thread::sleep(Duration::from_millis(250));
                let targets: Vec<String> = lock(&this.slots).iter().filter(|(_, s)| s.state == State::Ready && s.credential.is_some()).map(|(b, _)| b.clone()).collect();
                let mut models: Vec<Value> = Vec::new();
                for backend in targets {
                    models.extend(this.poll_slot(&backend).unwrap_or_default());
                }
                if let Some(external) = this.external.as_ref().filter(|_| this.tenta_bin.is_none()) {
                    let fresh = external.stats().ok();
                    let key = |v: &Option<Value>| v.as_ref().map(|s| s["models"].to_string());
                    let changed = key(&fresh) != key(&lock(&this.external_stats));
                    if let Some(stats) = &fresh {
                        models.extend(stats["models"].as_array().cloned().unwrap_or_default().into_iter().map(|mut m| { m["backend"] = json!("attached"); m }));
                    }
                    *lock(&this.external_stats) = fresh;
                    if changed {
                        this.publish();
                    }
                }
                this.hub.set_engine_stats((!models.is_empty()).then(|| json!({ "models": models })));
            })
            .ok();
    }

    /// Background sampling of the engine processes' CPU and memory.
    pub fn spawn_background(self: &Arc<Self>) {
        self.spawn_stats_poller();
        let this = Arc::clone(self);
        std::thread::Builder::new()
            .name("ui-procstat".into())
            .spawn(move || loop {
                std::thread::sleep(Duration::from_secs(2));
                let pids: Vec<(String, u32)> = lock(&this.slots).iter().filter_map(|(b, s)| s.proc.as_ref().map(|p| (b.clone(), p.pid))).collect();
                for (backend, pid) in pids {
                    let (cpu, rss) = sample_process(pid).unwrap_or_default();
                    if let Some(slot) = lock(&this.slots).get_mut(&backend) {
                        slot.cpu_percent = cpu;
                        slot.rss_mb = rss;
                    }
                }
                // The attached engine: found by its listening socket, found again if it restarts.
                if let Some(external) = this.external.as_ref().filter(|_| this.tenta_bin.is_none()) {
                    let known = lock(&this.attached_proc).map(|p| p.pid);
                    let sample = known.and_then(|pid| sample_process(pid).map(|s| (pid, s))).or_else(|| {
                        let pid = pid_listening_on(&external.address)?;
                        Some((pid, sample_process(pid)?))
                    });
                    *lock(&this.attached_proc) = sample.map(|(pid, (cpu_percent, rss_mb))| ProcSample { pid, cpu_percent, rss_mb });
                }
            })
            .ok();
    }

    fn default_params(spec: &ModelSpec, given: &LaunchParams) -> LaunchParams {
        let mut p = given.clone();
        let ctx = spec.context_length.unwrap_or(8192);
        p.positions.get_or_insert(match spec.kind {
            Kind::Chat => ctx.min(32768) as u32,
            _ => ctx.min(8192) as u32,
        });
        p
    }

    /// Adds `spec` to the backend's slot and (re)starts the slot's engine process.
    pub fn load(self: &Arc<Self>, backend: &str, spec: ModelSpec, params: LaunchParams) -> Result<(), String> {
        if self.tenta_bin.is_none() {
            return Err("No engine binary is configured. Start the UI with --tenta-bin PATH (or set TENTA_BIN).".into());
        }
        if !BACKENDS.contains(&backend) {
            return Err(format!("Unknown backend {backend}."));
        }
        if let Some(d) = lock(&self.devices).get(backend)
            && !d.available {
                return Err(format!("Backend {backend} is not available on this machine: {}", d.note));
            }
        if !spec.path.is_file() {
            return Err(format!("{} is not a file.", spec.path.display()));
        }
        if spec.path.extension().is_some_and(|e| e.eq_ignore_ascii_case("onnx")) && backend != "cpu" {
            return Err("ONNX models run on the cpu backend.".into());
        }
        let mut specs: Vec<ModelSpec> = lock(&self.slots).get(backend).map(|s| s.specs.clone()).unwrap_or_default();
        specs.retain(|s| s.name != spec.name);
        if let Some(other) = specs.iter().find(|s| s.kind.profile() != spec.kind.profile()) {
            return Err(format!(
                "{} ({}) and {} ({}) are framed differently, and the engine sets that per process, so they cannot share the {backend} backend. Unload one first, or load it on another backend (encoders fit the cpu backend).",
                spec.name, spec.kind.as_str(), other.name, other.kind.as_str()
            ));
        }
        let params = Self::default_params(&spec, &params);
        specs.push(spec);
        self.start_slot(backend, specs, params);
        Ok(())
    }

    pub fn unload(self: &Arc<Self>, name: &str) -> Result<(), String> {
        let (backend, remaining, params) = {
            let slots = lock(&self.slots);
            let (backend, slot) = slots.iter().find(|(_, s)| s.specs.iter().any(|m| m.name == name)).ok_or_else(|| format!("{name} is not loaded."))?;
            let remaining: Vec<ModelSpec> = slot.specs.iter().filter(|m| m.name != name).cloned().collect();
            (backend.clone(), remaining, slot.params.clone())
        };
        if remaining.is_empty() {
            self.stop(&backend)
        } else {
            self.start_slot(&backend, remaining, params);
            Ok(())
        }
    }

    pub fn stop(self: &Arc<Self>, backend: &str) -> Result<(), String> {
        let proc = {
            let mut slots = lock(&self.slots);
            let slot = slots.get_mut(backend).ok_or_else(|| format!("Nothing runs on {backend}."))?;
            slot.epoch = self.generation.fetch_add(1, Ordering::AcqRel) + 1;
            slot.stopping = true;
            slot.state = if slot.proc.is_some() { State::Stopping } else { State::Stopped };
            slot.specs.clear();
            slot.loaded.clear();
            slot.stats = None;
            slot.credential = None;
            slot.proc.take()
        };
        self.publish();
        if let Some(proc) = proc {
            let this = Arc::clone(self);
            let backend = backend.to_owned();
            std::thread::Builder::new()
                .name("ui-stop".into())
                .spawn(move || {
                    terminate(&proc);
                    if let Some(slot) = lock(&this.slots).get_mut(&backend)
                        && slot.proc.is_none() && slot.state == State::Stopping {
                            slot.state = State::Stopped;
                        }
                    this.publish();
                })
                .map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    pub fn shutdown(&self) {
        let procs: Vec<Proc> = lock(&self.slots).values_mut().filter_map(|s| s.proc.take()).collect();
        for proc in &procs {
            run("kill", &["-TERM", &proc.pid.to_string()]);
        }
        for proc in &procs {
            if !wait_for(&proc.exited, Duration::from_secs(8)) {
                run("kill", &["-KILL", &proc.pid.to_string()]);
            }
        }
    }

    fn build_args(&self, backend: &str, specs: &[ModelSpec], params: &LaunchParams, bind: &str) -> Vec<String> {
        let mut a: Vec<String> = Vec::new();
        for s in specs {
            a.push("--model".into());
            a.push(format!("{}={}", s.name, s.path.display()));
        }
        a.push("serve".into());
        a.extend(["--backend".into(), backend.into(), "--bind".into(), bind.into()]);
        if let Some(n) = params.positions {
            a.extend(["--positions".into(), n.to_string()]);
        }
        if let Some(n) = params.max_output_tokens {
            a.extend(["--max-output-tokens".into(), n.to_string()]);
        }
        match specs.first().map(|s| s.kind.profile()) {
            Some("chat") => {
                a.extend(["--framing".into(), "none-added".into(), "--chat-template".into(), "as-model-declares".into()]);
                if specs.iter().all(|s| s.thinks) {
                    a.extend(["--reasoning".into(), "<think>,</think>".into()]);
                }
            }
            Some("encoder") => a.extend(["--framing".into(), "as-model-declares".into(), "--chat-template".into(), "none".into()]),
            _ => {}
        }
        if let Some(p) = &params.precision {
            a.extend(["--precision".into(), p.clone()]);
        }
        if let Some(k) = &params.kv_cache {
            a.extend(["--kv-cache".into(), k.clone()]);
        }
        if let Some(d) = &params.devices {
            a.extend(["--devices".into(), d.clone()]);
        }
        a
    }

    fn start_slot(self: &Arc<Self>, backend: &str, specs: Vec<ModelSpec>, params: LaunchParams) {
        lock(&self.no_stats).remove(backend);
        let epoch = self.generation.fetch_add(1, Ordering::AcqRel) + 1;
        let old = {
            let mut slots = lock(&self.slots);
            let slot = slots.entry(backend.to_owned()).or_insert_with(Slot::fresh);
            let old = slot.proc.take();
            slot.epoch = epoch;
            slot.state = State::Starting;
            slot.stopping = false;
            slot.specs = specs.clone();
            slot.params = params.clone();
            slot.credential = None;
            slot.listening = false;
            slot.loaded = specs.iter().map(|s| (s.name.clone(), Loaded::default())).collect();
            slot.stats = None;
            slot.precision = None;
            slot.error = None;
            slot.last_tenta_error = None;
            slot.started = Some(Instant::now());
            slot.cpu_percent = None;
            slot.rss_mb = None;
            old
        };
        self.publish();
        let this = Arc::clone(self);
        let backend = backend.to_owned();
        std::thread::Builder::new()
            .name("ui-launch".into())
            .spawn(move || {
                if let Some(old) = old {
                    terminate(&old);
                }
                if let Err(e) = this.spawn_child(&backend, epoch, &specs, &params) {
                    this.fail(&backend, epoch, e);
                }
            })
            .ok();
    }

    fn fail(self: &Arc<Self>, backend: &str, epoch: u64, error: String) {
        if let Some(slot) = lock(&self.slots).get_mut(backend)
            && slot.epoch == epoch {
                slot.state = State::Failed;
                slot.error = Some(error);
            }
        self.publish();
    }

    fn spawn_child(self: &Arc<Self>, backend: &str, epoch: u64, specs: &[ModelSpec], params: &LaunchParams) -> Result<(), String> {
        let bin = self.tenta_bin.clone().ok_or("no engine binary")?;
        let port = free_port().map_err(|e| format!("cannot pick a port: {e}"))?;
        let bind = format!("127.0.0.1:{port}");
        let args = self.build_args(backend, specs, params, &bind);
        {
            let mut slots = lock(&self.slots);
            let Some(slot) = slots.get_mut(backend).filter(|s| s.epoch == epoch) else { return Ok(()) };
            slot.address = bind.clone();
            slot.args = std::iter::once(bin.display().to_string()).chain(args.iter().cloned()).collect();
            slot.log.push_back(format!("$ {}", slot.args.join(" ")));
        }
        let mut child = Command::new(&bin)
            .args(&args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("cannot start {}: {e}", bin.display()))?;
        let exited = Arc::new(AtomicBool::new(false));
        let pid = child.id();
        {
            let mut slots = lock(&self.slots);
            match slots.get_mut(backend).filter(|s| s.epoch == epoch) {
                Some(slot) => slot.proc = Some(Proc { pid, exited: Arc::clone(&exited) }),
                None => {
                    // Superseded while starting: this process is nobody's.
                    drop(slots);
                    child.kill().ok();
                    child.wait().ok();
                    return Ok(());
                }
            }
        }
        let mut readers = Vec::new();
        for (stream, is_err) in [(child.stdout.take().map(|s| Box::new(s) as Box<dyn std::io::Read + Send>), false), (child.stderr.take().map(|s| Box::new(s) as Box<dyn std::io::Read + Send>), true)] {
            let Some(stream) = stream else { continue };
            let (this, backend) = (Arc::clone(self), backend.to_owned());
            readers.push(std::thread::spawn(move || {
                for line in BufReader::new(stream).lines().map_while(Result::ok) {
                    this.on_line(&backend, epoch, &line, is_err);
                }
            }));
        }
        let (this, backend) = (Arc::clone(self), backend.to_owned());
        std::thread::Builder::new()
            .name("ui-engine-wait".into())
            .spawn(move || {
                let status = child.wait();
                for r in readers {
                    r.join().ok();
                }
                exited.store(true, Ordering::Release);
                this.on_exit(&backend, epoch, status.map(|s| s.to_string()).unwrap_or_else(|e| e.to_string()));
            })
            .map_err(|e| e.to_string())?;
        Ok(())
    }

    fn on_exit(self: &Arc<Self>, backend: &str, epoch: u64, status: String) {
        if let Some(slot) = lock(&self.slots).get_mut(backend)
            && slot.epoch == epoch {
                slot.proc = None;
                slot.credential = None;
                if slot.stopping {
                    slot.state = State::Stopped;
                } else {
                    slot.state = State::Failed;
                    slot.error = Some(slot.last_tenta_error.clone().unwrap_or_else(|| format!("The engine exited ({status}).")));
                }
            }
        self.publish();
    }

    fn on_line(self: &Arc<Self>, backend: &str, epoch: u64, line: &str, is_err: bool) {
        let (mut changed, mut became_ready) = (false, false);
        // The engine's bearer is read from the line below and never stored or published with it.
        let shown = redact_credential(line);
        {
            let mut slots = lock(&self.slots);
            let Some(slot) = slots.get_mut(backend).filter(|s| s.epoch == epoch) else { return };
            slot.log.push_back(if is_err { format!("! {shown}") } else { shown.clone() });
            while slot.log.len() > LOG_LINES {
                slot.log.pop_front();
            }
            if let Some(rest) = line.strip_prefix("tenta: ") {
                slot.last_tenta_error = Some(rest.to_owned());
            } else if let Some(rest) = line.strip_prefix("tenta ") {
                // Readiness, the credential and the precision words only: every figure is read
                // from `/v1/stats` (`stats_figures`), never from these lines.
                let f = fields(rest);
                let kind = rest.split_whitespace().next().unwrap_or("");
                if kind == "serve" && f.contains_key("credential") {
                    slot.credential = f.get("credential").map(|c| (*c).to_owned());
                    changed = true;
                } else if kind == "serve" && f.contains_key("address") {
                    slot.listening = true;
                } else if kind == "serve" && f.contains_key("model_name") {
                    if let Some(m) = slot.loaded.get_mut(f["model_name"]) {
                        m.ready = true;
                    }
                    changed = true;
                } else if kind == "precision_effective" {
                    slot.precision = Some(format!("prompt {} · decode {} · kv {}", f.get("effective_prompt").unwrap_or(&"?"), f.get("effective_decode").unwrap_or(&"?"), f.get("effective_kv_cache").unwrap_or(&"?")));
                }
            }
            if slot.state == State::Starting && slot.listening && slot.credential.is_some() && slot.loaded.values().all(|m| m.ready) {
                slot.state = State::Ready;
                became_ready = true;
                changed = true;
            }
        }
        if changed {
            self.publish();
        }
        if became_ready {
            self.poll_now(backend);
        }
        self.hub.publish("log", &json!({ "backend": backend, "line": shown, "stderr": is_err }));
    }

    /// Where a chat request for `model` goes, or why it cannot go anywhere yet.
    pub fn resolve_chat(&self, model: Option<&str>) -> Result<(EngineClient, String), Unavailable> {
        let slots = lock(&self.slots);
        let mut loading = None;
        for slot in slots.values() {
            for spec in slot.specs.iter().filter(|s| s.kind == Kind::Chat) {
                if model.is_some_and(|m| m != spec.name) {
                    continue;
                }
                match (slot.state, &slot.credential) {
                    (State::Ready, Some(token)) => return Ok((EngineClient::new(slot.address.clone(), Some(token.clone())), spec.name.clone())),
                    (State::Failed, _) => loading = Some(Unavailable::Failed(spec.name.clone())),
                    _ if loading.is_none() => loading = Some(Unavailable::Loading(spec.name.clone())),
                    _ => {}
                }
            }
        }
        if let Some(e) = loading {
            return Err(e);
        }
        if let Some(external) = &self.external {
            // An engine that started with models names them in its stats; the request must name one.
            let stats = lock(&self.external_stats);
            let served: Vec<&Value> = stats.as_ref().and_then(|s| s["models"].as_array()).map(|a| a.iter().filter(|m| m["kv"].is_object()).collect()).unwrap_or_default();
            let name = model.filter(|m| served.iter().any(|s| s["name"] == *m)).map(str::to_owned).or_else(|| served.first().and_then(|s| s["name"].as_str().map(str::to_owned)));
            return Ok((external.clone(), name.or_else(|| model.map(str::to_owned)).unwrap_or_else(|| "default".to_owned())));
        }
        Err(match model {
            Some(m) => Unavailable::Unknown(m.to_owned()),
            None => Unavailable::NoModel,
        })
    }

    pub fn log(&self, backend: &str, n: usize) -> Vec<String> {
        lock(&self.slots).get(backend).map(|s| s.log.iter().rev().take(n).rev().cloned().collect()).unwrap_or_default()
    }

    pub fn loaded_names(&self) -> Vec<String> {
        lock(&self.slots).values().flat_map(|s| s.specs.iter().map(|m| m.name.clone())).collect()
    }

    pub fn snapshot(&self) -> Value {
        let slots = lock(&self.slots);
        let devices = lock(&self.devices);
        let mut slot_json: Vec<Value> = slots
            .iter()
            .map(|(backend, s)| {
                let models: Vec<Value> = s
                    .specs
                    .iter()
                    .map(|spec| {
                        let l = s.loaded.get(&spec.name).cloned().unwrap_or_default();
                        let base = json!({ "name": spec.name, "path": spec.path.to_string_lossy(), "kind": spec.kind.as_str(), "ready": l.ready });
                        with_figures(base, stats_figures(stats_entry(s.stats.as_ref(), &spec.name).unwrap_or(&Value::Null)))
                    })
                    .collect();
                json!({ "backend": backend, "state": s.state.as_str(), "pid": s.proc.as_ref().map(|p| p.pid), "address": s.address, "error": s.error, "models": models,
                        "precision": s.precision, "args": s.args, "cpu_percent": s.cpu_percent, "rss_mb": s.rss_mb,
                        "uptime_s": s.started.filter(|_| s.state != State::Stopped).map(|t| t.elapsed().as_secs()), "params": {
                            "positions": s.params.positions, "max_output_tokens": s.params.max_output_tokens, "precision": s.params.precision, "kv_cache": s.params.kv_cache, "devices": s.params.devices } })
            })
            .collect();
        slot_json.sort_by_key(|v| v["backend"].as_str().unwrap_or("").to_owned());
        if let (Some(external), None) = (&self.external, &self.tenta_bin) {
            slot_json.push(self.attached_slot(external));
        }
        let backends: Vec<Value> = BACKENDS
            .iter()
            .map(|b| {
                let d = devices.get(*b);
                // Without an engine binary nothing probes: an attached engine holds the cards, and a
                // probe beside it would be a second process on them. Say so instead of "probing".
                let probe = if d.is_some() { "done" } else if self.tenta_bin.is_some() { "running" } else { "not-run" };
                json!({ "backend": b, "probed": d.is_some(), "probe": probe, "available": d.is_some_and(|d| d.available), "total": d.map(|d| d.total), "free": d.map(|d| d.free), "note": d.map(|d| d.note.as_str()) })
            })
            .collect();
        json!({ "managed": self.tenta_bin.is_some(), "tenta_bin": self.tenta_bin.as_ref().map(|p| p.to_string_lossy().into_owned()), "external": self.external.as_ref().map(|e| e.address.clone()),
                "backends": backends, "cards": crate::gpu::system_cards().iter().map(card_json).collect::<Vec<_>>(), "slots": slot_json })
    }

    /// The attached engine as one slot: its models from `/v1/stats` (what is really served, with the
    /// figures its start-up lines printed), joined with the paths the launcher passed.
    fn attached_slot(&self, external: &EngineClient) -> Value {
        let stats = lock(&self.external_stats).clone();
        let attached = lock(&self.attached).clone();
        let served: Vec<Value> = stats.as_ref().and_then(|s| s["models"].as_array().cloned()).unwrap_or_default();
        let mut models: Vec<Value> = served
            .iter()
            .map(|m| {
                let name = m["name"].as_str().unwrap_or("");
                let path = attached.iter().find(|(n, _)| n == name).map(|(_, p)| p.to_string_lossy().into_owned());
                let base = json!({ "name": name, "path": path, "kind": if m["kv"].is_object() { "chat" } else { "encoder" }, "ready": true });
                with_figures(base, stats_figures(m))
            })
            .collect();
        // Models the launcher named but the engine does not list yet (still starting) are shown as loading.
        for (name, path) in &attached {
            if !models.iter().any(|m| m["name"] == name.as_str()) {
                let base = json!({ "name": name, "path": path.to_string_lossy(), "kind": "chat", "ready": false });
                models.push(with_figures(base, stats_figures(&Value::Null)));
            }
        }
        let up = stats.is_some();
        let proc = *lock(&self.attached_proc);
        json!({ "backend": "attached", "state": if up { "ready" } else if self.started.elapsed() < Duration::from_secs(30) { "starting" } else { "failed" },
                "pid": proc.map(|p| p.pid), "pid_source": proc.map(|_| "the process listening on the engine's port"), "address": external.address,
                "error": if up { Value::Null } else { json!("The engine does not answer /v1/stats. It may be an older build without the route.") },
                "models": models, "precision": null, "args": [], "cpu_percent": proc.and_then(|p| p.cpu_percent), "rss_mb": proc.and_then(|p| p.rss_mb),
                // The engine's own uptime, from its /v1/stats.
                "uptime_s": stats.as_ref().and_then(|s| s["uptime_ms"].as_u64()).map(|ms| ms / 1000), "params": {} })
    }

    /// Tells the browsers the engine changed, and tells the metrics bar what the engine reserved.
    pub fn publish(&self) {
        let snapshot = self.snapshot();
        let (mut used, mut total, mut window) = (0u64, 0u64, None::<u64>);
        {
            let slots = lock(&self.slots);
            let devices = lock(&self.devices);
            for (backend, slot) in slots.iter().filter(|(_, s)| matches!(s.state, State::Ready | State::Starting)) {
                let figures: Vec<Value> = slot.specs.iter().filter_map(|spec| stats_entry(slot.stats.as_ref(), &spec.name)).map(stats_figures).collect();
                if backend != "cpu" {
                    used += figures.iter().filter_map(|f| f["on_card_total"].as_u64()).sum::<u64>();
                    total = total.max(devices.get(backend.as_str()).map(|d| d.total).unwrap_or(0));
                }
                for spec in slot.specs.iter().filter(|s| s.kind == Kind::Chat) {
                    window = window.max(stats_entry(slot.stats.as_ref(), &spec.name).and_then(|m| m["kv"]["window_tokens"].as_u64()));
                }
            }
        }
        if let Some(stats) = lock(&self.external_stats).as_ref() {
            for m in stats["models"].as_array().into_iter().flatten() {
                used += stats_figures(m)["on_card_total"].as_u64().unwrap_or(0);
                if m["kv"].is_object() {
                    window = window.max(m["kv"]["window_tokens"].as_u64());
                }
            }
        }
        use crate::metrics::GB;
        self.hub.set_engine_view((used > 0 && total > 0).then(|| (used as f64 / GB, total as f64 / GB)), window);
        self.hub.publish("engine", &snapshot);
    }
}

fn card_json(c: &crate::gpu::Card) -> Value {
    json!({ "node": c.node, "pci_slot": c.pci_slot, "name": c.name, "device_id": format!("{:04x}", c.device_id), "vram_total": c.vram_total, "vram_used": c.vram_used, "busy_percent": c.busy_percent })
}

/// `line` with the value of every `credential=` word replaced: the engine's bearer goes to the
/// engine client only, never into the log the API and the event stream serve.
pub fn redact_credential(line: &str) -> String {
    line.split(' ')
        .map(|word| match word.split_once("credential=") {
            Some((before, _)) => format!("{before}credential=<redacted>"),
            None => word.to_owned(),
        })
        .collect::<Vec<_>>()
        .join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(name: &str, kind: Kind) -> ModelSpec {
        ModelSpec { name: name.into(), path: PathBuf::from(format!("/m/{name}.gguf")), kind, thinks: false, context_length: Some(4096) }
    }

    #[test]
    fn fields_split_key_value_tokens_and_ignore_the_rest() {
        let f = fields("serve address=127.0.0.1:1 routes=\"POST /a,POST /b\" models=1");
        assert_eq!(f["address"], "127.0.0.1:1");
        assert_eq!(f["models"], "1");
        assert!(!f.contains_key("serve"));
    }

    /// **The engine's bearer never reaches the log or the event stream** (review M2).
    #[test]
    fn the_engine_credential_is_redacted_from_the_log() {
        assert_eq!(
            redact_credential("tenta serve credential=abc123 note=process-local"),
            "tenta serve credential=<redacted> note=process-local"
        );
        assert_eq!(redact_credential("tenta serve slots=4"), "tenta serve slots=4");
    }

    #[test]
    fn arguments_follow_the_engine_command_line() {
        let sup = Supervisor::new(Some("/bin/true".into()), Hub::new(), None);
        let chat = sup.build_args("apple-gpu", &[spec("a", Kind::Chat)], &LaunchParams { positions: Some(8192), ..Default::default() }, "127.0.0.1:9");
        let joined = chat.join(" ");
        assert!(joined.starts_with("--model a=/m/a.gguf serve --backend apple-gpu --bind 127.0.0.1:9"), "{joined}");
        assert!(!joined.contains("--seats") && joined.contains("--positions 8192") && joined.contains("--framing none-added --chat-template as-model-declares"));
        let enc = sup.build_args("cpu", &[spec("e", Kind::Encoder)], &LaunchParams::default(), "127.0.0.1:9").join(" ");
        assert!(enc.contains("--framing as-model-declares --chat-template none") && !enc.contains("--reasoning"));
        let mut thinker = spec("t", Kind::Chat);
        thinker.thinks = true;
        assert!(sup.build_args("amd", &[thinker], &LaunchParams::default(), "x").join(" ").contains("--reasoning <think>,</think>"));
    }

    #[test]
    fn a_chat_model_and_an_encoder_cannot_share_a_process() {
        let sup = Supervisor::new(Some("/bin/true".into()), Hub::new(), None);
        lock(&sup.slots).insert("cpu".into(), {
            let mut s = Slot::fresh();
            s.specs = vec![spec("enc", Kind::Encoder)];
            s
        });
        let dir = std::env::temp_dir().join(format!("tenta-sup-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("c.gguf");
        std::fs::write(&file, b"x").unwrap();
        let mut chat = spec("c", Kind::Chat);
        chat.path = file;
        let err = sup.load("cpu", chat, LaunchParams::default()).unwrap_err();
        assert!(err.contains("cannot share"), "{err}");
        std::fs::remove_dir_all(dir).ok();
    }

    /// One `/v1/stats` answer, as the engine writes it, with the figures its start-up lines printed.
    fn stats_answer(name: &str) -> Value {
        json!({ "uptime_ms": 1, "models": [{ "name": name, "seats": { "total": 4, "busy": 1 },
            "kv": { "blocks_total": 26226, "blocks_free": 26000, "blocks_used": 226, "window_tokens": 16384 },
            "prefix_cache": null, "drafter_attached": true,
            "start": { "placement": { "weights": 25351618560u64, "weights_on_card": 20000000000u64, "weights_in_host": 3000000000u64,
                                      "weights_on_disk": 2351618560u64, "cache_bytes": 13965459456u64, "cache_on_card": 13965459456u64, "on_card_total": 64072560640u64 },
                       "drafter": { "id": "a-drafter", "kind": "dflash", "device_bytes": 4016069696u64, "rank_bytes": [3000000000u64, 1016069696u64], "embedding": "host", "rings": 16 },
                       "composition": { "devices": [0, 1], "span": "tensor", "exchange_precision": "bf16", "sampler": "device", "picks": "device", "drafter_choice": "dflash(a-drafter) reason=detected" } },
            "requests": [] }] })
    }

    /// **A slot that turns ready is asked for its figures at once**, without the poller (which this
    /// test never starts): its weights and drafter are known well before a poll round would come.
    #[test]
    fn a_slot_that_turns_ready_reads_its_figures_at_once() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap().to_string();
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { continue };
                let mut buf = [0u8; 1024];
                let _ = std::io::Read::read(&mut stream, &mut buf);
                let body = stats_answer("c").to_string();
                let _ = std::io::Write::write_all(&mut stream, format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).as_bytes());
            }
        });
        let sup = Supervisor::new(Some("/bin/true".into()), Hub::new(), None);
        {
            let mut s = Slot::fresh();
            s.epoch = 1;
            s.state = State::Starting;
            s.address = address.clone();
            s.specs = vec![spec("c", Kind::Chat)];
            s.loaded.insert("c".into(), Loaded::default());
            lock(&sup.slots).insert("amd".into(), s);
        }
        for line in [format!("tenta serve address={address} models=1"), "tenta serve credential=k".into(), "tenta serve model_name=c path=/m/c.gguf".into()] {
            sup.on_line("amd", 1, &line, false);
        }
        assert_eq!(sup.snapshot()["slots"][0]["state"], "ready");
        let started = Instant::now();
        while lock(&sup.slots)["amd"].stats.is_none() {
            assert!(started.elapsed() < Duration::from_secs(2), "the figures were not read on the ready transition");
            std::thread::sleep(Duration::from_millis(10));
        }
        let model = &sup.snapshot()["slots"][0]["models"][0];
        assert_eq!((model["figures"].as_str(), model["weights"].as_u64(), model["drafter"]["id"].as_str()), (Some("reported"), Some(25351618560), Some("a-drafter")));
    }

    /// **An attached engine's process is the one listening on its port**: its pid (and so its CPU and
    /// memory) come from the operating system, its uptime from its own `/v1/stats`. A port nobody
    /// listens on, and an engine on another host, find no process rather than a wrong one.
    #[test]
    fn the_attached_engines_process_is_found_by_its_listening_socket() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap().to_string();
        if cfg!(target_os = "linux") {
            assert_eq!(pid_listening_on(&address), Some(std::process::id()));
        }
        drop(listener);
        assert_eq!(pid_listening_on(&address), None, "nobody listens there any more");
        assert_eq!(pid_listening_on("192.0.2.7:8181"), None, "another host's process is not looked up");
        let sup = Supervisor::new(None, Hub::new(), Some(EngineClient::new(address, None)));
        *lock(&sup.external_stats) = Some(json!({ "uptime_ms": 754_321, "models": [] }));
        *lock(&sup.attached_proc) = Some(ProcSample { pid: 42, cpu_percent: Some(97.0), rss_mb: Some(1234.0) });
        let slot = sup.snapshot()["slots"][0].clone();
        assert_eq!((slot["pid"].as_u64(), slot["uptime_s"].as_u64(), slot["cpu_percent"].as_f64(), slot["rss_mb"].as_f64()), (Some(42), Some(754), Some(97.0), Some(1234.0)));
        let backends: Vec<String> = sup.snapshot()["backends"].as_array().unwrap().iter().map(|b| format!("{}:{}", b["backend"].as_str().unwrap(), b["probe"].as_str().unwrap())).collect();
        if cfg!(target_os = "macos") {
            assert_eq!(backends, ["apple-gpu:not-run", "cpu:not-run"]);
        } else {
            assert_eq!(backends, ["amd:not-run", "cpu:not-run"], "no Apple GPU off macOS, and no probe beside an attached engine");
        }
    }

    /// The figure fields of a snapshot's model, which both modes must agree on.
    fn figure_fields(model: &Value) -> Value {
        let keys = ["figures", "context_window", "served_window", "seats", "kv_blocks", "weights", "weights_on_card", "weights_in_host", "weights_on_disk",
                    "cache_bytes", "cache_on_card", "on_card_total", "placement_reported", "drafter", "drafter_attached", "composition"];
        Value::Object(keys.iter().map(|k| ((*k).to_owned(), model[*k].clone())).collect())
    }

    /// **Lines drive readiness; the figures are the stats report's alone**: a placement line on the
    /// engine's output sets no figure, and the slot's `/v1/stats` sets every one.
    #[test]
    fn startup_lines_drive_the_state_to_ready_and_the_stats_give_the_numbers() {
        let hub = Hub::new();
        let sup = Supervisor::new(Some("/bin/true".into()), hub, None);
        {
            let mut slots = lock(&sup.slots);
            let mut s = Slot::fresh();
            s.epoch = 7;
            s.state = State::Starting;
            s.address = "127.0.0.1:5".into();
            s.specs = vec![spec("emb", Kind::Encoder)];
            s.loaded.insert("emb".into(), Loaded::default());
            slots.insert("cpu".into(), s);
        }
        for line in [
            "tenta placement card_before=99 card_now=98 weights=288391168 weights_on_card=288391168 weights_in_host=0 cache=100663296 cache_on_card=100663296 on_card_total=489734144 model=emb",
            "tenta weight_tiers weights=288391168 weights_on_card=288391168 weights_in_host=0 weights_on_disk=0 model=emb",
            "tenta kv_pool blocks=128 free=128 cache_bytes=100663296 regions=1 window=2048 served_window=2048 model=emb",
            "tenta serve address=127.0.0.1:5 routes=\"POST /v1/chat/completions\" models=1",
            "tenta serve credential=tenta-local-1 note=x",
            "tenta serve model_name=emb path=/m/emb.gguf context_window=2048 concurrent_requests=1",
        ] {
            sup.on_line("cpu", 7, line, false);
        }
        sup.on_line("cpu", 6, "tenta serve credential=STALE", false); // a line from a superseded process
        let snap = sup.snapshot();
        let slot = &snap["slots"][0];
        assert_eq!(slot["state"], "ready");
        // the start line is not read for figures: unknown (never zero) until the engine's report
        assert!(slot["models"][0]["weights"].is_null() && slot["models"][0]["on_card_total"].is_null() && slot["models"][0]["cache_bytes"].is_null());
        assert_eq!((slot["models"][0]["placement_reported"].as_bool(), slot["models"][0]["figures"].as_str()), (Some(false), Some("loading")));
        assert!(slot["models"][0]["served_window"].is_null());
        lock(&sup.slots).get_mut("cpu").unwrap().stats = Some(stats_answer("emb"));
        let snap = sup.snapshot();
        let model = &snap["slots"][0]["models"][0];
        assert_eq!(model["figures"], "reported");
        assert_eq!(model["on_card_total"], 64072560640u64);
        assert_eq!(model["weights_on_disk"], 2351618560u64);
        assert_eq!(model["served_window"], 16384);
        assert_eq!(model["seats"], 4);
        assert_eq!(model["drafter"]["rank_bytes"][1], 1016069696u64);
        assert!(matches!(sup.resolve_chat(Some("emb")), Err(Unavailable::Unknown(_))), "an encoder is not a chat target");
    }

    /// **One stats JSON, one rendering**: the supervised slot and the attached slot built from the
    /// same `/v1/stats` answer carry the same figures, nonzero, drafter and composition included.
    #[test]
    fn attached_and_supervised_modes_render_the_same_figures_from_one_stats_answer() {
        let answer = stats_answer("qwen27");
        let managed = Supervisor::new(Some("/bin/true".into()), Hub::new(), None);
        {
            let mut s = Slot::fresh();
            s.epoch = 1;
            s.state = State::Ready;
            s.specs = vec![spec("qwen27", Kind::Chat)];
            s.loaded.insert("qwen27".into(), Loaded { ready: true });
            s.stats = Some(answer.clone());
            lock(&managed.slots).insert("amd".into(), s);
        }
        let attached = Supervisor::new(None, Hub::new(), Some(EngineClient::new("127.0.0.1:9", Some("k".into()))));
        attached.set_attached(vec![("qwen27".into(), PathBuf::from("/m/qwen27.gguf"))]);
        *lock(&attached.external_stats) = Some(answer);
        let supervised = figure_fields(&managed.snapshot()["slots"][0]["models"][0]);
        let external = figure_fields(&attached.snapshot()["slots"][0]["models"][0]);
        assert_eq!(supervised, external);
        assert_eq!(supervised["weights"], 25351618560u64);
        assert_eq!(supervised["cache_bytes"], 13965459456u64);
        assert_eq!(supervised["drafter"]["id"], "a-drafter");
        assert_eq!(supervised["drafter"]["embedding"], "host");
        assert_eq!(supervised["composition"]["exchange_precision"], "bf16");
    }

    #[test]
    fn an_engine_refusal_becomes_the_failure_message() {
        let sup = Supervisor::new(Some("/bin/true".into()), Hub::new(), None);
        {
            let mut slots = lock(&sup.slots);
            let mut s = Slot::fresh();
            s.epoch = 1;
            s.state = State::Starting;
            slots.insert("amd".into(), s);
        }
        sup.on_line("amd", 1, "tenta: sizing the working set of model `x`: refused", true);
        sup.on_exit("amd", 1, "exit status: 1".into());
        let snap = sup.snapshot();
        assert_eq!(snap["slots"][0]["state"], "failed");
        assert!(snap["slots"][0]["error"].as_str().unwrap().contains("sizing the working set"));
    }

    #[test]
    fn an_attached_engine_is_one_slot_built_from_its_own_stats() {
        let sup = Supervisor::new(None, Hub::new(), Some(EngineClient::new("127.0.0.1:9", Some("k".into()))));
        sup.set_attached(vec![("qwen27".into(), PathBuf::from("/m/qwen27.gguf"))]);
        // Before the first answer the model the launcher named is shown as loading, and chat is not ready.
        assert_eq!(sup.snapshot()["slots"][0]["models"][0]["ready"], false);
        *lock(&sup.external_stats) = Some(json!({ "models": [{ "name": "qwen27", "seats": { "total": 2, "busy": 0 }, "kv": { "blocks_total": 512, "blocks_free": 512, "window_tokens": 16384 }, "requests": [] },
                                                              { "name": "emb", "seats": { "total": 1, "busy": 0 }, "kv": null, "requests": [] }] }));
        let snap = sup.snapshot();
        let slot = &snap["slots"][0];
        assert_eq!((slot["backend"].as_str(), slot["state"].as_str()), (Some("attached"), Some("ready")));
        assert_eq!((slot["models"][0]["kind"].as_str(), slot["models"][0]["path"].as_str(), slot["models"][0]["served_window"].as_u64()), (Some("chat"), Some("/m/qwen27.gguf"), Some(16384)));
        assert_eq!(slot["models"][1]["kind"], "encoder");
        // Chat goes to the model the engine really serves, whatever name the conversation remembered.
        assert_eq!(sup.resolve_chat(Some("old-name")).unwrap().1, "qwen27");
        assert_eq!(sup.resolve_chat(None).unwrap().1, "qwen27");
    }

    #[test]
    fn chat_resolution_explains_why_it_cannot_send() {
        let sup = Supervisor::new(Some("/bin/true".into()), Hub::new(), None);
        assert!(matches!(sup.resolve_chat(None), Err(Unavailable::NoModel)));
        assert!(matches!(sup.resolve_chat(Some("x")), Err(Unavailable::Unknown(_))));
        let ext = Supervisor::new(None, Hub::new(), Some(EngineClient::new("127.0.0.1:1", None)));
        assert_eq!(ext.resolve_chat(Some("m")).unwrap().1, "m");
    }
}
