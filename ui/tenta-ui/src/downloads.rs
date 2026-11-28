// =============================================================================
// File: downloads.rs
// Description: The model catalogue seen from the UI (TF-P02-137): `tenta models list --json` for what can be downloaded and what is cached, and one `tenta models pull <id> --json` child a download, its progress read line by line. The UI links no engine code: the engine binary is the only thing that downloads.
// Example: let id = downloads.start("whisper-base")?; let state = downloads.job(&id);
// =============================================================================

//! **The UI drives the CLI.** A download is a child process, `tenta models pull <id> --json`; its standard output is one JSON object a line (progress, then a final
//! `verified` or `failed` with the refusal's name), which this module keeps as the job's state. Cancelling kills the child; its partial file stays, so a pull
//! after a cancel resumes. The token for a gated repository is the child's own environment (`HF_TOKEN` or the hub's token file): this module never reads, stores,
//! logs or returns one.

use std::collections::HashMap;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::{Value, json};

/// The most downloads running at once.
pub const MAX_RUNNING: usize = 2;
/// How long a catalogue listing is kept before the engine binary is asked again.
const LIST_TTL: Duration = Duration::from_secs(2);

/// Whether `id` is a plain catalogue name (the same rule as `tenta-catalog`'s): 1 to 64 characters of lowercase letters, digits, `.`, `-`, `_`.
#[must_use]
pub fn is_plain_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && id.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'.' | b'-' | b'_'))
        && id.bytes().next().is_some_and(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
}

/// One download.
pub struct Job {
    pub id: String,
    pub model: String,
    state: Mutex<Value>,
    /// Bumped when a job ends, so the listing (which shows what is in the cache) is read again.
    settled: Arc<AtomicU64>,
    done: AtomicBool,
    cancelled: AtomicBool,
    child: Mutex<Option<Child>>,
}

impl Job {
    /// The job as the API returns it: the last object the child printed, with the job's own fields.
    #[must_use]
    pub fn snapshot(&self) -> Value {
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner()).clone();
        if let Some(object) = state.as_object_mut() {
            object.insert("job".into(), json!(self.id));
            object.insert("model".into(), json!(self.model));
            object.insert("done".into(), json!(self.done.load(Ordering::SeqCst)));
        }
        state
    }

    #[must_use]
    pub fn is_done(&self) -> bool {
        self.done.load(Ordering::SeqCst)
    }
}

#[derive(Default)]
struct Listing {
    at: Option<Instant>,
    settled_seen: u64,
    entries: Vec<Value>,
}

/// The downloads of this UI.
pub struct Downloads {
    bin: Option<PathBuf>,
    jobs: Mutex<HashMap<String, Arc<Job>>>,
    counter: AtomicU64,
    settled: Arc<AtomicU64>,
    listing: Mutex<Listing>,
    cache: std::sync::OnceLock<Option<PathBuf>>,
}

impl Downloads {
    #[must_use]
    pub fn new(bin: Option<PathBuf>) -> Self {
        Self {
            bin,
            jobs: Mutex::new(HashMap::new()),
            counter: AtomicU64::new(0),
            settled: Arc::new(AtomicU64::new(0)),
            listing: Mutex::new(Listing::default()),
            cache: std::sync::OnceLock::new(),
        }
    }

    /// Whether this UI has an engine binary to download with.
    #[must_use]
    pub fn available(&self) -> bool {
        self.bin.is_some()
    }

    fn command(&self, args: &[&str]) -> Result<Command, String> {
        let bin = self.bin.as_ref().ok_or("downloads need the engine binary: start the UI with --tenta-bin PATH (or set TENTA_BIN)")?;
        let mut command = Command::new(bin);
        command.arg("models").args(args).stdin(Stdio::null());
        Ok(command)
    }

    /// The directory models are cached in (`tenta models path`), so the library can scan it.
    #[must_use]
    pub fn cache_root(&self) -> Option<PathBuf> {
        self.cache
            .get_or_init(|| {
                let output = self.command(&["path"]).ok()?.stderr(Stdio::null()).output().ok()?;
                let text = String::from_utf8(output.stdout).ok()?;
                let line = text.lines().next()?.trim();
                (output.status.success() && !line.is_empty()).then(|| PathBuf::from(line))
            })
            .clone()
    }

    /// **What can be downloaded and what is cached**: one object a catalogue entry, as `tenta models list --json` prints them, each with its running job (if any).
    ///
    /// # Errors
    /// No engine binary, or the binary failed.
    pub fn catalog(&self) -> Result<Vec<Value>, String> {
        let mut listing = self.listing.lock().unwrap_or_else(|p| p.into_inner());
        // a job that ended since the listing was read has changed the cache: read it again at once, not after the TTL
        let settled = self.settled.load(Ordering::SeqCst);
        if listing.at.is_none_or(|at| at.elapsed() > LIST_TTL) || listing.settled_seen != settled {
            let output = self.command(&["list", "--json"])?.stderr(Stdio::null()).output().map_err(|e| e.to_string())?;
            if !output.status.success() {
                return Err("`tenta models list` failed".to_owned());
            }
            listing.entries = String::from_utf8_lossy(&output.stdout).lines().filter_map(|line| serde_json::from_str(line).ok()).collect();
            listing.at = Some(Instant::now());
            listing.settled_seen = settled;
        }
        let jobs = self.jobs.lock().unwrap_or_else(|p| p.into_inner());
        Ok(listing.entries.iter().map(|entry| with_job(entry, &jobs)).collect())
    }

    /// Starts a download of `model`, or returns the job already downloading it.
    ///
    /// # Errors
    /// An id that is not a plain name, too many downloads, no engine binary, or the child could not be started.
    pub fn start(&self, model: &str) -> Result<String, String> {
        if !is_plain_id(model) {
            return Err("a model id is lowercase letters, digits, '.', '-' and '_'".to_owned());
        }
        let command = self.command(&["pull", model, "--json"])?;
        self.start_with(command, model)
    }

    fn start_with(&self, mut command: Command, model: &str) -> Result<String, String> {
        let mut jobs = self.jobs.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(running) = jobs.values().find(|job| job.model == model && !job.is_done()) {
            return Ok(running.id.clone());
        }
        if jobs.values().filter(|job| !job.is_done()).count() >= MAX_RUNNING {
            return Err(format!("{MAX_RUNNING} downloads are running already; wait for one to finish"));
        }
        // its own process group on Unix, so a cancel reaches the grandchildren too
        #[cfg(unix)]
        std::os::unix::process::CommandExt::process_group(&mut command, 0);
        let mut child = command.stdout(Stdio::piped()).stderr(Stdio::null()).spawn().map_err(|e| format!("starting the download: {e}"))?;
        let stdout = child.stdout.take().ok_or("the download has no output")?;
        let id = format!("d{}", self.counter.fetch_add(1, Ordering::SeqCst) + 1);
        let job = Arc::new(Job {
            id: id.clone(),
            model: model.to_owned(),
            state: Mutex::new(json!({ "state": "starting" })),
            settled: Arc::clone(&self.settled),
            done: AtomicBool::new(false),
            cancelled: AtomicBool::new(false),
            child: Mutex::new(Some(child)),
        });
        // finished jobs are kept for a while for the page to read, not forever
        if jobs.len() >= 64 {
            jobs.retain(|_, job| !job.is_done());
        }
        jobs.insert(id.clone(), Arc::clone(&job));
        drop(jobs);
        self.listing.lock().unwrap_or_else(|p| p.into_inner()).at = None;
        std::thread::spawn(move || read_job(&job, stdout));
        Ok(id)
    }

    #[must_use]
    pub fn job(&self, id: &str) -> Option<Arc<Job>> {
        self.jobs.lock().unwrap_or_else(|p| p.into_inner()).get(id).cloned()
    }

    /// Ends a running download. Its partial file stays: a pull after it resumes.
    ///
    /// # Errors
    /// An unknown job.
    pub fn cancel(&self, id: &str) -> Result<(), String> {
        let job = self.job(id).ok_or("no such download")?;
        if job.is_done() {
            return Ok(());
        }
        job.cancelled.store(true, Ordering::SeqCst);
        if let Some(child) = job.child.lock().unwrap_or_else(|p| p.into_inner()).as_mut() {
            kill_tree(child);
        }
        Ok(())
    }

    /// Removes a cached model (`tenta models remove <id> --yes`).
    ///
    /// # Errors
    /// An id that is not a plain name, a download of it running, or the engine binary's refusal.
    pub fn remove(&self, model: &str) -> Result<(), String> {
        if !is_plain_id(model) {
            return Err("a model id is lowercase letters, digits, '.', '-' and '_'".to_owned());
        }
        if self.jobs.lock().unwrap_or_else(|p| p.into_inner()).values().any(|job| job.model == model && !job.is_done()) {
            return Err("it is being downloaded; cancel the download first".to_owned());
        }
        let output = self.command(&["remove", model, "--yes"])?.output().map_err(|e| e.to_string())?;
        self.listing.lock().unwrap_or_else(|p| p.into_inner()).at = None;
        if output.status.success() {
            Ok(())
        } else {
            Err(String::from_utf8_lossy(&output.stderr).trim().to_owned())
        }
    }
}

/// **Ends the child and what it started** (`curl` is its child): the whole tree on Windows (`taskkill /T`), the process group on Unix (the child was made a group
/// leader when it was started), so a cancelled download leaves no orphan writing to the partial file a resume would append to.
fn kill_tree(child: &mut Child) {
    let pid = child.id().to_string();
    #[cfg(windows)]
    drop(Command::new("taskkill").args(["/PID", &pid, "/T", "/F"]).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).status());
    #[cfg(unix)]
    drop(Command::new("kill").args(["-TERM", "--", &format!("-{pid}")]).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).status());
    drop(child.kill());
}

/// Reads the child's lines until it ends, keeping the last object as the state, and then settles the job.
fn read_job(job: &Job, stdout: std::process::ChildStdout) {
    read_lines(job, stdout);
    let status = job.child.lock().unwrap_or_else(|p| p.into_inner()).take().and_then(|mut child| child.wait().ok());
    settle(job, status.is_some_and(|s| s.success()));
}

/// Keeps the last JSON object a line of `reader` holds as the job's state.
fn read_lines(job: &Job, reader: impl std::io::Read) {
    for line in BufReader::new(reader).lines().map_while(Result::ok) {
        if let Ok(value @ Value::Object(_)) = serde_json::from_str::<Value>(&line) {
            *job.state.lock().unwrap_or_else(|p| p.into_inner()) = value;
        }
    }
}

/// Ends a job: a cancelled one is `cancelled`; one whose child did not end in `verified` with a good exit status, and did not name its own failure, is a failure
/// named `io`; then the job is done.
fn settle(job: &Job, exited_well: bool) {
    let mut state = job.state.lock().unwrap_or_else(|p| p.into_inner());
    let last = state.get("state").and_then(Value::as_str).map(str::to_owned);
    if job.cancelled.load(Ordering::SeqCst) {
        *state = json!({ "state": "cancelled" });
    } else if !(last.as_deref() == Some("verified") && exited_well) && last.as_deref() != Some("failed") {
        *state = json!({ "state": "failed", "refusal": "io", "detail": "the download ended without a result" });
    }
    drop(state);
    job.done.store(true, Ordering::SeqCst);
    job.settled.fetch_add(1, Ordering::SeqCst);
}

/// An entry with the job that is downloading it, if one is.
fn with_job(entry: &Value, jobs: &HashMap<String, Arc<Job>>) -> Value {
    let mut entry = entry.clone();
    let id = entry.get("id").and_then(Value::as_str).unwrap_or_default().to_owned();
    if let (Some(object), Some(job)) = (entry.as_object_mut(), jobs.values().find(|job| job.model == id && !job.is_done())) {
        object.insert("job".into(), job.snapshot());
    }
    entry
}

/// `path` as the library scans it: the cache root, if it exists.
#[must_use]
pub fn existing(path: Option<PathBuf>) -> Option<PathBuf> {
    path.filter(|p| Path::new(p).is_dir())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn job(model: &str) -> Job {
        Job {
            id: "d1".to_owned(),
            model: model.to_owned(),
            state: Mutex::new(json!({ "state": "starting" })),
            settled: Arc::new(AtomicU64::new(0)),
            done: AtomicBool::new(false),
            cancelled: AtomicBool::new(false),
            child: Mutex::new(None),
        }
    }

    /// A command that runs for a while and prints nothing a job could use.
    fn slow() -> Command {
        if cfg!(windows) {
            let mut command = Command::new("ping");
            command.args(["-n", "5", "127.0.0.1"]);
            command
        } else {
            let mut command = Command::new("sleep");
            command.arg("5");
            command
        }
    }

    /// **Ids are plain names**, so a model id can never reach the child's arguments as anything else.
    #[test]
    fn ids_are_plain_names() {
        for good in ["whisper-base", "qwen3.5-4b-q4km", "piper-en_us-ljspeech-medium", "a"] {
            assert!(is_plain_id(good), "{good}");
        }
        for bad in ["", "..", "../x", "A", "a b", "a/b", "-a", ".a", "a;b", &"a".repeat(65)] {
            assert!(!is_plain_id(bad), "{bad:?}");
        }
    }

    /// **A job keeps the last object its child printed; a child that ends in `verified` with a good exit is done and well.**
    #[test]
    fn a_job_keeps_the_last_object_its_child_printed() {
        let job = job("m");
        let output = b"{\"id\":\"m\",\"bytes\":5,\"total\":10,\"state\":\"fetching\"}
not json
{\"id\":\"m\",\"state\":\"verified\"}
";
        read_lines(&job, &output[..]);
        assert_eq!(job.snapshot()["state"], "verified");
        settle(&job, true);
        // ending a job tells the listing the cache changed
        assert_eq!(job.settled.load(Ordering::SeqCst), 1);
        let snapshot = job.snapshot();
        assert_eq!((snapshot["state"].as_str(), snapshot["done"].as_bool()), (Some("verified"), Some(true)));
        assert_eq!(snapshot["model"], "m");
        assert_eq!(snapshot["job"], "d1");
    }

    /// **A child that says `verified` and then exits badly, or says nothing usable, is a failed job named `io`; one that named its own refusal keeps it; a cancelled job is `cancelled`.**
    #[test]
    fn a_job_is_settled_by_what_the_child_said_and_how_it_ended() {
        let silent = job("m");
        read_lines(&silent, &b"not json
"[..]);
        settle(&silent, true);
        assert_eq!((silent.snapshot()["state"].as_str(), silent.snapshot()["refusal"].as_str()), (Some("failed"), Some("io")));
        let bad_exit = job("m");
        read_lines(&bad_exit, &b"{\"state\":\"verified\"}
"[..]);
        settle(&bad_exit, false);
        assert_eq!(bad_exit.snapshot()["state"], "failed");
        let refused = job("m");
        read_lines(&refused, &b"{\"id\":\"m\",\"state\":\"failed\",\"refusal\":\"pin-digest\",\"detail\":\"x\"}
"[..]);
        settle(&refused, false);
        assert_eq!(refused.snapshot()["refusal"], "pin-digest");
        let cancelled = job("m");
        cancelled.cancelled.store(true, Ordering::SeqCst);
        settle(&cancelled, false);
        assert_eq!(cancelled.snapshot()["state"], "cancelled");
    }

    /// **Downloads need the engine binary, and say so.**
    #[test]
    fn no_binary_is_said_plainly() {
        let downloads = Downloads::new(None);
        assert!(!downloads.available());
        assert!(downloads.start("whisper-base").expect_err("no binary").contains("--tenta-bin"));
        assert!(downloads.catalog().is_err());
        assert!(downloads.start("../x").is_err());
        assert!(downloads.remove("A").is_err());
        assert!(downloads.cancel("d9").is_err());
        assert!(downloads.cache_root().is_none());
    }

    /// **A second start of one model is the same job, a third download is refused, an entry shows its job, and a cancel ends the child.**
    #[test]
    fn one_job_a_model_and_at_most_two_at_once() {
        let downloads = Downloads::new(Some(PathBuf::from("unused")));
        let first = downloads.start_with(slow(), "m1").expect("started");
        assert_eq!(downloads.start_with(slow(), "m1").expect("same"), first);
        let second = downloads.start_with(slow(), "m2").expect("started");
        assert_ne!(first, second);
        assert!(downloads.start_with(slow(), "m3").expect_err("full").contains("running already"));
        let entry = json!({ "id": "m1", "state": "absent" });
        let shown = with_job(&entry, &downloads.jobs.lock().expect("jobs"));
        assert_eq!(shown["job"]["job"], first.as_str());
        assert!(with_job(&json!({ "id": "other" }), &downloads.jobs.lock().expect("jobs")).get("job").is_none());
        for id in [&first, &second] {
            downloads.cancel(id).expect("cancelled");
        }
        for id in [&first, &second] {
            let job = downloads.job(id).expect("job");
            for _ in 0..200 {
                if job.is_done() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(25));
            }
            assert_eq!(job.snapshot()["state"], "cancelled");
        }
    }
}
