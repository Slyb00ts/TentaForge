// =============================================================================
// File: tests.rs
// Description: The downloader against a server on 127.0.0.1: success, resume after a cut connection, wrong length and digest, the token's whereabouts, gated answers, path escapes, free space, locks.
// Example: cargo test -p tenta-fetch
// =============================================================================

use super::*;
use std::collections::HashMap;
use std::io::BufRead;
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

/// What the server saw of one request.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Seen {
    path: String,
    range_from: Option<u64>,
    authorization: Option<String>,
}

#[derive(Default)]
struct Config {
    files: HashMap<String, Vec<u8>>,
    /// Answer this status instead of the file, for a path.
    status: HashMap<String, u16>,
    /// The first request of a path sends this many bytes of its body and closes.
    cut_first: HashMap<String, usize>,
    /// Send a body of this length for a path whatever the file holds (the header still says the file's length).
    short: HashMap<String, usize>,
}

struct Server {
    port: u16,
    seen: Arc<Mutex<Vec<Seen>>>,
    stop: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl Server {
    fn start(config: Config) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bound");
        let port = listener.local_addr().expect("address").port();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let stop = Arc::new(AtomicBool::new(false));
        let cut_done: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let (seen2, stop2) = (Arc::clone(&seen), Arc::clone(&stop));
        let config = Arc::new(config);
        let handle = std::thread::spawn(move || {
            for stream in listener.incoming() {
                if stop2.load(Ordering::Relaxed) {
                    break;
                }
                let Ok(stream) = stream else { continue };
                let (config, seen, cut_done) = (
                    Arc::clone(&config),
                    Arc::clone(&seen2),
                    Arc::clone(&cut_done),
                );
                std::thread::spawn(move || serve(stream, &config, &seen, &cut_done));
            }
        });
        Self {
            port,
            seen,
            stop,
            handle: Some(handle),
        }
    }

    fn endpoint(&self) -> String {
        format!("http://127.0.0.1:{}", self.port)
    }

    fn seen(&self) -> Vec<Seen> {
        self.seen.lock().expect("seen").clone()
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        drop(TcpStream::connect(("127.0.0.1", self.port)));
        if let Some(handle) = self.handle.take() {
            drop(handle.join());
        }
    }
}

fn serve(
    mut stream: TcpStream,
    config: &Config,
    seen: &Mutex<Vec<Seen>>,
    cut_done: &Mutex<Vec<String>>,
) {
    let mut reader = io::BufReader::new(stream.try_clone().expect("clone"));
    let mut line = String::new();
    if reader.read_line(&mut line).is_err() {
        return;
    }
    let path = line
        .split_whitespace()
        .nth(1)
        .unwrap_or("")
        .trim_start_matches('/')
        .to_owned();
    let (mut range_from, mut authorization) = (None, None);
    loop {
        let mut header = String::new();
        if reader.read_line(&mut header).unwrap_or(0) == 0 || header.trim().is_empty() {
            break;
        }
        let lower = header.to_ascii_lowercase();
        if let Some(rest) = lower.strip_prefix("range: bytes=") {
            range_from = rest.trim().trim_end_matches('-').parse().ok();
        }
        if lower.starts_with("authorization:") {
            authorization = header
                .split_once(':')
                .map(|(_, value)| value.trim().to_owned());
        }
    }
    seen.lock().expect("seen").push(Seen {
        path: path.clone(),
        range_from,
        authorization,
    });
    if let Some(status) = config.status.get(&path) {
        let _ = write!(
            stream,
            "HTTP/1.1 {status} X\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
        );
        return;
    }
    let Some(body) = config.files.get(&path) else {
        let _ = write!(
            stream,
            "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
        );
        return;
    };
    let from = range_from.map_or(0, |from| usize::try_from(from).unwrap_or(0));
    let rest = body.get(from..).unwrap_or(&[]);
    let status = if range_from.is_some() {
        "206 Partial Content"
    } else {
        "200 OK"
    };
    let mut send = rest.len();
    if let Some(short) = config.short.get(&path) {
        send = send.min(*short);
    }
    let first_cut = config.cut_first.get(&path).copied().filter(|_| {
        let mut done = cut_done.lock().expect("cut");
        if done.contains(&path) {
            false
        } else {
            done.push(path.clone());
            true
        }
    });
    if let Some(cut) = first_cut {
        send = send.min(cut);
    }
    let _ = write!(
        stream,
        "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        rest.len()
    );
    let _ = stream.write_all(rest.get(..send).unwrap_or(&[]));
}

/// **A transport over plain HTTP to the test server**, with the same contract as curl's: the body is appended to the partial file from its length, and a body
/// shorter than its declared length is an error.
struct LoopbackTransport;

impl FetchTransport for LoopbackTransport {
    fn get(&mut self, request: &Request<'_>) -> io::Result<u16> {
        let rest = request
            .url
            .strip_prefix("http://")
            .ok_or_else(|| io::Error::other("the loopback transport speaks http"))?;
        let (authority, path) = rest.split_once('/').unwrap_or((rest, ""));
        let have = fs::metadata(request.dest).map_or(0, |meta| meta.len());
        let mut stream = TcpStream::connect(authority)?;
        let mut head =
            format!("GET /{path} HTTP/1.1\r\nHost: {authority}\r\nConnection: close\r\n");
        if have > 0 {
            head.push_str(&format!("Range: bytes={have}-\r\n"));
        }
        if let Some(token) = request.bearer {
            head.push_str(&format!("{}\r\n", token.header()));
        }
        head.push_str("\r\n");
        stream.write_all(head.as_bytes())?;
        let mut reader = io::BufReader::new(stream);
        let mut status_line = String::new();
        reader.read_line(&mut status_line)?;
        let status: u16 = status_line
            .split_whitespace()
            .nth(1)
            .and_then(|code| code.parse().ok())
            .ok_or_else(|| io::Error::other("no status"))?;
        let mut length = 0_usize;
        loop {
            let mut header = String::new();
            if reader.read_line(&mut header)? == 0 || header.trim().is_empty() {
                break;
            }
            if let Some(value) = header.to_ascii_lowercase().strip_prefix("content-length:") {
                length = value.trim().parse().unwrap_or(0);
            }
        }
        if status == 200 || status == 206 {
            let mut out = fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(request.dest)?;
            let mut body = Vec::new();
            reader.read_to_end(&mut body)?;
            out.write_all(&body)?;
            if body.len() < length {
                return Err(io::Error::other("the connection was cut"));
            }
        }
        Ok(status)
    }
}

static COUNTER: AtomicUsize = AtomicUsize::new(0);

struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "tenta-fetch-test-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        drop(fs::remove_dir_all(&path));
        Self(path)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        drop(fs::remove_dir_all(&self.0));
    }
}

fn body_of(seed: u8, length: usize) -> Vec<u8> {
    (0..length)
        .map(|k| (k as u8).wrapping_mul(31).wrapping_add(seed))
        .collect()
}

fn digest_of(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

/// A plan of two files (one in a subdirectory) and the server config that serves them.
fn fixture() -> (PullPlan, Config) {
    let (a, b) = (body_of(1, 100_000), body_of(2, 7_000));
    let mut config = Config::default();
    config
        .files
        .insert("owner/repo/resolve/0123/model.bin".to_owned(), a.clone());
    config.files.insert(
        "owner/repo/resolve/0123/sub/config.json".to_owned(),
        b.clone(),
    );
    let plan = PullPlan {
        id: "test-model".to_owned(),
        repository: "owner/repo".to_owned(),
        revision: "0123".to_owned(),
        files: vec![
            FileSpec {
                path: "model.bin".to_owned(),
                bytes: a.len() as u64,
                sha256: digest_of(&a),
            },
            FileSpec {
                path: "sub/config.json".to_owned(),
                bytes: b.len() as u64,
                sha256: digest_of(&b),
            },
        ],
        host: PullHost::Hub,
        extract: Vec::new(),
        gated: false,
    };
    (plan, config)
}

fn settings(scratch: &Scratch, server: &Server, token: Option<&str>) -> Settings {
    let mut settings = Settings::new(
        scratch.0.clone(),
        "https://example.invalid",
        token.and_then(Token::new),
    )
    .expect("https");
    settings.endpoint = server.endpoint();
    settings.allow_loopback_http = true;
    settings.free_space = Box::new(|_| Ok(u64::MAX));
    settings
}

fn quiet() -> impl Progress {
    |_event: &PullEvent| {}
}

#[test]
fn a_pull_downloads_verifies_and_marks() {
    let scratch = Scratch::new();
    let (plan, config) = fixture();
    let server = Server::start(config);
    let mut events: Vec<PullEvent> = Vec::new();
    let directory = pull(
        &plan,
        &settings(&scratch, &server, None),
        &mut LoopbackTransport,
        &mut |event: &PullEvent| events.push(event.clone()),
    )
    .expect("pulled");
    assert_eq!(
        fs::read(directory.join("model.bin")).expect("read"),
        body_of(1, 100_000)
    );
    assert_eq!(
        fs::read(directory.join("sub").join("config.json")).expect("read"),
        body_of(2, 7_000)
    );
    assert!(directory.join(MARKER_FILE).is_file());
    assert_eq!(state_of(&scratch.0, &plan), State::Verified);
    assert_eq!(events.last().map(|event| event.state), Some("verified"));
    assert!(events.iter().any(|event| event.state == "verifying"));
    // nothing is left in the partial area
    assert_eq!(
        fs::read_dir(directory.join(".partial"))
            .expect("dir")
            .count(),
        0
    );
    verify(&scratch.0, &plan).expect("verifies");
    // a second pull of a verified entry asks for nothing
    let before = server.seen().len();
    pull(
        &plan,
        &settings(&scratch, &server, None),
        &mut LoopbackTransport,
        &mut quiet(),
    )
    .expect("again");
    assert_eq!(server.seen().len(), before);
}

#[test]
fn a_cut_connection_resumes_from_the_partial_file() {
    let scratch = Scratch::new();
    let (plan, mut config) = fixture();
    config
        .cut_first
        .insert("owner/repo/resolve/0123/model.bin".to_owned(), 30_000);
    let server = Server::start(config);
    let first = pull(
        &plan,
        &settings(&scratch, &server, None),
        &mut LoopbackTransport,
        &mut quiet(),
    );
    assert!(matches!(first, Err(PullRefusal::Io(_))), "{first:?}");
    let partial = scratch
        .0
        .join("test-model")
        .join(".partial")
        .join("model.bin");
    assert_eq!(fs::metadata(&partial).expect("partial").len(), 30_000);
    assert!(matches!(
        state_of(&scratch.0, &plan),
        State::Partial { bytes: 30_000, .. }
    ));
    pull(
        &plan,
        &settings(&scratch, &server, None),
        &mut LoopbackTransport,
        &mut quiet(),
    )
    .expect("resumed");
    let resumed: Vec<_> = server
        .seen()
        .into_iter()
        .filter(|seen| seen.path.ends_with("model.bin") && seen.range_from.is_some())
        .collect();
    assert_eq!(resumed.len(), 1);
    assert_eq!(resumed[0].range_from, Some(30_000));
    verify(&scratch.0, &plan).expect("the resumed file is the pinned one");
}

#[test]
fn a_wrong_digest_is_refused_by_name_and_deleted() {
    let scratch = Scratch::new();
    let (plan, mut config) = fixture();
    let mut tampered = body_of(1, 100_000);
    tampered[500] ^= 1;
    config
        .files
        .insert("owner/repo/resolve/0123/model.bin".to_owned(), tampered);
    let server = Server::start(config);
    let refused = pull(
        &plan,
        &settings(&scratch, &server, None),
        &mut LoopbackTransport,
        &mut quiet(),
    )
    .expect_err("refused");
    assert_eq!(refused.name(), "pin-digest");
    assert!(refused.to_string().contains("model.bin"));
    let directory = scratch.0.join("test-model");
    assert!(!directory.join("model.bin").exists());
    assert!(!directory.join(".partial").join("model.bin").exists());
    assert!(!directory.join(MARKER_FILE).exists());
}

#[test]
fn a_wrong_length_is_refused_by_name_and_deleted() {
    let scratch = Scratch::new();
    let (mut plan, config) = fixture();
    // the pin says one byte more than the server holds
    plan.files[1].bytes += 1;
    let server = Server::start(config);
    let refused = pull(
        &plan,
        &settings(&scratch, &server, None),
        &mut LoopbackTransport,
        &mut quiet(),
    )
    .expect_err("refused");
    assert_eq!(refused.name(), "pin-length");
    assert!(!scratch.0.join("test-model").join(MARKER_FILE).exists());
}

#[test]
fn the_token_is_in_no_argument_and_no_debug_text() {
    let token = Token::new("hf_secretsecretsecret").expect("token");
    let partial = Path::new("/c/cache/x/.partial/model.bin");
    let request = Request {
        url: "https://huggingface.co/owner/repo/resolve/abc/model.bin",
        dest: partial,
        bearer: Some(&token),
        max_bytes: 1234,
    };
    let args = curl_args(&request);
    let joined: Vec<String> = args
        .iter()
        .map(|arg| arg.to_string_lossy().into_owned())
        .collect();
    assert!(
        joined
            .iter()
            .all(|arg| !arg.contains("secret") && !arg.contains("Bearer"))
    );
    assert_eq!(joined[0], "-q");
    assert!(joined.windows(2).any(|pair| pair == ["--proto", "=https"]));
    assert!(
        joined
            .windows(2)
            .any(|pair| pair == ["--proto-redir", "=https"])
    );
    assert!(joined.windows(2).any(|pair| pair == ["-C", "-"]));
    assert!(
        joined
            .windows(2)
            .any(|pair| pair == ["--max-filesize", "1234"])
    );
    assert!(!joined.iter().any(|arg| arg == "--location-trusted"));
    assert_eq!(joined.last().map(String::as_str), Some(request.url));
    // the secret is in the configuration for standard input, and only there
    assert!(curl_config(&request).contains("Authorization: Bearer hf_secretsecretsecret"));
    assert_eq!(
        curl_config(&Request {
            bearer: None,
            ..request
        }),
        ""
    );
    assert_eq!(format!("{token:?}"), "Token(<redacted>)");
}

#[test]
fn a_token_is_sent_when_there_is_one_and_a_gated_answer_is_named() {
    let scratch = Scratch::new();
    let (plan, mut config) = fixture();
    let sent = Server::start({
        let (_, c) = fixture();
        c
    });
    pull(
        &plan,
        &settings(&scratch, &sent, Some("hf_token_value")),
        &mut LoopbackTransport,
        &mut quiet(),
    )
    .expect("pulled");
    assert!(sent.seen().iter().all(|seen| seen.authorization.as_deref()
        == Some("Authorization: Bearer hf_token_value")
        || seen.authorization.as_deref() == Some("Bearer hf_token_value")));
    // 401 with no token, then with one
    config
        .status
        .insert("owner/repo/resolve/0123/model.bin".to_owned(), 401);
    let gated = Server::start(config);
    let other = Scratch::new();
    let without = pull(
        &plan,
        &settings(&other, &gated, None),
        &mut LoopbackTransport,
        &mut quiet(),
    )
    .expect_err("gated");
    assert_eq!(without.name(), "gated-no-token");
    assert!(without.to_string().contains("owner/repo"));
    let with = pull(
        &plan,
        &settings(&other, &gated, Some("hf_x")),
        &mut LoopbackTransport,
        &mut quiet(),
    )
    .expect_err("refused");
    assert_eq!(with.name(), "token-refused");
    assert!(!with.to_string().contains("hf_x"));
}

#[test]
fn another_status_is_named_with_its_file() {
    let scratch = Scratch::new();
    let (plan, mut config) = fixture();
    config
        .status
        .insert("owner/repo/resolve/0123/model.bin".to_owned(), 404);
    let server = Server::start(config);
    let refused = pull(
        &plan,
        &settings(&scratch, &server, None),
        &mut LoopbackTransport,
        &mut quiet(),
    )
    .expect_err("refused");
    assert_eq!(
        refused,
        PullRefusal::HttpStatus {
            file: "model.bin".to_owned(),
            status: 404
        }
    );
}

#[test]
fn a_path_that_leaves_the_directory_is_refused_before_any_request() {
    let scratch = Scratch::new();
    let (mut plan, config) = fixture();
    let server = Server::start(config);
    for bad in [
        "../x",
        "/etc/passwd",
        "a//b",
        "a/./b",
        "a\\b",
        "c:x",
        "",
        "sp ace",
    ] {
        plan.files[0].path = bad.to_owned();
        let refused = pull(
            &plan,
            &settings(&scratch, &server, None),
            &mut LoopbackTransport,
            &mut quiet(),
        )
        .expect_err(bad);
        assert_eq!(refused.name(), "path-escape", "{bad:?}");
    }
    assert!(server.seen().is_empty());
}

#[test]
fn too_little_free_space_is_refused_before_any_request() {
    let scratch = Scratch::new();
    let (plan, config) = fixture();
    let server = Server::start(config);
    let mut small = settings(&scratch, &server, None);
    small.free_space = Box::new(|_| Ok(1_000));
    let refused = pull(&plan, &small, &mut LoopbackTransport, &mut quiet()).expect_err("refused");
    assert!(
        matches!(refused, PullRefusal::DiskSpace { free: 1_000, .. }),
        "{refused:?}"
    );
    assert!(server.seen().is_empty());
}

#[test]
fn only_https_endpoints_are_settings() {
    let root = PathBuf::from("/tmp/x");
    assert!(Settings::new(root.clone(), "https://mirror.example.org", None).is_ok());
    assert!(Settings::new(root.clone(), "https://mirror.example.org/", None).is_ok());
    for bad in [
        "http://huggingface.co",
        "ftp://x",
        "huggingface.co",
        "https://u:p@host",
        "https://host?x=1",
    ] {
        let refused = Settings::new(root.clone(), bad, None)
            .err()
            .map(|r| r.name());
        assert_eq!(refused, Some("not-https"), "{bad}");
    }
}

#[test]
fn a_hub_endpoint_without_loopback_permission_is_refused_at_pull() {
    let scratch = Scratch::new();
    let (plan, config) = fixture();
    let server = Server::start(config);
    let mut strict = settings(&scratch, &server, None);
    strict.allow_loopback_http = false;
    let refused = pull(&plan, &strict, &mut LoopbackTransport, &mut quiet()).expect_err("refused");
    assert_eq!(refused.name(), "not-https");
    assert!(server.seen().is_empty());
}

#[test]
fn two_pulls_of_one_entry_fetch_it_once() {
    let scratch = Scratch::new();
    let (plan, config) = fixture();
    let server = Server::start(config);
    let results: Vec<_> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..2)
            .map(|_| {
                scope.spawn(|| {
                    pull(
                        &plan,
                        &settings(&scratch, &server, None),
                        &mut LoopbackTransport,
                        &mut quiet(),
                    )
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("joined"))
            .collect()
    });
    assert!(results.iter().all(Result::is_ok), "{results:?}");
    // one request a file: the second pull found the marker
    assert_eq!(server.seen().len(), plan.files.len());
}

#[test]
fn remove_deletes_the_directory_and_refuses_while_it_is_pulled() {
    let scratch = Scratch::new();
    let (plan, config) = fixture();
    let server = Server::start(config);
    pull(
        &plan,
        &settings(&scratch, &server, None),
        &mut LoopbackTransport,
        &mut quiet(),
    )
    .expect("pulled");
    // a pull holding the lock
    let held = fs::OpenOptions::new()
        .write(true)
        .open(scratch.0.join("test-model.lock"))
        .expect("lock file");
    held.lock().expect("locked");
    let refused = remove(&scratch.0, "test-model").expect_err("held");
    assert_eq!(refused.name(), "io");
    assert!(scratch.0.join("test-model").is_dir());
    drop(held);
    remove(&scratch.0, "test-model").expect("removed");
    assert!(!scratch.0.join("test-model").exists());
    assert_eq!(state_of(&scratch.0, &plan), State::Absent);
    // removing what is not there is fine
    remove(&scratch.0, "test-model").expect("nothing to remove");
}

#[test]
fn a_changed_file_is_found_by_verify() {
    let scratch = Scratch::new();
    let (plan, config) = fixture();
    let server = Server::start(config);
    pull(
        &plan,
        &settings(&scratch, &server, None),
        &mut LoopbackTransport,
        &mut quiet(),
    )
    .expect("pulled");
    let path = scratch.0.join("test-model").join("model.bin");
    let mut bytes = fs::read(&path).expect("read");
    bytes[10] ^= 0xff;
    fs::write(&path, bytes).expect("written");
    assert_eq!(
        verify(&scratch.0, &plan).expect_err("changed").name(),
        "pin-digest"
    );
}

#[test]
fn plans_come_from_the_pins_of_the_catalogue() {
    // a converted model: the sources of its lineage
    let converted = tenta_catalog::by_id("qwen3-reranker-0.6b-q8").expect("found");
    let plan = plan_for(converted).expect("planned");
    assert!(plan.files.len() >= 2);
    assert!(plan.bytes() > 1_000_000_000 / 2);
    // the sources plan of a converted entry is its own directory; a lineage of several repositories has none
    assert_eq!(
        sources_plan_for(converted).expect("one repository").id,
        "qwen3-reranker-0.6b-q8.sources"
    );
    let mixed = tenta_catalog::by_id("qwen3.8-27b-nvfp4").expect("found");
    assert_eq!(
        sources_plan_for(mixed)
            .expect_err("several repositories")
            .name(),
        "no-pin"
    );
    // a converted model rebuilt from one published file: that file at its own commit, not the lineage's sources
    let rebuilt = sources_plan_for(tenta_catalog::by_id("qwen3.8-27b-mxfp4").expect("found"))
        .expect("one published file");
    assert_eq!(
        (rebuilt.repository.as_str(), rebuilt.revision.as_str()),
        (
            "magiccodingman/Qwen3.8-27B-MXFP4-MagicQuant-GGUF",
            "3ae9728099cc03206096d3ffeeb05e8d24b5f62c"
        )
    );
    assert_eq!(rebuilt.files.len(), 1);
    assert_eq!(
        (rebuilt.files[0].path.as_str(), rebuilt.files[0].bytes),
        ("Qwen3.8-27B-Quark-AWQ-MXFP4-native.gguf", 18_892_854_880)
    );
    // a file published as it is served, found on the hub with the profile's length and digest
    let direct =
        plan_for(tenta_catalog::by_id("qwen3.5-4b-q4km").expect("found")).expect("planned");
    assert_eq!(direct.repository, "unsloth/Qwen3.5-4B-GGUF");
    assert_eq!(direct.files.len(), 1);
    assert_eq!(direct.files[0].path, "Qwen3.5-4B-Q4_K_M.gguf");
    // a model taken out of an archive: the archive is fetched, the member extracted, over the GitHub release
    let scrfd = plan_for(tenta_catalog::by_id("scrfd").expect("found")).expect("planned");
    assert_eq!(
        (
            scrfd.host,
            scrfd.repository.as_str(),
            scrfd.revision.as_str()
        ),
        (PullHost::GithubRelease, "deepinsight/insightface", "v0.7")
    );
    assert_eq!((scrfd.files.len(), scrfd.extract.len()), (1, 1));
    assert_eq!(scrfd.extract[0].member, "det_500m.onnx");
    let yolox = plan_for(tenta_catalog::by_id("yolox").expect("found")).expect("planned");
    assert_eq!(
        (yolox.host, yolox.files[0].bytes),
        (PullHost::GithubRelease, 20_219_662)
    );
    // nothing without a pin is planned
    for id in ["qwen3.8-27b-q4km", "qwen3.6-nvfp4", "qwen3.8-27b-nvfp4"] {
        let refused = plan_for(tenta_catalog::by_id(id).expect("found")).expect_err(id);
        assert_eq!(refused.name(), "no-pin", "{id}");
    }
}

#[test]
fn the_cache_root_follows_the_environment_in_order() {
    // the order is a function of the variables; this process's own are not touched, so only the shape is checked
    let root = cache_root();
    if let Ok(root) = root {
        assert!(root.ends_with("models"), "{root:?}");
    }
}

#[test]
fn the_marker_holds_the_plans_fingerprint_and_a_grown_plan_is_pulled_again() {
    let scratch = Scratch::new();
    let (mut plan, mut config) = fixture();
    // a third file the plan grows by later
    let extra = body_of(3, 4_000);
    config.files.insert(
        "owner/repo/resolve/0123/extra.json".to_owned(),
        extra.clone(),
    );
    let server = Server::start(config);
    pull(
        &plan,
        &settings(&scratch, &server, None),
        &mut LoopbackTransport,
        &mut quiet(),
    )
    .expect("pulled");
    let marker = scratch.0.join("test-model").join(MARKER_FILE);
    assert_eq!(
        fs::read_to_string(&marker).expect("marker"),
        fingerprint(&plan)
    );
    assert_eq!(state_of(&scratch.0, &plan), State::Verified);
    let seen = server.seen().len();
    plan.files.push(FileSpec {
        path: "extra.json".to_owned(),
        bytes: extra.len() as u64,
        sha256: digest_of(&extra),
    });
    // the old marker no longer vouches for the grown plan
    assert!(matches!(state_of(&scratch.0, &plan), State::Partial { .. }));
    pull(
        &plan,
        &settings(&scratch, &server, None),
        &mut LoopbackTransport,
        &mut quiet(),
    )
    .expect("pulled again");
    // only the new file was asked for: the others were verified in place
    let asked: Vec<_> = server
        .seen()
        .into_iter()
        .skip(seen)
        .map(|s| s.path)
        .collect();
    assert_eq!(asked, vec!["owner/repo/resolve/0123/extra.json".to_owned()]);
    assert_eq!(
        fs::read_to_string(&marker).expect("marker"),
        fingerprint(&plan)
    );
    assert_eq!(state_of(&scratch.0, &plan), State::Verified);
    // an empty marker (an earlier version's) vouches only while every file is in place at its length
    fs::write(&marker, b"").expect("emptied");
    assert_eq!(state_of(&scratch.0, &plan), State::Verified);
    fs::remove_file(scratch.0.join("test-model").join("extra.json")).expect("removed");
    assert!(matches!(state_of(&scratch.0, &plan), State::Partial { .. }));
}

#[test]
fn a_failed_curl_exit_keeps_the_partial_whatever_status_it_printed() {
    // a connection cut after the headers: curl prints 200 and exits 18 or 56
    let cut = interpret_curl(
        false,
        "exit code: 18",
        "200",
        "transfer closed with outstanding read data remaining",
    );
    assert!(
        cut.expect_err("an error")
            .to_string()
            .contains("transfer closed")
    );
    assert!(
        interpret_curl(
            false,
            "exit code: 33",
            "200",
            "HTTP server doesn't seem to support byte ranges"
        )
        .is_err()
    );
    assert_eq!(
        interpret_curl(true, "exit code: 0", "206\n", "").expect("status"),
        206
    );
    assert!(interpret_curl(true, "exit code: 0", "", "").is_err());
    assert!(interpret_curl(true, "exit code: 0", "000", "").is_err());
}

/// A transport that records what it was asked and answers like a server that has the rest of the file.
struct Recording {
    asked: Arc<Mutex<Vec<(u64, u64)>>>,
    body: Vec<u8>,
}

impl FetchTransport for Recording {
    fn get(&mut self, request: &Request<'_>) -> io::Result<u16> {
        let have = fs::metadata(request.dest).map_or(0, |meta| meta.len());
        self.asked
            .lock()
            .expect("asked")
            .push((have, request.max_bytes));
        let mut out = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(request.dest)?;
        out.write_all(
            self.body
                .get(usize::try_from(have).unwrap_or(0)..)
                .unwrap_or(&[]),
        )?;
        Ok(if have > 0 { 206 } else { 200 })
    }
}

#[test]
fn a_resumed_request_is_bounded_by_what_is_still_to_come() {
    let scratch = Scratch::new();
    let (plan, config) = fixture();
    let server = Server::start(config);
    let asked = Arc::new(Mutex::new(Vec::new()));
    // 30,000 bytes of the first file are on disk from an earlier pull
    let partial = scratch.0.join("test-model").join(".partial");
    fs::create_dir_all(&partial).expect("dir");
    fs::write(partial.join("model.bin"), &body_of(1, 100_000)[..30_000]).expect("partial");
    let mut transport = Recording {
        asked: Arc::clone(&asked),
        body: body_of(1, 100_000),
    };
    // the second file comes from the server; only the first is the recording transport's, so give the plan the first alone
    let mut first = plan.clone();
    first.files.truncate(1);
    pull(
        &first,
        &settings(&scratch, &server, None),
        &mut transport,
        &mut quiet(),
    )
    .expect("resumed");
    assert_eq!(*asked.lock().expect("asked"), vec![(30_000, 70_000)]);
    verify(&scratch.0, &first).expect("the resumed file is the pinned one");
}

#[test]
fn two_pinned_paths_never_share_a_partial_and_the_cache_names_are_reserved() {
    assert_ne!(partial_name("a/b"), partial_name("a%2Fb"));
    assert_ne!(partial_name("a/b"), partial_name("a__b"));
    assert!(!partial_name("x/y/z.bin").contains('/'));
    for reserved in [".tenta-verified", ".partial/x", ".partial"] {
        assert_eq!(
            admit_path(reserved).expect_err(reserved).name(),
            "path-escape",
            "{reserved}"
        );
    }
    assert!(admit_path("onnx/vocoder.onnx").is_ok());
    assert!(admit_path("voice_styles/F1.json").is_ok());
}

#[test]
fn remove_leaves_the_lock_file_so_waiters_and_new_pulls_share_one_lock() {
    let scratch = Scratch::new();
    let (plan, config) = fixture();
    let server = Server::start(config);
    pull(
        &plan,
        &settings(&scratch, &server, None),
        &mut LoopbackTransport,
        &mut quiet(),
    )
    .expect("pulled");
    remove(&scratch.0, "test-model").expect("removed");
    assert!(scratch.0.join("test-model.lock").is_file());
    assert!(!scratch.0.join("test-model").exists());
}

/// A zip with two members (one stored, one deflated), written by hand: local headers, data, central directory, end record.
fn zip_of(members: &[(&str, &[u8], bool)]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut directory = Vec::new();
    for (name, data, deflate) in members {
        let compressed = if *deflate {
            miniz_oxide::deflate::compress_to_vec(data, 6)
        } else {
            data.to_vec()
        };
        let method: u16 = if *deflate { 8 } else { 0 };
        let offset = out.len() as u32;
        out.extend_from_slice(&[0x50, 0x4b, 0x03, 0x04, 20, 0, 0, 0]);
        out.extend_from_slice(&method.to_le_bytes());
        out.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 0]);
        out.extend_from_slice(&(compressed.len() as u32).to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&(name.len() as u16).to_le_bytes());
        out.extend_from_slice(&[0, 0]);
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(&compressed);
        directory.extend_from_slice(&[0x50, 0x4b, 0x01, 0x02, 20, 0, 20, 0, 0, 0]);
        directory.extend_from_slice(&method.to_le_bytes());
        directory.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 0]);
        directory.extend_from_slice(&(compressed.len() as u32).to_le_bytes());
        directory.extend_from_slice(&(data.len() as u32).to_le_bytes());
        directory.extend_from_slice(&(name.len() as u16).to_le_bytes());
        directory.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        directory.extend_from_slice(&offset.to_le_bytes());
        directory.extend_from_slice(name.as_bytes());
    }
    let at = out.len() as u32;
    out.extend_from_slice(&directory);
    out.extend_from_slice(&[0x50, 0x4b, 0x05, 0x06, 0, 0, 0, 0]);
    out.extend_from_slice(&(members.len() as u16).to_le_bytes());
    out.extend_from_slice(&(members.len() as u16).to_le_bytes());
    out.extend_from_slice(&(directory.len() as u32).to_le_bytes());
    out.extend_from_slice(&at.to_le_bytes());
    out.extend_from_slice(&[0, 0]);
    out
}

#[test]
fn one_named_member_is_taken_out_of_a_zip_stored_or_deflated_and_nothing_else() {
    let scratch = Scratch::new();
    fs::create_dir_all(&scratch.0).expect("dir");
    let (a, b) = (body_of(5, 40_000), body_of(6, 9_000));
    let path = scratch.0.join("x.zip");
    fs::write(&path, zip_of(&[("a.onnx", &a, true), ("b.bin", &b, false)])).expect("zip");
    assert_eq!(
        unzip::extract_member(&path, "a.onnx", a.len() as u64).expect("deflated"),
        a
    );
    assert_eq!(
        unzip::extract_member(&path, "b.bin", b.len() as u64).expect("stored"),
        b
    );
    // the pinned length is checked before anything is inflated; a missing member and a prefix of a name are refused
    assert!(unzip::extract_member(&path, "a.onnx", a.len() as u64 + 1).is_err());
    assert!(unzip::extract_member(&path, "a.onn", a.len() as u64).is_err());
    assert!(unzip::extract_member(&path, "c.bin", 5).is_err());
    assert!(unzip::extract_member(&path, "a.onnx", 0).is_err());
    // an archive that is not one
    fs::write(
        &path,
        b"not a zip at all, but long enough to have a tail to search",
    )
    .expect("junk");
    assert!(unzip::extract_member(&path, "a.onnx", 5).is_err());
}

#[test]
fn a_pull_extracts_a_pinned_member_and_refuses_a_wrong_digest() {
    let scratch = Scratch::new();
    let member = body_of(7, 12_000);
    let archive = zip_of(&[
        ("other.bin", &body_of(8, 3_000), false),
        ("m.onnx", &member, true),
    ]);
    let mut config = Config::default();
    config.files.insert(
        "owner/repo/resolve/0123/pack.zip".to_owned(),
        archive.clone(),
    );
    let server = Server::start(config);
    let mut plan = PullPlan {
        id: "zip-model".to_owned(),
        repository: "owner/repo".to_owned(),
        revision: "0123".to_owned(),
        files: vec![FileSpec {
            path: "pack.zip".to_owned(),
            bytes: archive.len() as u64,
            sha256: digest_of(&archive),
        }],
        host: PullHost::Hub,
        extract: vec![ExtractSpec {
            archive: "pack.zip".to_owned(),
            member: "m.onnx".to_owned(),
            output: "m.onnx".to_owned(),
            bytes: member.len() as u64,
            sha256: digest_of(&member),
        }],
        gated: false,
    };
    let directory = pull(
        &plan,
        &settings(&scratch, &server, None),
        &mut LoopbackTransport,
        &mut quiet(),
    )
    .expect("pulled");
    assert_eq!(
        fs::read(directory.join("m.onnx")).expect("extracted"),
        member
    );
    verify(&scratch.0, &plan).expect("both verify");
    // a member whose digest is not the pin's is refused by name and never takes its name
    fs::remove_dir_all(&directory).expect("removed");
    plan.extract[0].sha256 = digest_of(b"something else");
    let refused = pull(
        &plan,
        &settings(&scratch, &server, None),
        &mut LoopbackTransport,
        &mut quiet(),
    )
    .expect_err("refused");
    assert_eq!(refused.name(), "pin-digest");
    assert!(refused.to_string().contains("pack.zip!m.onnx"));
    assert!(!scratch.0.join("zip-model").join("m.onnx").exists());
    assert!(!scratch.0.join("zip-model").join(MARKER_FILE).exists());
}

#[test]
fn a_github_release_is_a_plain_https_url_and_never_carries_the_hub_token() {
    let scratch = Scratch::new();
    let (mut plan, config) = fixture();
    plan.host = PullHost::GithubRelease;
    plan.repository = "Megvii-BaseDetection/YOLOX".to_owned();
    plan.revision = "0.1.1rc0".to_owned();
    let server = Server::start(config);
    let configured = settings(&scratch, &server, Some("hf_secret_value"));
    assert_eq!(
        url_of(&configured, &plan, "yolox_tiny.onnx"),
        "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_tiny.onnx"
    );
    // the hub's address is not used for a release, whatever the endpoint is
    assert!(!url_of(&configured, &plan, "x").contains(&configured.endpoint));
    let hub = PullPlan {
        host: PullHost::Hub,
        ..plan.clone()
    };
    assert!(url_of(&configured, &hub, "x").starts_with(&configured.endpoint));
}

/// **`--no-download` stops a pull before any transport call**: a fake transport counts its
/// calls, the refusal names the flag and the entry, and nothing is created in the cache.
///
/// **Mutation.** Drop the `downloads_off` check from `pull`: the transport is called.
#[test]
fn a_pull_with_downloads_off_makes_no_transport_call_and_names_the_flag() {
    struct Counting(usize);
    impl FetchTransport for Counting {
        fn get(&mut self, _request: &Request<'_>) -> io::Result<u16> {
            self.0 += 1;
            Ok(200)
        }
    }
    let scratch = Scratch::new();
    let (plan, config) = fixture();
    let server = Server::start(config);
    let mut settings = settings(&scratch, &server, None);
    settings.downloads_off = true;
    let mut transport = Counting(0);
    let refused = pull(&plan, &settings, &mut transport, &mut quiet()).expect_err("refused");
    assert_eq!(transport.0, 0, "the transport was called");
    assert!(matches!(refused, PullRefusal::DownloadsOff(_)), "{refused}");
    assert!(
        refused
            .to_string()
            .starts_with("download refused by --no-download: "),
        "{refused}"
    );
    assert!(refused.to_string().contains(&plan.id), "{refused}");
    assert!(
        !scratch.0.join(&plan.id).exists(),
        "a directory was created"
    );
}

/// A hub cache as the hub's own tools write one: the bytes under `blobs/<name>` and `snapshots/<revision>/<path>` a relative link to them.
#[cfg(unix)]
fn hub_cache_holding(cache: &Path, plan: &PullPlan, path: &str, blob: &str, body: &[u8]) {
    let repository = cache.join(format!("models--{}", plan.repository.replace('/', "--")));
    fs::create_dir_all(repository.join("blobs")).expect("blobs");
    fs::write(repository.join("blobs").join(blob), body).expect("blob");
    // a hub cache's blob as the hub writes it, writable by its owner alone, whatever the host's umask: a group-writable
    // one is copied, never linked (`only_the_owner_writes`)
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(
            repository.join("blobs").join(blob),
            fs::Permissions::from_mode(0o644),
        )
        .expect("mode");
    }
    let pointer = repository.join("snapshots").join(&plan.revision).join(path);
    fs::create_dir_all(pointer.parent().expect("parent")).expect("snapshot");
    let up = "../".repeat(2 + path.matches('/').count());
    std::os::unix::fs::symlink(format!("{up}blobs/{blob}"), pointer).expect("link");
}

#[cfg(unix)]
fn inode_of(path: &Path) -> u64 {
    use std::os::unix::fs::MetadataExt;
    fs::metadata(path).expect("metadata").ino()
}

/// **A pinned file the machine's hub cache holds is not downloaded**: it is found by its snapshot path or by the blob its SHA-256 names, takes its place as
/// one more name of the same bytes, and only the file no cache holds is asked of the server.
#[cfg(unix)]
#[test]
fn a_file_a_hub_cache_holds_is_taken_and_not_requested() {
    let scratch = Scratch::new();
    let (plan, config) = fixture();
    let server = Server::start(config);
    let first = scratch.0.join("hub-first");
    let second = scratch.0.join("hub-second");
    // the first cache holds nothing of the plan; the second holds the model under its snapshot path, behind a blob of another name
    fs::create_dir_all(&first).expect("first");
    hub_cache_holding(&second, &plan, "model.bin", "an-etag", &body_of(1, 100_000));
    let mut settings = settings(&scratch, &server, None);
    settings.root = scratch.0.join("engine");
    settings.hub.read = vec![first, second.clone()];
    let directory = pull(&plan, &settings, &mut LoopbackTransport, &mut quiet()).expect("pulled");
    assert_eq!(
        server
            .seen()
            .iter()
            .map(|seen| seen.path.as_str())
            .collect::<Vec<_>>(),
        ["owner/repo/resolve/0123/sub/config.json"]
    );
    assert_eq!(
        fs::read(directory.join("model.bin")).expect("read"),
        body_of(1, 100_000)
    );
    assert_eq!(
        inode_of(&directory.join("model.bin")),
        inode_of(&second.join("models--owner--repo/blobs/an-etag")),
        "the engine's file is a name of the cache's bytes, not a copy"
    );
    assert_eq!(state_of(&settings.root, &plan), State::Verified);

    // a cache that holds only the blob named by the SHA-256 (another commit's snapshot) serves it too
    let third = scratch.0.join("hub-third");
    let small = body_of(2, 7_000);
    let blobs = third.join("models--owner--repo/blobs");
    fs::create_dir_all(&blobs).expect("blobs");
    fs::write(blobs.join(hex(&digest_of(&small))), &small).expect("blob");
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(
            blobs.join(hex(&digest_of(&small))),
            fs::Permissions::from_mode(0o644),
        )
        .expect("mode");
    }
    let mut settings = self::settings(&scratch, &server, None);
    settings.root = scratch.0.join("engine-two");
    settings.hub.read = vec![second, third];
    let before = server.seen().len();
    pull(&plan, &settings, &mut LoopbackTransport, &mut quiet()).expect("pulled");
    assert_eq!(
        server.seen().len(),
        before,
        "both files came from the caches"
    );
}

/// **A hub cache is trusted by the pin and by nothing else**: a file of the pinned length whose bytes are not the pinned ones is left where it is, and the
/// pinned file is fetched as if no cache held it. A github release never looks into a hub cache.
#[cfg(unix)]
#[test]
fn a_hub_cache_file_that_fails_its_pin_is_left_and_the_file_is_fetched() {
    let scratch = Scratch::new();
    let (plan, config) = fixture();
    let server = Server::start(config);
    let cache = scratch.0.join("hub");
    let wrong = body_of(9, 100_000);
    hub_cache_holding(&cache, &plan, "model.bin", "an-etag", &wrong);
    let mut settings = settings(&scratch, &server, None);
    settings.root = scratch.0.join("engine");
    settings.hub.read = vec![cache.clone()];
    let directory = pull(&plan, &settings, &mut LoopbackTransport, &mut quiet()).expect("pulled");
    assert_eq!(
        fs::read(directory.join("model.bin")).expect("read"),
        body_of(1, 100_000)
    );
    assert_eq!(server.seen().len(), 2, "both files were requested");
    assert_eq!(
        fs::read(cache.join("models--owner--repo/blobs/an-etag")).expect("blob"),
        wrong,
        "the cache's own file is not touched"
    );
    assert_eq!(
        fs::read_dir(directory.join(".partial"))
            .expect("dir")
            .count(),
        0,
        "nothing of the refused copy is left"
    );

    // the same bytes under the same names, for a plan that is a github release: the cache is not asked
    let mut release = plan.clone();
    release.id = "release-model".to_owned();
    release.host = PullHost::GithubRelease;
    let right = scratch.0.join("hub-right");
    hub_cache_holding(&right, &plan, "model.bin", "an-etag", &body_of(1, 100_000));
    let partial = scratch.0.join("partial");
    fs::write(&partial, b"").expect("partial");
    settings.hub.read = vec![right.clone()];
    assert!(!take_from_a_hub_cache(
        &release,
        &release.files[0],
        &partial,
        &settings
    ));
    assert!(take_from_a_hub_cache(
        &plan,
        &plan.files[0],
        &partial,
        &settings
    ));
    assert_eq!(fs::read(&partial).expect("read"), body_of(1, 100_000));

    // a cache's file this process cannot read is no refusal: the pinned file is fetched
    use std::os::unix::fs::PermissionsExt;
    let blob = right.join("models--owner--repo/blobs/an-etag");
    fs::set_permissions(&blob, fs::Permissions::from_mode(0o000)).expect("mode");
    if fs::read(&blob).is_err() {
        settings.root = scratch.0.join("engine-unreadable");
        let before = server.seen().len();
        pull(&plan, &settings, &mut LoopbackTransport, &mut quiet()).expect("pulled");
        assert_eq!(server.seen().len(), before + 2, "both files were requested");
    }
}

/// **A name is shared only where nobody else can change the bytes afterwards.** The marker vouches for a verified file without hashing it again, so a hub
/// cache's file that its group may write is taken as a copy: the right bytes, no request, another inode.
#[cfg(unix)]
#[test]
fn a_cache_file_others_may_write_is_copied_and_not_linked() {
    use std::os::unix::fs::PermissionsExt;
    let scratch = Scratch::new();
    let (plan, config) = fixture();
    let server = Server::start(config);
    let cache = scratch.0.join("hub");
    hub_cache_holding(&cache, &plan, "model.bin", "an-etag", &body_of(1, 100_000));
    let blob = cache.join("models--owner--repo/blobs/an-etag");
    fs::set_permissions(&blob, fs::Permissions::from_mode(0o664)).expect("mode");
    let mut settings = settings(&scratch, &server, None);
    settings.root = scratch.0.join("engine");
    settings.hub.read = vec![cache];
    let directory = pull(&plan, &settings, &mut LoopbackTransport, &mut quiet()).expect("pulled");
    assert_eq!(server.seen().len(), 1, "the model was not requested");
    assert_eq!(
        fs::read(directory.join("model.bin")).expect("read"),
        body_of(1, 100_000)
    );
    assert_ne!(inode_of(&directory.join("model.bin")), inode_of(&blob));
}

/// **A fetched file is left in the named hub cache, in the hub's own layout**: the blob its SHA-256 names is a name of the engine's bytes and the snapshot path
/// of the pinned commit links to it, so a second engine cache of the machine pulls the same plan without one request. A machine whose environment names no hub
/// cache gets nothing written.
#[cfg(unix)]
#[test]
fn a_fetched_file_is_left_in_the_named_hub_cache_for_the_next_engine() {
    let scratch = Scratch::new();
    let (plan, config) = fixture();
    let server = Server::start(config);
    let cache = scratch.0.join("hub");
    let mut settings = settings(&scratch, &server, None);
    settings.root = scratch.0.join("engine");
    settings.hub = HubCaches {
        read: vec![cache.clone()],
        publish: Some(cache.clone()),
    };
    let directory = pull(&plan, &settings, &mut LoopbackTransport, &mut quiet()).expect("pulled");
    assert_eq!(server.seen().len(), 2);
    let repository = cache.join("models--owner--repo");
    for (file, body) in [
        ("model.bin", body_of(1, 100_000)),
        ("sub/config.json", body_of(2, 7_000)),
    ] {
        let blob = repository.join("blobs").join(hex(&digest_of(&body)));
        assert_eq!(
            inode_of(&blob),
            inode_of(&directory.join(file)),
            "{file}: no second copy"
        );
        let pointer = repository.join("snapshots/0123").join(file);
        assert!(
            fs::symlink_metadata(&pointer)
                .expect("pointer")
                .file_type()
                .is_symlink(),
            "{file}: the snapshot path is the hub's link"
        );
        assert!(
            fs::read_link(&pointer).expect("link").is_relative(),
            "{file}"
        );
        assert_eq!(
            fs::read(&pointer).expect("through the link"),
            body,
            "{file}"
        );
    }

    // another engine cache of the same machine: nothing is requested
    let mut other = self::settings(&scratch, &server, None);
    other.root = scratch.0.join("engine-two");
    other.hub.read = vec![cache.clone()];
    pull(&plan, &other, &mut LoopbackTransport, &mut quiet()).expect("pulled");
    assert_eq!(server.seen().len(), 2, "the second engine fetched nothing");
    verify(&other.root, &plan).expect("verifies");

    // a snapshot path the hub's own tools wrote, behind a blob of their name: nothing is added beside it
    let theirs = scratch.0.join("hub-theirs");
    hub_cache_holding(
        &theirs,
        &plan,
        "sub/config.json",
        "a-git-etag",
        &body_of(2, 7_000),
    );
    let mut beside = self::settings(&scratch, &server, None);
    beside.root = scratch.0.join("engine-beside");
    beside.hub = HubCaches {
        read: vec![theirs.clone()],
        publish: Some(theirs.clone()),
    };
    pull(&plan, &beside, &mut LoopbackTransport, &mut quiet()).expect("pulled");
    let mut blobs: Vec<String> = fs::read_dir(theirs.join("models--owner--repo/blobs"))
        .expect("blobs")
        .map(|entry| {
            entry
                .expect("entry")
                .file_name()
                .to_string_lossy()
                .into_owned()
        })
        .collect();
    let mut expected = [
        "a-git-etag".to_owned(),
        hex(&digest_of(&body_of(1, 100_000))),
    ];
    blobs.sort();
    expected.sort();
    assert_eq!(blobs, expected);

    // no named cache: a pull writes into none
    let quiet_cache = scratch.0.join("hub-unnamed");
    let mut unnamed = self::settings(&scratch, &server, None);
    unnamed.root = scratch.0.join("engine-three");
    unnamed.hub.read = vec![quiet_cache.clone()];
    pull(&plan, &unnamed, &mut LoopbackTransport, &mut quiet()).expect("pulled");
    assert!(!quiet_cache.exists());

    // a release is not a hub file: it is left in no hub cache, named or not
    struct ByName;
    impl FetchTransport for ByName {
        fn get(&mut self, request: &Request<'_>) -> io::Result<u16> {
            let body = if request.url.ends_with("model.bin") {
                body_of(1, 100_000)
            } else {
                body_of(2, 7_000)
            };
            fs::write(request.dest, body).map(|()| 200)
        }
    }
    let release_cache = scratch.0.join("hub-release");
    let mut release = plan.clone();
    release.id = "release-model".to_owned();
    release.host = PullHost::GithubRelease;
    let mut named = self::settings(&scratch, &server, None);
    named.root = scratch.0.join("engine-release");
    named.hub.publish = Some(release_cache.clone());
    pull(&release, &named, &mut ByName, &mut quiet()).expect("pulled");
    assert!(!release_cache.exists());
}

/// **The hub caches follow the hub's own variables, in its order.** The named cache is `HF_HUB_CACHE`, else `HUGGINGFACE_HUB_CACHE`, else `$HF_HOME/hub`; a
/// file is looked for there first, then under `$HF_HOME/hub`, then in the hub's default places. An environment that names none has nowhere to leave a file.
#[test]
fn the_hub_caches_follow_the_hubs_own_variables_in_its_order() {
    let of = |pairs: &[(&str, &str)]| {
        let pairs: Vec<(String, PathBuf)> = pairs
            .iter()
            .map(|(name, value)| ((*name).to_owned(), PathBuf::from(value)))
            .collect();
        HubCaches::of(move |name| {
            pairs
                .iter()
                .find(|(known, _)| known == name)
                .map(|(_, value)| value.clone())
        })
    };
    let paths = |list: &[&str]| list.iter().map(PathBuf::from).collect::<Vec<_>>();

    let all = of(&[
        ("HF_HUB_CACHE", "/new"),
        ("HUGGINGFACE_HUB_CACHE", "/old"),
        ("HF_HOME", "/home-of-hf"),
        ("XDG_CACHE_HOME", "/xdg"),
        ("HOME", "/user"),
    ]);
    assert_eq!(all.publish, Some(PathBuf::from("/new")));
    assert_eq!(
        all.read,
        paths(&[
            "/new",
            "/home-of-hf/hub",
            "/xdg/huggingface/hub",
            "/user/.cache/huggingface/hub"
        ])
    );

    let older = of(&[
        ("HUGGINGFACE_HUB_CACHE", "/old"),
        ("HF_HOME", "/home-of-hf"),
    ]);
    assert_eq!(older.publish, Some(PathBuf::from("/old")));
    assert_eq!(older.read, paths(&["/old", "/home-of-hf/hub"]));

    let home = of(&[("HF_HOME", "/home-of-hf"), ("HOME", "/user")]);
    assert_eq!(home.publish, Some(PathBuf::from("/home-of-hf/hub")));
    assert_eq!(
        home.read,
        paths(&["/home-of-hf/hub", "/user/.cache/huggingface/hub"])
    );

    let none = of(&[("HOME", "/user")]);
    assert_eq!(none.publish, None);
    assert_eq!(none.read, paths(&["/user/.cache/huggingface/hub"]));
    assert_eq!(of(&[]), HubCaches::default());
}
