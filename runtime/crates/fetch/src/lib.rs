// =============================================================================
// File: lib.rs
// Description: The downloader of the model catalogue (TF-P02-137): pinned files from Hugging Face into a private cache, with resume, a token that stays out of every log and argument list, progress, a free-space check, and a SHA-256 pin on every file before it takes its name.
// Example: let plan = tenta_fetch::plan_for(&tenta_catalog::by_id("whisper-base").unwrap())?; tenta_fetch::pull(&plan, &settings, &mut transport, &mut progress)?;
// =============================================================================
#![forbid(unsafe_code)]

//! **What a download is allowed to do.** A [`PullPlan`] names the files of one catalogue entry, each pinned by length and SHA-256; [`pull`] writes them into
//! `<cache>/<id>/` through a private directory and a `.partial` area, checks length and digest from the bytes on disk, and only then gives a file its name. The
//! `.tenta-verified` marker is written last. A wrong pin deletes the file and ends the pull with a named [`PullRefusal`]. Nothing a download contains is executed
//! or interpreted here.
//!
//! **The token.** [`Token`] has no `Display` and a redacting `Debug`; the curl transport hands it to the child through a configuration read from standard
//! input, so it is in no argument list, no URL and no log line; curl does not forward it to another host on a redirect (the hub's CDN is fetched without it).
//!
//! **The hub's own cache.** A pinned hub file that a Hugging Face cache of this machine already holds is taken from it instead of downloaded, and a file
//! fetched here is left in the cache the environment names, so one copy serves every engine of the machine ([`HubCaches`]). Such a file is trusted as a
//! downloaded one is, by its length and digest.
//!
//! **Resume.** The partial file of a pull is kept; the next pull asks the transport to continue from its length. The whole file is hashed at the end, so a
//! resumed file is trusted only once its digest matches.

use std::ffi::OsString;
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use sha2::{Digest, Sha256};
use tenta_catalog::{Acquire, ModelEntry, Pin, SourceHost};

/// The file a cache directory holds once every pinned file in it was verified.
pub const MARKER_FILE: &str = ".tenta-verified";
pub use hub_cache::HubCaches;
/// The one switch that forbids every download (`--no-download`), for the callers that fetch beside this crate.
pub use tenta_core_types::download;

/// The default endpoint; `HF_ENDPOINT` may name another **https** one (a user's mirror). Pins decide what is accepted either way.
pub const DEFAULT_ENDPOINT: &str = "https://huggingface.co";

/// **Why a pull ended**, by name. The CLI prints `name()` first, then the detail.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PullRefusal {
    /// The id names nothing in the catalogue.
    UnknownId(String),
    /// The entry pins no file (yet), or needs a step this downloader does not do.
    NoPin(String),
    /// The cache volume has less free space than the pull needs.
    DiskSpace { need: u64, free: u64 },
    /// The hub refused with 401 or 403 and no token was available.
    GatedNoToken { repository: String },
    /// The hub refused the token that was sent.
    TokenRefused { repository: String },
    /// The hub answered a status other than 200 and 206.
    HttpStatus { file: String, status: u16 },
    /// The file's length is not the pin's.
    PinLength { file: String, want: u64, got: u64 },
    /// The file's SHA-256 is not the pin's.
    PinDigest {
        file: String,
        want: String,
        got: String,
    },
    /// A pinned path leaves the entry's directory.
    PathEscape(String),
    /// The endpoint is not https.
    NotHttps(String),
    /// Downloads are switched off (`--no-download`); the text names what was refused.
    DownloadsOff(String),
    /// A file system or transport error, with its text.
    Io(String),
}

impl PullRefusal {
    /// The name the CLI and the API print.
    #[must_use]
    pub const fn name(&self) -> &'static str {
        match self {
            Self::UnknownId(_) => "unknown-id",
            Self::NoPin(_) => "no-pin",
            Self::DiskSpace { .. } => "disk-space",
            Self::GatedNoToken { .. } => "gated-no-token",
            Self::TokenRefused { .. } => "token-refused",
            Self::HttpStatus { .. } => "http-status",
            Self::PinLength { .. } => "pin-length",
            Self::PinDigest { .. } => "pin-digest",
            Self::PathEscape(_) => "path-escape",
            Self::NotHttps(_) => "not-https",
            Self::DownloadsOff(_) => "downloads-off",
            Self::Io(_) => "io",
        }
    }
}

impl std::fmt::Display for PullRefusal {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let name = self.name();
        match self {
            Self::UnknownId(id) => write!(formatter, "{name}: `{id}` is not in the catalogue"),
            Self::NoPin(why) => write!(formatter, "{name}: {why}"),
            Self::DiskSpace { need, free } => write!(
                formatter,
                "{name}: the pull needs {need} bytes and the cache volume has {free} free"
            ),
            Self::GatedNoToken { repository } => write!(
                formatter,
                "{name}: {repository} asks for a token; set HF_TOKEN or sign in with the hub's own tool"
            ),
            Self::TokenRefused { repository } => {
                write!(formatter, "{name}: {repository} refused the token")
            }
            Self::HttpStatus { file, status } => {
                write!(formatter, "{name}: {file} answered {status}")
            }
            Self::PinLength { file, want, got } => write!(
                formatter,
                "{name}: {file} is {got} bytes and its pin says {want}"
            ),
            Self::PinDigest { file, want, got } => write!(
                formatter,
                "{name}: {file} hashes to {got} and its pin says {want}"
            ),
            Self::PathEscape(path) => write!(formatter, "{name}: `{path}` leaves the directory"),
            Self::NotHttps(endpoint) => {
                write!(formatter, "{name}: `{endpoint}` is not an https address")
            }
            Self::DownloadsOff(text) => formatter.write_str(text),
            Self::Io(text) => write!(formatter, "{name}: {text}"),
        }
    }
}

impl From<io::Error> for PullRefusal {
    fn from(error: io::Error) -> Self {
        Self::Io(error.to_string())
    }
}

/// **A hub token.** No `Display`, a redacting `Debug`: it cannot be printed by accident.
#[derive(Clone)]
pub struct Token(String);

impl Token {
    /// A token from its text; blank text is no token.
    #[must_use]
    pub fn new(text: &str) -> Option<Self> {
        let text = text.trim();
        (!text.is_empty()).then(|| Self(text.to_owned()))
    }

    /// The token from `HF_TOKEN`, else the hub tool's own token file (`$HF_HOME/token`, else `~/.cache/huggingface/token`).
    #[must_use]
    pub fn from_environment() -> Option<Self> {
        if let Some(text) = std::env::var("HF_TOKEN").ok().and_then(|t| Self::new(&t)) {
            return Some(text);
        }
        let home = std::env::var_os("HF_HOME").map(PathBuf::from).or_else(|| {
            std::env::var_os("HOME")
                .or_else(|| std::env::var_os("USERPROFILE"))
                .map(|home| PathBuf::from(home).join(".cache").join("huggingface"))
        })?;
        fs::read_to_string(home.join("token"))
            .ok()
            .and_then(|text| Self::new(&text))
    }

    fn header(&self) -> String {
        format!("Authorization: Bearer {}", self.0)
    }
}

impl std::fmt::Debug for Token {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("Token(<redacted>)")
    }
}

/// One file to fetch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileSpec {
    /// The path inside the repository and inside the entry's directory, `/`-separated.
    pub path: String,
    pub bytes: u64,
    pub sha256: [u8; 32],
}

/// Where a plan's files come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PullHost {
    /// The hub (or the endpoint of [`Settings`]); the token may be sent.
    Hub,
    /// A GitHub release; https only, and never a token.
    GithubRelease,
}

/// A member to take out of an archive the plan fetches.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExtractSpec {
    pub archive: String,
    pub member: String,
    pub output: String,
    pub bytes: u64,
    pub sha256: [u8; 32],
}

/// **What one pull fetches**: the files of an entry, from one repository at one commit, into `<cache>/<id>/`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PullPlan {
    pub id: String,
    pub repository: String,
    pub revision: String,
    pub files: Vec<FileSpec>,
    /// Where the files are served from.
    pub host: PullHost,
    /// Members taken out of fetched archives, each pinned by its own length and digest.
    pub extract: Vec<ExtractSpec>,
    /// Whether the entry is gated on the hub (a token is expected).
    pub gated: bool,
}

impl PullPlan {
    /// The bytes the files add up to.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.files.iter().map(|file| file.bytes).sum()
    }
}

fn decode_hex(text: &str) -> Option<[u8; 32]> {
    if text.len() != 64 {
        return None;
    }
    let mut out = [0_u8; 32];
    for (slot, pair) in out.iter_mut().zip(text.as_bytes().as_chunks::<2>().0) {
        let digit = |b: u8| match b {
            b'0'..=b'9' => Some(b - b'0'),
            b'a'..=b'f' => Some(b - b'a' + 10),
            _ => None,
        };
        *slot = digit(pair[0])? << 4 | digit(pair[1])?;
    }
    Some(out)
}

/// **What a verified directory's marker holds**: the SHA-256 of the plan (every path, length and digest, in order). A directory whose marker holds anything
/// else (an older plan, an empty file) is not trusted as complete: the next pull verifies the files in place, fetches what is missing and writes the marker again.
#[must_use]
pub fn fingerprint(plan: &PullPlan) -> String {
    let mut hasher = Sha256::new();
    for file in &plan.files {
        hasher.update(file.path.as_bytes());
        hasher.update([0]);
        hasher.update(file.bytes.to_le_bytes());
        hasher.update(file.sha256);
    }
    for spec in &plan.extract {
        hasher.update(spec.archive.as_bytes());
        hasher.update([0]);
        hasher.update(spec.member.as_bytes());
        hasher.update([0]);
        hasher.update(spec.output.as_bytes());
        hasher.update([0]);
        hasher.update(spec.bytes.to_le_bytes());
        hasher.update(spec.sha256);
    }
    hex(&hasher.finalize())
}

fn marker_matches(directory: &Path, plan: &PullPlan) -> bool {
    let Ok(text) = fs::read_to_string(directory.join(MARKER_FILE)) else {
        return false;
    };
    if text.trim() == fingerprint(plan) {
        return true;
    }
    // a marker an earlier version wrote (empty) vouches for the files it saw: it is trusted while every file of the plan is in place at its pinned length
    text.trim().is_empty()
        && plan.files.iter().all(|file| {
            fs::metadata(directory.join(&file.path)).is_ok_and(|meta| meta.len() == file.bytes)
        })
}

/// The lowercase hexadecimal of a digest.
#[must_use]
pub fn hex(digest: &[u8]) -> String {
    use std::fmt::Write as _;
    digest
        .iter()
        .fold(String::with_capacity(digest.len() * 2), |mut out, byte| {
            let _ = write!(out, "{byte:02x}");
            out
        })
}

/// **The plan an entry's pins make**, or why it has none. A converted entry's plan fetches its pinned *sources* (the conversion is the caller's next step);
/// the project's hosted copy, when it is configured, is a plan of its own that the caller tries first.
///
/// # Errors
/// [`PullRefusal::NoPin`] for an entry that pins nothing; [`PullRefusal::PathEscape`] for a pinned path that leaves the directory.
pub fn plan_for(entry: &ModelEntry) -> Result<PullPlan, PullRefusal> {
    plan_checked(model_plan(entry)?)
}

fn plan_checked(plan: PullPlan) -> Result<PullPlan, PullRefusal> {
    for file in &plan.files {
        admit_path(&file.path)?;
    }
    for spec in &plan.extract {
        admit_path(&spec.output)?;
        if !plan.files.iter().any(|file| file.path == spec.archive) {
            return Err(PullRefusal::NoPin(format!(
                "{}: `{}` is not among the files fetched",
                plan.id, spec.archive
            )));
        }
    }
    if plan.files.is_empty() {
        return Err(PullRefusal::NoPin(format!("{} pins no file", plan.id)));
    }
    Ok(plan)
}

/// **The plan that fetches the pinned sources of a converted entry** ([`ModelEntry::sources`]; writing the served file from them is the caller's next step),
/// whether or not a hosted copy is configured.
///
/// # Errors
/// [`PullRefusal::NoPin`] for an entry that is not converted or whose sources are not in one repository.
pub fn sources_plan_for(entry: &ModelEntry) -> Result<PullPlan, PullRefusal> {
    let revision = entry
        .sources_revision()
        .filter(|_| matches!(entry.source, Acquire::HostedThenConvert))
        .ok_or_else(|| PullRefusal::NoPin(format!("{} is not a converted entry", entry.id)))?;
    let repository = entry.sources_repository().ok_or_else(|| {
        PullRefusal::NoPin(format!(
            "{}: its sources come from several repositories and where each file lives is not recorded yet",
            entry.id
        ))
    })?;
    plan_checked(PullPlan {
        id: format!("{}.sources", entry.id),
        repository: repository.to_owned(),
        revision: revision.to_owned(),
        files: entry
            .sources()
            .iter()
            .map(|file| FileSpec {
                path: file.path.to_owned(),
                bytes: file.bytes,
                sha256: file.sha256,
            })
            .collect(),
        host: PullHost::Hub,
        extract: Vec::new(),
        gated: entry.gated,
    })
}

fn model_plan(entry: &ModelEntry) -> Result<PullPlan, PullRefusal> {
    if let Pin::Unpinned(why) = entry.pin() {
        return Err(PullRefusal::NoPin(format!("{}: {why}", entry.id)));
    }
    match entry.source {
        Acquire::Direct(Some(repository)) | Acquire::Bundle(repository) => Ok(PullPlan {
            id: entry.id.to_owned(),
            repository: repository.name.to_owned(),
            revision: repository.revision.to_owned(),
            files: repository
                .files
                .iter()
                .map(|file| {
                    Ok(FileSpec {
                        path: file.path.to_owned(),
                        bytes: file.bytes,
                        sha256: decode_hex(file.sha256).ok_or_else(|| {
                            PullRefusal::NoPin(format!("{} has a malformed digest", file.path))
                        })?,
                    })
                })
                .collect::<Result<_, PullRefusal>>()?,
            host: match repository.host {
                SourceHost::Hub => PullHost::Hub,
                SourceHost::GithubRelease => PullHost::GithubRelease,
            },
            extract: repository
                .extract
                .iter()
                .map(|spec| {
                    Ok(ExtractSpec {
                        archive: spec.archive.to_owned(),
                        member: spec.member.to_owned(),
                        output: spec.output.to_owned(),
                        bytes: spec.bytes,
                        sha256: decode_hex(spec.sha256).ok_or_else(|| {
                            PullRefusal::NoPin(format!("{} has a malformed digest", spec.output))
                        })?,
                    })
                })
                .collect::<Result<_, PullRefusal>>()?,
            gated: entry.gated,
        }),
        // the project's hosted copy of the served file; the sources are `sources_plan_for`
        Acquire::HostedThenConvert if tenta_catalog::HOSTED.configured() => Ok(PullPlan {
            id: entry.id.to_owned(),
            repository: tenta_catalog::HOSTED.repository.to_owned(),
            revision: tenta_catalog::HOSTED.revision.to_owned(),
            files: vec![FileSpec {
                path: entry.served_file(),
                bytes: entry
                    .served_bytes()
                    .ok_or_else(|| PullRefusal::NoPin(format!("{} has no profile", entry.id)))?,
                sha256: entry
                    .served_sha256()
                    .ok_or_else(|| PullRefusal::NoPin(format!("{} has no profile", entry.id)))?,
            }],
            host: PullHost::Hub,
            extract: Vec::new(),
            gated: false,
        }),
        Acquire::HostedThenConvert => sources_plan_for(entry),
        Acquire::Direct(None) => Err(PullRefusal::NoPin(format!(
            "{} has no recorded source",
            entry.id
        ))),
    }
}

/// **A pinned path stays inside its directory**: relative, `/`-separated, no empty part, no `.` or `..`, printable ASCII without a backslash or a colon.
///
/// # Errors
/// [`PullRefusal::PathEscape`].
pub fn admit_path(path: &str) -> Result<(), PullRefusal> {
    let bad = path.is_empty()
        || path.starts_with('/')
        || path
            .bytes()
            .any(|b| !b.is_ascii_graphic() || matches!(b, b'\\' | b':'))
        || path
            .split('/')
            .any(|part| part.is_empty() || part == "." || part == "..");
    // the cache's own names are not a pinned file's
    let reserved = path == MARKER_FILE || path.split('/').next() == Some(".partial");
    if bad || reserved {
        Err(PullRefusal::PathEscape(path.to_owned()))
    } else {
        Ok(())
    }
}

/// Free bytes on the volume of a path.
pub type FreeSpace = Box<dyn Fn(&Path) -> io::Result<u64>>;

/// **The settings of a pull.**
pub struct Settings {
    /// The cache root; one directory per entry id below it.
    pub root: PathBuf,
    /// `https://host`, without a trailing slash.
    pub endpoint: String,
    pub token: Option<Token>,
    /// Free bytes on the volume of a path; replaceable in tests.
    pub free_space: FreeSpace,
    /// Whether a plain `http://127.0.0.1` endpoint is accepted (tests only).
    pub allow_loopback_http: bool,
    /// Whether downloads are switched off (`--no-download`): [`pull`]
    /// refuses before any transport call.
    pub downloads_off: bool,
    /// The machine's Hugging Face caches: a pinned hub file one of them holds is taken from it, a fetched one is left in the named one.
    pub hub: HubCaches,
}

impl Settings {
    /// The settings of this process: the cache under `TENTA_MODEL_CACHE`, else the platform's cache directory; the endpoint from `HF_ENDPOINT` (https
    /// only), else the hub; the token and the hub's own caches from the environment.
    ///
    /// # Errors
    /// [`PullRefusal::NotHttps`] for an `HF_ENDPOINT` that is not https; [`PullRefusal::Io`] when no cache directory can be named.
    pub fn from_environment() -> Result<Self, PullRefusal> {
        let endpoint = std::env::var("HF_ENDPOINT")
            .ok()
            .filter(|value| !value.is_empty())
            .unwrap_or_else(|| DEFAULT_ENDPOINT.to_owned());
        let mut settings = Self::new(cache_root()?, &endpoint, Token::from_environment())?;
        settings.hub = HubCaches::from_environment();
        Ok(settings)
    }

    /// Settings over `root` and `endpoint`, with no hub cache of the machine.
    ///
    /// # Errors
    /// [`PullRefusal::NotHttps`].
    pub fn new(root: PathBuf, endpoint: &str, token: Option<Token>) -> Result<Self, PullRefusal> {
        let endpoint = endpoint.trim_end_matches('/').to_owned();
        if !endpoint.starts_with("https://") || endpoint.contains(['@', ' ', '?', '#']) {
            return Err(PullRefusal::NotHttps(endpoint));
        }
        Ok(Self {
            root,
            endpoint,
            token,
            free_space: Box::new(|path| fs2::available_space(path)),
            allow_loopback_http: false,
            downloads_off: tenta_core_types::download::forbidden(),
            hub: HubCaches::default(),
        })
    }
}

/// **The cache root**: `$TENTA_MODEL_CACHE`, else `$XDG_CACHE_HOME/tentaforge/models`, else `%LOCALAPPDATA%\tentaforge\models` (Windows),
/// `~/Library/Caches/tentaforge/models` (macOS) or `~/.cache/tentaforge/models`.
///
/// # Errors
/// [`PullRefusal::Io`] when none of them can be named.
pub fn cache_root() -> Result<PathBuf, PullRefusal> {
    let var = |name: &str| std::env::var_os(name).filter(|value| !value.is_empty());
    if let Some(explicit) = var("TENTA_MODEL_CACHE") {
        return Ok(PathBuf::from(explicit));
    }
    if let Some(cache) = var("XDG_CACHE_HOME") {
        return Ok(PathBuf::from(cache).join("tentaforge").join("models"));
    }
    if cfg!(windows)
        && let Some(local) = var("LOCALAPPDATA")
    {
        return Ok(PathBuf::from(local).join("tentaforge").join("models"));
    }
    let home = var("HOME").or_else(|| var("USERPROFILE")).ok_or_else(|| {
        PullRefusal::Io(
            "no TENTA_MODEL_CACHE, XDG_CACHE_HOME or home directory names a cache".to_owned(),
        )
    })?;
    let base = PathBuf::from(home);
    Ok(if cfg!(target_os = "macos") {
        base.join("Library")
            .join("Caches")
            .join("tentaforge")
            .join("models")
    } else {
        base.join(".cache").join("tentaforge").join("models")
    })
}

/// A request to the transport: continue the file at `dest` (its current length is where to resume) from `url`.
pub struct Request<'a> {
    pub url: &'a str,
    pub dest: &'a Path,
    pub bearer: Option<&'a Token>,
    /// The largest body accepted: the bytes still to come (the pin's length less the partial file's).
    pub max_bytes: u64,
}

/// How a file reaches the disk: the body is **appended** to `dest` from its current length (an absent file is empty), and the HTTP status is answered.
pub trait FetchTransport {
    /// # Errors
    /// A transport failure (no status).
    fn get(&mut self, request: &Request<'_>) -> io::Result<u16>;
}

/// **The arguments of the curl child**, a pure function so a test can read them: `-q` first (no `~/.curlrc`), HTTPS only, redirects https only and never
/// carrying the token to another host, resume with `-C -`, the status on standard output. **The token is not among them**: it travels on standard input.
#[must_use]
pub fn curl_args(request: &Request<'_>) -> Vec<OsString> {
    let mut args: Vec<OsString> = [
        "-q",
        "--silent",
        "--show-error",
        "--location",
        "--proto",
        "=https",
        "--proto-redir",
        "=https",
        "--connect-timeout",
        "30",
        "--speed-limit",
        "1024",
        "--speed-time",
        "120",
        "-C",
        "-",
        "--write-out",
        "%{http_code}",
        "--max-filesize",
    ]
    .iter()
    .map(OsString::from)
    .collect();
    args.push(request.max_bytes.to_string().into());
    args.push("--config".into());
    args.push("-".into());
    args.push("--output".into());
    args.push(request.dest.as_os_str().to_owned());
    args.push("--".into());
    args.push(request.url.into());
    args
}

/// **The configuration the curl child reads from standard input**: the token's header, if any. Kept apart from [`curl_args`] so the secret is only ever in a pipe.
fn curl_config(request: &Request<'_>) -> String {
    request.bearer.map_or_else(String::new, |token| {
        format!("header = \"{}\"\n", token.header())
    })
}

/// The production transport: `curl`.
#[derive(Clone, Copy, Debug, Default)]
pub struct CurlFetch;

impl FetchTransport for CurlFetch {
    fn get(&mut self, request: &Request<'_>) -> io::Result<u16> {
        if tenta_core_types::download::forbidden() {
            return Err(io::Error::other(tenta_core_types::download::refusal(
                request.url,
            )));
        }
        let mut child = std::process::Command::new("curl")
            .args(curl_args(request))
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()?;
        if let Some(mut stdin) = child.stdin.take() {
            // a closed pipe is curl having exited; its status says why
            drop(stdin.write_all(curl_config(request).as_bytes()));
        }
        let output = child.wait_with_output()?;
        interpret_curl(
            output.status.success(),
            &output.status.to_string(),
            &String::from_utf8_lossy(&output.stdout),
            &String::from_utf8_lossy(&output.stderr),
        )
    }
}

/// **What a finished curl child means**: a failed exit (a cut connection, a server that ignores `Range`, a body past `--max-filesize`) is an error **whatever
/// status it printed**, so the partial file it leaves is kept for the next pull to resume; only a clean exit answers the HTTP status. curl's own message never
/// holds the configuration (the token); the URL is not secret.
pub(crate) fn interpret_curl(
    exited_well: bool,
    exit: &str,
    stdout: &str,
    stderr: &str,
) -> io::Result<u16> {
    if !exited_well {
        return Err(io::Error::other(format!(
            "curl exited with {exit}: {}",
            stderr.trim()
        )));
    }
    match stdout.trim().parse::<u16>() {
        Ok(status) if status != 0 => Ok(status),
        _ => Err(io::Error::other("curl answered no HTTP status")),
    }
}

/// One progress report.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PullEvent {
    pub id: String,
    pub file: String,
    /// Bytes of this file on disk now.
    pub bytes: u64,
    /// The file's pinned length.
    pub total: u64,
    pub files_done: usize,
    pub files_total: usize,
    /// `fetching`, `verifying` or `verified`.
    pub state: &'static str,
}

/// Where progress goes.
pub trait Progress {
    fn update(&mut self, event: &PullEvent);
}

impl<F: FnMut(&PullEvent)> Progress for F {
    fn update(&mut self, event: &PullEvent) {
        self(event);
    }
}

/// The length and SHA-256 of a file, read in 1 MiB pieces.
///
/// # Errors
/// What the read says.
pub fn digest_file(path: &Path) -> io::Result<(u64, [u8; 32])> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0_u8; 1 << 20];
    let mut length = 0_u64;
    loop {
        let read = file.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        hasher.update(buffer.get(..read).unwrap_or(&[]));
        length += read as u64;
    }
    Ok((length, hasher.finalize().into()))
}

#[cfg(unix)]
fn private_directory(path: &Path) -> io::Result<()> {
    use std::os::unix::fs::DirBuilderExt;
    fs::DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(path)
}

#[cfg(not(unix))]
fn private_directory(path: &Path) -> io::Result<()> {
    fs::create_dir_all(path)
}

/// What the cache holds for an entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum State {
    Absent,
    /// Bytes on disk (partial files and finished ones) over the plan's total.
    Partial {
        bytes: u64,
        total: u64,
    },
    Verified,
}

/// **The state of a plan's directory**, without hashing: the marker, else the sizes found.
#[must_use]
pub fn state_of(root: &Path, plan: &PullPlan) -> State {
    let directory = root.join(&plan.id);
    if marker_matches(&directory, plan) {
        return State::Verified;
    }
    let mut bytes = 0_u64;
    for file in &plan.files {
        let finished = directory.join(&file.path);
        let partial = directory.join(".partial").join(partial_name(&file.path));
        bytes += fs::metadata(&finished)
            .or_else(|_| fs::metadata(&partial))
            .map_or(0, |meta| meta.len().min(file.bytes));
    }
    if bytes == 0 {
        State::Absent
    } else {
        State::Partial {
            bytes,
            total: plan.bytes(),
        }
    }
}

/// The name a file's partial takes under `.partial/`: `%` and `/` escaped, so two different pinned paths can never share one.
fn partial_name(path: &str) -> String {
    path.replace('%', "%25").replace('/', "%2F")
}

fn url_of(settings: &Settings, plan: &PullPlan, path: &str) -> String {
    match plan.host {
        PullHost::Hub => format!(
            "{}/{}/resolve/{}/{}",
            settings.endpoint, plan.repository, plan.revision, path
        ),
        PullHost::GithubRelease => format!(
            "https://github.com/{}/releases/download/{}/{}",
            plan.repository, plan.revision, path
        ),
    }
}

/// **Pulls a plan into `<root>/<id>/`.** Under an exclusive lock on `<root>/<id>.lock`: a directory already marked is left as it is; otherwise the free
/// space is checked, each file is fetched (resuming its partial), verified by length and SHA-256 and renamed into place, and the marker is written last.
/// A file that is already in place is verified again and kept when its pin holds.
///
/// # Errors
/// A named [`PullRefusal`]; the partial of a file whose pin failed is deleted, the files already verified are kept for the next pull.
pub fn pull(
    plan: &PullPlan,
    settings: &Settings,
    transport: &mut (dyn FetchTransport + Send),
    progress: &mut dyn Progress,
) -> Result<PathBuf, PullRefusal> {
    if settings.downloads_off {
        return Err(PullRefusal::DownloadsOff(
            tenta_core_types::download::refusal(&format!(
                "{} ({} files from {})",
                plan.id,
                plan.files.len(),
                settings.endpoint
            )),
        ));
    }
    for file in &plan.files {
        admit_path(&file.path)?;
    }
    if plan.files.is_empty() {
        return Err(PullRefusal::NoPin(format!("{} pins no file", plan.id)));
    }
    if !settings.allow_loopback_http && !settings.endpoint.starts_with("https://") {
        return Err(PullRefusal::NotHttps(settings.endpoint.clone()));
    }
    private_directory(&settings.root)?;
    let lock = fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(settings.root.join(format!("{}.lock", plan.id)))?;
    lock.lock()?;
    let directory = settings.root.join(&plan.id);
    if marker_matches(&directory, plan) {
        return Ok(directory);
    }
    private_directory(&directory)?;
    private_directory(&directory.join(".partial"))?;
    // the space still to be written: the pinned bytes less what is on disk already, with a margin
    let on_disk = match state_of(&settings.root, plan) {
        State::Partial { bytes, .. } => bytes,
        State::Absent | State::Verified => 0,
    };
    let need = plan
        .bytes()
        .saturating_sub(on_disk)
        .saturating_add(plan.bytes() / 20)
        .saturating_add(1 << 20);
    let free = (settings.free_space)(&settings.root)?;
    if free < need {
        return Err(PullRefusal::DiskSpace { need, free });
    }
    let total = plan.files.len();
    for (done, file) in plan.files.iter().enumerate() {
        fetch_file(
            plan, file, done, total, &directory, settings, transport, progress,
        )?;
    }
    for spec in &plan.extract {
        extract_one(plan, spec, &directory)?;
    }
    fs::write(directory.join(MARKER_FILE), fingerprint(plan))?;
    progress.update(&PullEvent {
        id: plan.id.clone(),
        file: String::new(),
        bytes: plan.bytes(),
        total: plan.bytes(),
        files_done: total,
        files_total: total,
        state: "verified",
    });
    Ok(directory)
}

/// **Takes a pinned member out of a fetched archive**: found by its exact name, its length checked before anything is inflated, its SHA-256 checked before it takes
/// its name. An output already in place at its pin is kept.
fn extract_one(plan: &PullPlan, spec: &ExtractSpec, directory: &Path) -> Result<(), PullRefusal> {
    let output = directory.join(&spec.output);
    if let Ok((length, digest)) = digest_file(&output)
        && length == spec.bytes
        && digest == spec.sha256
    {
        return Ok(());
    }
    let body = unzip::extract_member(&directory.join(&spec.archive), &spec.member, spec.bytes)?;
    let digest: [u8; 32] = Sha256::digest(&body).into();
    if digest != spec.sha256 {
        return Err(PullRefusal::PinDigest {
            file: format!("{}!{}", spec.archive, spec.member),
            want: hex(&spec.sha256),
            got: hex(&digest),
        });
    }
    let partial = directory.join(".partial").join(partial_name(&spec.output));
    fs::write(&partial, &body)?;
    if let Some(parent) = output.parent() {
        private_directory(parent)?;
    }
    fs::rename(&partial, &output)?;
    let _ = plan;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn fetch_file(
    plan: &PullPlan,
    file: &FileSpec,
    done: usize,
    total: usize,
    directory: &Path,
    settings: &Settings,
    transport: &mut (dyn FetchTransport + Send),
    progress: &mut dyn Progress,
) -> Result<(), PullRefusal> {
    let final_path = directory.join(&file.path);
    let report = |bytes: u64, state: &'static str, progress: &mut dyn Progress| {
        progress.update(&PullEvent {
            id: plan.id.clone(),
            file: file.path.clone(),
            bytes,
            total: file.bytes,
            files_done: done,
            files_total: total,
            state,
        });
    };
    // a file in place whose pin holds is kept
    if final_path.is_file() {
        report(file.bytes, "verifying", progress);
        match digest_file(&final_path) {
            Ok((length, digest)) if length == file.bytes && digest == file.sha256 => return Ok(()),
            _ => fs::remove_file(&final_path)?,
        }
    }
    let partial = directory.join(".partial").join(partial_name(&file.path));
    // a copy one of the machine's hub caches holds is taken instead of a download
    let taken = take_from_a_hub_cache(plan, file, &partial, settings);
    let mut have = fs::metadata(&partial).map_or(0, |meta| meta.len());
    if have > file.bytes {
        fs::remove_file(&partial)?;
        have = 0;
    }
    if have < file.bytes {
        let url = url_of(settings, plan, &file.path);
        // the user's hub token goes to the hub and nowhere else
        let token = settings
            .token
            .as_ref()
            .filter(|_| plan.host == PullHost::Hub);
        // the transport blocks in a thread of its own; this thread reports the size of the partial file while it runs
        let status = std::thread::scope(|scope| {
            let request = Request {
                url: &url,
                dest: &partial,
                bearer: token,
                max_bytes: file.bytes.saturating_sub(have),
            };
            let running = scope.spawn(move || transport.get(&request));
            let mut last = Instant::now();
            while !running.is_finished() {
                std::thread::sleep(Duration::from_millis(50));
                if last.elapsed() >= Duration::from_millis(500) {
                    last = Instant::now();
                    report(
                        fs::metadata(&partial).map_or(0, |meta| meta.len()),
                        "fetching",
                        progress,
                    );
                }
            }
            running
                .join()
                .unwrap_or_else(|_| Err(io::Error::other("the transport panicked")))
        });
        let status = status?;
        match status {
            200 | 206 => {}
            401 | 403 => {
                return Err(if token.is_some() {
                    PullRefusal::TokenRefused {
                        repository: plan.repository.clone(),
                    }
                } else {
                    PullRefusal::GatedNoToken {
                        repository: plan.repository.clone(),
                    }
                });
            }
            other => {
                return Err(PullRefusal::HttpStatus {
                    file: file.path.clone(),
                    status: other,
                });
            }
        }
    }
    report(file.bytes, "verifying", progress);
    // what was taken from a hub cache was hashed under its own name before it took the partial's
    if !taken {
        let (length, digest) = digest_file(&partial)?;
        if length != file.bytes {
            fs::remove_file(&partial)?;
            return Err(PullRefusal::PinLength {
                file: file.path.clone(),
                want: file.bytes,
                got: length,
            });
        }
        if digest != file.sha256 {
            fs::remove_file(&partial)?;
            return Err(PullRefusal::PinDigest {
                file: file.path.clone(),
                want: hex(&file.sha256),
                got: hex(&digest),
            });
        }
    }
    if let Some(parent) = final_path.parent() {
        private_directory(parent)?;
    }
    fs::rename(&partial, &final_path)?;
    if plan.host == PullHost::Hub {
        // the named hub cache gets a name of the same bytes; a cache that takes no link (another volume, another owner) changes nothing here
        drop(settings.hub.leave(
            &plan.repository,
            &plan.revision,
            &file.path,
            &hex(&file.sha256),
            &final_path,
        ));
    }
    Ok(())
}

/// **Takes a pinned hub file from a Hugging Face cache of this machine**: a name of its bytes (a copy where somebody else could change them afterwards, or the
/// cache is on another volume) is hashed under a name no pinned path's partial can have, and takes the partial's name only when its length and SHA-256 are the
/// pin's. Answers whether the partial now holds the pinned bytes. **A cache is never a reason to refuse**: a file that cannot be read, linked or copied, or
/// that fails its pin, is left where it was and the pinned file is fetched as if no cache held it.
fn take_from_a_hub_cache(
    plan: &PullPlan,
    file: &FileSpec,
    partial: &Path,
    settings: &Settings,
) -> bool {
    if plan.host != PullHost::Hub {
        return false;
    }
    let Some(held) = settings.hub.held(
        &plan.repository,
        &plan.revision,
        &file.path,
        file.bytes,
        &hex(&file.sha256),
    ) else {
        return false;
    };
    // `partial_name` writes `%` as `%25`, so no pinned path's partial ends in `%hub`
    let mut taking = partial.as_os_str().to_owned();
    taking.push("%hub");
    let taking = PathBuf::from(taking);
    drop(fs::remove_file(&taking));
    let taken = hub_cache::bring(&held, &taking).is_ok()
        && matches!(digest_file(&taking), Ok((length, digest)) if length == file.bytes && digest == file.sha256)
        && fs::rename(&taking, partial).is_ok();
    if !taken {
        drop(fs::remove_file(&taking));
    }
    taken
}

/// **Re-hashes a verified directory against its plan.** Answers the first file that no longer matches, by name.
///
/// # Errors
/// [`PullRefusal::PinLength`] or [`PullRefusal::PinDigest`] for the first file that differs, [`PullRefusal::Io`] for one that cannot be read.
pub fn verify(root: &Path, plan: &PullPlan) -> Result<(), PullRefusal> {
    let directory = root.join(&plan.id);
    for file in &plan.files {
        admit_path(&file.path)?;
        let (length, digest) = digest_file(&directory.join(&file.path))?;
        if length != file.bytes {
            return Err(PullRefusal::PinLength {
                file: file.path.clone(),
                want: file.bytes,
                got: length,
            });
        }
        if digest != file.sha256 {
            return Err(PullRefusal::PinDigest {
                file: file.path.clone(),
                want: hex(&file.sha256),
                got: hex(&digest),
            });
        }
    }
    for spec in &plan.extract {
        admit_path(&spec.output)?;
        let (length, digest) = digest_file(&directory.join(&spec.output))?;
        if length != spec.bytes {
            return Err(PullRefusal::PinLength {
                file: spec.output.clone(),
                want: spec.bytes,
                got: length,
            });
        }
        if digest != spec.sha256 {
            return Err(PullRefusal::PinDigest {
                file: spec.output.clone(),
                want: hex(&spec.sha256),
                got: hex(&digest),
            });
        }
    }
    Ok(())
}

/// **Removes an entry's directory** under its lock, and the lock file with it. A directory that is not there is not an error.
///
/// # Errors
/// [`PullRefusal::Io`] when the lock is held (a pull is running) or the removal fails.
pub fn remove(root: &Path, id: &str) -> Result<(), PullRefusal> {
    let lock_path = root.join(format!("{id}.lock"));
    let lock = fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(&lock_path)?;
    lock.try_lock().map_err(|_| {
        PullRefusal::Io(format!(
            "{id} is being pulled or held open; try again when it has finished"
        ))
    })?;
    let directory = root.join(id);
    if directory.exists() {
        fs::remove_dir_all(&directory)?;
    }
    // the lock file stays: removing it would let a waiter lock the unlinked file while a new pull locks a fresh one
    drop(lock);
    Ok(())
}

mod hub_cache;
mod unzip;

#[cfg(test)]
mod tests;
