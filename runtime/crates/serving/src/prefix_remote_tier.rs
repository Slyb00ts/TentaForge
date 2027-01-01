// =============================================================================
// File: prefix_remote_tier.rs
// Description: The remote tier of the prefix cache (L4, ADR-0054 decision 7): a client of a cache
//              server that seals what leaves the device, writes it through, finds and fetches what
//              another server computed, and fails closed (every error, timeout and open circuit is
//              a miss, never a stall), and the stack that puts it below host memory and the disk.
// Example: let tier = Stacked::new(Some(Box::new(host)), RemoteTier::open(config)?);
// =============================================================================

//! **The tier, and the rules it keeps.**
//!
//! - **Write-through.** An image the device gives up is offered to the near tiers (host memory,
//!   disk) and, sealed, to the server by a worker thread: the serve loop pays no network time and
//!   no sealing. At most [`PUTS_IN_FLIGHT`] images wait for the worker; a further one is not sent.
//! - **Find, then fetch.** A lookup asks the server which of the prompt's block addresses on the
//!   chunk grid it holds, in one request with a hard deadline ([`PROBE`]); the deepest hit is
//!   fetched by the worker in windows ([`PrefixBlockTier::fetch`] answers `Pending` until it
//!   lands, as for the disk), verified in full (the pins, the root, the shape, the unwrapped key,
//!   the sealed tokens chained to the address) and opened. Anything that does not check is a miss.
//! - **Failure is a miss.** A connection that cannot open, a deadline, an error frame, a frame that
//!   does not authenticate, a record that does not verify, a body that does not open: the answer
//!   is "not held". After [`BREAKER_FAILURES`] failures in a row the circuit opens for
//!   [`BREAKER_OPEN`]: calls are skipped without touching the network, so a dead server costs one
//!   connect timeout and then nothing.
//! - **Keys.** Every entry is sealed under a fresh key; the key travels wrapped under the cluster
//!   key (a file every serving process of the cluster holds, and the server does not), bound to
//!   every field of the record. The server holds ciphertext it cannot open.

use crate::execute::PrefixTier;
use crate::prefix_cache::TierBytes;
use crate::prefix_cache::{
    BlockKey, Demotion, PrefixBlockTier, PrefixScope, SHARED_BLOCK_TOKENS, TierCounts, TierEntry,
    TierFetch, TierHit, TierPlace, block_keys,
};
use crate::prefix_persist::{MasterKey, Row, open_tokens, seal_tokens};
use crate::prefix_remote::{
    EXISTS_MAX, Link, Record, WINDOW_BYTES, WireKind, address as address_of, with_address,
};
use crate::prefix_seal::{PrefixKeyRing, SealIdentity, os_entropy};
use crate::prefix_tiers::{PREFETCH_PATIENCE, sealed_as, sealed_bytes};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::io;
use std::net::{TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};
use zeroize::Zeroizing;

/// **How long a lookup may wait for the server's answer**: the serve loop stalls this long at
/// most, once, per lookup that reaches the network.
pub const PROBE: Duration = Duration::from_millis(50);

/// How long a connection may take to open (the handshake included).
pub const CONNECT: Duration = Duration::from_millis(500);

/// How long one frame of a put or a fetch may take.
pub const FRAME: Duration = Duration::from_secs(10);

/// **Consecutive failures that open the circuit**, and how long it stays open.
pub const BREAKER_FAILURES: u32 = 3;
pub const BREAKER_OPEN: Duration = Duration::from_secs(10);

/// **How many images may wait for, or be on their way through, the worker** at once.
pub const PUTS_IN_FLIGHT: usize = 2;

/// How many keys the tier remembers having written (so an eviction exports nothing for them).
const WRITTEN_KEYS: usize = 4096;

/// How many entries a lookup has found and nobody fetched yet the tier remembers.
const FOUND_ENTRIES: usize = 256;

/// **How long the tier waits on the server**: an existence query in all, and a fetch from its
/// request to its opened image before the entry counts as gone.
#[derive(Clone, Copy, Debug)]
struct Patience {
    probe: Duration,
    prefetch: Duration,
}

impl Patience {
    /// The serving tier's: [`PROBE`] and [`PREFETCH_PATIENCE`].
    const SERVING: Self = Self {
        probe: PROBE,
        prefetch: PREFETCH_PATIENCE,
    };
}

/// **The bit that tells a remote tier's entry numbers from the near tiers'.**
pub const REMOTE_BIT: u64 = 1 << 63;

/// **What a remote tier needs.**
#[derive(Clone)]
pub struct RemoteConfig {
    /// `host:port` of the cache server.
    pub address: String,
    /// The secret of the handshake.
    pub secret: Arc<Zeroizing<[u8; 32]>>,
    /// The cluster key entry keys are wrapped under.
    pub(crate) cluster: Arc<MasterKey>,
    /// What computed this process's entries ([`crate::prefix_persist::computation_identity`]):
    /// the executable, the computing flags and the numeric environment.
    pub computation: [u8; 32],
    /// This server's pins digest ([`crate::prefix_tiers::pins_digest`] of the pinned versions
    /// and [`Self::computation`]), set by [`Self::bound_to`] when the tiers are opened.
    pub pins: [u8; 32],
}

impl PartialEq for RemoteConfig {
    /// The address and what computed the entries; never a key.
    fn eq(&self, other: &Self) -> bool {
        self.address == other.address && self.computation == other.computation
    }
}

impl Eq for RemoteConfig {}

impl RemoteConfig {
    /// **A configuration from the operator's files**: the handshake secret and the cluster key,
    /// each 32 bytes (or 64 hex digits) in a file only its owner may read.
    ///
    /// # Errors
    ///
    /// A file that is missing, readable by others, or not a key, by name and never with a byte
    /// of the key.
    pub fn from_files(
        address: &str,
        secret_file: &std::path::Path,
        cluster_file: &std::path::Path,
        computation: [u8; 32],
    ) -> Result<Self, String> {
        let secret = crate::prefix_persist::read_key_file(secret_file)?;
        let same = |other: &std::path::Path| {
            matches!(
                (std::fs::canonicalize(secret_file), std::fs::canonicalize(other)),
                (Ok(first), Ok(second)) if first == second
            ) || matches!(
                crate::prefix_persist::read_key_file(other),
                Ok(key) if key.as_slice() == secret.as_slice()
            )
        };
        if same(cluster_file) {
            return Err(
                "the handshake secret and the cluster key are the same: the cache server holds \
                 the first, and must never hold the key that opens what it stores"
                    .to_owned(),
            );
        }
        let cluster = MasterKey::load(
            &crate::prefix_persist::MasterKeySource::Supplied(cluster_file.to_path_buf()),
            std::path::Path::new(""),
        )?;
        Ok(Self {
            address: address.to_owned(),
            secret: Arc::new(secret),
            cluster: Arc::new(cluster),
            computation,
            pins: [0; 32],
        })
    }

    /// The same configuration for the executor serving `versions`.
    #[must_use]
    pub fn bound_to(mut self, versions: &tenta_request_runtime::intake::PinnedVersions) -> Self {
        self.pins = crate::prefix_tiers::pins_digest(versions, &self.computation);
        self
    }
}

impl std::fmt::Debug for RemoteConfig {
    /// Never a key.
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("RemoteConfig")
            .field("address", &self.address)
            .finish_non_exhaustive()
    }
}

/// **The circuit breaker**: shared by the lookup's connection and the worker's.
#[derive(Debug, Default)]
struct Breaker {
    failures: AtomicU32,
    open_until: Mutex<Option<Instant>>,
}

impl Breaker {
    fn open(&self) -> bool {
        let mut until = self
            .open_until
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        match *until {
            Some(at) if Instant::now() < at => true,
            Some(_) => {
                // Half open: one more failure opens it again at once.
                *until = None;
                self.failures
                    .store(BREAKER_FAILURES.saturating_sub(1), Ordering::SeqCst);
                false
            }
            None => false,
        }
    }

    fn failed(&self) {
        if self.failures.fetch_add(1, Ordering::SeqCst) + 1 >= BREAKER_FAILURES {
            *self
                .open_until
                .lock()
                .unwrap_or_else(PoisonError::into_inner) = Some(Instant::now() + BREAKER_OPEN);
        }
    }

    fn worked(&self) {
        self.failures.store(0, Ordering::SeqCst);
    }
}

/// **The existence query, off the serve loop.** A lookup must never wait on a name lookup, a
/// connect, a handshake or a slow server: the query runs on a thread of its own and the lookup
/// waits for its answer no longer than its deadline ([`PROBE`]) in all. A query still unanswered
/// when the next lookup comes makes that lookup a miss at once, and its late answer is dropped.
struct Prober {
    /// What a new thread is built from, should this one die.
    config: RemoteConfig,
    breaker: Arc<Breaker>,
    /// How long a lookup waits for an answer, and how long the query's frame may take.
    deadline: Duration,
    requests: Option<mpsc::Sender<(u64, Vec<[u8; 32]>)>>,
    answers: mpsc::Receiver<(u64, Option<Vec<bool>>)>,
    outstanding: Option<u64>,
    sequence: u64,
}

impl Prober {
    fn start(
        config: RemoteConfig,
        breaker: Arc<Breaker>,
        deadline: Duration,
    ) -> Result<Self, String> {
        let (requests, answers) = Self::spawn(&config, &breaker, deadline)?;
        Ok(Self {
            config,
            breaker,
            deadline,
            requests: Some(requests),
            answers,
            outstanding: None,
            sequence: 0,
        })
    }

    #[allow(clippy::type_complexity)]
    fn spawn(
        config: &RemoteConfig,
        breaker: &Arc<Breaker>,
        deadline: Duration,
    ) -> Result<
        (
            mpsc::Sender<(u64, Vec<[u8; 32]>)>,
            mpsc::Receiver<(u64, Option<Vec<bool>>)>,
        ),
        String,
    > {
        let mut client = Client::new(config.clone(), Arc::clone(breaker));
        let (requests, inbox) = mpsc::channel::<(u64, Vec<[u8; 32]>)>();
        let (outbox, answers) = mpsc::channel();
        std::thread::Builder::new()
            .name("tenta-prefix-probe".to_owned())
            .spawn(move || {
                while let Ok((sequence, addresses)) = inbox.recv() {
                    if outbox
                        .send((sequence, client.exists(&addresses, deadline)))
                        .is_err()
                    {
                        return;
                    }
                }
            })
            .map_err(|error| format!("the remote tier's probe cannot start: {error}"))?;
        Ok((requests, answers))
    }

    /// A thread that died (a panic in a call) is replaced, so the tier does not miss for ever.
    fn respawn(&mut self) {
        self.outstanding = None;
        match Self::spawn(&self.config, &self.breaker, self.deadline) {
            Ok((requests, answers)) => {
                self.requests = Some(requests);
                self.answers = answers;
            }
            Err(_) => self.requests = None,
        }
    }

    /// Which of `addresses` the server holds, within the deadline; `None` for anything else.
    fn ask(&mut self, addresses: Vec<[u8; 32]>) -> Option<Vec<bool>> {
        while let Ok((sequence, _late)) = self.answers.try_recv() {
            if self.outstanding == Some(sequence) {
                self.outstanding = None;
            }
        }
        if self.outstanding.is_some() {
            return None;
        }
        self.sequence += 1;
        let sequence = self.sequence;
        let sent = self
            .requests
            .as_ref()
            .is_some_and(|requests| requests.send((sequence, addresses)).is_ok());
        if !sent {
            self.respawn();
            return None;
        }
        self.outstanding = Some(sequence);
        let deadline = Instant::now() + self.deadline;
        loop {
            let left = deadline.saturating_duration_since(Instant::now());
            let (answered, held) = match self.answers.recv_timeout(left) {
                Ok(answer) => answer,
                Err(mpsc::RecvTimeoutError::Timeout) => return None,
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    self.respawn();
                    return None;
                }
            };
            if self.outstanding == Some(answered) {
                self.outstanding = None;
            }
            if answered == sequence {
                return held;
            }
        }
    }
}

/// **One connection's worth of client**: opened when needed, dropped on any error.
struct Client {
    config: RemoteConfig,
    link: Option<Link<TcpStream>>,
    breaker: Arc<Breaker>,
}

/// What a put came to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Put {
    Stored,
    Already,
    Failed,
}

impl Client {
    fn new(config: RemoteConfig, breaker: Arc<Breaker>) -> Self {
        Self {
            config,
            link: None,
            breaker,
        }
    }

    fn connect(&self) -> io::Result<Link<TcpStream>> {
        let mut last = None;
        for address in self.config.address.to_socket_addrs()? {
            match TcpStream::connect_timeout(&address, CONNECT) {
                Ok(stream) => {
                    stream.set_nodelay(true)?;
                    stream.set_read_timeout(Some(CONNECT))?;
                    stream.set_write_timeout(Some(CONNECT))?;
                    return Link::connect(stream, self.config.secret.as_slice());
                }
                Err(error) => last = Some(error),
            }
        }
        Err(last.unwrap_or_else(|| io::Error::other("the address names no host")))
    }

    fn exchange(
        &mut self,
        kind: WireKind,
        payload: &[u8],
        deadline: Duration,
    ) -> io::Result<(WireKind, Vec<u8>)> {
        if self.link.is_none() {
            self.link = Some(self.connect()?);
        }
        let link = self
            .link
            .as_mut()
            .ok_or_else(|| io::Error::other("no link"))?;
        link.stream().set_read_timeout(Some(deadline))?;
        link.stream().set_write_timeout(Some(deadline))?;
        link.send(kind, payload)?;
        link.receive()
    }

    /// One request and its reply under `deadline` a frame; `None` is a failure (the link dropped,
    /// the breaker told) or an open circuit.
    fn call(
        &mut self,
        kind: WireKind,
        payload: &[u8],
        deadline: Duration,
    ) -> Option<(WireKind, Vec<u8>)> {
        if self.breaker.open() {
            return None;
        }
        // A link the server closed while it sat idle fails on first use: once, on a link that
        // was already open, is not the server being down. Only a first frame of a request can
        // start over on a new link; the later frames of an upload then fail, and the put with them.
        let reused = self.link.is_some();
        let mut answered = self.exchange(kind, payload, deadline);
        if answered.is_err() && reused {
            self.link = None;
            answered = self.exchange(kind, payload, deadline);
        }
        match answered {
            Ok(reply) => {
                self.breaker.worked();
                Some(reply)
            }
            Err(_) => {
                self.link = None;
                self.breaker.failed();
                None
            }
        }
    }

    /// Which of `addresses` the server holds, the answer within `deadline`; `None` for any failure.
    fn exists(&mut self, addresses: &[[u8; 32]], deadline: Duration) -> Option<Vec<bool>> {
        let payload: Vec<u8> = addresses.iter().flatten().copied().collect();
        match self.call(WireKind::Exists, &payload, deadline)? {
            (WireKind::Done, bitmap) if bitmap.len() == addresses.len() => {
                Some(bitmap.iter().map(|byte| *byte == 1).collect())
            }
            _ => None,
        }
    }

    fn put(&mut self, record: &Record, body: &[u8]) -> Put {
        let mut begin = (body.len() as u64).to_le_bytes().to_vec();
        begin.extend_from_slice(&record.encode());
        match self.call(WireKind::PutBegin, &begin, FRAME) {
            Some((WireKind::Done, answer)) if answer == [1] => return Put::Already,
            Some((WireKind::Done, _)) => {}
            _ => return Put::Failed,
        }
        let mut offset = 0usize;
        for window in body.chunks(WINDOW_BYTES) {
            let mut payload = (offset as u64).to_le_bytes().to_vec();
            payload.extend_from_slice(window);
            if !matches!(
                self.call(WireKind::PutData, &payload, FRAME),
                Some((WireKind::Done, _))
            ) {
                return Put::Failed;
            }
            offset += window.len();
        }
        // The tag over the whole body, so the server keeps only what was sent.
        let digest: [u8; 32] = Sha256::digest(body).into();
        let Some(tag) = self.link.as_ref().map(|link| link.body_tag(&digest)) else {
            return Put::Failed;
        };
        match self.call(WireKind::PutEnd, &tag, FRAME) {
            Some((WireKind::Done, _)) => Put::Stored,
            _ => Put::Failed,
        }
    }

    /// The record of `address`, then its body: `fits` sees the record first and a body is
    /// fetched only for one it accepts, so a record that cannot be the one wanted costs one frame.
    fn get(
        &mut self,
        address: &[u8; 32],
        fits: &dyn Fn(&Record) -> bool,
    ) -> Option<(Record, Vec<u8>)> {
        let (WireKind::Done, meta) =
            self.call(WireKind::GetMeta, &with_address(address, &[]), FRAME)?
        else {
            return None;
        };
        let record = Record::decode(&meta)?;
        if record.address() != *address || !record.shaped() || !fits(&record) {
            return None;
        }
        let total = usize::try_from(record.sealed_bytes).ok()?;
        let mut body = Vec::new();
        body.try_reserve_exact(total).ok()?;
        while body.len() < total {
            let want = (total - body.len()).min(WINDOW_BYTES);
            let mut rest = (body.len() as u64).to_le_bytes().to_vec();
            rest.extend_from_slice(&(want as u32).to_le_bytes());
            let (WireKind::Done, window) =
                self.call(WireKind::GetRange, &with_address(address, &rest), FRAME)?
            else {
                return None;
            };
            if window.len() != want {
                return None;
            }
            body.extend_from_slice(&window);
        }
        Some((record, body))
    }

    fn evict(&mut self, address: &[u8; 32]) {
        let _answered = self.call(WireKind::Evict, &with_address(address, &[]), FRAME);
    }
}

/// **Seals `image` for the server**: a fresh key, the image and the tokens sealed under it, the key
/// wrapped under the cluster key over every field of the record.
fn seal_record(
    entry: &TierEntry,
    image: &[u8],
    pins: &[u8; 32],
    cluster: &MasterKey,
) -> Option<(Record, Vec<u8>)> {
    let mut ring = PrefixKeyRing::default();
    let raw = ring.fresh_raw().ok()?;
    let mut record = Record {
        scope: entry.scope,
        root: entry.root,
        key: entry.key,
        pins: *pins,
        positions: entry.positions() as u64,
        image_bytes: image.len() as u64,
        sealed_bytes: sealed_bytes(image.len() as u64),
        generation: 0,
        snapshot: entry.snapshot,
        nonce: Vec::new(),
        wrapped: Vec::new(),
        tokens: Vec::new(),
    };
    let (number, name) = record.naming();
    let wrote = sealed_as(number, entry.scope)?;
    ring.install(wrote, &raw, 0, None).ok()?;
    let identity = SealIdentity {
        wrote,
        tier: PrefixTier::RemoteDisk,
        name: &name,
        positions: record.positions,
        prefix: &entry.key,
    };
    let (generation, body) = ring.seal(&identity, image).ok()?;
    record.generation = generation;
    record.tokens = seal_tokens(
        &raw,
        &entry.tokens,
        &Row::tokens_bound(&name, &entry.key, record.positions),
    )?;
    let (nonce, wrapped) = cluster.wrap(&raw, &record.row().bound(), os_entropy).ok()?;
    record.nonce = nonce.to_vec();
    record.wrapped = wrapped;
    (record.shaped() && body.len() as u64 == record.sealed_bytes).then_some((record, body))
}

/// **What a lookup knows about the entry it found**, to check the record against.
#[derive(Clone, Debug)]
struct Expected {
    address: [u8; 32],
    scope: PrefixScope,
    root: BlockKey,
    key: BlockKey,
    positions: usize,
    tokens: Vec<u32>,
}

/// **Verifies a record and opens its body**, or `None` (a miss) for anything that does not check.
/// Whether a record names the entry that was asked for, before its body is fetched.
fn record_is_expected(expected: &Expected, pins: &[u8; 32], record: &Record) -> bool {
    record.pins == *pins
        && record.scope == expected.scope
        && record.root == expected.root
        && record.key == expected.key
        && record.positions == expected.positions as u64
        && record.address() == expected.address
        && record.shaped()
}

fn open_record(
    expected: &Expected,
    pins: &[u8; 32],
    cluster: &MasterKey,
    record: &Record,
    body: &[u8],
) -> Option<Vec<u8>> {
    if !record_is_expected(expected, pins, record) || body.len() as u64 != record.sealed_bytes {
        return None;
    }
    let (number, name) = record.naming();
    let raw = cluster.unwrap_key(&record.nonce, &record.wrapped, &record.row().bound())?;
    let tokens = open_tokens(
        &raw,
        &record.tokens,
        &Row::tokens_bound(&name, &record.key, record.positions),
    )
    .filter(|tokens| *tokens == expected.tokens)?;
    if block_keys(&record.root, &tokens).last() != Some(&record.key) {
        return None;
    }
    let mut ring = PrefixKeyRing::default();
    let wrote = sealed_as(number, record.scope)?;
    ring.install(wrote, &raw, 0, None).ok()?;
    let identity = SealIdentity {
        wrote,
        tier: PrefixTier::RemoteDisk,
        name: &name,
        positions: record.positions,
        prefix: &record.key,
    };
    ring.open(&identity, record.generation, body).ok()
}

enum Job {
    Put {
        entry: TierEntry,
        image: Arc<TierBytes>,
    },
    Get {
        number: u64,
        expected: Expected,
    },
    Evict {
        address: [u8; 32],
    },
}

enum Done {
    Put(Put, u64, BlockKey),
    Got { number: u64, image: Option<Vec<u8>> },
}

struct Worker {
    jobs: Option<mpsc::Sender<Job>>,
    done: mpsc::Receiver<Done>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Drop for Worker {
    fn drop(&mut self) {
        drop(self.jobs.take());
        if let Some(thread) = self.thread.take() {
            let _joined = thread.join();
        }
    }
}

fn run_worker(
    config: &RemoteConfig,
    breaker: Arc<Breaker>,
    inbox: &mpsc::Receiver<Job>,
    outbox: &mpsc::Sender<Done>,
) {
    let mut client = Client::new(config.clone(), breaker);
    while let Ok(job) = inbox.recv() {
        let done = match job {
            Job::Put { entry, image } => {
                let key = entry.key;
                // the worker's own copy of a region-backed image; the serve loop never copies it
                let bytes = image.to_vec();
                let sealed = seal_record(&entry, &bytes, &config.pins, &config.cluster);
                let (outcome, bytes) = match sealed {
                    Some((record, body)) => (client.put(&record, &body), body.len() as u64),
                    None => (Put::Failed, 0),
                };
                Some(Done::Put(outcome, bytes, key))
            }
            Job::Get { number, expected } => {
                let image = match client.get(&expected.address, &|record| {
                    record_is_expected(&expected, &config.pins, record)
                }) {
                    Some((record, body)) => {
                        let opened =
                            open_record(&expected, &config.pins, &config.cluster, &record, &body);
                        if opened.is_none() {
                            // There and does not check: erased, so that it neither hides the
                            // shallower entries nor costs another download. (A server that is
                            // down gave no record and is already counted by the breaker.)
                            client.evict(&expected.address);
                        }
                        opened
                    }
                    None => None,
                };
                Some(Done::Got { number, image })
            }
            Job::Evict { address } => {
                client.evict(&address);
                None
            }
        };
        if let Some(done) = done
            && outbox.send(done).is_err()
        {
            return;
        }
    }
}

enum State {
    Found,
    Loading(Instant),
    Ready(Arc<TierBytes>),
}

struct Found {
    expected: Expected,
    state: State,
}

/// **The remote tier.**
pub(crate) struct RemoteTier {
    config: RemoteConfig,
    breaker: Arc<Breaker>,
    probe: Prober,
    worker: Worker,
    in_flight: usize,
    found: BTreeMap<u64, Found>,
    order: VecDeque<u64>,
    next: u64,
    written: BTreeSet<BlockKey>,
    written_order: VecDeque<BlockKey>,
    too_large_from: usize,
    counts: TierCounts,
    gets_in_flight: usize,
    /// How long a fetch may run before its entry counts as gone.
    prefetch: Duration,
}

impl std::fmt::Debug for RemoteTier {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("RemoteTier")
            .field("address", &self.config.address)
            .finish_non_exhaustive()
    }
}

impl RemoteTier {
    /// **Starts the tier's worker.** No connection is opened here: a server that is down at start
    /// is down for the first lookup, not for the process.
    ///
    /// # Errors
    ///
    /// The worker thread cannot start.
    pub fn open(config: RemoteConfig) -> Result<Self, String> {
        Self::waiting(config, Patience::SERVING)
    }

    /// The tier that waits on the server as `patience` says ([`Self::open`]:
    /// [`Patience::SERVING`]). Tests that assert what the server holds and hands back wait as
    /// long as a loaded machine needs, so an answer slower than the serving deadlines (a miss by
    /// design) is not read as an absent or unreadable entry.
    fn waiting(config: RemoteConfig, patience: Patience) -> Result<Self, String> {
        let breaker = Arc::new(Breaker::default());
        let (jobs, inbox) = mpsc::channel::<Job>();
        let (outbox, done) = mpsc::channel::<Done>();
        let thread = {
            let (config, breaker) = (config.clone(), Arc::clone(&breaker));
            std::thread::Builder::new()
                .name("tenta-prefix-remote".to_owned())
                .spawn(move || run_worker(&config, breaker, &inbox, &outbox))
                .map_err(|error| format!("the remote prefix tier's worker cannot start: {error}"))?
        };
        Ok(Self {
            probe: Prober::start(config.clone(), Arc::clone(&breaker), patience.probe)?,
            prefetch: patience.prefetch,
            config,
            breaker,
            worker: Worker {
                jobs: Some(jobs),
                done,
                thread: Some(thread),
            },
            in_flight: 0,
            found: BTreeMap::new(),
            order: VecDeque::new(),
            next: 1,
            written: BTreeSet::new(),
            written_order: VecDeque::new(),
            too_large_from: usize::MAX,
            counts: TierCounts::default(),
            gets_in_flight: 0,
        })
    }

    fn send(&self, job: Job) -> bool {
        self.worker
            .jobs
            .as_ref()
            .is_some_and(|jobs| jobs.send(job).is_ok())
    }

    fn remember(&mut self, key: BlockKey) {
        if self.written.insert(key) {
            self.written_order.push_back(key);
            while self.written_order.len() > WRITTEN_KEYS {
                if let Some(old) = self.written_order.pop_front() {
                    self.written.remove(&old);
                }
            }
        }
    }

    fn apply(&mut self, done: Done) {
        match done {
            Done::Put(outcome, bytes, key) => {
                self.in_flight = self.in_flight.saturating_sub(1);
                match outcome {
                    Put::Stored => {
                        self.counts.remote_puts += 1;
                        self.counts.remote_put_bytes += bytes;
                    }
                    Put::Already => self.counts.kept += 1,
                    Put::Failed => {
                        // Not on the server: the card may give it up again and try again.
                        self.written.remove(&key);
                        self.written_order.retain(|held| *held != key);
                        self.counts.remote_put_failed += 1;
                    }
                }
            }
            Done::Got { number, image } => {
                self.gets_in_flight = self.gets_in_flight.saturating_sub(1);
                let id = number | REMOTE_BIT;
                match (image, self.found.get_mut(&id)) {
                    (Some(image), Some(found)) => {
                        self.counts.remote_fetched += 1;
                        self.counts.remote_fetch_bytes += image.len() as u64;
                        found.state = State::Ready(Arc::new(TierBytes::heap(image)));
                    }
                    (None, Some(_)) => {
                        self.counts.remote_fetch_failed += 1;
                        self.found.remove(&id);
                    }
                    _ => {}
                }
            }
        }
    }

    fn drain(&mut self) {
        while let Ok(done) = self.worker.done.try_recv() {
            self.apply(done);
        }
    }

    fn forget_found(&mut self, id: u64) {
        self.found.remove(&id);
        self.order.retain(|held| *held != id);
    }
}

impl PrefixBlockTier for RemoteTier {
    fn tier(&self) -> &'static str {
        "remote"
    }

    fn accepts(&self) -> bool {
        true
    }

    fn offered(&self, positions: usize) -> bool {
        positions < self.too_large_from
    }

    fn holds(&mut self, key: &BlockKey) -> bool {
        self.written.contains(key)
    }

    fn demote(&mut self, entry: TierEntry, image: Vec<u8>) -> bool {
        self.demote_shared(entry, Arc::new(TierBytes::heap(image)))
    }

    fn demote_shared(&mut self, entry: TierEntry, image: Arc<TierBytes>) -> bool {
        self.drain();
        if image.is_empty()
            || entry.positions() == 0
            || !entry.positions().is_multiple_of(SHARED_BLOCK_TOKENS)
            || self.in_flight >= PUTS_IN_FLIGHT
            || self.breaker.open()
        {
            self.counts.declined += 1;
            if self.breaker.open() {
                self.counts.remote_skipped += 1;
            }
            return false;
        }
        let key = entry.key;
        if self.send(Job::Put { entry, image }) {
            self.in_flight += 1;
            self.remember(key);
            self.counts.demoted += 1;
            true
        } else {
            self.counts.declined += 1;
            false
        }
    }

    fn lookup(
        &mut self,
        (scope, root): (PrefixScope, BlockKey),
        tokens: &[u32],
        chunk: usize,
    ) -> Option<TierHit> {
        self.drain();
        if chunk == 0 || !chunk.is_multiple_of(SHARED_BLOCK_TOKENS) {
            return None;
        }
        let most = tokens.len().saturating_sub(1) / SHARED_BLOCK_TOKENS;
        let whole = tokens.get(..most * SHARED_BLOCK_TOKENS)?;
        let keys = block_keys(&root, whole);
        let candidates: Vec<(usize, BlockKey)> = (1..=most)
            .rev()
            .filter(|blocks| {
                let positions = blocks * SHARED_BLOCK_TOKENS;
                positions >= chunk && positions.is_multiple_of(chunk)
            })
            .take(EXISTS_MAX)
            .filter_map(|blocks| Some((blocks, *keys.get(blocks - 1)?)))
            .collect();
        if candidates.is_empty() {
            return None;
        }
        if self.breaker.open() {
            self.counts.remote_skipped += 1;
            return None;
        }
        let addresses: Vec<[u8; 32]> = candidates
            .iter()
            .map(|(_, key)| address_of(key, &self.config.pins))
            .collect();
        let Some(held) = self.probe.ask(addresses.clone()) else {
            self.counts.remote_skipped += 1;
            return None;
        };
        let at = held.iter().position(|present| *present)?;
        let (blocks, key) = *candidates.get(at)?;
        let address = *addresses.get(at)?;
        let positions = blocks * SHARED_BLOCK_TOKENS;
        // The same entry asked again (a request retried while it loads) is the same load.
        if let Some((id, _)) = self
            .found
            .iter()
            .find(|(_, found)| found.expected.address == address)
        {
            return Some(TierHit {
                entry: *id,
                positions,
                place: TierPlace::Disk,
            });
        }
        let number = self.next;
        self.next += 1;
        let id = number | REMOTE_BIT;
        self.found.insert(
            id,
            Found {
                expected: Expected {
                    address,
                    scope,
                    root,
                    key,
                    positions,
                    tokens: tokens.get(..positions)?.to_vec(),
                },
                state: State::Found,
            },
        );
        self.order.push_back(id);
        while self.order.len() > FOUND_ENTRIES {
            if let Some(old) = self.order.pop_front() {
                self.found.remove(&old);
            }
        }
        self.counts.remote_hits += 1;
        Some(TierHit {
            entry: id,
            positions,
            place: TierPlace::Disk,
        })
    }

    fn fetch(&mut self, entry: u64) -> TierFetch {
        self.drain();
        let Some(found) = self.found.get_mut(&entry) else {
            return TierFetch::Gone;
        };
        match &found.state {
            State::Ready(image) => {
                let image = Arc::clone(image);
                self.forget_found(entry);
                TierFetch::Ready(image)
            }
            State::Loading(since) => {
                if since.elapsed() > self.prefetch {
                    self.counts.remote_fetch_failed += 1;
                    self.forget_found(entry);
                    TierFetch::Gone
                } else {
                    TierFetch::Pending
                }
            }
            State::Found => {
                let expected = found.expected.clone();
                if self.breaker.open() {
                    self.counts.remote_skipped += 1;
                    self.forget_found(entry);
                    return TierFetch::Gone;
                }
                if self.send(Job::Get {
                    number: entry & !REMOTE_BIT,
                    expected,
                }) {
                    self.gets_in_flight += 1;
                    if let Some(found) = self.found.get_mut(&entry) {
                        found.state = State::Loading(Instant::now());
                    }
                    TierFetch::Pending
                } else {
                    self.forget_found(entry);
                    TierFetch::Gone
                }
            }
        }
    }

    fn wait(&mut self, entry: u64, patience: Duration) -> TierFetch {
        let deadline = Instant::now() + patience;
        loop {
            match self.fetch(entry) {
                TierFetch::Pending => {}
                answered => return answered,
            }
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return TierFetch::Pending;
            }
            match self.worker.done.recv_timeout(left) {
                Ok(done) => self.apply(done),
                Err(_) => return TierFetch::Pending,
            }
        }
    }

    fn forget(&mut self, entry: u64) {
        // The backend refused an image the checks accepted: it is not worth another fetch.
        if let Some(found) = self.found.get(&entry) {
            let address = found.expected.address;
            let _sent = self.send(Job::Evict { address });
        }
        self.forget_found(entry);
    }

    fn imported(&mut self, landed: bool, took: Duration) {
        let micros = u64::try_from(took.as_micros()).unwrap_or(u64::MAX);
        self.counts.import_micros = self.counts.import_micros.saturating_add(micros);
        if landed {
            self.counts.imported += 1;
        } else {
            self.counts.import_missed += 1;
        }
    }

    fn settle(&mut self) {
        self.drain();
    }

    fn quiesce(&mut self, patience: Duration) {
        let deadline = Instant::now() + patience;
        self.drain();
        while self.in_flight > 0 || self.gets_in_flight > 0 {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return;
            }
            match self.worker.done.recv_timeout(left) {
                Ok(done) => self.apply(done),
                Err(_) => return,
            }
        }
    }

    fn counts(&self) -> TierCounts {
        TierCounts {
            entries: self.written.len() as u64,
            ..self.counts
        }
    }
}

/// **The near tiers over the remote one**: write-through, near first on a lookup, the deeper hit
/// wins, a tie goes to the near tier (no network). Entry numbers with [`REMOTE_BIT`] are the remote
/// tier's.
#[derive(Debug)]
pub(crate) struct Stacked {
    near: Option<Box<dyn PrefixBlockTier>>,
    far: RemoteTier,
}

impl Stacked {
    /// The stack.
    #[must_use]
    pub fn new(near: Option<Box<dyn PrefixBlockTier>>, far: RemoteTier) -> Self {
        Self { near, far }
    }
}

impl PrefixBlockTier for Stacked {
    fn tier(&self) -> &'static str {
        if self.near.is_some() {
            "near+remote"
        } else {
            "remote"
        }
    }

    fn accepts(&self) -> bool {
        true
    }

    fn note_export(&mut self, took: Duration) {
        if let Some(near) = self.near.as_mut() {
            near.note_export(took);
        } else {
            let micros = u64::try_from(took.as_micros()).unwrap_or(u64::MAX);
            self.far.counts.export_micros = self.far.counts.export_micros.saturating_add(micros);
        }
    }

    fn note_prefetch_wait(&mut self) {
        if let Some(near) = self.near.as_mut() {
            near.note_prefetch_wait();
        }
        self.far.counts.prefetch_waits += 1;
    }

    fn offered(&self, positions: usize) -> bool {
        self.far.offered(positions)
            || self
                .near
                .as_ref()
                .is_some_and(|near| near.offered(positions))
    }

    fn holds(&mut self, key: &BlockKey) -> bool {
        // Nothing is exported again for a chain every tier below the device already has.
        let near = self.near.as_mut().is_none_or(|near| near.holds(key));
        near && self.far.holds(key)
    }

    fn demote(&mut self, entry: TierEntry, image: Vec<u8>) -> bool {
        self.demote_shared(entry, Arc::new(TierBytes::heap(image)))
    }

    fn demote_shared(&mut self, entry: TierEntry, image: Arc<TierBytes>) -> bool {
        let sent = self.far.demote_shared(entry.clone(), Arc::clone(&image));
        let kept = self
            .near
            .as_mut()
            .is_some_and(|near| near.demote_shared(entry, image));
        sent || kept
    }

    fn lookup(
        &mut self,
        key: (PrefixScope, BlockKey),
        tokens: &[u32],
        chunk: usize,
    ) -> Option<TierHit> {
        let near = self
            .near
            .as_mut()
            .and_then(|near| near.lookup(key, tokens, chunk));
        // A near hit as deep as the prompt allows needs no network call.
        let deepest = (tokens.len().saturating_sub(1) / SHARED_BLOCK_TOKENS) * SHARED_BLOCK_TOKENS;
        if near.is_some_and(|hit| hit.positions >= deepest) {
            return near;
        }
        let far = self.far.lookup(key, tokens, chunk);
        match (near, far) {
            (Some(near), Some(far)) if far.positions > near.positions => Some(far),
            (Some(near), _) => Some(near),
            (None, far) => far,
        }
    }

    fn fetch(&mut self, entry: u64) -> TierFetch {
        if entry & REMOTE_BIT != 0 {
            self.far.fetch(entry)
        } else {
            self.near
                .as_mut()
                .map_or(TierFetch::Gone, |near| near.fetch(entry))
        }
    }

    fn wait(&mut self, entry: u64, patience: Duration) -> TierFetch {
        if entry & REMOTE_BIT != 0 {
            self.far.wait(entry, patience)
        } else {
            self.near
                .as_mut()
                .map_or(TierFetch::Gone, |near| near.wait(entry, patience))
        }
    }

    fn forget(&mut self, entry: u64) {
        if entry & REMOTE_BIT != 0 {
            self.far.forget(entry);
        } else if let Some(near) = self.near.as_mut() {
            near.forget(entry);
        }
    }

    // A seat image (ABI 49 group 43) is the near tiers' alone: it lives no longer than this process.
    fn begin_seat_demotion(
        &mut self,
        entry: &TierEntry,
        image_bytes: u64,
        memory: bool,
    ) -> Demotion {
        self.near.as_mut().map_or(Demotion::Decline, |near| {
            near.begin_seat_demotion(entry, image_bytes, memory)
        })
    }

    fn demote_seat(&mut self, entry: TierEntry, image: Vec<u8>) -> bool {
        self.near
            .as_mut()
            .is_some_and(|near| near.demote_seat(entry, image))
    }

    fn seat_entry(&mut self, key: &BlockKey) -> Option<u64> {
        self.near.as_mut().and_then(|near| near.seat_entry(key))
    }

    fn imported(&mut self, landed: bool, took: Duration) {
        // Counted once, with the near tier's figures when there is one.
        if let Some(near) = self.near.as_mut() {
            near.imported(landed, took);
        } else {
            self.far.imported(landed, took);
        }
    }

    fn settle(&mut self) {
        if let Some(near) = self.near.as_mut() {
            near.settle();
        }
        self.far.settle();
    }

    fn quiesce(&mut self, patience: Duration) {
        if let Some(near) = self.near.as_mut() {
            near.quiesce(patience);
        }
        self.far.quiesce(patience);
    }

    fn counts(&self) -> TierCounts {
        let far = self.far.counts();
        let Some(near) = self.near.as_ref() else {
            return far;
        };
        TierCounts {
            remote_puts: far.remote_puts,
            remote_put_failed: far.remote_put_failed,
            remote_hits: far.remote_hits,
            remote_fetched: far.remote_fetched,
            remote_fetch_failed: far.remote_fetch_failed,
            remote_skipped: far.remote_skipped,
            remote_put_bytes: far.remote_put_bytes,
            remote_fetch_bytes: far.remote_fetch_bytes,
            ..near.counts()
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]
mod tests {
    use super::*;
    use crate::prefix_cache_server::{CacheServer, ServerConfig};
    use std::path::{Path, PathBuf};

    const BLOCK: usize = SHARED_BLOCK_TOKENS;

    /// **A cache server's directory, removed with everything in it when the test ends**, passed
    /// or failed (the guard drops while a failing test unwinds). Bound before the server, so the
    /// server stops first.
    struct Directory(PathBuf);

    impl Directory {
        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for Directory {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn directory(name: &str) -> Directory {
        let path = std::env::temp_dir().join(format!(
            "tenta-prefix-remote-{name}-{}-{}",
            std::process::id(),
            crate::prefix_seal::next_writer()
        ));
        let _ = std::fs::remove_dir_all(&path);
        Directory(path)
    }

    fn secret(byte: u8) -> Zeroizing<[u8; 32]> {
        Zeroizing::new([byte; 32])
    }

    /// A server over a directory of its own; the directory is the first of the pair, so a
    /// `let (home, server)` drops the server first.
    fn server(name: &str, size: u64) -> (Directory, CacheServer) {
        let home = directory(name);
        let server = CacheServer::start(
            "127.0.0.1:0",
            ServerConfig::new(home.path().to_path_buf(), size, secret(1)),
        )
        .unwrap();
        (home, server)
    }

    /// **How long the tests that assert what the server holds and hands back wait on it.** The
    /// serving deadlines are misses by design (ADR-0054): an existence answer slower than
    /// [`PROBE`] (50 ms) and a fetch slower than [`PREFETCH_PATIENCE`] (10 s; a 35 MiB body is
    /// sealed, tagged and opened by an unoptimised build here) are "not held". A loaded machine
    /// (the full test run) misses both, and such a test would fail an `is_some` or a read-back,
    /// or pass an `is_none` for the wrong reason. Every wait below returns as soon as its answer
    /// lands; `a_silent_server_costs_one_deadline_and_then_nothing` holds the serving tier to
    /// [`PROBE`].
    const PATIENT: Duration = Duration::from_secs(120);

    /// A tier that waits on the server as long as [`PATIENT`].
    fn patient(config: RemoteConfig) -> RemoteTier {
        RemoteTier::waiting(
            config,
            Patience {
                probe: PATIENT,
                prefetch: PATIENT,
            },
        )
        .unwrap()
    }

    fn config(server: &CacheServer, cluster: u8, pins: u8) -> RemoteConfig {
        RemoteConfig {
            address: server.local_addr().to_string(),
            secret: Arc::new(secret(1)),
            cluster: Arc::new(MasterKey::from_bytes(&[cluster; 32]).unwrap()),
            computation: [0; 32],
            pins: [pins; 32],
        }
    }

    fn scope() -> PrefixScope {
        PrefixScope::Context {
            tenant: 3,
            context: 1,
        }
    }

    const ROOT: BlockKey = [9; 32];

    fn entry(blocks: usize) -> TierEntry {
        let tokens: Vec<u32> = (0..(blocks * BLOCK) as u32).collect();
        TierEntry {
            key: *block_keys(&ROOT, &tokens).last().unwrap(),
            scope: scope(),
            root: ROOT,
            tokens,
            snapshot: false,
        }
    }

    /// The prompt an entry's prefix is the start of, one token longer.
    fn prompt(blocks: usize) -> Vec<u32> {
        (0..(blocks * BLOCK + 1) as u32).collect()
    }

    fn image(seed: u8, bytes: usize) -> Vec<u8> {
        (0..bytes)
            .map(|at| seed.wrapping_add((at % 251) as u8))
            .collect()
    }

    fn fetched(tier: &mut RemoteTier, hit: TierHit) -> Option<Arc<TierBytes>> {
        match tier.wait(hit.entry, PATIENT) {
            TierFetch::Ready(image) => Some(image),
            _ => None,
        }
    }

    /// **An image one server wrote another finds and reads back whole**: sealed under a key the
    /// server never holds, found by the address of its block on the chunk grid, fetched in
    /// windows, verified and opened.
    #[test]
    fn a_second_tier_finds_and_reads_what_the_first_wrote() {
        let (_home, server) = server("two-tiers", 1 << 30);
        let mut writer = patient(config(&server, 5, 7));
        let mut reader = patient(config(&server, 5, 7));
        // More than a 4 MiB segment and not a whole number of them.
        let bytes = image(3, (5 << 20) + 17);
        assert!(writer.demote(entry(4), bytes.clone()));
        writer.quiesce(PATIENT);
        assert_eq!(writer.counts().remote_puts, 1);
        assert!(writer.holds(&entry(4).key));
        let hit = reader
            .lookup((scope(), ROOT), &prompt(4), BLOCK)
            .expect("the entry is found");
        assert_eq!(hit.positions, 4 * BLOCK);
        let image = fetched(&mut reader, hit).expect("the image is read back");
        assert_eq!(image.to_vec(), bytes);
        assert_eq!(reader.counts().remote_fetched, 1);
        // The server's file holds no plaintext.
        let counts = server.counts();
        assert_eq!(counts.entries, 1);
        assert!(counts.bytes > bytes.len() as u64);
    }

    /// **Only the entry's own end hits, on the grid, below the prompt, in its own scope and pins.**
    #[test]
    fn a_lookup_hits_only_at_an_entrys_end_in_its_scope_and_pins() {
        let (_home, server) = server("lookups", 1 << 30);
        let mut writer = patient(config(&server, 5, 7));
        assert!(writer.demote(entry(4), image(1, 70_000)));
        writer.quiesce(PATIENT);
        let mut same = patient(config(&server, 5, 7));
        // The prompt is the entry's tokens and nothing more: the entry would be the whole prompt.
        assert!(
            same.lookup((scope(), ROOT), &prompt(4)[..4 * BLOCK], BLOCK)
                .is_none()
        );
        // A prompt that ends before the entry's end.
        assert!(same.lookup((scope(), ROOT), &prompt(3), BLOCK).is_none());
        // A chunk the entry's end is not on.
        assert!(
            same.lookup((scope(), ROOT), &prompt(4), 3 * BLOCK)
                .is_none()
        );
        // Another scope's root never meets the entry's address.
        let other = PrefixScope::Context {
            tenant: 4,
            context: 1,
        };
        let other_root = [8u8; 32];
        assert!(
            same.lookup((other, other_root), &prompt(4), BLOCK)
                .is_none()
        );
        // Other pins (another model, flags or binary) never meet it either.
        let mut pinned = patient(config(&server, 5, 8));
        assert!(pinned.lookup((scope(), ROOT), &prompt(4), BLOCK).is_none());
        // And the right prompt does.
        assert!(same.lookup((scope(), ROOT), &prompt(5), BLOCK).is_some());
    }

    /// **Two cards of one architecture share BF16 prompts on the server, and another architecture finds none**, under one
    /// executable and one plan: the address and the record both name the pins, so even the first card's root finds nothing.
    ///
    /// **Mutation.** Leave the architecture out of the pins: the other card finds the entry.
    #[test]
    fn a_bf16_prompt_is_found_by_its_own_architecture_alone() {
        let (_home, server) = server("architecture", 1 << 30);
        let base = crate::fixture::versions();
        let on = |name| {
            let pins = crate::composition::pins_of_one_bfloat_term(&base, name);
            patient(config(&server, 5, 0).bound_to(&pins))
        };
        let (mut writer, mut same, mut other) = (on("sm86"), on("sm86"), on("sm121a"));
        assert!(writer.demote(entry(4), image(1, 70_000)));
        writer.quiesce(PATIENT);
        assert!(other.lookup((scope(), ROOT), &prompt(4), BLOCK).is_none());
        assert!(same.lookup((scope(), ROOT), &prompt(4), BLOCK).is_some());
    }

    /// **A reader without the cluster key finds the entry and cannot read it**: a miss, and the
    /// server's bytes stay sealed.
    #[test]
    fn another_cluster_key_finds_and_cannot_open() {
        let (_home, server) = server("cluster-key", 1 << 30);
        let mut writer = patient(config(&server, 5, 7));
        assert!(writer.demote(entry(2), image(1, 40_000)));
        writer.quiesce(PATIENT);
        let mut stranger = patient(config(&server, 6, 7));
        let hit = stranger
            .lookup((scope(), ROOT), &prompt(2), BLOCK)
            .expect("the address is found");
        assert!(fetched(&mut stranger, hit).is_none());
        assert_eq!(stranger.counts().remote_fetch_failed, 1);
    }

    /// **A body changed on the server's disk is a miss, never wrong bytes.**
    #[test]
    fn a_tampered_body_is_a_miss() {
        let (home, server) = server("tamper", 1 << 30);
        let mut writer = patient(config(&server, 5, 7));
        assert!(writer.demote(entry(2), image(1, 40_000)));
        writer.quiesce(PATIENT);
        let file = std::fs::read_dir(home.path())
            .unwrap()
            .map(|item| item.unwrap().path())
            .find(|path| path.extension().is_some_and(|extension| extension == "rec"))
            .unwrap();
        let mut bytes = std::fs::read(&file).unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 0x40;
        std::fs::write(&file, bytes).unwrap();
        let mut reader = patient(config(&server, 5, 7));
        let hit = reader
            .lookup((scope(), ROOT), &prompt(2), BLOCK)
            .expect("found");
        assert!(fetched(&mut reader, hit).is_none());
        assert_eq!(reader.counts().remote_fetch_failed, 1);
    }

    /// **A server that is not there costs one connect and then nothing**: lookups answer a miss,
    /// puts are declined, and after three failures the circuit is open.
    ///
    /// Each of the first lookups waits for its query's refusal (a patient probe), so the three
    /// failures are counted when the third lookup returns; with the production deadline a lookup
    /// may give up before the refusal is counted, and the next one is a miss at once without a
    /// query. Nothing listens on port zero, so no other test's server can take the dead address
    /// (a dropped server's port may be handed to the next one bound).
    #[test]
    fn a_dead_server_is_a_miss_and_the_circuit_opens() {
        let mut tier = patient(RemoteConfig {
            address: "127.0.0.1:0".to_owned(),
            secret: Arc::new(secret(1)),
            cluster: Arc::new(MasterKey::from_bytes(&[5; 32]).unwrap()),
            computation: [0; 32],
            pins: [7; 32],
        });
        let started = Instant::now();
        for _ in 0..BREAKER_FAILURES {
            assert!(tier.lookup((scope(), ROOT), &prompt(2), BLOCK).is_none());
        }
        assert!(tier.breaker.open());
        assert_eq!(tier.probe.sequence, u64::from(BREAKER_FAILURES));
        // Open: a lookup is a miss without a query, and a put is declined.
        let skipped = tier.counts().remote_skipped;
        assert!(tier.lookup((scope(), ROOT), &prompt(2), BLOCK).is_none());
        assert_eq!(
            tier.probe.sequence,
            u64::from(BREAKER_FAILURES),
            "no network call"
        );
        assert_eq!(tier.counts().remote_skipped, skipped + 1);
        assert!(!tier.demote(entry(2), image(1, 40_000)));
        assert_eq!(tier.in_flight, 0, "no put sent");
        assert!(started.elapsed() < Duration::from_secs(5));
    }

    /// **A server that accepts and never answers cannot stall a lookup**: the query runs off the
    /// serve loop, the lookup gives up at its deadline, and the next one does not even wait.
    #[test]
    fn a_silent_server_costs_one_deadline_and_then_nothing() {
        let silent = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let mut tier = RemoteTier::open(RemoteConfig {
            address: silent.local_addr().unwrap().to_string(),
            secret: Arc::new(secret(1)),
            cluster: Arc::new(MasterKey::from_bytes(&[5; 32]).unwrap()),
            computation: [0; 32],
            pins: [7; 32],
        })
        .unwrap();
        let first = Instant::now();
        assert!(tier.lookup((scope(), ROOT), &prompt(2), BLOCK).is_none());
        assert!(
            first.elapsed() < Duration::from_millis(800),
            "{:?}",
            first.elapsed()
        );
        let second = Instant::now();
        assert!(tier.lookup((scope(), ROOT), &prompt(2), BLOCK).is_none());
        assert!(
            second.elapsed() < Duration::from_millis(300),
            "{:?}",
            second.elapsed()
        );
        assert!(tier.counts().remote_skipped >= 1);
    }

    /// **A body changed on the path, past the bytes a frame's tag covers, is not kept.**
    #[test]
    fn a_body_without_the_right_whole_body_tag_is_refused() {
        let (_home, server) = server("body-tag", 1 << 24);
        let config = config(&server, 5, 7);
        let (record, body) =
            seal_record(&entry(2), &image(3, 6 << 20), &config.pins, &config.cluster).unwrap();
        let mut client = Client::new(config.clone(), Arc::new(Breaker::default()));
        let mut begin = (body.len() as u64).to_le_bytes().to_vec();
        begin.extend_from_slice(&record.encode());
        assert!(matches!(
            client.call(WireKind::PutBegin, &begin, FRAME),
            Some((WireKind::Done, _))
        ));
        let mut changed = body.clone();
        if let Some(byte) = changed.get_mut(5 << 20) {
            *byte ^= 1;
        }
        for (at, window) in changed.chunks(WINDOW_BYTES).enumerate() {
            let mut payload = ((at * WINDOW_BYTES) as u64).to_le_bytes().to_vec();
            payload.extend_from_slice(window);
            assert!(matches!(
                client.call(WireKind::PutData, &payload, FRAME),
                Some((WireKind::Done, _))
            ));
        }
        // The tag of the body that was meant, not of the one that arrived.
        let digest: [u8; 32] = Sha256::digest(&body).into();
        let tag = client.link.as_ref().unwrap().body_tag(&digest);
        assert!(matches!(
            client.call(WireKind::PutEnd, &tag, FRAME),
            Some((WireKind::Refused, _))
        ));
        let mut other = Client::new(config.clone(), Arc::new(Breaker::default()));
        let address = record.address();
        assert_eq!(other.exists(&[address], PATIENT), Some(vec![false]));
    }

    /// **A peer that dribbles a byte at a time through the handshake is cut off at the
    /// handshake's own deadline, not at the sum of its reads.**
    #[test]
    fn a_dribbled_handshake_is_cut_off() {
        use std::io::{Read, Write};
        let (_home, server) = server("dribble", 1 << 20);
        let mut stream = TcpStream::connect(server.local_addr()).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_millis(100)))
            .unwrap();
        let started = Instant::now();
        let mut closed = false;
        let mut buffer = [0u8; 64];
        while started.elapsed() < Duration::from_secs(9) {
            let _ = stream.write_all(&[0]);
            match stream.read(&mut buffer) {
                Ok(0) => {
                    closed = true;
                    break;
                }
                Ok(_) => {}
                Err(error) if error.kind() == io::ErrorKind::ConnectionReset => {
                    closed = true;
                    break;
                }
                Err(_) => {}
            }
            std::thread::sleep(Duration::from_millis(900));
        }
        assert!(closed, "still open after {:?}", started.elapsed());
        assert!(started.elapsed() < Duration::from_secs(8));
    }

    /// **A client with the wrong secret says nothing and learns nothing.**
    #[test]
    fn the_wrong_secret_is_refused() {
        let (_home, server) = server("secret", 1 << 20);
        let mut tier = RemoteTier::open(RemoteConfig {
            secret: Arc::new(secret(2)),
            ..config(&server, 5, 7)
        })
        .unwrap();
        assert!(tier.lookup((scope(), ROOT), &prompt(2), BLOCK).is_none());
        assert!(
            !tier.demote(entry(2), image(1, 40_000)) || {
                tier.quiesce(PATIENT);
                tier.counts().remote_put_failed == 1
            }
        );
        assert_eq!(server.counts().entries, 0);
        assert!(server.counts().handshakes_refused >= 1);
    }

    /// **The server keeps its byte budget, least recently used out first, and its files across a
    /// restart.**
    #[test]
    fn the_server_evicts_the_oldest_and_keeps_its_files_across_a_restart() {
        let home = directory("budget");
        let start = |size| {
            CacheServer::start(
                "127.0.0.1:0",
                ServerConfig::new(home.path().to_path_buf(), size, secret(1)),
            )
            .unwrap()
        };
        let one = sealed_bytes(300_000) + 4096;
        let server = start(one * 2 + 4096);
        let mut tier = RemoteTier::open(config(&server, 5, 7)).unwrap();
        for blocks in [2, 3, 4] {
            assert!(tier.demote(entry(blocks), image(blocks as u8, 300_000)));
            tier.quiesce(PATIENT);
        }
        assert_eq!(server.counts().entries, 2);
        assert!(server.counts().evicted >= 1);
        let mut reader = patient(config(&server, 5, 7));
        assert!(reader.lookup((scope(), ROOT), &prompt(2), BLOCK).is_none());
        assert!(reader.lookup((scope(), ROOT), &prompt(4), BLOCK).is_some());
        drop((reader, tier));
        drop(server);
        let again = start(one * 2 + 4096);
        assert_eq!(again.counts().entries, 2);
        let mut reader = patient(config(&again, 5, 7));
        let hit = reader
            .lookup((scope(), ROOT), &prompt(4), BLOCK)
            .expect("kept");
        assert!(fetched(&mut reader, hit).is_some());
    }

    /// **An image larger than the server's budget is refused, not stored.**
    #[test]
    fn an_image_past_the_budget_is_refused() {
        let (_home, server) = server("too-big", 100_000);
        let mut tier = RemoteTier::open(config(&server, 5, 7)).unwrap();
        assert!(tier.demote(entry(2), image(1, 300_000)));
        tier.quiesce(PATIENT);
        assert_eq!(tier.counts().remote_put_failed, 1);
        assert_eq!(server.counts().entries, 0);
    }

    /// **A body longer than one window travels in several.**
    #[test]
    fn a_body_of_several_windows_round_trips() {
        let (_home, server) = server("windows", 1 << 30);
        let mut writer = patient(config(&server, 5, 7));
        let mut reader = patient(config(&server, 5, 7));
        let bytes = image(9, WINDOW_BYTES + (3 << 20) + 5);
        assert!(writer.demote(entry(8), bytes.clone()));
        writer.quiesce(PATIENT);
        assert_eq!(writer.counts().remote_puts, 1);
        let hit = reader
            .lookup((scope(), ROOT), &prompt(8), BLOCK)
            .expect("found");
        let image = fetched(&mut reader, hit).expect("read back");
        assert_eq!(image.to_vec(), bytes);
    }

    /// **The stack: write-through, the deeper hit wins, a near hit of full depth makes no call.**
    #[test]
    fn the_stack_writes_through_and_prefers_the_deeper_hit() {
        use crate::prefix_tiers::{HostTiers, TierBudgets};
        let (_home, server) = server("stack", 1 << 30);
        let near = HostTiers::open(TierBudgets::memory(1 << 24)).unwrap();
        let mut stack = Stacked::new(Some(Box::new(near)), patient(config(&server, 5, 7)));
        let bytes = image(4, 100_000);
        assert!(stack.demote(entry(4), bytes.clone()));
        stack.quiesce(PATIENT);
        // Near holds the entry at its end; the prompt allows no deeper: no network call.
        let hit = stack.lookup((scope(), ROOT), &prompt(4), BLOCK).unwrap();
        assert_eq!(hit.entry & REMOTE_BIT, 0);
        assert_eq!(stack.counts().remote_puts, 1);
        // Another process with no near tier finds it on the server.
        let mut other = Stacked::new(None, patient(config(&server, 5, 7)));
        let hit = other.lookup((scope(), ROOT), &prompt(6), BLOCK).unwrap();
        assert_ne!(hit.entry & REMOTE_BIT, 0);
        let TierFetch::Ready(image) = other.wait(hit.entry, PATIENT) else {
            panic!("not read back");
        };
        assert_eq!(image.to_vec(), bytes);
        // The prompt reaches deeper than the near entry: the stack asks the server too, finds
        // nothing deeper, and answers the near hit.
        let hit = stack.lookup((scope(), ROOT), &prompt(6), BLOCK).unwrap();
        assert_eq!(hit.positions, 4 * BLOCK);
    }
}
