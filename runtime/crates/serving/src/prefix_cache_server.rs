// =============================================================================
// File: prefix_cache_server.rs
// Description: The remote prefix cache server (`tenta cache-server`, ADR-0054 decision 7): sealed
//              records and their sealed bodies in one directory, least recently used out first,
//              served to authenticated clients over `prefix_remote`'s framed protocol.
// Example: let server = CacheServer::start("127.0.0.1:0", ServerConfig::new(dir, 1 << 30, secret))?;
// =============================================================================

//! **What the server is and is not.** A store of opaque, sealed bytes under content addresses. It
//! checks the *shape* of what it is given (whole blocks, a sealed length that frames the image
//! length, bounded fields) and enforces its own byte budget, and it holds **no key that opens a
//! body**: the entry key is wrapped under the cluster key, which the server is never given. Whoever
//! copies its directory, or runs it, sees the metadata the wire shows (see [`crate::prefix_remote`])
//! and ciphertext. A client that holds the shared secret can store, read and erase any entry (the
//! secret is the authority; there are no per-tenant accounts here), and can fill the budget with
//! garbage that its readers will fail to authenticate: a miss, never a wrong answer.
//!
//! **Files.** `<address>.rec` is `TFRS0001 ‖ metadata length ‖ record ‖ body`, published atomically
//! (a `.tmp` name, `fsync`, rename, directory `fsync`) once the whole body has arrived; a start
//! removes every `.tmp` and every `.rec` whose name, length or record do not agree, and evicts the
//! least recently used (oldest modified) files past the budget.
//!
//! **Bounds.** At most [`MAX_CONNECTIONS`] connections; one upload at a time per connection; the
//! bytes being uploaded and the bytes held never exceed the budget together; a connection silent
//! for [`IDLE`] is closed; a frame is checked against the protocol's bound before an allocation.

use crate::prefix_remote::{
    Link, MAX_CONTROL, Record, WINDOW_BYTES, WireKind, address as address_of, proofs_equal,
    split_address,
};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::net::{TcpListener, TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;
use zeroize::Zeroizing;

/// The first bytes of a stored file.
const FILE_MAGIC: &[u8; 8] = b"TFRS0001";

/// **How many connections the server serves at once**; one more is closed unanswered.
pub const MAX_CONNECTIONS: usize = 64;

/// **How long a connection may be silent** before the server closes it.
pub const IDLE: Duration = Duration::from_secs(60);

/// How long the handshake and a write may take.
const HANDSHAKE: Duration = Duration::from_secs(5);

/// **What a server needs**: the directory, the byte budget and the shared secret.
pub struct ServerConfig {
    pub directory: PathBuf,
    pub size: u64,
    pub secret: Zeroizing<[u8; 32]>,
}

impl ServerConfig {
    /// A configuration.
    #[must_use]
    pub fn new(directory: PathBuf, size: u64, secret: Zeroizing<[u8; 32]>) -> Self {
        Self {
            directory,
            size,
            secret,
        }
    }
}

/// What the server counts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ServerCounts {
    pub entries: u64,
    pub bytes: u64,
    pub budget: u64,
    pub puts: u64,
    pub already: u64,
    pub refused: u64,
    pub gets: u64,
    pub hits: u64,
    pub evicted: u64,
    pub connections: u64,
    pub handshakes_refused: u64,
}

impl ServerCounts {
    const WORDS: usize = 11;

    /// The counters as the words a `Stats` reply carries.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        [
            self.entries,
            self.bytes,
            self.budget,
            self.puts,
            self.already,
            self.refused,
            self.gets,
            self.hits,
            self.evicted,
            self.connections,
            self.handshakes_refused,
        ]
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect()
    }

    /// The counters of a `Stats` reply.
    #[must_use]
    pub fn decode(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != Self::WORDS * 8 {
            return None;
        }
        let (words, _) = bytes.as_chunks::<8>();
        let mut word = words.iter().map(|chunk| u64::from_le_bytes(*chunk));
        Some(Self {
            entries: word.next()?,
            bytes: word.next()?,
            budget: word.next()?,
            puts: word.next()?,
            already: word.next()?,
            refused: word.next()?,
            gets: word.next()?,
            hits: word.next()?,
            evicted: word.next()?,
            connections: word.next()?,
            handshakes_refused: word.next()?,
        })
    }
}

#[derive(Debug)]
struct Held {
    /// The file's length, header and body.
    bytes: u64,
    /// Where the record ends and the body starts.
    body_at: u64,
    used: u64,
}

#[derive(Debug)]
struct Store {
    directory: PathBuf,
    budget: u64,
    held: BTreeMap<[u8; 32], Held>,
    used: u64,
    /// Bytes of uploads under way: reserved, not yet held.
    inflight: u64,
    tick: u64,
    counts: ServerCounts,
}

fn hex(address: &[u8; 32]) -> String {
    let mut name = String::with_capacity(64);
    for byte in address {
        name.push_str(&format!("{byte:02x}"));
    }
    name
}

fn path_of(directory: &Path, address: &[u8; 32]) -> PathBuf {
    directory.join(format!("{}.rec", hex(address)))
}

/// The header a file starts with: magic, the record's length, the record.
fn file_header(record: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(12 + record.len());
    out.extend_from_slice(FILE_MAGIC);
    out.extend_from_slice(&(record.len() as u32).to_le_bytes());
    out.extend_from_slice(record);
    out
}

/// Reads the record at the front of `file`, answering it and where the body starts.
fn read_header(file: &mut File) -> io::Result<(Record, u64)> {
    let mut head = [0u8; 12];
    file.seek(SeekFrom::Start(0))?;
    file.read_exact(&mut head)?;
    let (magic, length) = head.split_at(8);
    if magic != FILE_MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "not a cache file",
        ));
    }
    let length = u32::from_le_bytes(length.try_into().map_err(|_| io::ErrorKind::InvalidData)?);
    let length = length as usize;
    if length > MAX_CONTROL {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "a record past its bound",
        ));
    }
    let mut record = vec![0u8; length];
    file.read_exact(&mut record)?;
    let record = Record::decode(&record)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "not a record"))?;
    Ok((record, 12 + length as u64))
}

impl Store {
    fn open(directory: &Path, budget: u64) -> io::Result<Self> {
        crate::osfs::create_private_dir(directory, true)?;
        let mut found = Vec::new();
        for item in std::fs::read_dir(directory)? {
            let item = item?;
            let path = item.path();
            let name = item.file_name().to_string_lossy().into_owned();
            if name.ends_with(".tmp") {
                let _removed = std::fs::remove_file(&path);
                continue;
            }
            let Some(stem) = name.strip_suffix(".rec") else {
                continue;
            };
            let modified = item
                .metadata()
                .and_then(|metadata| metadata.modified())
                .unwrap_or(std::time::UNIX_EPOCH);
            let kept = File::open(&path).ok().and_then(|mut file| {
                let length = file.metadata().ok()?.len();
                let (record, body_at) = read_header(&mut file).ok()?;
                let address = record.address();
                (hex(&address) == stem
                    && record.shaped()
                    && body_at.checked_add(record.sealed_bytes) == Some(length))
                .then_some((address, length, body_at))
            });
            match kept {
                Some((address, length, body_at)) => {
                    found.push((modified, address, length, body_at))
                }
                None => {
                    let _removed = std::fs::remove_file(&path);
                }
            }
        }
        found.sort_by_key(|(modified, ..)| *modified);
        let mut store = Self {
            directory: directory.to_path_buf(),
            budget,
            held: BTreeMap::new(),
            used: 0,
            inflight: 0,
            tick: 0,
            counts: ServerCounts {
                budget,
                ..ServerCounts::default()
            },
        };
        for (_, address, bytes, body_at) in found {
            store.tick += 1;
            store.used += bytes;
            store.held.insert(
                address,
                Held {
                    bytes,
                    body_at,
                    used: store.tick,
                },
            );
        }
        store.make_room(0);
        Ok(store)
    }

    fn counts(&self) -> ServerCounts {
        ServerCounts {
            entries: self.held.len() as u64,
            bytes: self.used,
            ..self.counts
        }
    }

    /// Evicts the least recently used entries until `extra` more bytes fit.
    fn make_room(&mut self, extra: u64) {
        while self.used.saturating_add(extra) > self.budget {
            let Some(oldest) = self
                .held
                .iter()
                .min_by_key(|(_, held)| held.used)
                .map(|(address, _)| *address)
            else {
                break;
            };
            self.remove(&oldest);
            self.counts.evicted += 1;
        }
    }

    fn remove(&mut self, address: &[u8; 32]) -> bool {
        let Some(held) = self.held.remove(address) else {
            return false;
        };
        self.used = self.used.saturating_sub(held.bytes);
        let _removed = std::fs::remove_file(path_of(&self.directory, address));
        true
    }

    fn touch(&mut self, address: &[u8; 32]) -> Option<(u64, u64)> {
        self.tick += 1;
        let tick = self.tick;
        let held = self.held.get_mut(address)?;
        held.used = tick;
        Some((held.bytes, held.body_at))
    }
}

/// **A running server**: its address, and a way to stop it.
pub struct CacheServer {
    store: Arc<Mutex<Store>>,
    local: std::net::SocketAddr,
    stop: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl std::fmt::Debug for CacheServer {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("CacheServer")
            .field("local", &self.local)
            .finish_non_exhaustive()
    }
}

impl CacheServer {
    /// **Opens the directory and starts serving** on `listen`.
    ///
    /// # Errors
    ///
    /// The directory or the address cannot be used.
    pub fn start(listen: impl ToSocketAddrs, config: ServerConfig) -> io::Result<Self> {
        if config.size == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a cache server with no size keeps nothing",
            ));
        }
        let store = Arc::new(Mutex::new(Store::open(&config.directory, config.size)?));
        let listener = TcpListener::bind(listen)?;
        listener.set_nonblocking(true)?;
        let local = listener.local_addr()?;
        let stop = Arc::new(AtomicBool::new(false));
        let thread = {
            let (store, stop) = (Arc::clone(&store), Arc::clone(&stop));
            let secret = config.secret;
            std::thread::Builder::new()
                .name("tenta-cache-server".to_owned())
                .spawn(move || accept_loop(&listener, &store, &secret, &stop))?
        };
        Ok(Self {
            store,
            local,
            stop,
            thread: Some(thread),
        })
    }

    /// The address the server listens on.
    #[must_use]
    pub const fn local_addr(&self) -> std::net::SocketAddr {
        self.local
    }

    /// What the server counts and holds.
    #[must_use]
    pub fn counts(&self) -> ServerCounts {
        self.store
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .counts()
    }

    /// Serves until the process ends.
    pub fn wait(mut self) {
        if let Some(thread) = self.thread.take() {
            let _joined = thread.join();
        }
    }
}

impl Drop for CacheServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(thread) = self.thread.take() {
            let _joined = thread.join();
        }
    }
}

fn accept_loop(
    listener: &TcpListener,
    store: &Arc<Mutex<Store>>,
    secret: &Zeroizing<[u8; 32]>,
    stop: &AtomicBool,
) {
    let live = Arc::new(AtomicUsize::new(0));
    while !stop.load(Ordering::SeqCst) {
        match listener.accept() {
            Ok((stream, _)) => {
                if live.fetch_add(1, Ordering::SeqCst) >= MAX_CONNECTIONS {
                    live.fetch_sub(1, Ordering::SeqCst);
                    drop(stream);
                    continue;
                }
                let (store, ended, secret) = (Arc::clone(store), Arc::clone(&live), secret.clone());
                let spawned = std::thread::Builder::new()
                    .name("tenta-cache-conn".to_owned())
                    .spawn(move || {
                        let _ended = serve_connection(stream, &store, &secret);
                        ended.fetch_sub(1, Ordering::SeqCst);
                    });
                if spawned.is_err() {
                    // The closure (and its stream) is gone with the failed spawn.
                    live.fetch_sub(1, Ordering::SeqCst);
                }
            }
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(20));
            }
            Err(_) => std::thread::sleep(Duration::from_millis(100)),
        }
    }
}

/// An upload under way on one connection.
struct Upload {
    address: [u8; 32],
    file: File,
    path: PathBuf,
    expected: u64,
    received: u64,
    header: u64,
    reserved: u64,
    /// Over the body as it arrives, checked against the client's tag at the end.
    digest: Sha256,
}

fn lock(store: &Mutex<Store>) -> std::sync::MutexGuard<'_, Store> {
    store.lock().unwrap_or_else(PoisonError::into_inner)
}

fn serve_connection(
    stream: TcpStream,
    store: &Mutex<Store>,
    secret: &Zeroizing<[u8; 32]>,
) -> io::Result<()> {
    // A socket accepted from a non-blocking listener may inherit its mode.
    stream.set_nonblocking(false)?;
    stream.set_nodelay(true)?;
    stream.set_read_timeout(Some(HANDSHAKE))?;
    stream.set_write_timeout(Some(HANDSHAKE))?;
    // One deadline for the whole handshake: a peer that sends a byte at a time, each inside the
    // per-read timeout, still has its socket shut when [`HANDSHAKE`] has passed.
    let (finished, waiting) = std::sync::mpsc::channel::<()>();
    let watched = stream.try_clone()?;
    let watchdog = std::thread::Builder::new()
        .name("tenta-cache-handshake".to_owned())
        .spawn(move || {
            if matches!(
                waiting.recv_timeout(HANDSHAKE),
                Err(std::sync::mpsc::RecvTimeoutError::Timeout)
            ) {
                let _shut = watched.shutdown(std::net::Shutdown::Both);
            }
        })?;
    let accepted = Link::accept(stream, secret.as_slice());
    let _told = finished.send(());
    let _joined = watchdog.join();
    let mut link = match accepted {
        Ok(link) => link,
        Err(error) => {
            lock(store).counts.handshakes_refused += 1;
            return Err(error);
        }
    };
    lock(store).counts.connections += 1;
    link.stream().set_read_timeout(Some(IDLE))?;
    link.stream().set_write_timeout(Some(IDLE))?;
    let mut upload: Option<Upload> = None;
    let result = (|| -> io::Result<()> {
        loop {
            let (kind, payload) = link.receive()?;
            let (answer, body) = handle(store, &mut upload, kind, &payload, &|digest| {
                link.body_tag(digest)
            });
            link.send(answer, &body)?;
            if answer == WireKind::Refused {
                return Ok(());
            }
        }
    })();
    // An upload cut short gives its reservation and its temporary file back.
    if let Some(open) = upload.take() {
        let _removed = std::fs::remove_file(&open.path);
        let mut store = lock(store);
        store.inflight = store.inflight.saturating_sub(open.reserved);
    }
    result
}

fn refuse(store: &Mutex<Store>, why: &str) -> (WireKind, Vec<u8>) {
    lock(store).counts.refused += 1;
    (WireKind::Refused, why.as_bytes().to_vec())
}

fn handle(
    store: &Mutex<Store>,
    upload: &mut Option<Upload>,
    kind: WireKind,
    payload: &[u8],
    body_tag: &dyn Fn(&[u8; 32]) -> [u8; 32],
) -> (WireKind, Vec<u8>) {
    match kind {
        WireKind::PutBegin => put_begin(store, upload, payload),
        WireKind::PutData => put_data(store, upload, payload),
        WireKind::PutEnd => put_end(store, upload, payload, body_tag),
        WireKind::GetMeta => {
            let Some((address, _)) = split_address(payload) else {
                return refuse(store, "a short request");
            };
            let mut guard = lock(store);
            guard.counts.gets += 1;
            let Some(_) = guard.touch(&address) else {
                return (WireKind::Missing, Vec::new());
            };
            let path = path_of(&guard.directory, &address);
            drop(guard);
            let Some(record) = File::open(path)
                .and_then(|mut file| read_header(&mut file))
                .ok()
                .map(|(record, _)| record)
            else {
                return (WireKind::Missing, Vec::new());
            };
            lock(store).counts.hits += 1;
            (WireKind::Done, record.encode())
        }
        WireKind::GetRange => get_range(store, payload),
        WireKind::Exists => {
            if !payload.len().is_multiple_of(32)
                || payload.len() / 32 > crate::prefix_remote::EXISTS_MAX
            {
                return refuse(store, "a malformed existence query");
            }
            let guard = lock(store);
            let (addresses, _) = payload.as_chunks::<32>();
            let answer = addresses
                .iter()
                .map(|address| u8::from(guard.held.contains_key(address)))
                .collect();
            (WireKind::Done, answer)
        }
        WireKind::Evict => {
            let Some((address, _)) = split_address(payload) else {
                return refuse(store, "a short request");
            };
            lock(store).remove(&address);
            (WireKind::Done, Vec::new())
        }
        WireKind::Stats => (WireKind::Done, lock(store).counts().encode()),
        WireKind::Done | WireKind::Missing | WireKind::Refused => {
            refuse(store, "a reply sent as a request")
        }
    }
}

fn put_begin(
    store: &Mutex<Store>,
    upload: &mut Option<Upload>,
    payload: &[u8],
) -> (WireKind, Vec<u8>) {
    if upload.is_some() {
        return refuse(store, "an upload is already open on this connection");
    }
    let Some((length, rest)) = payload.split_first_chunk::<8>() else {
        return refuse(store, "a short request");
    };
    let length = u64::from_le_bytes(*length);
    let Some(record) = Record::decode(rest) else {
        return refuse(store, "not a record");
    };
    if !record.shaped() || length != record.sealed_bytes {
        return refuse(
            store,
            "a record whose shape is not one this protocol writes",
        );
    }
    let address = address_of(&record.key, &record.pins);
    let header = file_header(&record.encode());
    let Some(total) = (header.len() as u64).checked_add(length) else {
        return refuse(store, "a body longer than any budget");
    };
    let mut guard = lock(store);
    if guard.held.contains_key(&address) {
        guard.touch(&address);
        guard.counts.already += 1;
        return (WireKind::Done, vec![1]);
    }
    if total > guard.budget || guard.inflight.saturating_add(total) > guard.budget {
        guard.counts.refused += 1;
        return (
            WireKind::Refused,
            b"larger than the server's budget allows".to_vec(),
        );
    }
    // Its own name: two connections sending the same entry never write one file.
    let path = guard.directory.join(format!(
        "{}.{}.tmp",
        hex(&address),
        UPLOADS.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    let opened =
        crate::osfs::owner_only(OpenOptions::new().write(true).create(true).truncate(true))
            .open(&path)
            .and_then(|mut file| file.write_all(&header).map(|()| file));
    let Ok(file) = opened else {
        guard.counts.refused += 1;
        return (WireKind::Refused, b"the server cannot write".to_vec());
    };
    guard.inflight += total;
    drop(guard);
    *upload = Some(Upload {
        address,
        file,
        path,
        expected: length,
        received: 0,
        header: header.len() as u64,
        reserved: total,
        digest: Sha256::new(),
    });
    (WireKind::Done, vec![0])
}

static UPLOADS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn put_data(
    store: &Mutex<Store>,
    upload: &mut Option<Upload>,
    payload: &[u8],
) -> (WireKind, Vec<u8>) {
    let Some(open) = upload.as_mut() else {
        return refuse(store, "no upload is open");
    };
    let Some((offset, bytes)) = payload.split_first_chunk::<8>() else {
        return refuse(store, "a short request");
    };
    let offset = u64::from_le_bytes(*offset);
    let end = open.received.saturating_add(bytes.len() as u64);
    if offset != open.received || bytes.len() > WINDOW_BYTES || end > open.expected {
        return refuse(store, "a window out of order or past the body");
    }
    if open.file.write_all(bytes).is_err() {
        return refuse(store, "the server cannot write");
    }
    open.digest.update(bytes);
    open.received = end;
    (WireKind::Done, Vec::new())
}

fn put_end(
    store: &Mutex<Store>,
    upload: &mut Option<Upload>,
    payload: &[u8],
    body_tag: &dyn Fn(&[u8; 32]) -> [u8; 32],
) -> (WireKind, Vec<u8>) {
    let Some(mut open) = upload.take() else {
        return refuse(store, "no upload is open");
    };
    // Every byte of the body, hashed as it arrived, against the tag the client made under the
    // connection's key: what the server keeps is what the client sent.
    let digest: [u8; 32] = std::mem::take(&mut open.digest).finalize().into();
    let intact =
        <[u8; 32]>::try_from(payload).is_ok_and(|given| proofs_equal(&given, &body_tag(&digest)));
    let published = (open.received == open.expected && intact)
        .then(|| open.file.sync_all().ok())
        .flatten()
        .and_then(|()| {
            let mut guard = lock(store);
            if guard.held.contains_key(&open.address) {
                // Another connection stored it first: this copy is the same entry.
                guard.inflight = guard.inflight.saturating_sub(open.reserved);
                guard.touch(&open.address);
                let _removed = std::fs::remove_file(&open.path);
                return Some(());
            }
            let target = path_of(&guard.directory, &open.address);
            std::fs::rename(&open.path, &target).ok()?;
            let _synced = File::open(&guard.directory).and_then(|dir| dir.sync_all());
            guard.inflight = guard.inflight.saturating_sub(open.reserved);
            guard.make_room(open.reserved);
            guard.tick += 1;
            let tick = guard.tick;
            guard.used += open.reserved;
            guard.held.insert(
                open.address,
                Held {
                    bytes: open.reserved,
                    body_at: open.header,
                    used: tick,
                },
            );
            guard.counts.puts += 1;
            Some(())
        });
    if published.is_some() {
        (WireKind::Done, Vec::new())
    } else {
        let _removed = std::fs::remove_file(&open.path);
        let mut guard = lock(store);
        guard.inflight = guard.inflight.saturating_sub(open.reserved);
        guard.counts.refused += 1;
        (WireKind::Refused, b"the upload did not complete".to_vec())
    }
}

fn get_range(store: &Mutex<Store>, payload: &[u8]) -> (WireKind, Vec<u8>) {
    let Some((address, rest)) = split_address(payload) else {
        return refuse(store, "a short request");
    };
    let Some((offset, rest)) = rest.split_first_chunk::<8>() else {
        return refuse(store, "a short request");
    };
    let Some((length, _)) = rest.split_first_chunk::<4>() else {
        return refuse(store, "a short request");
    };
    let offset = u64::from_le_bytes(*offset);
    let length = u32::from_le_bytes(*length) as usize;
    if length > WINDOW_BYTES {
        return refuse(store, "a window past the bound");
    }
    let mut guard = lock(store);
    let Some((bytes, body_at)) = guard.touch(&address) else {
        return (WireKind::Missing, Vec::new());
    };
    let path = path_of(&guard.directory, &address);
    drop(guard);
    let body = bytes - body_at;
    if offset > body {
        return refuse(store, "an offset past the body");
    }
    let take = (length as u64).min(body - offset) as usize;
    let mut window = vec![0u8; take];
    let read = File::open(path).and_then(|mut file| {
        file.seek(SeekFrom::Start(body_at + offset))?;
        file.read_exact(&mut window)
    });
    if read.is_err() {
        return (WireKind::Missing, Vec::new());
    }
    (WireKind::Done, window)
}
