// =============================================================================
// File: prefix_persist.rs
// Description: The persistent disk tier's custody (ADR-0056,
//              `--prefix-cache-disk-persist`): the operator's master key, the per-entry keys
//              wrapped under it, and the SQLite manifest (WAL) that names every sealed file, so a
//              restart finds what the disk holds and drops whatever no longer belongs to the model.
// Example: let master = MasterKey::load(&MasterKeySource::Created(path), &cache_dir)?;
// =============================================================================

//! **What persists, and under what.** Each entry's image is sealed exactly as the ephemeral tier
//! seals it ([`crate::prefix_seal`]: AES-256-GCM, 4 MiB segments, associated data naming the file,
//! positions and content address) under **a key of its own**. Ephemeral, that key lives only in the
//! worker's memory. Persistent, it is also written to the manifest **wrapped** — AES-256-GCM under
//! the operator's **master key**, with a fresh random nonce, its associated data binding every
//! field of the entry's row — so the bytes on the disk never hold an entry key in the clear. The
//! entry's tokens (needed to find it again: the tier's index is a token radix) are sealed under the
//! entry key in the row too; they are a tenant's prompt.
//!
//! **The master key** is 32 bytes in a file only its owner may read (`0600`, refused with any
//! group or other permission bit), created with fresh OS randomness on first start at the default
//! path or read from one the operator names, or 64 hex digits in an environment variable. It must
//! not lie inside the cache directory: a key beside the ciphertext protects nothing.
//!
//! **The manifest** is one SQLite database per served model's directory, in WAL mode with
//! `synchronous = FULL` and `secure_delete`: a row is written only after its file is durable, in
//! one transaction, and an erase deletes the row (the wrapped key) before the file is unlinked. A
//! process killed at any point leaves either a committed row whose file is durable, or a file no
//! row names (swept at the next start), or a row whose file is gone (dropped at the next start) —
//! never a row naming bytes it did not seal. A database that does not open, fails its integrity
//! check, is another schema version or was written under another master key is recreated empty
//! and every file beside it deleted: the tier is a cache.
//!
//! **What it protects against, and what it does not** (the threat model of the amendment). It
//! keeps the cached prompts' key/value bytes, recurrent state and tokens unreadable to whoever
//! copies, images, backs up or recovers **the cache directory or its disk without the master key**
//! — a stolen or decommissioned drive, a backup of the data volume, another account that can read
//! the volume but not the key file — and it makes the whole cache unreadable at once by destroying
//! the key file (crypto-erase of everything). It detects tampering: a row or a file altered,
//! swapped, truncated, replayed or moved is dropped (a miss), never served. It does **not**
//! protect against anyone who can read the master key (the same user, root, a process that reads
//! this server's environment or memory), against a running server's memory (keys are not
//! `mlock`ed; swap and core dumps can carry them), or against an attacker who deletes or rolls the
//! whole directory back to an older consistent state (that is a miss or an older valid cache, never
//! a wrong answer). Erasing one entry deletes its wrapped key and its file; an SSD, a snapshot or
//! the WAL may keep old copies of either, which stay sealed under keys only the master key can
//! unwrap — so a single entry's erase is complete only together with the master key's destruction.
//! The lengths and count of the files, the scope numbers, positions and times in the rows are not
//! hidden.

use std::path::{Path, PathBuf};

use aes_gcm::Aes256Gcm;
use aes_gcm::aead::{AeadInOut, KeyInit};
use rusqlite::{Connection, OptionalExtension, params};
use sha2::{Digest, Sha256};
use zeroize::Zeroizing;

use crate::prefix_cache::{BlockKey, PrefixScope};

/// The manifest's file name inside a served model's persistent directory.
pub const MANIFEST_NAME: &str = "manifest.sqlite";

/// The manifest's schema. Another version is recreated empty: no migration of a cache.
const SCHEMA_VERSION: i64 = 1;

/// The domain the master key's identity is hashed under.
const MASTER_ID_DOMAIN: &[u8] = b"tenta-serving/prefix-master-id/v1";

/// The domain a wrapped entry key's associated data opens with.
const WRAP_DOMAIN: &[u8] = b"tenta-serving/prefix-key-wrap/v1";

/// The domain an entry's sealed tokens' associated data opens with.
const TOKENS_DOMAIN: &[u8] = b"tenta-serving/prefix-tokens/v1";

/// **The nonce an entry's tokens are sealed under, by that entry's own key**: segment field all
/// ones and generation zero. An image's segments use generations from one ([`crate::prefix_seal`]),
/// so no image nonce under the same key is ever this one, and the tokens are sealed once a key.
const TOKENS_NONCE: [u8; 12] = [0xFF, 0xFF, 0xFF, 0xFF, 0, 0, 0, 0, 0, 0, 0, 0];

/// AES-GCM's tag.
const TAG_BYTES: usize = 16;

/// **Where the master key comes from.**
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MasterKeySource {
    /// A key file created (`0600`, its directory `0700`, 32 bytes of OS randomness) when it does
    /// not exist — the default path, outside every cache directory.
    Created(PathBuf),
    /// A key file the operator supplied (`--prefix-cache-key-file`): it must exist.
    Supplied(PathBuf),
}

impl MasterKeySource {
    /// The source for the operator's line: the path, never a key byte.
    #[must_use]
    pub fn describe(&self) -> String {
        match self {
            Self::Created(path) => format!("file:{} (created when absent)", path.display()),
            Self::Supplied(path) => format!("file:{}", path.display()),
        }
    }
}

/// **What `--prefix-cache-disk-persist` declares for one served model**: where the master key
/// comes from, and the model's name, which names its directory under the cache directory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Persistence {
    pub key: MasterKeySource,
    pub label: String,
    /// **What computed the entries** ([`computation_identity`]): the executable and the command
    /// line words that can change a cached byte. Bound into every row's
    /// pins, so a cache another build, precision, prompt pass or override wrote is dropped at
    /// start rather than imported because its image happens to have the same layout.
    pub computation: [u8; 32],
}

/// **The identity of what computes a served model's cache entries**: SHA-256 over the running
/// executable's bytes, the command line `words` the caller kept (every word that can change a
/// cached byte: precision, prompt pass, devices and span, drafter, model, window — the caller
/// leaves out only budgets, addresses and the tiers' own paths). Nothing in the environment changes
/// what is computed. Conservative by design: a new binary empties the persistent cache rather than
/// risk an entry computed another way.
pub fn computation_identity(
    executable: &Path,
    words: &[std::ffi::OsString],
) -> std::io::Result<[u8; 32]> {
    use std::io::Read;
    let mut hasher = Sha256::new();
    hasher.update(b"tenta-serving/prefix-persist-computation/v1\0");
    let mut file = std::fs::File::open(executable)?;
    let mut buffer = vec![0u8; 1 << 20];
    let mut length = 0_u64;
    loop {
        let read = file.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        hasher.update(buffer.get(..read).unwrap_or_default());
        length += read as u64;
    }
    hasher.update(length.to_be_bytes());
    let field = |hasher: &mut Sha256, bytes: &[u8]| {
        hasher.update((bytes.len() as u64).to_be_bytes());
        hasher.update(bytes);
    };
    hasher.update((words.len() as u64).to_be_bytes());
    for word in words {
        field(&mut hasher, &crate::osfs::os_str_bytes(word));
    }
    Ok(hasher.finalize().into())
}

/// **The directory a served model's persistent entries live in** under the cache directory: a
/// digest of its served name, so any name is a safe path and two names never share one.
#[must_use]
pub fn model_directory(cache: &Path, label: &str) -> PathBuf {
    let mut hasher = Sha256::new();
    hasher.update(b"tenta-serving/prefix-persist-model/v1\0");
    hasher.update(label.as_bytes());
    let digest: [u8; 32] = hasher.finalize().into();
    let tag: String = digest
        .iter()
        .take(8)
        .map(|byte| format!("{byte:02x}"))
        .collect();
    cache.join(format!("persist-{tag}"))
}

/// **The operator's master key**, as a cipher, and the identity the manifest records it by.
pub(crate) struct MasterKey {
    /// Boxed so the expanded key schedule stays at one heap address (see `prefix_seal`).
    cipher: Box<Aes256Gcm>,
    id: [u8; 32],
}

impl std::fmt::Debug for MasterKey {
    /// Never the key.
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("MasterKey").finish_non_exhaustive()
    }
}

/// The 32 key bytes of a key file's text: 32 raw bytes, or 64 hex digits and at most
/// one trailing newline. All zeroes is no key.
fn key_bytes(text: &[u8]) -> Option<Zeroizing<[u8; 32]>> {
    let mut key = Zeroizing::new([0u8; 32]);
    if text.len() == 32 {
        key.copy_from_slice(text);
    } else {
        let hex = text.strip_suffix(b"\n").unwrap_or(text);
        if hex.len() != 64 {
            return None;
        }
        let digit = |byte: u8| char::from(byte).to_digit(16);
        let (pairs, rest) = hex.as_chunks::<2>();
        if !rest.is_empty() {
            return None;
        }
        for (slot, [high, low]) in key.iter_mut().zip(pairs) {
            *slot = u8::try_from(digit(*high)? * 16 + digit(*low)?).ok()?;
        }
    }
    (!key.iter().all(|byte| *byte == 0)).then_some(key)
}

/// **Whether `path` lies inside `directory`**: the deepest existing ancestor of `path` resolved
/// (links followed), with the rest of its components after it, against `directory` resolved.
fn inside(path: &Path, directory: &Path) -> bool {
    let Ok(directory) = std::fs::canonicalize(directory) else {
        return false;
    };
    let mut existing = path.to_path_buf();
    let mut rest = Vec::new();
    loop {
        if let Ok(resolved) = std::fs::canonicalize(&existing) {
            let full = rest
                .iter()
                .rev()
                .fold(resolved, |at, part: &std::ffi::OsString| at.join(part));
            return full.starts_with(&directory);
        }
        match (
            existing.file_name().map(std::ffi::OsStr::to_os_string),
            existing.parent(),
        ) {
            (Some(name), Some(parent)) => {
                rest.push(name);
                existing = parent.to_path_buf();
            }
            _ => return false,
        }
    }
}

impl MasterKey {
    /// **Loads the master key `source` names**, creating the default file when it does not exist.
    /// Refused, by name and never with a key byte: a key file inside `cache` (beside the
    /// ciphertext), a link, a file any group or other permission bit is set on, contents that are
    /// not 32 bytes or 64 hex digits, an all-zero key.
    pub(crate) fn load(source: &MasterKeySource, cache: &Path) -> Result<Self, String> {
        let key = match source {
            MasterKeySource::Created(path) | MasterKeySource::Supplied(path) => {
                if inside(path, cache) {
                    return Err(format!(
                        "the prefix cache's master key file {} lies inside its cache directory {}: \
                         a key beside the ciphertext protects nothing; keep it elsewhere",
                        path.display(),
                        cache.display()
                    ));
                }
                if matches!(source, MasterKeySource::Created(_))
                    && std::fs::symlink_metadata(path).is_err()
                {
                    // Another process starting at once may have made it first: then it is read.
                    create_key_file(path)?;
                }
                read_key_file(path)?
            }
        };
        Self::from_bytes(&key)
    }

    /// The cipher and identity of `key`.
    pub(crate) fn from_bytes(key: &[u8; 32]) -> Result<Self, String> {
        let cipher = Aes256Gcm::new_from_slice(key)
            .map_err(|_| "the prefix cache's master key is not a key".to_owned())?;
        let mut hasher = Sha256::new();
        hasher.update(MASTER_ID_DOMAIN);
        hasher.update(key);
        Ok(Self {
            cipher: Box::new(cipher),
            id: hasher.finalize().into(),
        })
    }

    /// **Wraps an entry key** under a fresh random nonce, its associated data `bound`: answers the
    /// nonce and the wrapped key with its tag.
    pub(crate) fn wrap(
        &self,
        entry_key: &[u8; 32],
        bound: &[u8],
        entropy: crate::prefix_seal::EntropySource,
    ) -> Result<([u8; 12], Vec<u8>), String> {
        let mut nonce = [0u8; 12];
        entropy(&mut nonce).map_err(|_| "the OS random source gave no nonce".to_owned())?;
        let mut wrapped = entry_key.to_vec();
        let Ok(tag) = self.cipher.encrypt_inout_detached(
            &nonce.into(),
            &wrap_associated(bound),
            wrapped.as_mut_slice().into(),
        ) else {
            // The buffer may still hold the key in the clear.
            wipe(&mut wrapped);
            return Err("the master key refused to wrap".to_owned());
        };
        wrapped.extend_from_slice(tag.as_slice());
        Ok((nonce, wrapped))
    }

    /// **Unwraps an entry key**, or `None` when its tag does not verify over `bound`: another
    /// master key, or any bound field of the row changed.
    pub(crate) fn unwrap_key(
        &self,
        nonce: &[u8],
        wrapped: &[u8],
        bound: &[u8],
    ) -> Option<Zeroizing<[u8; 32]>> {
        let nonce: [u8; 12] = nonce.try_into().ok()?;
        if wrapped.len() != 32 + TAG_BYTES {
            return None;
        }
        let (sealed, tag) = wrapped.split_at(32);
        let tag: [u8; TAG_BYTES] = tag.try_into().ok()?;
        let mut key = Zeroizing::new([0u8; 32]);
        key.copy_from_slice(sealed);
        self.cipher
            .decrypt_inout_detached(
                &nonce.into(),
                &wrap_associated(bound),
                key.as_mut_slice().into(),
                &tag.into(),
            )
            .ok()?;
        Some(key)
    }
}

/// **Overwrites a buffer that held key text** before it is freed. `zeroize` is built without its
/// allocation support here, so a `Vec` is wiped by hand; `black_box` keeps the writes from being
/// optimised away as dead.
fn wipe(bytes: &mut [u8]) {
    bytes.fill(0);
    std::hint::black_box(bytes);
}

fn wrap_associated(bound: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(WRAP_DOMAIN.len() + 8 + bound.len());
    out.extend_from_slice(&(WRAP_DOMAIN.len() as u64).to_be_bytes());
    out.extend_from_slice(WRAP_DOMAIN);
    out.extend_from_slice(bound);
    out
}

/// Creates the default key file: its directory owner-only, the file `0600`, 32 bytes of OS
/// randomness, durable before it is read back.
fn create_key_file(path: &Path) -> Result<(), String> {
    use std::io::Write;
    if let Some(parent) = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        crate::osfs::create_private_dir(parent, true)
            .map_err(|error| format!("{} cannot be created: {error}", parent.display()))?;
    }
    let mut key = Zeroizing::new([0u8; 32]);
    crate::prefix_seal::os_entropy(key.as_mut_slice())
        .map_err(|_| "the OS random source gave no master key".to_owned())?;
    if key.iter().all(|byte| *byte == 0) {
        return Err("the OS random source gave no master key".to_owned());
    }
    let mut file =
        match crate::osfs::owner_only(std::fs::OpenOptions::new().write(true).create_new(true))
            .open(path)
        {
            Ok(file) => file,
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => return Ok(()),
            Err(error) => return Err(format!("{} cannot be created: {error}", path.display())),
        };
    file.write_all(key.as_slice())
        .and_then(|()| file.sync_all())
        .map_err(|error| format!("{} cannot be written: {error}", path.display()))?;
    if let Some(parent) = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        let _synced = std::fs::File::open(parent).and_then(|directory| directory.sync_all());
    }
    Ok(())
}

/// Reads a key file: a regular file (a link is refused), owner-only, 32 bytes or 64 hex digits.
/// **A 32-byte secret from an owner-only file** (the cache server's handshake secret), refused by
/// name on the same grounds as a master key file.
pub fn read_secret_file(path: &Path) -> Result<Zeroizing<[u8; 32]>, String> {
    read_key_file(path)
}

pub(crate) fn read_key_file(path: &Path) -> Result<Zeroizing<[u8; 32]>, String> {
    use std::io::Read;
    let metadata = std::fs::symlink_metadata(path).map_err(|error| {
        format!(
            "the prefix cache's master key file {} cannot be read: {error}",
            path.display()
        )
    })?;
    if !metadata.file_type().is_file() {
        return Err(format!(
            "the prefix cache's master key file {} is not a regular file",
            path.display()
        ));
    }
    if let Some(mode) = crate::osfs::exposed_mode(&metadata) {
        return Err(format!(
            "the prefix cache's master key file {} may be read by others (mode {mode:o}); make it \
             owner-only (chmod 600)",
            path.display()
        ));
    }
    // A fixed buffer one byte past the longest form, so a longer file is told apart, wiped on drop.
    let mut text = Zeroizing::new([0u8; 66]);
    let mut length = 0;
    let mut file = std::fs::File::open(path).map_err(|error| {
        format!(
            "the prefix cache's master key file {} cannot be read: {error}",
            path.display()
        )
    })?;
    while let Some(rest) = text.get_mut(length..).filter(|rest| !rest.is_empty()) {
        match file.read(rest) {
            Ok(0) => break,
            Ok(read) => length += read,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(error) => {
                return Err(format!(
                    "the prefix cache's master key file {} cannot be read: {error}",
                    path.display()
                ));
            }
        }
    }
    text.get(..length).and_then(key_bytes).ok_or_else(|| {
        format!(
            "the prefix cache's master key file {} must hold 32 bytes or 64 hex digits of a key \
             that is not all zeroes",
            path.display()
        )
    })
}

/// **Seals an entry's tokens under its own key**, bound to `bound`.
pub(crate) fn seal_tokens(entry_key: &[u8; 32], tokens: &[u32], bound: &[u8]) -> Option<Vec<u8>> {
    let cipher = Aes256Gcm::new_from_slice(entry_key).ok()?;
    let mut body: Vec<u8> = tokens
        .iter()
        .flat_map(|token| token.to_le_bytes())
        .collect();
    let tag = cipher
        .encrypt_inout_detached(
            &TOKENS_NONCE.into(),
            &tokens_associated(bound),
            body.as_mut_slice().into(),
        )
        .ok()?;
    body.extend_from_slice(tag.as_slice());
    Some(body)
}

/// **Opens an entry's sealed tokens**, or `None` when they do not authenticate.
pub(crate) fn open_tokens(entry_key: &[u8; 32], sealed: &[u8], bound: &[u8]) -> Option<Vec<u32>> {
    let cipher = Aes256Gcm::new_from_slice(entry_key).ok()?;
    let split = sealed.len().checked_sub(TAG_BYTES)?;
    if !split.is_multiple_of(4) {
        return None;
    }
    let (body, tag) = sealed.split_at(split);
    let tag: [u8; TAG_BYTES] = tag.try_into().ok()?;
    let mut clear = body.to_vec();
    cipher
        .decrypt_inout_detached(
            &TOKENS_NONCE.into(),
            &tokens_associated(bound),
            clear.as_mut_slice().into(),
            &tag.into(),
        )
        .ok()?;
    let (words, _) = clear.as_chunks::<4>();
    Some(words.iter().copied().map(u32::from_le_bytes).collect())
}

fn tokens_associated(bound: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(TOKENS_DOMAIN.len() + 8 + bound.len());
    out.extend_from_slice(&(TOKENS_DOMAIN.len() as u64).to_be_bytes());
    out.extend_from_slice(TOKENS_DOMAIN);
    out.extend_from_slice(bound);
    out
}

/// **One persisted entry's row**: every fact the tier needs to find, verify and read the entry
/// again. Everything but `used` is bound into the wrapped key's associated data ([`Self::bound`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Row {
    pub(crate) entry: u64,
    pub(crate) file: String,
    pub(crate) scope: PrefixScope,
    pub(crate) root: BlockKey,
    pub(crate) key: BlockKey,
    pub(crate) pins: [u8; 32],
    pub(crate) positions: u64,
    pub(crate) image_bytes: u64,
    pub(crate) sealed_bytes: u64,
    pub(crate) generation: u64,
    pub(crate) snapshot: bool,
    pub(crate) nonce: Vec<u8>,
    pub(crate) wrapped: Vec<u8>,
    pub(crate) tokens: Vec<u8>,
    pub(crate) used: u64,
}

/// The scope's three words in a row.
const fn scope_words(scope: PrefixScope) -> (i64, u64, u64) {
    match scope {
        PrefixScope::Context { tenant, context } => (0, tenant, context),
        PrefixScope::Tenant { tenant } => (1, tenant, 0),
        PrefixScope::All => (2, 0, 0),
    }
}

/// The scope of a row's three words, or `None` for words no scope writes.
const fn scope_of(kind: i64, tenant: u64, context: u64) -> Option<PrefixScope> {
    match (kind, tenant, context) {
        (0, tenant, context) => Some(PrefixScope::Context { tenant, context }),
        (1, tenant, 0) => Some(PrefixScope::Tenant { tenant }),
        (2, 0, 0) => Some(PrefixScope::All),
        _ => None,
    }
}

impl Row {
    /// **The bytes the wrapped key is bound to**: every field but the wrap itself and `used`,
    /// fixed-width, the file name length-prefixed, so two rows never encode alike.
    pub(crate) fn bound(&self) -> Vec<u8> {
        let (kind, tenant, context) = scope_words(self.scope);
        let mut out = Vec::with_capacity(256 + self.file.len() + self.tokens.len());
        out.extend_from_slice(&self.entry.to_be_bytes());
        out.extend_from_slice(&(self.file.len() as u64).to_be_bytes());
        out.extend_from_slice(self.file.as_bytes());
        out.extend_from_slice(&kind.to_be_bytes());
        out.extend_from_slice(&tenant.to_be_bytes());
        out.extend_from_slice(&context.to_be_bytes());
        out.extend_from_slice(&self.root);
        out.extend_from_slice(&self.key);
        out.extend_from_slice(&self.pins);
        out.extend_from_slice(&self.positions.to_be_bytes());
        out.extend_from_slice(&self.image_bytes.to_be_bytes());
        out.extend_from_slice(&self.sealed_bytes.to_be_bytes());
        out.extend_from_slice(&self.generation.to_be_bytes());
        out.push(u8::from(self.snapshot));
        // The sealed tokens too: a row's tokens swapped for another row's fail the wrap.
        out.extend_from_slice(&(self.tokens.len() as u64).to_be_bytes());
        out.extend_from_slice(&self.tokens);
        out
    }

    /// **The bytes the sealed tokens are bound to**: the file, the chain key and the positions.
    pub(crate) fn tokens_bound(file: &str, key: &BlockKey, positions: u64) -> Vec<u8> {
        let mut out = Vec::with_capacity(64 + file.len());
        out.extend_from_slice(&(file.len() as u64).to_be_bytes());
        out.extend_from_slice(file.as_bytes());
        out.extend_from_slice(key);
        out.extend_from_slice(&positions.to_be_bytes());
        out
    }
}

/// **How the manifest came up**: whether it had to be recreated, and why.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Opened {
    /// The database did not open, failed its integrity check, or was another schema version.
    pub(crate) recreated: bool,
    /// It was written under another master key: every row was dropped.
    pub(crate) other_master: bool,
}

/// **The SQLite manifest of one served model's persistent directory.**
pub(crate) struct Manifest {
    connection: Connection,
    master: MasterKey,
}

impl std::fmt::Debug for Manifest {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("Manifest").finish_non_exhaustive()
    }
}

/// The database and its WAL and shared-memory files.
fn database_files(directory: &Path) -> [PathBuf; 3] {
    [
        directory.join(MANIFEST_NAME),
        directory.join(format!("{MANIFEST_NAME}-wal")),
        directory.join(format!("{MANIFEST_NAME}-shm")),
    ]
}

/// Opens the database at `path` with the pragmas the manifest's durability rests on, creates its
/// tables, and answers it with its schema version and master identity (`None` when unset).
fn connect(path: &Path) -> rusqlite::Result<(Connection, Option<i64>, Option<Vec<u8>>)> {
    let connection = Connection::open(path)?;
    connection.busy_timeout(std::time::Duration::from_secs(5))?;
    let mode: String = connection.query_row("PRAGMA journal_mode = WAL", [], |row| row.get(0))?;
    if !mode.eq_ignore_ascii_case("wal") {
        return Err(rusqlite::Error::InvalidQuery);
    }
    connection.execute_batch(
        "PRAGMA synchronous = FULL;
         PRAGMA secure_delete = ON;",
    )?;
    let check: String = connection.query_row("PRAGMA quick_check", [], |row| row.get(0))?;
    if check != "ok" {
        return Err(rusqlite::Error::InvalidQuery);
    }
    connection.execute_batch(
        "CREATE TABLE IF NOT EXISTS meta (name TEXT PRIMARY KEY, value BLOB NOT NULL);
         CREATE TABLE IF NOT EXISTS entries (
             entry INTEGER PRIMARY KEY,
             file TEXT NOT NULL UNIQUE,
             scope_kind INTEGER NOT NULL,
             scope_tenant INTEGER NOT NULL,
             scope_context INTEGER NOT NULL,
             root BLOB NOT NULL,
             chain BLOB NOT NULL,
             pins BLOB NOT NULL,
             positions INTEGER NOT NULL,
             image_bytes INTEGER NOT NULL,
             sealed_bytes INTEGER NOT NULL,
             generation INTEGER NOT NULL,
             snapshot INTEGER NOT NULL,
             nonce BLOB NOT NULL,
             wrapped BLOB NOT NULL,
             tokens BLOB NOT NULL,
             used INTEGER NOT NULL
         );",
    )?;
    let meta = |name: &str| -> rusqlite::Result<Option<Vec<u8>>> {
        connection
            .query_row("SELECT value FROM meta WHERE name = ?1", [name], |row| {
                row.get(0)
            })
            .optional()
    };
    let schema = meta("schema")?
        .and_then(|bytes| <[u8; 8]>::try_from(bytes.as_slice()).ok())
        .map(i64::from_be_bytes);
    let master = meta("master")?;
    Ok((connection, schema, master))
}

/// SQLite keeps integers as signed 64-bit; every count here is far below `i64::MAX`.
fn signed(value: u64) -> i64 {
    i64::try_from(value).unwrap_or(i64::MAX)
}

fn unsigned(value: i64) -> Option<u64> {
    u64::try_from(value).ok()
}

impl Manifest {
    /// **Opens the manifest in `directory` under `master`**, answering it, every row it holds, and
    /// how it came up. A database that does not open or check, or is another schema version, is
    /// deleted and recreated empty; one written under another master key keeps no row. A refusal
    /// means a new database could not be made either.
    pub(crate) fn open(
        directory: &Path,
        master: MasterKey,
    ) -> Result<(Self, Vec<Row>, Opened), String> {
        let path = directory.join(MANIFEST_NAME);
        let mut opened = Opened::default();
        let (connection, schema, recorded) = match connect(&path) {
            Ok((connection, schema, recorded))
                if schema.is_none_or(|schema| schema == SCHEMA_VERSION) =>
            {
                (connection, schema, recorded)
            }
            _ => {
                opened.recreated = true;
                for file in database_files(directory) {
                    match std::fs::remove_file(&file) {
                        Ok(()) => {}
                        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                        Err(error) => {
                            return Err(format!("{} cannot be removed: {error}", file.display()));
                        }
                    }
                }
                connect(&path).map_err(|error| {
                    format!(
                        "the prefix manifest {} cannot be made: {error}",
                        path.display()
                    )
                })?
            }
        };
        let manifest = Self { connection, master };
        let failed = |error: rusqlite::Error| {
            format!("the prefix manifest {} refused: {error}", path.display())
        };
        if schema.is_none() {
            manifest
                .connection
                .execute(
                    "INSERT OR REPLACE INTO meta (name, value) VALUES ('schema', ?1)",
                    [SCHEMA_VERSION.to_be_bytes().to_vec()],
                )
                .map_err(failed)?;
        }
        if recorded.as_deref() != Some(manifest.master.id.as_slice()) {
            opened.other_master = recorded.is_some();
            let transaction = manifest
                .connection
                .unchecked_transaction()
                .map_err(failed)?;
            transaction
                .execute("DELETE FROM entries", [])
                .map_err(failed)?;
            transaction
                .execute(
                    "INSERT OR REPLACE INTO meta (name, value) VALUES ('master', ?1)",
                    [manifest.master.id.to_vec()],
                )
                .map_err(failed)?;
            transaction.commit().map_err(failed)?;
        }
        let rows = manifest.rows().map_err(failed)?;
        Ok((manifest, rows, opened))
    }

    /// Every row, those whose words no scope writes skipped (they are deleted by the caller as
    /// files no row names).
    fn rows(&self) -> rusqlite::Result<Vec<Row>> {
        let mut statement = self.connection.prepare(
            "SELECT entry, file, scope_kind, scope_tenant, scope_context, root, chain, pins,
                    positions, image_bytes, sealed_bytes, generation, snapshot, nonce, wrapped,
                    tokens, used
             FROM entries ORDER BY used",
        )?;
        let rows = statement.query_map([], |row| {
            Ok((
                row.get::<_, i64>(0)?,
                row.get::<_, String>(1)?,
                (
                    row.get::<_, i64>(2)?,
                    row.get::<_, i64>(3)?,
                    row.get::<_, i64>(4)?,
                ),
                row.get::<_, Vec<u8>>(5)?,
                row.get::<_, Vec<u8>>(6)?,
                row.get::<_, Vec<u8>>(7)?,
                (
                    row.get::<_, i64>(8)?,
                    row.get::<_, i64>(9)?,
                    row.get::<_, i64>(10)?,
                    row.get::<_, i64>(11)?,
                    row.get::<_, i64>(12)?,
                ),
                (
                    row.get::<_, Vec<u8>>(13)?,
                    row.get::<_, Vec<u8>>(14)?,
                    row.get::<_, Vec<u8>>(15)?,
                    row.get::<_, i64>(16)?,
                ),
            ))
        })?;
        let raw: Vec<_> = rows.collect::<rusqlite::Result<_>>()?;
        drop(statement);
        let mut out = Vec::with_capacity(raw.len());
        let mut undecodable = Vec::new();
        for (entry, file, (kind, tenant, context), root, chain, pins, numbers, wrap) in raw {
            let (positions, image_bytes, sealed_bytes, generation, snapshot) = numbers;
            let (nonce, wrapped, tokens, used) = wrap;
            let decoded = (|| {
                Some(Row {
                    entry: unsigned(entry)?,
                    file,
                    scope: scope_of(kind, unsigned(tenant)?, unsigned(context)?)?,
                    root: root.try_into().ok()?,
                    key: chain.try_into().ok()?,
                    pins: pins.try_into().ok()?,
                    positions: unsigned(positions)?,
                    image_bytes: unsigned(image_bytes)?,
                    sealed_bytes: unsigned(sealed_bytes)?,
                    generation: unsigned(generation)?,
                    snapshot: match snapshot {
                        0 => false,
                        1 => true,
                        _ => return None,
                    },
                    nonce,
                    wrapped,
                    tokens,
                    used: unsigned(used)?,
                })
            })();
            match decoded {
                Some(row) => out.push(row),
                // A row no build of this schema writes: dropped; its file is then one no row
                // names, which the tier sweeps.
                None => undecodable.push(entry),
            }
        }
        for entry in undecodable {
            self.connection
                .execute("DELETE FROM entries WHERE entry = ?1", [entry])?;
        }
        Ok(out)
    }

    /// The master key, for wrapping and unwrapping.
    pub(crate) const fn master(&self) -> &MasterKey {
        &self.master
    }

    /// **Records `row`**, in one transaction, durable on return (`synchronous = FULL`).
    pub(crate) fn insert(&self, row: &Row) -> Result<(), String> {
        let (kind, tenant, context) = scope_words(row.scope);
        self.connection
            .execute(
                "INSERT INTO entries (entry, file, scope_kind, scope_tenant, scope_context, root,
                     chain, pins, positions, image_bytes, sealed_bytes, generation, snapshot,
                     nonce, wrapped, tokens, used)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17)",
                params![
                    signed(row.entry),
                    row.file,
                    kind,
                    signed(tenant),
                    signed(context),
                    row.root.to_vec(),
                    row.key.to_vec(),
                    row.pins.to_vec(),
                    signed(row.positions),
                    signed(row.image_bytes),
                    signed(row.sealed_bytes),
                    signed(row.generation),
                    i64::from(row.snapshot),
                    row.nonce,
                    row.wrapped,
                    row.tokens,
                    signed(row.used),
                ],
            )
            .map(|_| ())
            .map_err(|error| error.to_string())
    }

    /// **Deletes `file`'s row** — its wrapped key with it — durable on return. A row that is not
    /// there is not an error.
    pub(crate) fn delete(&self, file: &str) -> Result<(), String> {
        self.connection
            .execute("DELETE FROM entries WHERE file = ?1", [file])
            .map(|_| ())
            .map_err(|error| error.to_string())
    }

    /// **Records when each of `files` was last used**, in one transaction: the order the next
    /// start evicts in.
    pub(crate) fn touch(&self, files: &[(String, u64)]) -> Result<(), String> {
        let transaction = self
            .connection
            .unchecked_transaction()
            .map_err(|error| error.to_string())?;
        for (file, used) in files {
            transaction
                .execute(
                    "UPDATE entries SET used = ?1 WHERE file = ?2",
                    params![signed(*used), file],
                )
                .map_err(|error| error.to_string())?;
        }
        transaction.commit().map_err(|error| error.to_string())
    }

    /// **Folds the WAL back into the database**, so what an erase deleted leaves the WAL too (as far
    /// as the filesystem lets it). Best effort.
    pub(crate) fn checkpoint(&self) {
        let _folded = self
            .connection
            .execute_batch("PRAGMA wal_checkpoint(TRUNCATE);");
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]
mod tests {
    use super::*;

    fn directory(name: &str) -> PathBuf {
        let path = std::env::temp_dir().join(format!(
            "tenta-prefix-persist-{name}-{}-{}",
            std::process::id(),
            crate::prefix_seal::next_writer()
        ));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        path
    }

    fn row(entry: u64) -> Row {
        Row {
            entry,
            file: format!("prefix-0000000000000001-{entry:016x}"),
            scope: PrefixScope::Tenant { tenant: 7 },
            root: [1; 32],
            key: [2; 32],
            pins: [3; 32],
            positions: 512,
            image_bytes: 4096,
            sealed_bytes: 4132,
            generation: 1,
            snapshot: true,
            nonce: vec![4; 12],
            wrapped: vec![5; 48],
            tokens: vec![6; 2064],
            used: entry * 10,
        }
    }

    /// **A key file is read only when it is the owner's alone, holds a key, and does not sit in the
    /// cache directory**; the default one is created `0600` with a key that is not all zeroes.
    ///
    /// **Mutation.** Drop the permission test, or the inside-the-cache test: a row moves.
    #[cfg(unix)]
    #[test]
    fn a_master_key_file_is_the_owners_alone_and_lives_apart_from_the_cache() {
        use std::os::unix::fs::PermissionsExt;
        let home = directory("key");
        let cache = home.join("cache");
        std::fs::create_dir_all(&cache).unwrap();
        let created = home.join("state/tenta/prefix-cache.key");
        let first = MasterKey::load(&MasterKeySource::Created(created.clone()), &cache).unwrap();
        let mode = std::fs::metadata(&created).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);
        assert_eq!(std::fs::read(&created).unwrap().len(), 32);
        // The same file again is the same key.
        let again = MasterKey::load(&MasterKeySource::Supplied(created.clone()), &cache).unwrap();
        assert_eq!(first.id, again.id);
        // Readable by the group: refused.
        std::fs::set_permissions(&created, std::fs::Permissions::from_mode(0o640)).unwrap();
        assert!(MasterKey::load(&MasterKeySource::Supplied(created.clone()), &cache).is_err());
        std::fs::set_permissions(&created, std::fs::Permissions::from_mode(0o600)).unwrap();
        // Inside the cache directory: refused, created or supplied.
        let beside = cache.join("master.key");
        assert!(MasterKey::load(&MasterKeySource::Created(beside.clone()), &cache).is_err());
        assert!(
            !beside.exists(),
            "nothing was created beside the ciphertext"
        );
        // 64 hex digits and a newline, and a supplied file that does not exist.
        let hex = home.join("hex.key");
        std::fs::write(&hex, format!("{}\n", "ab".repeat(32))).unwrap();
        std::fs::set_permissions(&hex, std::fs::Permissions::from_mode(0o600)).unwrap();
        assert!(MasterKey::load(&MasterKeySource::Supplied(hex.clone()), &cache).is_ok());
        std::fs::write(&hex, "00".repeat(32)).unwrap();
        assert!(
            MasterKey::load(&MasterKeySource::Supplied(hex), &cache).is_err(),
            "all zero"
        );
        assert!(MasterKey::load(&MasterKeySource::Supplied(home.join("absent")), &cache).is_err());
        let _ = std::fs::remove_dir_all(&home);
    }

    /// **A wrapped key opens only under its master key and its row's every bound field**; the
    /// wrapped bytes are not the key.
    ///
    /// **Mutation.** Leave a field out of `Row::bound`: that field's row moves.
    #[test]
    fn a_wrapped_key_opens_only_under_its_master_and_its_own_row() {
        let master = MasterKey::from_bytes(&[9; 32]).unwrap();
        let other = MasterKey::from_bytes(&[8; 32]).unwrap();
        let entry_key = [0x5A; 32];
        let base = row(3);
        let (nonce, wrapped) = master
            .wrap(&entry_key, &base.bound(), crate::prefix_seal::os_entropy)
            .unwrap();
        assert!(!wrapped.windows(8).any(|window| window == &entry_key[..8]));
        assert_eq!(
            master
                .unwrap_key(&nonce, &wrapped, &base.bound())
                .as_deref(),
            Some(&entry_key)
        );
        assert!(other.unwrap_key(&nonce, &wrapped, &base.bound()).is_none());
        let variants: Vec<(&str, Row)> = vec![
            (
                "entry",
                Row {
                    entry: 4,
                    ..base.clone()
                },
            ),
            (
                "file",
                Row {
                    file: "prefix-0000000000000002-0000000000000003".into(),
                    ..base.clone()
                },
            ),
            (
                "scope",
                Row {
                    scope: PrefixScope::Tenant { tenant: 8 },
                    ..base.clone()
                },
            ),
            (
                "root",
                Row {
                    root: [0; 32],
                    ..base.clone()
                },
            ),
            (
                "chain key",
                Row {
                    key: [0; 32],
                    ..base.clone()
                },
            ),
            (
                "pins",
                Row {
                    pins: [0; 32],
                    ..base.clone()
                },
            ),
            (
                "positions",
                Row {
                    positions: 528,
                    ..base.clone()
                },
            ),
            (
                "image bytes",
                Row {
                    image_bytes: 4097,
                    ..base.clone()
                },
            ),
            (
                "sealed bytes",
                Row {
                    sealed_bytes: 4133,
                    ..base.clone()
                },
            ),
            (
                "generation",
                Row {
                    generation: 2,
                    ..base.clone()
                },
            ),
            (
                "snapshot",
                Row {
                    snapshot: false,
                    ..base.clone()
                },
            ),
            (
                "tokens",
                Row {
                    tokens: vec![7; 2064],
                    ..base.clone()
                },
            ),
        ];
        for (field, variant) in variants {
            assert!(
                master
                    .unwrap_key(&nonce, &wrapped, &variant.bound())
                    .is_none(),
                "a row with another {field} unwrapped the key"
            );
        }
        // `used` is not bound: the order of eviction may move.
        let later = Row {
            used: 999,
            ..base.clone()
        };
        assert!(
            master
                .unwrap_key(&nonce, &wrapped, &later.bound())
                .is_some()
        );
    }

    /// **Tokens come back only under their entry's key and their own file, chain key and
    /// positions.**
    #[test]
    fn sealed_tokens_open_only_where_they_were_sealed() {
        let key = [0x33; 32];
        let tokens: Vec<u32> = (0..512).collect();
        let bound = Row::tokens_bound("prefix-a", &[1; 32], 512);
        let sealed = seal_tokens(&key, &tokens, &bound).unwrap();
        assert_eq!(sealed.len(), 512 * 4 + 16);
        assert_eq!(open_tokens(&key, &sealed, &bound), Some(tokens));
        assert!(open_tokens(&[0x34; 32], &sealed, &bound).is_none());
        assert!(
            open_tokens(&key, &sealed, &Row::tokens_bound("prefix-b", &[1; 32], 512)).is_none()
        );
        let mut flipped = sealed.clone();
        flipped[10] ^= 1;
        assert!(open_tokens(&key, &flipped, &bound).is_none());
    }

    /// **Rows survive a reopen; a database that is not one, or one of another master key, comes
    /// back empty.**
    ///
    /// **Mutation.** Skip the master comparison: the other-master reopen answers the rows.
    #[test]
    fn the_manifest_keeps_its_rows_and_recreates_what_it_cannot_trust() {
        let home = directory("manifest");
        let master = || MasterKey::from_bytes(&[9; 32]).unwrap();
        {
            let (manifest, rows, opened) = Manifest::open(&home, master()).unwrap();
            assert!(rows.is_empty());
            assert_eq!(opened, Opened::default());
            manifest.insert(&row(1)).unwrap();
            manifest.insert(&row(2)).unwrap();
            manifest.touch(&[(row(1).file, 50)]).unwrap();
            manifest.delete(&row(2).file).unwrap();
            manifest.insert(&row(3)).unwrap();
        }
        let (_, rows, opened) = Manifest::open(&home, master()).unwrap();
        assert_eq!(opened, Opened::default());
        assert_eq!(rows.len(), 2);
        // Ordered by use: 3 (30) before 1 (50).
        assert_eq!(rows[0], row(3));
        assert_eq!(rows[1], Row { used: 50, ..row(1) });
        // Another master key: no row is kept.
        let (_, rows, opened) =
            Manifest::open(&home, MasterKey::from_bytes(&[8; 32]).unwrap()).unwrap();
        assert!(rows.is_empty() && opened.other_master && !opened.recreated);
        // A file that is not a database: recreated empty.
        drop(rows);
        for file in database_files(&home) {
            let _ = std::fs::remove_file(file);
        }
        std::fs::write(home.join(MANIFEST_NAME), vec![0x42; 8192]).unwrap();
        let (manifest, rows, opened) = Manifest::open(&home, master()).unwrap();
        assert!(rows.is_empty() && opened.recreated);
        manifest.insert(&row(1)).unwrap();
        let _ = std::fs::remove_dir_all(&home);
    }

    /// **The directory a model persists in is a digest of its name**: the same name, the same
    /// directory; any other name, another.
    #[test]
    fn each_served_name_has_a_directory_of_its_own() {
        let cache = Path::new("/cache");
        assert_eq!(
            model_directory(cache, "default"),
            model_directory(cache, "default")
        );
        assert_ne!(
            model_directory(cache, "default"),
            model_directory(cache, "chat")
        );
        assert!(
            model_directory(cache, "../../etc")
                .strip_prefix(cache)
                .is_ok_and(|rest| rest.components().count() == 1)
        );
    }
}
