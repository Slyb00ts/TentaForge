// =============================================================================
// File: journal.rs
// Description: Where a consumption is written so that reopening the store shows it.
// Example: OperationStore::journaled(kind, Box::new(FileConsumptionJournal::at(path)))?
// =============================================================================

//! An atomicity claim about a store that only ever existed in memory is not a claim about anything.
//! Chapter 33 requires that consuming the token and writing the intent are one local transaction,
//! and the only way to see whether they were is to look at the store **after** the process that was
//! writing has gone away.
//!
//! So the consumption ledger is a trait with a durable reference implementation. The owning stores
//! chapter 33 names — the binding registry, the submission journal, the preparation registry, the
//! `StepCommitStore` and the control plane's ownership store — each have their own durable medium
//! and implement [`ConsumptionJournal`] over it. [`FileConsumptionJournal`] is this crate's own,
//! append-only and `fsync`ed per record, and it is what makes `consume_and_intent_are_atomic` a
//! statement about a store reopened from disk rather than about a cloned map.
//!
//! ## What the reference journal is and is not
//!
//! It is a correctness proof of the contract, not a production write-ahead log: one line per
//! record, `sync_all` per append, no compaction, no checksum beyond the parse, and it re-derives a
//! slot generation by counting from [`SlotGeneration::initial`] because `tenta-executor` offers no
//! constructor from a raw number — which bounds a generation it can read back. A journal record it
//! cannot read back exactly is a refusal, never a partially reconstructed intent.
//!
//! ## The torn tail
//!
//! An append is `write_all` followed by `sync_all`, so a process that dies inside the append leaves
//! a **prefix** of the last line on the medium: a fragment with no terminating newline. That is the
//! ordinary outcome of a crash during an append, not damage, and refusing the whole journal for it
//! would make the store unopenable — so recovery would be impossible for every record that *was*
//! completed. A trailing fragment with no newline is therefore dropped, and only records the writer
//! finished are read back. Nothing else is relaxed: a newline-terminated line that does not decode
//! is still a refusal for the whole journal, because that is damage rather than a torn append.
//!
//! Which is a claim about a **prefix**, and only about a prefix. A newline-terminated line that
//! does not decode is refused, and so is a blank one: the writers here emit one non-empty line
//! ending in exactly one newline, so anything else between two newlines is damage rather than a
//! torn append. `every_torn_prefix_of_a_record_is_dropped_and_every_terminated_one_refuses` walks
//! every prefix length of a real record, both ways, for both ledgers.
//!
//! ## Two ledgers, one key space
//!
//! The consumption ledger is keyed by `WorkAdmissionId`, and that identity is minted by
//! [`crate::authority::AuthorizationStateMachine`]. A durable ledger keyed by a counter that is
//! rebuilt from zero on restart refuses the first legitimate consumptions after a crash — including
//! the `Recovery` operation that is supposed to clean up after it. So the issuing side has a
//! durable ledger too: [`AuthorityLedger`], written at the same linearization point chapter 33
//! calls an atomic write. It holds the revocations and the policy publications as well, because
//! those are minted here too and nothing upstream of this crate can be asked for them again.

use crate::admission::{AdmissionSubject, AuthorizationLogIndex, WorkAdmissionId};
use crate::authority::IssuedAdmission;
use crate::context::PolicyVersion;
use crate::error::{SecurityRefusal, SecurityResult};
use crate::operation::AuthorizedOperationKind;
use crate::store::{BackendAttribution, OperationIntent};
use sha2::Digest;
use std::fmt;
use std::fs::File;
use std::fs::OpenOptions;
use std::io::{Read, Seek, SeekFrom, Write};
#[cfg(target_os = "linux")]
use std::os::fd::AsRawFd;
#[cfg(unix)]
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
#[cfg(windows)]
use std::os::windows::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use tenta_core_types::{
    AuthorityDomainId, ContentHash, RequestId, RevocationEpoch, SchemaId, SecureTimestamp,
    SecurityContextId, TenantId,
};
use tenta_executor::identity::{BackendIncarnationId, OperationAttemptId};
use tenta_executor::recovery::{BackendOperationKind, OperationIdempotencyKey};
use tenta_executor::slot::{RequestSlotId, SlotGeneration};

/// The last field of every record on every medium here.
///
/// It exists for one case, and the case is not hypothetical. Truncating a record whose final field
/// is a bare number — an issuance's token expiry, a publication's linearization index — leaves a
/// line that still has the right shape and still parses, to a *different* value: `... 1700000000`
/// cut short is `... 17`, a token that expires eighty years early or an index in the wrong place in
/// the order. Only a trailing newline can make such a line reachable, and this writer's newline is
/// the last byte it writes, so a torn append cannot produce one — but a torn fragment followed by a
/// later successful append can, and so can a damaged medium. With a terminator after the last real
/// field, every truncation loses either the terminator or the field count, and both are refusals.
const END_OF_RECORD: &str = ".";

/// Refuses a record that does not end where the writer ended it.
fn check_terminator(line: &str, terminator: &str) -> SecurityResult<()> {
    if terminator == END_OF_RECORD {
        return Ok(());
    }
    Err(unreadable(format!(
        "`{line}` does not end in a record terminator, so it is a fragment rather than a record"
    )))
}

/// The highest slot generation the reference journal reconstructs. Beyond it the record is refused
/// rather than reconstructed by a loop nobody would want to wait for.
const GENERATION_CEILING: u64 = 1 << 20;

/// One consumption, as it is written down.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConsumptionRecord {
    admission: u64,
    intent: OperationIntent,
}

impl ConsumptionRecord {
    #[must_use]
    pub const fn new(admission: u64, intent: OperationIntent) -> Self {
        Self { admission, intent }
    }

    #[must_use]
    pub const fn admission(&self) -> u64 {
        self.admission
    }

    #[must_use]
    pub const fn intent(&self) -> &OperationIntent {
        &self.intent
    }

    #[must_use]
    pub fn into_parts(self) -> (u64, OperationIntent) {
        (self.admission, self.intent)
    }
}

/// Where the store that owns an operation writes the consumption of its token.
///
/// [`Self::append`] must not return until the record would survive the loss of the process. That
/// is the whole contract: everything the store does after a successful append is an optimisation of
/// what a reopen would rebuild anyway.
pub trait ConsumptionJournal: fmt::Debug + Send {
    /// Appends one consumption durably.
    fn append(&mut self, record: &ConsumptionRecord) -> SecurityResult<()>;

    /// Everything the journal holds, in the order it was written.
    fn read(&self) -> SecurityResult<Vec<ConsumptionRecord>>;
}

/// An append-only file, one line per consumption, `fsync`ed before the append returns.
#[derive(Clone, Debug)]
pub struct FileConsumptionJournal {
    path: PathBuf,
}

impl FileConsumptionJournal {
    #[must_use]
    pub fn at(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }
}

fn unreadable(detail: impl Into<String>) -> SecurityRefusal {
    SecurityRefusal::JournalUnreadable {
        detail: detail.into(),
    }
}

impl ConsumptionJournal for FileConsumptionJournal {
    fn append(&mut self, record: &ConsumptionRecord) -> SecurityResult<()> {
        append_line(&self.path, &encode(record))
    }

    fn read(&self) -> SecurityResult<Vec<ConsumptionRecord>> {
        let text = read_medium(&self.path)?;
        complete_lines(&text).map(decode).collect()
    }
}

/// One publication of authority this machine made, as it was written down.
///
/// A revocation and a policy publication are the two things `AuthorizationStateMachine` **mints**
/// rather than receives. Chapter 33 makes a revocation a linearization point of the same machine as
/// an admission, so it carries the index it took in the one order; a policy publication is not an
/// event of that order and carries none.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PublishedAuthority {
    context: SecurityContextId,
    published_policy: PolicyVersion,
    published_epoch: RevocationEpoch,
    index: Option<AuthorizationLogIndex>,
}

impl PublishedAuthority {
    #[must_use]
    pub const fn new(
        context: SecurityContextId,
        published_policy: PolicyVersion,
        published_epoch: RevocationEpoch,
        index: Option<AuthorizationLogIndex>,
    ) -> Self {
        Self {
            context,
            published_policy,
            published_epoch,
            index,
        }
    }

    #[must_use]
    pub const fn context(&self) -> SecurityContextId {
        self.context
    }

    #[must_use]
    pub const fn published_policy(&self) -> PolicyVersion {
        self.published_policy
    }

    #[must_use]
    pub const fn published_epoch(&self) -> RevocationEpoch {
        self.published_epoch
    }

    /// Where the publication landed in the one order, for a revocation; nothing for a policy
    /// publication, which chapter 33 does not make an event of that order.
    #[must_use]
    pub const fn index(&self) -> Option<AuthorizationLogIndex> {
        self.index
    }
}

/// One event of the authorization state machine's single order.
///
/// Both variants live in one medium, in the order they happened, because chapter 33's rule is that
/// admission and revocation are events of the **same** machine. Two media would be two orders, and
/// the comparison "before the revocation" would stop being a comparison of two numbers.
#[derive(Clone, Debug, PartialEq, Eq)]
#[allow(clippy::large_enum_variant)]
#[non_exhaustive]
pub enum AuthorityRecord {
    /// A token was issued.
    Admission(IssuedAdmission),
    /// A revocation epoch or a policy version was published.
    Publication(PublishedAuthority),
}

/// Where the authorization state machine writes what it mints.
///
/// Chapter 33 calls the linearization point of an admission an atomic write. This is that write on
/// a medium, and it exists for two reasons the in-memory record cannot serve.
///
/// The identity an admission mints is the key of the **durable** consumption ledger. A machine
/// rebuilt from nothing after a crash would hand out identities the consumption ledger already
/// holds, and every one of them would be refused as already consumed — starting with the recovery
/// the crash made necessary.
///
/// And the published revocation epoch is minted here too. This crate has no upstream policy source
/// to re-read it from, so a machine that forgot it would let a context be reopened at the epoch it
/// held **before** the revocation — which un-revokes a revoked credential. That is what
/// `a_revocation_is_not_undone_by_a_restart` reproduces.
pub trait AuthorityLedger: fmt::Debug + Send {
    /// Acquires the OS-backed exclusive writer lease for this ledger namespace.
    fn acquire_exclusive(&mut self) -> SecurityResult<()>;
    /// Records one event durably. It must not return until the record would survive the loss of
    /// the process.
    fn append(&mut self, record: &AuthorityRecord) -> SecurityResult<()>;

    /// Everything the ledger holds, in the order it was written.
    fn read(&self) -> SecurityResult<Vec<AuthorityRecord>>;

    /// Reads the immutable installation header, if this medium has one.
    fn read_header(&mut self) -> SecurityResult<Option<AuthorityLedgerHeader>>;

    /// Installs the immutable installation header before any issuance.
    fn install_header(&mut self, header: &AuthorityLedgerHeader) -> SecurityResult<()>;
}

/// The immutable origin that authenticates every record in one authority ledger.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AuthorityLedgerHeader {
    domain_id: AuthorityDomainId,
    installation_identity: [u8; 32],
}

impl AuthorityLedgerHeader {
    #[must_use]
    pub(crate) const fn new(domain_id: AuthorityDomainId, installation_identity: [u8; 32]) -> Self {
        Self {
            domain_id,
            installation_identity,
        }
    }

    #[must_use]
    pub const fn domain_id(&self) -> &AuthorityDomainId {
        &self.domain_id
    }

    #[must_use]
    pub const fn installation_identity(&self) -> &[u8; 32] {
        &self.installation_identity
    }
}

/// An append-only file, one line per event, `fsync`ed before the append returns.
#[derive(Debug)]
pub struct FileAuthorityLedger {
    path: PathBuf,
    name: Option<std::ffi::OsString>,
    directory: Option<File>,
    /// The canonical path the directory was opened by. Where the platform has no descriptor-relative
    /// namespace (`/proc/self/fd`, Linux), children are named through it.
    directory_path: PathBuf,
    lock: Option<File>,
    header: Option<File>,
}

impl FileAuthorityLedger {
    #[must_use]
    pub fn at(path: impl Into<PathBuf>) -> Self {
        let path = path.into();
        let name = path.file_name().map(std::ffi::OsStr::to_owned);
        Self {
            path,
            name,
            directory: None,
            directory_path: PathBuf::new(),
            lock: None,
            header: None,
        }
    }

    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for FileAuthorityLedger {
    /// Unlocks before the file closes. The lock belongs to the open file, not to this descriptor of it: a child process
    /// another thread is starting holds a copy of every descriptor until it runs its program, and a close alone leaves the
    /// ledger owned until then. Nothing is left to write here: every append and the header are flushed before their call
    /// returns.
    fn drop(&mut self) {
        if let Some(lock) = &self.lock {
            let _ = fs2::FileExt::unlock(lock);
        }
    }
}

impl AuthorityLedger for FileAuthorityLedger {
    fn acquire_exclusive(&mut self) -> SecurityResult<()> {
        if self.lock.is_some() {
            return Ok(());
        }
        let parent = self.path.parent().unwrap_or_else(|| Path::new("."));
        let parent = if parent.as_os_str().is_empty() {
            Path::new(".")
        } else {
            parent
        };
        let name = self
            .name
            .as_deref()
            .ok_or_else(|| unreadable("authority ledger path has no filename"))?;
        let parent = std::fs::canonicalize(parent).map_err(|error| {
            unreadable(format!(
                "{} parent could not be resolved: {error}",
                displayed(parent)
            ))
        })?;
        let directory = OpenOptions::new()
            .read(true)
            .open(&parent)
            .map_err(|error| {
                unreadable(format!(
                    "{} could not be opened: {error}",
                    displayed(&parent)
                ))
            })?;
        if !directory
            .metadata()
            .map_err(|error| {
                unreadable(format!(
                    "{} could not be inspected: {error}",
                    displayed(&parent)
                ))
            })?
            .is_dir()
        {
            return Err(unreadable("authority ledger parent is not a directory"));
        }
        let stable_path = descriptor_child(&directory, &parent, name);
        let file = match OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .custom_flags(O_NOFOLLOW)
            .open(&stable_path)
        {
            Ok(file) => file,
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => OpenOptions::new()
                .read(true)
                .write(true)
                .custom_flags(O_NOFOLLOW)
                .open(&stable_path)
                .map_err(|open_error| {
                    unreadable(format!(
                        "{} could not be opened: {open_error}",
                        displayed(&self.path)
                    ))
                })?,
            Err(error) => {
                return Err(unreadable(format!(
                    "{} could not be created: {error}",
                    displayed(&self.path)
                )));
            }
        };
        validate_regular_single_link(&file, "authority ledger")?;
        fs2::FileExt::try_lock_exclusive(&file)
            .map_err(|error| unreadable(format!("authority ledger is already owned: {error}")))?;
        self.directory = Some(directory);
        self.directory_path = parent;
        self.lock = Some(file);
        Ok(())
    }

    fn append(&mut self, record: &AuthorityRecord) -> SecurityResult<()> {
        let line = encode_authority(record);
        let lock = self.lock.as_ref().ok_or_else(|| {
            unreadable("the authority ledger must be exclusively acquired before writing")
        })?;
        self.validate_namespace()?;
        let mut file = lock.try_clone().map_err(|error| {
            unreadable(format!("the authority ledger could not be cloned: {error}"))
        })?;
        file.seek(SeekFrom::End(0))
            .map_err(|error| unreadable(format!("the authority ledger could not seek: {error}")))?;
        file.write_all(line.as_bytes()).map_err(|error| {
            unreadable(format!(
                "the authority record could not be written: {error}"
            ))
        })?;
        file.sync_all().map_err(|error| {
            unreadable(format!(
                "the authority record could not be flushed: {error}"
            ))
        })
    }

    fn read(&self) -> SecurityResult<Vec<AuthorityRecord>> {
        let lock = self.lock.as_ref().ok_or_else(|| {
            unreadable("the authority ledger must be exclusively acquired before reading")
        })?;
        self.validate_namespace()?;
        let mut file = lock.try_clone().map_err(|error| {
            unreadable(format!("the authority ledger could not be cloned: {error}"))
        })?;
        file.seek(SeekFrom::Start(0))
            .map_err(|error| unreadable(format!("the authority ledger could not seek: {error}")))?;
        let mut text = String::new();
        file.read_to_string(&mut text).map_err(|error| {
            unreadable(format!("the authority ledger could not be read: {error}"))
        })?;
        complete_lines(&text).map(decode_authority).collect()
    }

    fn read_header(&mut self) -> SecurityResult<Option<AuthorityLedgerHeader>> {
        self.validate_namespace()?;
        let directory = self.directory.as_ref().ok_or_else(|| {
            unreadable("the authority ledger must be exclusively acquired before reading")
        })?;
        let name = self
            .name
            .as_deref()
            .ok_or_else(|| unreadable("authority ledger path has no filename"))?;
        let path = descriptor_child(directory, &self.directory_path, &header_name(name));
        if self.header.is_none() {
            self.header = match OpenOptions::new()
                .read(true)
                .custom_flags(O_NOFOLLOW)
                .open(&path)
            {
                Ok(file) => {
                    validate_regular_single_link(&file, "authority header")?;
                    Some(file)
                }
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
                Err(error) => {
                    return Err(unreadable(format!(
                        "{} could not be read: {error}",
                        displayed(&path)
                    )));
                }
            };
        }
        match self.header.as_ref() {
            Some(file) => {
                validate_path_identity(file, &path, "authority header")?;
                let mut file = file.try_clone().map_err(|error| {
                    unreadable(format!("{} could not be cloned: {error}", displayed(&path)))
                })?;
                file.seek(SeekFrom::Start(0)).map_err(|error| {
                    unreadable(format!("{} could not seek: {error}", displayed(&path)))
                })?;
                let mut text = String::new();
                file.read_to_string(&mut text).map_err(|error| {
                    unreadable(format!("{} could not be read: {error}", displayed(&path)))
                })?;
                decode_header(text.trim()).map(Some)
            }
            None => Ok(None),
        }
    }

    fn install_header(&mut self, header: &AuthorityLedgerHeader) -> SecurityResult<()> {
        self.validate_namespace()?;
        let directory = self.directory.as_ref().ok_or_else(|| {
            unreadable("the authority ledger must be exclusively acquired before writing")
        })?;
        let name = self
            .name
            .as_deref()
            .ok_or_else(|| unreadable("authority ledger path has no filename"))?;
        let path = descriptor_child(directory, &self.directory_path, &header_name(name));
        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .custom_flags(O_NOFOLLOW)
            .open(&path)
            .map_err(|error| {
                unreadable(format!(
                    "{} could not be installed: {error}",
                    displayed(&path)
                ))
            })?;
        file.write_all(encode_header(header).as_bytes())
            .map_err(|error| {
                unreadable(format!(
                    "the authority header could not be written: {error}"
                ))
            })?;
        file.write_all(b"\n").map_err(|error| {
            unreadable(format!(
                "the authority header terminator could not be written: {error}"
            ))
        })?;
        file.sync_all().map_err(|error| {
            unreadable(format!(
                "the authority header could not be flushed: {error}"
            ))
        })?;
        self.header = Some(file);
        directory.sync_all().map_err(|error| {
            unreadable(format!(
                "the authority header directory could not be flushed: {error}"
            ))
        })
    }
}

impl FileAuthorityLedger {
    fn validate_namespace(&self) -> SecurityResult<()> {
        let lock = self
            .lock
            .as_ref()
            .ok_or_else(|| unreadable("the authority ledger must be exclusively acquired first"))?;
        let directory = self
            .directory
            .as_ref()
            .ok_or_else(|| unreadable("the authority ledger namespace is unavailable"))?;
        validate_regular_single_link(lock, "authority ledger")?;
        let name = self
            .name
            .as_deref()
            .ok_or_else(|| unreadable("authority ledger path has no filename"))?;
        let path = descriptor_child(directory, &self.directory_path, name);
        validate_path_identity(lock, &path, "authority ledger")?;
        if let Some(header) = self.header.as_ref() {
            let path = descriptor_child(directory, &self.directory_path, &header_name(name));
            validate_path_identity(header, &path, "authority header")?;
        }
        Ok(())
    }
}

fn encode_header(header: &AuthorityLedgerHeader) -> String {
    format!(
        "authority-header-v1 {} {}",
        encode_hash(header.domain_id().as_content_hash()),
        hex_bytes(header.installation_identity())
    )
}

fn decode_header(line: &str) -> SecurityResult<AuthorityLedgerHeader> {
    let fields: Vec<&str> = line.split(' ').collect();
    let [kind, domain, identity] = fields.as_slice() else {
        return Err(unreadable("authority header has the wrong field count"));
    };
    if *kind != "authority-header-v1" {
        return Err(unreadable("authority header has an unknown schema"));
    }
    let domain = AuthorityDomainId::new(decode_hash(domain)?)?;
    if identity.len() != 64 {
        return Err(unreadable(
            "authority installation identity is not thirty-two bytes",
        ));
    }
    if !identity.is_ascii() {
        return Err(unreadable(
            "authority installation identity is not hexadecimal",
        ));
    }
    let mut bytes = [0_u8; 32];
    for (index, byte) in bytes.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&identity[index * 2..index * 2 + 2], 16)
            .map_err(|_| unreadable("authority installation identity is not hexadecimal"))?;
    }
    if bytes.iter().all(|byte| *byte == 0) {
        return Err(unreadable("authority installation identity is zero"));
    }
    let schema = SchemaId::new(
        AuthorityDomainId::SCHEMA_NAME,
        AuthorityDomainId::SCHEMA_VERSION,
    )?;
    let mut hasher = sha2::Sha256::new();
    hasher.update(schema.canonical_prefix());
    hasher.update(bytes);
    let expected = AuthorityDomainId::new(ContentHash::new(schema, hasher.finalize().into()))?;
    if domain != expected {
        return Err(unreadable(
            "authority header domain does not match its installation identity",
        ));
    }
    Ok(AuthorityLedgerHeader::new(domain, bytes))
}

fn hex_bytes(bytes: &[u8; 32]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

// Linux's descriptor-relative namespace is required for the stable /proc/self/fd paths below.
#[cfg(target_os = "linux")]
const O_NOFOLLOW: i32 = 0x20000;
// Darwin's `<sys/fcntl.h>` value. The `/proc/self/fd` namespace below does not exist there, so a
// journal opened on macOS is refused at run time; the constant lets the crate compile.
#[cfg(any(target_os = "macos", target_os = "ios"))]
const O_NOFOLLOW: i32 = 0x0100;
// Windows: `FILE_FLAG_OPEN_REPARSE_POINT` opens a link itself instead of following it.
#[cfg(windows)]
const O_NOFOLLOW: u32 = 0x0020_0000;

#[cfg(target_os = "linux")]
fn descriptor_child(directory: &File, _directory_path: &Path, name: &std::ffi::OsStr) -> PathBuf {
    PathBuf::from(format!("/proc/self/fd/{}", directory.as_raw_fd())).join(name)
}

/// Darwin has no descriptor-relative namespace: the child is named through the directory's
/// canonical path, resolved when the ledger was acquired. The namespace checks
/// (`validate_namespace`, `validate_path_identity`) still compare the opened files with what that
/// path names now, so a replaced namespace is refused as on Linux.
#[cfg(all(unix, not(target_os = "linux")))]
fn descriptor_child(_directory: &File, directory_path: &Path, name: &std::ffi::OsStr) -> PathBuf {
    directory_path.join(name)
}

/// Windows names the child through the directory path, as Darwin does.
#[cfg(windows)]
fn descriptor_child(_directory: &File, directory_path: &Path, name: &std::ffi::OsStr) -> PathBuf {
    directory_path.join(name)
}

fn header_name(name: &std::ffi::OsStr) -> std::ffi::OsString {
    let mut header = name.to_owned();
    header.push(".authority-header");
    header
}

fn validate_regular_single_link(file: &File, label: &str) -> SecurityResult<()> {
    let metadata = file
        .metadata()
        .map_err(|error| unreadable(format!("{label} could not be inspected: {error}")))?;
    if !metadata.is_file() {
        return Err(unreadable(format!("{label} is not a regular file")));
    }
    #[cfg(unix)]
    if metadata.nlink() != 1 {
        return Err(unreadable(format!("{label} must have exactly one link")));
    }
    // std exposes no link count on Windows without `unsafe`, which this crate forbids: refuse.
    #[cfg(windows)]
    return Err(unreadable(format!(
        "{label}: a single-link check is not available on Windows, so the ledger is refused"
    )));
    #[cfg(unix)]
    Ok(())
}

fn validate_path_identity(file: &File, path: &Path, label: &str) -> SecurityResult<()> {
    let current = OpenOptions::new()
        .read(true)
        .custom_flags(O_NOFOLLOW)
        .open(path)
        .map_err(|error| unreadable(format!("{label} namespace changed: {error}")))?;
    validate_regular_single_link(&current, label)?;
    let expected = file
        .metadata()
        .map_err(|error| unreadable(format!("{label} could not be inspected: {error}")))?;
    let found = current
        .metadata()
        .map_err(|error| unreadable(format!("{label} could not be inspected: {error}")))?;
    // Windows refused the ledger at `validate_regular_single_link`, which this follows.
    #[cfg(unix)]
    if (expected.dev(), expected.ino()) != (found.dev(), found.ino()) {
        return Err(unreadable(format!("{label} namespace changed")));
    }
    #[cfg(windows)]
    let _ = (&expected, &found);
    Ok(())
}

/// One event as one line. The first field says which kind, and there is no default kind.
fn encode_authority(record: &AuthorityRecord) -> String {
    match record {
        AuthorityRecord::Admission(issued) => encode_issued(issued),
        AuthorityRecord::Publication(published) => format!(
            "p1 {} {} {} {} {END_OF_RECORD}\n",
            published.context().get(),
            published.published_policy().get(),
            published.published_epoch().get(),
            published
                .index()
                .map_or_else(|| "-".to_owned(), |index| index.get().to_string()),
        ),
    }
}

fn decode_authority(line: &str) -> SecurityResult<AuthorityRecord> {
    match line.split(' ').next() {
        Some("v3") => decode_issued(line).map(AuthorityRecord::Admission),
        Some("p1") => decode_published(line).map(AuthorityRecord::Publication),
        _ => Err(unreadable(format!(
            "`{line}` is not a record kind this build reads"
        ))),
    }
}

fn decode_published(line: &str) -> SecurityResult<PublishedAuthority> {
    let fields: Vec<&str> = line.split(' ').collect();
    let [_kind, context, policy, epoch, index, terminator] = fields.as_slice() else {
        return Err(unreadable(format!("`{line}` is not a publication record")));
    };
    check_terminator(line, terminator)?;
    let index = if *index == "-" {
        None
    } else {
        Some(AuthorizationLogIndex::at(number(
            Some(index),
            "linearization index",
        )?))
    };
    Ok(PublishedAuthority::new(
        SecurityContextId::new(number(Some(context), "security context")?)?,
        PolicyVersion::new(number(Some(policy), "policy version")?),
        RevocationEpoch::new(number(Some(epoch), "revocation epoch")?),
        index,
    ))
}

/// One issuance as one line.
fn encode_issued(record: &IssuedAdmission) -> String {
    format!(
        "v3 {} {} {} {} {} {} {} {} {} {} {} {END_OF_RECORD}\n",
        encode_hash(record.authority_domain_id().as_content_hash()),
        record.id().get(),
        record.index().get(),
        record.attempt().get(),
        encode_hash(record.idempotency_key().hash()),
        record.operation().code(),
        encode_subject(record.subject()),
        encode_hash(record.payload_hash()),
        record.policy_version().get(),
        record.revocation_epoch().get(),
        record.expires_at().seconds(),
    )
}

fn decode_issued(line: &str) -> SecurityResult<IssuedAdmission> {
    let fields: Vec<&str> = line.split(' ').collect();
    let [
        version,
        domain,
        id,
        index,
        attempt,
        idempotency,
        operation,
        subject,
        payload,
        policy,
        epoch,
        expires_at,
        terminator,
    ] = fields.as_slice()
    else {
        return Err(unreadable(format!("`{line}` is not an issuance record")));
    };
    check_terminator(line, terminator)?;
    if *version != "v3" {
        return Err(unreadable(format!(
            "`{version}` is not an issuance record version this build reads"
        )));
    }
    let domain = AuthorityDomainId::new(decode_hash(domain)?)?;
    let raw_operation = operation
        .parse::<u32>()
        .map_err(|_| unreadable(format!("`{operation}` is not an operation kind")))?;
    let operation = AuthorizedOperationKind::from_code(raw_operation).ok_or_else(|| {
        unreadable(format!(
            "operation kind {raw_operation} is not one this build knows"
        ))
    })?;
    Ok(IssuedAdmission::rebuilt(
        domain,
        WorkAdmissionId(number(Some(id), "admission")?),
        AuthorizationLogIndex::at(number(Some(index), "linearization index")?),
        OperationAttemptId::new(number(Some(attempt), "attempt")?)
            .map_err(|error| unreadable(format!("`{attempt}` is not an attempt: {error}")))?,
        OperationIdempotencyKey::new(decode_hash(idempotency)?),
        operation,
        decode_subject(subject)?,
        decode_hash(payload)?,
        PolicyVersion::new(number(Some(policy), "policy version")?),
        RevocationEpoch::new(number(Some(epoch), "revocation epoch")?),
        SecureTimestamp::from_seconds(number(Some(expires_at), "token expiry")?),
    ))
}

/// The bytes on the medium, or an empty journal if nothing was ever written.
fn read_medium(path: &Path) -> SecurityResult<String> {
    match std::fs::read_to_string(path) {
        Ok(text) => Ok(text),
        // Nothing written yet is not a damaged journal; it is an empty one.
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(String::new()),
        Err(error) => Err(unreadable(format!(
            "{} could not be read: {error}",
            displayed(path)
        ))),
    }
}

/// The lines an append actually finished writing.
///
/// A trailing fragment with no newline is what a crash inside `write_all` leaves behind. It is
/// dropped rather than decoded, because a record whose write never returned was never a record —
/// and because refusing the whole file for it would take every completed record down with it.
fn complete_lines(text: &str) -> impl Iterator<Item = &str> {
    let finished = match text.rfind('\n') {
        Some(last) => text.get(..=last).unwrap_or(""),
        None => "",
    };
    // No filter. Every writer here emits one non-empty line ending in exactly one newline, so a
    // blank or whitespace-only line between two newlines is damage — and skipping it would be the
    // one case where a *newline-terminated* line that cannot be a record is tolerated. It goes to
    // `decode`, which refuses it, and the refusal covers the whole journal.
    finished.lines()
}

/// One durable append: open, write the line, `fsync`, return.
fn append_line(path: &Path, line: &str) -> SecurityResult<()> {
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|error| unreadable(format!("{} could not be opened: {error}", displayed(path))))?;
    file.write_all(line.as_bytes())
        .map_err(|error| unreadable(format!("the record could not be written: {error}")))?;
    // The append is not an append until it is on the medium. Everything the atomicity claim says
    // is a claim about what is here after the process is gone.
    file.sync_all()
        .map_err(|error| unreadable(format!("the record could not be flushed: {error}")))?;
    Ok(())
}

fn displayed(path: &Path) -> String {
    path.display().to_string()
}

fn encode_hash(hash: &ContentHash) -> String {
    let mut text = String::new();
    text.push_str(hash.domain().name());
    text.push(':');
    text.push_str(&hash.domain().version().to_string());
    text.push(':');
    for byte in hash.digest() {
        text.push_str(&format!("{byte:02x}"));
    }
    text
}

fn decode_hash(text: &str) -> SecurityResult<ContentHash> {
    let mut parts = text.split(':');
    let (Some(name), Some(version), Some(digest), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return Err(unreadable(format!("`{text}` is not a content hash")));
    };
    let version = version
        .parse::<u32>()
        .map_err(|_| unreadable(format!("`{version}` is not a schema version")))?;
    let domain = SchemaId::new(name, version)?;
    if digest.len() != 64 {
        return Err(unreadable(format!("`{digest}` is not thirty-two bytes")));
    }
    let mut bytes = [0_u8; 32];
    for (index, target) in bytes.iter_mut().enumerate() {
        let start = index * 2;
        let Some(pair) = digest.get(start..start + 2) else {
            return Err(unreadable(format!("`{digest}` is not thirty-two bytes")));
        };
        *target = u8::from_str_radix(pair, 16)
            .map_err(|_| unreadable(format!("`{pair}` is not a hexadecimal byte")))?;
    }
    Ok(ContentHash::new(domain, bytes))
}

fn encode_subject(subject: AdmissionSubject) -> String {
    match subject {
        AdmissionSubject::Request {
            request,
            tenant,
            security_context,
        } => format!(
            "request:{}:{}:{}",
            request.get(),
            tenant.get(),
            security_context.get()
        ),
        AdmissionSubject::Slot {
            request,
            slot,
            generation,
            tenant,
            security_context,
        } => format!(
            "slot:{}:{}:{}:{}:{}",
            request.get(),
            slot.get(),
            generation.get(),
            tenant.get(),
            security_context.get()
        ),
    }
}

fn number(text: Option<&str>, what: &str) -> SecurityResult<u64> {
    let Some(text) = text else {
        return Err(unreadable(format!("the record has no {what}")));
    };
    text.parse::<u64>()
        .map_err(|_| unreadable(format!("`{text}` is not a {what}")))
}

fn generation(raw: u64) -> SecurityResult<SlotGeneration> {
    if raw == 0 || raw > GENERATION_CEILING {
        return Err(unreadable(format!(
            "slot generation {raw} is outside what the reference journal reconstructs"
        )));
    }
    let mut generation = SlotGeneration::initial();
    for _ in 1..raw {
        generation = generation
            .successor()
            .map_err(|error| unreadable(format!("slot generation {raw}: {error}")))?;
    }
    Ok(generation)
}

fn decode_subject(text: &str) -> SecurityResult<AdmissionSubject> {
    let mut parts = text.split(':');
    match parts.next() {
        Some("request") => {
            let request = RequestId::new(number(parts.next(), "request")?)?;
            let tenant = TenantId::new(number(parts.next(), "tenant")?)?;
            let security_context =
                SecurityContextId::new(number(parts.next(), "security context")?)?;
            if parts.next().is_some() {
                return Err(unreadable(format!("`{text}` is not a request subject")));
            }
            Ok(AdmissionSubject::Request {
                request,
                tenant,
                security_context,
            })
        }
        Some("slot") => {
            let request = RequestId::new(number(parts.next(), "request")?)?;
            let raw_slot = number(parts.next(), "slot")?;
            let slot = RequestSlotId::new(
                u32::try_from(raw_slot)
                    .map_err(|_| unreadable(format!("`{raw_slot}` is not a slot index")))?,
            );
            let generation = generation(number(parts.next(), "slot generation")?)?;
            let tenant = TenantId::new(number(parts.next(), "tenant")?)?;
            let security_context =
                SecurityContextId::new(number(parts.next(), "security context")?)?;
            if parts.next().is_some() {
                return Err(unreadable(format!("`{text}` is not a slot subject")));
            }
            Ok(AdmissionSubject::Slot {
                request,
                slot,
                generation,
                tenant,
                security_context,
            })
        }
        _ => Err(unreadable(format!("`{text}` is not an admission subject"))),
    }
}

fn encode_backend(backend: Option<&BackendAttribution>) -> String {
    match backend {
        None => "-".to_owned(),
        Some(attribution) => format!(
            "{}|{}|{}",
            attribution.kind(),
            attribution.incarnation().get(),
            attribution.recovery_domain()
        ),
    }
}

fn decode_backend(text: &str) -> SecurityResult<Option<BackendAttribution>> {
    if text == "-" {
        return Ok(None);
    }
    let mut parts = text.split('|');
    let (Some(kind), Some(incarnation), Some(domain), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return Err(unreadable(format!("`{text}` is not a backend attribution")));
    };
    let kind = BackendOperationKind::parse(kind).map_err(|error| {
        unreadable(format!("`{kind}` is not a backend operation kind: {error}"))
    })?;
    let incarnation = BackendIncarnationId::new(number(Some(incarnation), "backend incarnation")?)
        .map_err(|error| unreadable(format!("`{incarnation}` is not an incarnation: {error}")))?;
    Ok(Some(BackendAttribution::new(
        kind,
        incarnation,
        number(Some(domain), "recovery domain")?,
    )))
}

/// One record as one line. Every field is present, in one order, and no field can hold a separator.
fn encode(record: &ConsumptionRecord) -> String {
    let intent = record.intent();
    format!(
        "v2 {} {} {} {} {} {} {} {} {} {END_OF_RECORD}\n",
        encode_hash(intent.authority_domain_id().as_content_hash()),
        record.admission(),
        intent.operation().code(),
        encode_subject(intent.subject()),
        intent.attempt().get(),
        encode_hash(intent.idempotency_key().hash()),
        encode_hash(intent.payload_hash()),
        intent
            .handoff_claims()
            .map_or_else(|| "-".to_owned(), encode_hash),
        encode_backend(intent.backend()),
    )
}

fn decode(line: &str) -> SecurityResult<ConsumptionRecord> {
    let fields: Vec<&str> = line.split(' ').collect();
    let [
        version,
        domain,
        admission,
        operation,
        subject,
        attempt,
        idempotency,
        payload,
        claims,
        backend,
        terminator,
    ] = fields.as_slice()
    else {
        return Err(unreadable(format!("`{line}` is not a journal record")));
    };
    check_terminator(line, terminator)?;
    if *version != "v2" {
        return Err(unreadable(format!(
            "`{version}` is not a journal record version this build reads"
        )));
    }
    let domain = AuthorityDomainId::new(decode_hash(domain)?)?;
    let admission = number(Some(admission), "admission")?;
    let raw_operation = operation
        .parse::<u32>()
        .map_err(|_| unreadable(format!("`{operation}` is not an operation kind")))?;
    let operation = AuthorizedOperationKind::from_code(raw_operation).ok_or_else(|| {
        unreadable(format!(
            "operation kind {raw_operation} is not one this build knows"
        ))
    })?;
    let claims = if *claims == "-" {
        None
    } else {
        Some(decode_hash(claims)?)
    };
    let intent = OperationIntent::new(
        domain,
        operation,
        decode_subject(subject)?,
        OperationAttemptId::new(number(Some(attempt), "attempt")?)
            .map_err(|error| unreadable(format!("`{attempt}` is not an attempt: {error}")))?,
        OperationIdempotencyKey::new(decode_hash(idempotency)?),
        decode_hash(payload)?,
        claims,
        decode_backend(backend)?,
    );
    Ok(ConsumptionRecord::new(admission, intent))
}

#[cfg(test)]
mod tests {
    use super::FileAuthorityLedger;
    use crate::authority::AuthorizationStateMachine;
    #[cfg(unix)]
    use crate::journal::{AuthorityLedger, AuthorityLedgerHeader};
    use std::fs::OpenOptions;

    #[test]
    fn malformed_unicode_header_is_refused() {
        let ledger_path = std::env::temp_dir().join(format!(
            "tenta-security-malformed-header-{}.ledger",
            std::process::id()
        ));
        let header_path = ledger_path.with_file_name(format!(
            "{}.authority-header",
            ledger_path
                .file_name()
                .expect("a ledger filename")
                .to_string_lossy()
        ));
        let _ = std::fs::remove_file(&ledger_path);
        let _ = std::fs::remove_file(&header_path);
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&ledger_path)
            .expect("a ledger");
        std::fs::write(&header_path, b"authority-header-v1 \xff\n").expect("a malformed header");
        let result =
            AuthorizationStateMachine::journaled(Box::new(FileAuthorityLedger::at(&ledger_path)));
        assert!(result.is_err());
        let _ = std::fs::remove_file(&ledger_path);
        let _ = std::fs::remove_file(&header_path);
    }

    #[test]
    fn valid_unicode_header_with_sixty_four_bytes_is_refused() {
        let ledger_path = std::env::temp_dir().join(format!(
            "tenta-security-valid-unicode-header-{}.ledger",
            std::process::id()
        ));
        let header_path = ledger_path.with_file_name(format!(
            "{}.authority-header",
            ledger_path
                .file_name()
                .expect("a ledger filename")
                .to_string_lossy()
        ));
        let _ = std::fs::remove_file(&ledger_path);
        let _ = std::fs::remove_file(&header_path);
        let authority = AuthorizationStateMachine::new().expect("secure installation entropy");
        let authority_domain = authority
            .authority_domain_id()
            .expect("an authority domain");
        let domain = authority_domain.as_content_hash();
        let domain = format!(
            "{}:{}:{}",
            domain.domain().name(),
            domain.domain().version(),
            domain
                .digest()
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect::<String>()
        );
        let identity = "é".repeat(32);
        std::fs::write(
            &header_path,
            format!("authority-header-v1 {domain} {identity}\n"),
        )
        .expect("a hostile header");
        let result =
            AuthorizationStateMachine::journaled(Box::new(FileAuthorityLedger::at(&ledger_path)));
        assert!(result.is_err());
        let _ = std::fs::remove_file(&ledger_path);
        let _ = std::fs::remove_file(&header_path);
    }

    /// **A ledger let go can be owned again at once, a copy of its descriptor open elsewhere or not.** The copy stands for the
    /// one a child process holds between its start and its program.
    ///
    /// **Mutation.** Drop the unlock from `FileAuthorityLedger`'s drop: the second owner is refused.
    #[test]
    #[cfg(unix)]
    fn a_ledger_let_go_is_free_though_a_child_holds_its_descriptor() {
        let ledger_path = std::env::temp_dir().join(format!(
            "tenta-security-let-go-{}.ledger",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&ledger_path);
        let mut first = FileAuthorityLedger::at(&ledger_path);
        first.acquire_exclusive().expect("the first owner");
        let the_childs = first
            .lock
            .as_ref()
            .expect("an owned ledger's lock")
            .try_clone()
            .expect("a copy of the descriptor");
        let mut second = FileAuthorityLedger::at(&ledger_path);
        assert!(second.acquire_exclusive().is_err(), "owned twice");
        drop(first);
        second
            .acquire_exclusive()
            .expect("a ledger let go was still owned");
        drop(the_childs);
        let _ = std::fs::remove_file(&ledger_path);
    }

    #[test]
    #[cfg(unix)]
    fn installed_header_can_be_read_repeatedly() {
        let ledger_path = std::env::temp_dir().join(format!(
            "tenta-security-repeated-header-{}.ledger",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&ledger_path);
        let _ = std::fs::remove_file(ledger_path.with_file_name(format!(
            "{}.authority-header",
            ledger_path
                .file_name()
                .expect("a ledger filename")
                .to_string_lossy()
        )));
        let authority = AuthorizationStateMachine::new().expect("secure installation entropy");
        let header = AuthorityLedgerHeader::new(
            authority
                .authority_domain_id()
                .expect("an authority domain"),
            authority
                .installation_identity()
                .expect("an installation identity"),
        );
        let mut ledger = FileAuthorityLedger::at(&ledger_path);
        ledger
            .acquire_exclusive()
            .expect("the ledger can be acquired");
        ledger.install_header(&header).expect("the header installs");
        let first = ledger
            .read_header()
            .expect("the header can be read")
            .expect("the header exists");
        let second = ledger
            .read_header()
            .expect("the header can be read twice")
            .expect("the header exists twice");
        assert_eq!(first, second);
        let header_path = ledger_path.with_file_name(format!(
            "{}.authority-header",
            ledger_path
                .file_name()
                .expect("a ledger filename")
                .to_string_lossy()
        ));
        let _ = std::fs::remove_file(&ledger_path);
        let _ = std::fs::remove_file(header_path);
    }
}
