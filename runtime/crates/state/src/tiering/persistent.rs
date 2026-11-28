// =============================================================================
// File: persistent.rs
// Description: The local persistent tier: a write-ahead log with explicit barriers, an atomically
//              published manifest, and a recovery for every point the sequence can stop at.
// Example: tier.publish(&mut store, &manifest, &objects)?
// =============================================================================

//! Durability is proved here or it is not proved. Chapter 17.4 rules out the three ways it is
//! usually assumed — a write returning `Ok`, a file being present, a transport acknowledging — so
//! this module has a sequence with barriers in it, and a recovery that reads what actually reached
//! the store.
//!
//! ## The sequence, and why it is a value
//!
//! [`WalStep`] is the ordered list of what a publication does. It is a value rather than a comment
//! because the crash harness enumerates it: a test interrupts after every step, replays recovery,
//! and asserts the answer is the previous complete manifest or the new complete manifest and never
//! anything between. A sequence that lived only in the shape of a function could not be enumerated,
//! and "we tested the important points" is how a crash-safety claim becomes a hope.
//!
//! ## Two implementations of one trait
//!
//! [`BlockStore`] is the I/O boundary. [`FileBlockStore`] is real files with real `fsync`;
//! [`RecordingStore`] keeps the same ordering in memory and can be told to stop at operation *n*.
//! The file one is what a deployment uses and the recording one is what makes the harness
//! deterministic — a crash test that depends on the operating system choosing to crash is a test
//! that runs once.

use crate::canonical::CanonicalWriter;
use crate::error::{StateRefusal, StateResult};
use crate::tiering::exclusion::{ExclusionBoundary, ExclusiveNameMedium};
use crate::tiering::manifest::StateRepresentationManifest;
use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use tenta_core_types::ContentHash;

/// Makes every staging name unique within a process, so two attempts in one process cannot write
/// over each other's half-built content before either is linked.
static STAGING_SEQUENCE: AtomicU64 = AtomicU64::new(0);

/// One operation against the store.
///
/// `Barrier` is not a write. It is the point at which everything written before it is required to
/// have reached the medium, and it is a variant rather than a flag on a write because a barrier
/// that could be attached to a write is a barrier somebody forgets to attach.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum StoreOperation {
    Write { name: String, bytes: Vec<u8> },
    Barrier,
    Publish { name: String, bytes: Vec<u8> },
    Remove { name: String },
}

impl StoreOperation {
    #[must_use]
    pub fn label(&self) -> String {
        match self {
            Self::Write { name, .. } => format!("write {name}"),
            Self::Barrier => "barrier".to_owned(),
            Self::Publish { name, .. } => format!("publish {name}"),
            Self::Remove { name } => format!("remove {name}"),
        }
    }
}

/// The I/O boundary of the persistent tier.
///
/// Four operations and nothing that hides a barrier. `publish` is separate from `write` because it
/// is the one that has to be atomic: a reader sees the old contents or the new ones, never a
/// prefix.
pub trait BlockStore {
    fn write(&mut self, name: &str, bytes: &[u8]) -> StateResult<()>;

    /// Everything written so far has reached the medium.
    fn barrier(&mut self) -> StateResult<()>;

    /// Installs a name atomically.
    fn publish(&mut self, name: &str, bytes: &[u8]) -> StateResult<()>;

    fn remove(&mut self, name: &str) -> StateResult<()>;

    fn read(&self, name: &str) -> StateResult<Option<Vec<u8>>>;

    /// What the store is, for the evidence artifact: the medium and how it is mounted.
    fn description(&self) -> String;
}

/// One step of the publication sequence.
///
/// The order is the contract. Every step's index is an interruption point the harness replays.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum WalStep {
    /// The intent record: what is about to be published, by canonical hash.
    WriteIntent,
    /// Everything the intent names is on the medium.
    IntentBarrier,
    /// The object payloads themselves.
    WriteObjects,
    /// The payloads have reached the medium. Nothing may be published before this.
    ObjectBarrier,
    /// The manifest body, under a temporary name.
    WriteManifest,
    /// The manifest body has reached the medium.
    ManifestBarrier,
    /// The manifest becomes the current one, atomically. This is the commit point.
    PublishManifest,
    /// The manifest is durable.
    CommitBarrier,
    /// The intent record is no longer needed.
    ClearIntent,
}

impl WalStep {
    /// The whole sequence, in order. The harness interrupts after each of these.
    pub const SEQUENCE: [Self; 9] = [
        Self::WriteIntent,
        Self::IntentBarrier,
        Self::WriteObjects,
        Self::ObjectBarrier,
        Self::WriteManifest,
        Self::ManifestBarrier,
        Self::PublishManifest,
        Self::CommitBarrier,
        Self::ClearIntent,
    ];

    /// The steps of the sequence that are barriers. The durability proof's barrier count is this
    /// list's length, and `publish` asserts that it actually crossed that many.
    pub const BARRIERS: [Self; 4] = [
        Self::IntentBarrier,
        Self::ObjectBarrier,
        Self::ManifestBarrier,
        Self::CommitBarrier,
    ];

    /// Whether this step is a barrier.
    ///
    /// Read off [`Self::BARRIERS`] rather than restated as a `matches!`. Which steps are barriers
    /// is one rule; it had two definitions eight lines apart, and two places that must agree,
    /// changed one at a time, is the shape this tree has already paid for repeatedly.
    #[must_use]
    pub fn is_barrier(self) -> bool {
        Self::BARRIERS.contains(&self)
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::WriteIntent => "write-intent",
            Self::IntentBarrier => "intent-barrier",
            Self::WriteObjects => "write-objects",
            Self::ObjectBarrier => "object-barrier",
            Self::WriteManifest => "write-manifest",
            Self::ManifestBarrier => "manifest-barrier",
            Self::PublishManifest => "publish-manifest",
            Self::CommitBarrier => "commit-barrier",
            Self::ClearIntent => "clear-intent",
        }
    }

    /// Whether the publication is committed once this step has completed.
    ///
    /// Exactly one step is the commit point, and everything before it is invisible. This is what
    /// the harness asserts against: interrupted before it, recovery finds the old manifest;
    /// interrupted at or after it, recovery finds the new one.
    #[must_use]
    pub const fn is_committed(self) -> bool {
        matches!(
            self,
            Self::PublishManifest | Self::CommitBarrier | Self::ClearIntent
        )
    }
}

impl fmt::Display for WalStep {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// The intent record written before anything else.
///
/// Chapter 16's `LocalPersistent` sentence names three things a publication makes durable together
/// — the prepared blocks, the **refcounts** and the representation manifest — and the record used
/// to carry two of them. `object_refcounts` is the third: entry *i* is how many logical names of
/// this publication bind object *i*. Content addressing is what makes it more than bookkeeping —
/// two logical names holding identical bytes resolve to one physical object, so "how many names
/// hold this object" is a number that is not one and that nothing else on the medium records.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WalRecord {
    manifest_hash: ContentHash,
    object_hashes: Vec<ContentHash>,
    object_refcounts: Vec<u32>,
    schema_version: u32,
    checksum: ContentHash,
}

impl WalRecord {
    /// Builds a record and computes its own checksum.
    ///
    /// The checksum is independent of the content hashes it lists: chapter 17.4 asks for a schema
    /// version, a content hash *and* an independent checksum per block and per manifest, because a
    /// content hash proves what the bytes are and a checksum proves the bytes arrived.
    ///
    /// # Errors
    ///
    /// [`StateRefusal::WalRefcountMismatch`] if there is not exactly one refcount per object, or
    /// if any of them is zero. An object nothing names is not a prepared block.
    pub fn new(
        manifest_hash: ContentHash,
        object_hashes: Vec<ContentHash>,
        object_refcounts: Vec<u32>,
        schema_version: u32,
    ) -> StateResult<Self> {
        if object_refcounts.len() != object_hashes.len() || object_refcounts.contains(&0) {
            return Err(StateRefusal::WalRefcountMismatch {
                objects: object_hashes.len(),
                refcounts: object_refcounts.len(),
            });
        }
        let mut writer = CanonicalWriter::new();
        writer.text("state-wal-record");
        writer.u32(schema_version);
        writer.digest(&manifest_hash);
        writer.u64(object_hashes.len() as u64);
        for hash in &object_hashes {
            writer.digest(hash);
        }
        for count in &object_refcounts {
            writer.u32(*count);
        }
        let checksum = writer.hash(crate::canonical::schema("state-wal-record", 1)?)?;
        Ok(Self {
            manifest_hash,
            object_hashes,
            object_refcounts,
            schema_version,
            checksum,
        })
    }

    /// How many logical names of this publication bind each object, in the order
    /// [`Self::object_hashes`] lists them.
    #[must_use]
    pub fn object_refcounts(&self) -> &[u32] {
        &self.object_refcounts
    }

    #[must_use]
    pub const fn manifest_hash(&self) -> &ContentHash {
        &self.manifest_hash
    }

    #[must_use]
    pub fn object_hashes(&self) -> &[ContentHash] {
        &self.object_hashes
    }

    #[must_use]
    pub const fn schema_version(&self) -> u32 {
        self.schema_version
    }

    #[must_use]
    pub const fn checksum(&self) -> &ContentHash {
        &self.checksum
    }

    /// The record's bytes. Length-prefixed and self-describing, so a truncated one is detectable.
    pub fn encode(&self) -> StateResult<Vec<u8>> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&self.schema_version.to_be_bytes());
        bytes.extend_from_slice(self.manifest_hash.digest());
        bytes.extend_from_slice(&(self.object_hashes.len() as u32).to_be_bytes());
        for hash in &self.object_hashes {
            bytes.extend_from_slice(hash.digest());
        }
        for count in &self.object_refcounts {
            bytes.extend_from_slice(&count.to_be_bytes());
        }
        bytes.extend_from_slice(self.checksum.digest());
        Ok(bytes)
    }

    /// Reads a record back, refusing a truncated one and one whose checksum does not match.
    ///
    /// Every length is checked before it is used and every slice is taken with `get`. Bytes read
    /// off a medium after a crash are the least trustworthy input this runtime has.
    pub fn decode(bytes: &[u8], expected: &WalRecord) -> StateResult<Self> {
        let schema = bytes
            .get(..4)
            .and_then(|slice| <[u8; 4]>::try_from(slice).ok())
            .map(u32::from_be_bytes)
            .ok_or(StateRefusal::WalRecordTruncated)?;
        let manifest = bytes.get(4..36).ok_or(StateRefusal::WalRecordTruncated)?;
        let count = bytes
            .get(36..40)
            .and_then(|slice| <[u8; 4]>::try_from(slice).ok())
            .map(u32::from_be_bytes)
            .ok_or(StateRefusal::WalRecordTruncated)?;
        let count = usize::try_from(count).map_err(|_| StateRefusal::WalRecordTruncated)?;
        let mut offset = 40_usize;
        let mut object_hashes = Vec::with_capacity(count.min(1024));
        for index in 0..count {
            let end = offset
                .checked_add(32)
                .ok_or(StateRefusal::WalRecordTruncated)?;
            let slice = bytes
                .get(offset..end)
                .ok_or(StateRefusal::WalRecordTruncated)?;
            let digest =
                <[u8; 32]>::try_from(slice).map_err(|_| StateRefusal::WalRecordTruncated)?;
            // The domains come from the record that was expected: a hash's domain is not on the
            // wire, and inventing one would make two different digests compare equal.
            let domain = expected
                .object_hashes
                .get(index)
                .map(|hash| hash.domain().clone())
                .ok_or(StateRefusal::WalRecordTruncated)?;
            object_hashes.push(ContentHash::new(domain, digest));
            offset = end;
        }
        let mut object_refcounts = Vec::with_capacity(count.min(1024));
        for _ in 0..count {
            let end = offset
                .checked_add(4)
                .ok_or(StateRefusal::WalRecordTruncated)?;
            let refcount = bytes
                .get(offset..end)
                .and_then(|slice| <[u8; 4]>::try_from(slice).ok())
                .map(u32::from_be_bytes)
                .ok_or(StateRefusal::WalRecordTruncated)?;
            object_refcounts.push(refcount);
            offset = end;
        }
        let checksum_slice = bytes
            .get(
                offset
                    ..offset
                        .checked_add(32)
                        .ok_or(StateRefusal::WalRecordTruncated)?,
            )
            .ok_or(StateRefusal::WalRecordTruncated)?;
        let checksum_digest =
            <[u8; 32]>::try_from(checksum_slice).map_err(|_| StateRefusal::WalRecordTruncated)?;
        let manifest_digest =
            <[u8; 32]>::try_from(manifest).map_err(|_| StateRefusal::WalRecordTruncated)?;
        let record = Self::new(
            ContentHash::new(expected.manifest_hash.domain().clone(), manifest_digest),
            object_hashes,
            object_refcounts,
            schema,
        )?;
        if record.checksum().digest() != &checksum_digest {
            return Err(StateRefusal::WalChecksumMismatch);
        }
        Ok(record)
    }
}

/// The proof a persistent write actually happened.
///
/// It names the exact payload set. Chapter 17.4 is explicit that a proof for "a write" is not a
/// proof: what is durable is a manifest *and its objects*, and a proof that did not name them could
/// be presented for a different set.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DurabilityProof {
    manifest_hash: ContentHash,
    payload_root: ContentHash,
    barriers: usize,
}

impl DurabilityProof {
    #[must_use]
    pub const fn manifest_hash(&self) -> &ContentHash {
        &self.manifest_hash
    }

    /// The canonical root over the exact payload set this proof is for.
    #[must_use]
    pub const fn payload_root(&self) -> &ContentHash {
        &self.payload_root
    }

    /// How many barriers were crossed: three before the commit point and one after it, which is
    /// [`WalStep::BARRIERS`] and is counted by the run rather than restated here.
    #[must_use]
    pub const fn barriers(&self) -> usize {
        self.barriers
    }

    /// Refuses a proof that is not for this manifest and this payload set.
    pub fn admits(&self, manifest: &ContentHash, payload_root: &ContentHash) -> StateResult<()> {
        if &self.manifest_hash != manifest || &self.payload_root != payload_root {
            return Err(StateRefusal::DurabilityProofForAnotherPayload);
        }
        Ok(())
    }
}

const INTENT_NAME: &str = "wal.intent";
const MANIFEST_NAME: &str = "manifest.current";

/// The prefix every payload object is stored under.
///
/// It exists so that the three names this module reserves for itself — the intent record, the
/// manifest and its staging name — cannot be reached by a payload, whatever a caller calls its
/// objects.
const OBJECT_PREFIX: &str = "object.";

/// The name an object's bytes live under: its content hash, and nothing a caller chose.
///
/// This is what makes "data before pointer" a property of the medium rather than of the order two
/// statements happen to be written in. Chapter 16's rule is that append never overwrites a sealed
/// block, and the previous arrangement broke it in the plainest way available: payloads were
/// written under the caller's logical names, so publishing generation *n+1* wrote over generation
/// *n*'s bytes **three operations before the commit point**. An interruption in that window left
/// the still-current manifest naming objects whose bytes were gone — the loss of the last exact
/// copy that this whole layer exists to prevent.
///
/// A content-addressed name cannot do that. Distinct bytes land under a distinct name, so the
/// current manifest's objects are never a write target; identical bytes land under the same name,
/// where the only legal write is the one skipped by [`PersistentTier::write_object`] because the
/// bytes are already exactly those. The manifest carries the logical-to-physical map and its
/// atomic install is the single commit point.
#[must_use]
fn object_name(hash: &ContentHash) -> String {
    /// One hex digit of a nibble. A `match` rather than a table lookup, because indexing a table
    /// with a computed value is the shape this crate lints against and the compiler can see this
    /// one is total.
    const fn nibble(value: u8) -> char {
        match value & 0x0f {
            0 => '0',
            1 => '1',
            2 => '2',
            3 => '3',
            4 => '4',
            5 => '5',
            6 => '6',
            7 => '7',
            8 => '8',
            9 => '9',
            10 => 'a',
            11 => 'b',
            12 => 'c',
            13 => 'd',
            14 => 'e',
            _ => 'f',
        }
    }

    let mut name = String::with_capacity(OBJECT_PREFIX.len().saturating_add(64));
    name.push_str(OBJECT_PREFIX);
    for byte in hash.digest() {
        name.push(nibble(byte >> 4));
        name.push(nibble(*byte));
    }
    name
}

/// A manifest read back off the medium, with the names its objects are actually under.
///
/// [`PersistentTier::recover`] answers with a hash, which is an identity and not a location. A
/// caller that has to read a payload back needs the map, and it has to come from the manifest
/// rather than from the caller's memory of what it published — a caller that remembered would be
/// reading the generation it *meant* to publish, not the one that committed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PublishedManifest {
    manifest_hash: ContentHash,
    objects: BTreeMap<String, String>,
    refcounts: BTreeMap<String, u32>,
}

impl PublishedManifest {
    /// The canonical hash of the manifest that is current.
    #[must_use]
    pub const fn manifest_hash(&self) -> &ContentHash {
        &self.manifest_hash
    }

    /// The name this manifest's object for `logical` is stored under, if it names one.
    #[must_use]
    pub fn object_name(&self, logical: &str) -> Option<&str> {
        self.objects.get(logical).map(String::as_str)
    }

    /// Every logical name this manifest binds, with the name on the medium behind it.
    #[must_use]
    pub const fn objects(&self) -> &BTreeMap<String, String> {
        &self.objects
    }

    /// How many of this manifest's logical names bind a physical object, or `None` if it binds
    /// none.
    ///
    /// This is the refcount chapter 16 requires the WAL to publish atomically with the prepared
    /// blocks and the manifest, read back off the medium. It is not a guess reconstructed by a
    /// caller: the body carries the table, and [`PersistentTier::recover_published`] refuses a body
    /// whose table does not agree with its own logical-to-physical map, so a restart either gets
    /// counts that match the committed manifest or gets a refusal.
    #[must_use]
    pub fn refcount(&self, physical: &str) -> Option<u32> {
        self.refcounts.get(physical).copied()
    }

    /// Every physical object this manifest holds, with the number of its logical names behind it.
    #[must_use]
    pub const fn refcounts(&self) -> &BTreeMap<String, u32> {
        &self.refcounts
    }
}

/// The local persistent tier.
#[derive(Clone, Debug, Default)]
pub struct PersistentTier {
    schema_version: u32,
}

impl PersistentTier {
    #[must_use]
    pub const fn with_schema(schema_version: u32) -> Self {
        Self { schema_version }
    }

    /// Publishes a manifest and its objects, in the order [`WalStep::SEQUENCE`] declares.
    ///
    /// Every step goes through the store, so a store that stops at operation *n* stops the sequence
    /// there — which is what makes the crash harness able to interrupt anywhere without this
    /// function knowing about the harness.
    pub fn publish<S: BlockStore>(
        &self,
        store: &mut S,
        manifest: &StateRepresentationManifest,
        objects: &BTreeMap<String, Vec<u8>>,
    ) -> StateResult<DurabilityProof> {
        // One walk of the payload produces the hashes, the names on the medium and the map the
        // manifest carries, so the three cannot disagree about which object is which.
        let placement = Self::placement(objects)?;
        let object_hashes: Vec<ContentHash> =
            placement.iter().map(|placed| placed.hash.clone()).collect();
        // The refcount table, computed once from the same walk. Distinct logical names whose bytes
        // are identical land on one physical object, so the count is what says how many of this
        // manifest's names a single object is holding — the number a collector needs and the one
        // chapter 16 asks the WAL to publish beside the blocks and the manifest.
        let refcounts = Self::refcounts(&placement);
        let object_refcounts: Vec<u32> = placement
            .iter()
            .map(|placed| refcounts.get(&placed.physical).copied().unwrap_or(0))
            .collect();
        let payload_root = Self::payload_root(manifest.canonical_hash(), &object_hashes)?;
        let record = WalRecord::new(
            manifest.canonical_hash().clone(),
            object_hashes,
            object_refcounts,
            self.schema_version,
        )?;

        let mut barriers = 0_usize;
        let mut barrier = |store: &mut S| -> StateResult<()> {
            store.barrier()?;
            barriers = barriers.saturating_add(1);
            Ok(())
        };

        store.write(INTENT_NAME, &record.encode()?)?;
        barrier(store)?;
        // Data before pointer. Every payload goes under the name its own content hash gives it, so
        // nothing the current manifest references is a write target and an interruption anywhere in
        // this loop leaves the previous generation's bytes exactly where its manifest says they are.
        for placed in &placement {
            Self::write_object(store, placed)?;
        }
        barrier(store)?;
        let body = Self::manifest_bytes(manifest, &placement, &refcounts)?;
        store.write("manifest.next", &body)?;
        barrier(store)?;
        store.publish(MANIFEST_NAME, &body)?;
        barrier(store)?;
        store.remove(INTENT_NAME)?;

        // Counted, not remembered. The proof used to carry the literal `3` while the sequence
        // crossed four barriers and the evidence's own operation table listed four, because the
        // number lived in one place and the sequence in another.
        //
        // A refusal rather than a `debug_assert_eq!`: the assertion is compiled out of a release
        // build, which is exactly the build in which a durability proof carrying the wrong barrier
        // count would be issued and believed.
        if barriers != WalStep::BARRIERS.len() {
            return Err(StateRefusal::WalBarrierCountMismatch {
                crossed: barriers,
                declared: WalStep::BARRIERS.len(),
            });
        }
        Ok(DurabilityProof {
            manifest_hash: manifest.canonical_hash().clone(),
            payload_root,
            barriers,
        })
    }

    /// Reads back what is actually published.
    ///
    /// `None` means nothing complete is there — which after an interrupted first publication is the
    /// correct answer and not an error. What it never returns is a partial manifest: the manifest
    /// name is installed atomically, so it is either the whole previous body or the whole new one.
    pub fn recover<S: BlockStore>(&self, store: &S) -> StateResult<Option<ContentHash>> {
        Ok(self
            .recover_published(store)?
            .map(|published| published.manifest_hash))
    }

    /// The same recovery, with the names the current manifest's objects are under.
    ///
    /// The manifest is the pointer and the objects are the data, and this is the only supported way
    /// to get from one to the other: a caller that guessed a payload's name would be reading
    /// whatever is under that name rather than what the committed manifest says belongs there.
    pub fn recover_published<S: BlockStore>(
        &self,
        store: &S,
    ) -> StateResult<Option<PublishedManifest>> {
        let Some(bytes) = store.read(MANIFEST_NAME)? else {
            return Ok(None);
        };
        Self::published_from(&bytes)
    }

    /// Reads one of the current manifest's objects back, by the logical name the manifest binds.
    ///
    /// Refuses a logical name the manifest does not bind, and refuses a bound name whose bytes are
    /// not on the medium — which is exactly the state the previous write ordering could produce and
    /// which this tier must never be able to reach through its own publication path.
    pub fn read_object<S: BlockStore>(
        &self,
        store: &S,
        published: &PublishedManifest,
        logical: &str,
    ) -> StateResult<Vec<u8>> {
        let name = published
            .object_name(logical)
            .ok_or(StateRefusal::BlockNotOnMedium)?;
        store.read(name)?.ok_or(StateRefusal::BlockNotOnMedium)
    }

    /// Whether an interrupted publication left an intent record behind.
    ///
    /// A leftover intent is what a collector uses: it names the objects a publication was about to
    /// install, and the ones nothing adopted are collectable. It is not a reason to complete the
    /// publication — the commit point has passed or it has not.
    pub fn pending_intent<S: BlockStore>(
        &self,
        store: &S,
        expected: &WalRecord,
    ) -> StateResult<Option<WalRecord>> {
        let Some(bytes) = store.read(INTENT_NAME)? else {
            return Ok(None);
        };
        WalRecord::decode(&bytes, expected).map(Some)
    }

    /// Refuses to call a block clean on the strength of a file being there.
    ///
    /// Eight arguments, and the lint is allowed rather than satisfied: every one of them is a thing
    /// that has to be true, and folding some into a struct would make it possible to build that
    /// struct with a field missing — which is the shape this function exists to refuse.
    ///
    /// The rule chapter 17.4 states and the one this is named for: `Clean` is never inferred from
    /// the presence of a file or from an acknowledgement. It requires the sealed identity — the
    /// content hash and the independent checksum — and a durability proof for the exact payload
    /// set.
    #[allow(clippy::too_many_arguments)]
    pub fn admit_clean<S: BlockStore>(
        &self,
        store: &S,
        name: &str,
        sealed: Option<&ContentHash>,
        checksum: Option<&ContentHash>,
        proof: Option<&DurabilityProof>,
        manifest: &ContentHash,
        payload_root: &ContentHash,
    ) -> StateResult<()> {
        let Some(bytes) = store.read(name)? else {
            return Err(StateRefusal::BlockNotOnMedium);
        };
        let sealed = sealed.ok_or(StateRefusal::CleanWithoutSealedIdentity)?;
        let checksum = checksum.ok_or(StateRefusal::CleanWithoutSealedIdentity)?;
        let computed = Self::content_hash(&bytes, sealed.domain().name())?;
        if &computed != sealed {
            return Err(StateRefusal::ChecksumMismatch);
        }
        let independent = Self::checksum(&bytes)?;
        if &independent != checksum {
            return Err(StateRefusal::ChecksumMismatch);
        }
        let proof = proof.ok_or(StateRefusal::CleanWithoutDurabilityProof)?;
        proof.admits(manifest, payload_root)
    }

    /// The address of one payload object: a hash over its bytes and nothing else.
    ///
    /// One definition, called by the publication and by the writeback's verification. It used to be
    /// written out in both, and it used to include the object's *logical* name — which made the
    /// address a function of `(slot, bytes)` rather than of content. Two consequences, and the
    /// second is why this changed: the same bytes under two roles were stored twice, and every
    /// object was held by exactly one name, so the refcount chapter 16 requires the WAL to publish
    /// beside the blocks and the manifest would have been a column of ones. Content addressing is
    /// what makes it a real quantity — identical bytes, under two roles or carried unchanged across
    /// a generation, are one object with more than one holder, and that is the number a collector
    /// must have before it deletes anything.
    pub fn object_hash(bytes: &[u8]) -> StateResult<ContentHash> {
        let mut writer = CanonicalWriter::new();
        writer.text("state-object");
        writer.bytes(bytes);
        writer.hash(crate::canonical::schema("state-object", 1)?)
    }

    /// The content hash of an object.
    pub fn content_hash(bytes: &[u8], domain: &str) -> StateResult<ContentHash> {
        let mut writer = CanonicalWriter::new();
        writer.text("state-object-content");
        writer.bytes(bytes);
        writer.hash(crate::canonical::schema(domain, 1)?)
    }

    /// The independent checksum of an object, in its own domain so it cannot be mistaken for the
    /// content hash.
    pub fn checksum(bytes: &[u8]) -> StateResult<ContentHash> {
        let mut writer = CanonicalWriter::new();
        writer.text("state-object-checksum");
        writer.u64(bytes.len() as u64);
        writer.bytes(bytes);
        writer.hash(crate::canonical::schema("state-object-checksum", 1)?)
    }

    /// The canonical root over a payload set.
    pub fn payload_root(
        manifest: &ContentHash,
        object_hashes: &[ContentHash],
    ) -> StateResult<ContentHash> {
        let mut writer = CanonicalWriter::new();
        writer.text("state-payload-set");
        writer.digest(manifest);
        writer.u64(object_hashes.len() as u64);
        for hash in object_hashes {
            writer.digest(hash);
        }
        writer.hash(crate::canonical::schema("state-payload-set", 1)?)
    }

    /// Where one payload object goes: its logical name, its content hash and the name on the
    /// medium that hash gives it.
    fn placement(objects: &BTreeMap<String, Vec<u8>>) -> StateResult<Vec<PlacedObject<'_>>> {
        let mut placed = Vec::with_capacity(objects.len());
        for (name, bytes) in objects {
            let hash = Self::object_hash(bytes)?;
            placed.push(PlacedObject {
                physical: object_name(&hash),
                logical: name,
                bytes,
                hash,
            });
        }
        Ok(placed)
    }

    /// Puts one object on the medium, and refuses to write over bytes that are already there.
    ///
    /// The name is the content hash, so a name that already exists holds either exactly these bytes
    /// — in which case writing them again would truncate a file the current manifest may reference,
    /// for no gain — or bytes that do not hash to their own name, which is corruption and is a
    /// refusal rather than something to paper over.
    fn write_object<S: BlockStore>(store: &mut S, placed: &PlacedObject<'_>) -> StateResult<()> {
        match store.read(&placed.physical)? {
            Some(existing) if existing == placed.bytes => Ok(()),
            Some(_) => Err(StateRefusal::ChecksumMismatch),
            None => store.write(&placed.physical, placed.bytes),
        }
    }

    /// The manifest body: the manifest's own identity, then the map from logical name to the name
    /// on the medium. Every field is length-prefixed, so a truncated body is detectable rather than
    /// silently short.
    fn manifest_bytes(
        manifest: &StateRepresentationManifest,
        placement: &[PlacedObject<'_>],
        refcounts: &BTreeMap<String, u32>,
    ) -> StateResult<Vec<u8>> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(MANIFEST_MAGIC);
        bytes.extend_from_slice(manifest.canonical_hash().digest());
        let domain = manifest.canonical_hash().domain().name();
        Self::push_field(&mut bytes, domain.as_bytes())?;
        let count = u32::try_from(placement.len()).map_err(|_| StateRefusal::ManifestTruncated)?;
        bytes.extend_from_slice(&count.to_be_bytes());
        for placed in placement {
            Self::push_field(&mut bytes, placed.logical.as_bytes())?;
            Self::push_field(&mut bytes, placed.physical.as_bytes())?;
        }
        // The refcount table, in the same body and therefore installed by the same atomic
        // `manifest.current` publish. This is what makes chapter 16's "prepared blocks, refcounts
        // and the representation manifest, atomically" true of the commit point rather than of
        // three writes a reader has to hope all happened.
        let entries =
            u32::try_from(refcounts.len()).map_err(|_| StateRefusal::ManifestTruncated)?;
        bytes.extend_from_slice(&entries.to_be_bytes());
        for (physical, holders) in refcounts {
            Self::push_field(&mut bytes, physical.as_bytes())?;
            bytes.extend_from_slice(&holders.to_be_bytes());
        }
        Ok(bytes)
    }

    /// How many logical names bind each physical object in one publication.
    fn refcounts(placement: &[PlacedObject<'_>]) -> BTreeMap<String, u32> {
        let mut counts: BTreeMap<String, u32> = BTreeMap::new();
        for placed in placement {
            let holders = counts.entry(placed.physical.clone()).or_insert(0);
            *holders = holders.saturating_add(1);
        }
        counts
    }

    fn push_field(bytes: &mut Vec<u8>, field: &[u8]) -> StateResult<()> {
        let length = u32::try_from(field.len()).map_err(|_| StateRefusal::ManifestTruncated)?;
        bytes.extend_from_slice(&length.to_be_bytes());
        bytes.extend_from_slice(field);
        Ok(())
    }

    /// Reads one length-prefixed field, checking the length before it is used to slice.
    fn take_field<'a>(bytes: &'a [u8], cursor: &mut usize) -> StateResult<&'a [u8]> {
        let end = cursor
            .checked_add(4)
            .ok_or(StateRefusal::ManifestTruncated)?;
        let length = bytes
            .get(*cursor..end)
            .and_then(|slice| <[u8; 4]>::try_from(slice).ok())
            .map(u32::from_be_bytes)
            .ok_or(StateRefusal::ManifestTruncated)?;
        let length = usize::try_from(length).map_err(|_| StateRefusal::ManifestTruncated)?;
        let field_end = end
            .checked_add(length)
            .ok_or(StateRefusal::ManifestTruncated)?;
        let field = bytes
            .get(end..field_end)
            .ok_or(StateRefusal::ManifestTruncated)?;
        *cursor = field_end;
        Ok(field)
    }

    fn published_from(bytes: &[u8]) -> StateResult<Option<PublishedManifest>> {
        let magic = bytes
            .get(..MANIFEST_MAGIC.len())
            .ok_or(StateRefusal::ManifestTruncated)?;
        if magic != MANIFEST_MAGIC {
            return Err(StateRefusal::ManifestTruncated);
        }
        let digest_end = MANIFEST_MAGIC.len().saturating_add(32);
        let digest = bytes
            .get(MANIFEST_MAGIC.len()..digest_end)
            .and_then(|slice| <[u8; 32]>::try_from(slice).ok())
            .ok_or(StateRefusal::ManifestTruncated)?;
        let mut cursor = digest_end;
        let domain = Self::take_field(bytes, &mut cursor)?;
        let domain = std::str::from_utf8(domain).map_err(|_| StateRefusal::ManifestTruncated)?;
        let count_end = cursor
            .checked_add(4)
            .ok_or(StateRefusal::ManifestTruncated)?;
        let count = bytes
            .get(cursor..count_end)
            .and_then(|slice| <[u8; 4]>::try_from(slice).ok())
            .map(u32::from_be_bytes)
            .ok_or(StateRefusal::ManifestTruncated)?;
        cursor = count_end;
        let mut objects = BTreeMap::new();
        for _ in 0..count {
            let logical = Self::take_field(bytes, &mut cursor)?;
            let physical = Self::take_field(bytes, &mut cursor)?;
            let logical =
                std::str::from_utf8(logical).map_err(|_| StateRefusal::ManifestTruncated)?;
            let physical =
                std::str::from_utf8(physical).map_err(|_| StateRefusal::ManifestTruncated)?;
            objects.insert(logical.to_owned(), physical.to_owned());
        }
        let entries_end = cursor
            .checked_add(4)
            .ok_or(StateRefusal::ManifestTruncated)?;
        let entries = bytes
            .get(cursor..entries_end)
            .and_then(|slice| <[u8; 4]>::try_from(slice).ok())
            .map(u32::from_be_bytes)
            .ok_or(StateRefusal::ManifestTruncated)?;
        cursor = entries_end;
        let mut refcounts = BTreeMap::new();
        for _ in 0..entries {
            let physical = Self::take_field(bytes, &mut cursor)?;
            let physical =
                std::str::from_utf8(physical).map_err(|_| StateRefusal::ManifestTruncated)?;
            let holders_end = cursor
                .checked_add(4)
                .ok_or(StateRefusal::ManifestTruncated)?;
            let holders = bytes
                .get(cursor..holders_end)
                .and_then(|slice| <[u8; 4]>::try_from(slice).ok())
                .map(u32::from_be_bytes)
                .ok_or(StateRefusal::ManifestTruncated)?;
            cursor = holders_end;
            refcounts.insert(physical.to_owned(), holders);
        }
        // The table is checked against the map it is a table of. Two numbers on one medium that
        // must agree is the shape this tree has paid for repeatedly, and here the check costs one
        // walk: a body whose refcounts do not count its own logical names is refused rather than
        // handed to a collector that would act on it.
        let mut recomputed: BTreeMap<String, u32> = BTreeMap::new();
        for physical in objects.values() {
            let holders = recomputed.entry(physical.clone()).or_insert(0);
            *holders = holders.saturating_add(1);
        }
        if recomputed != refcounts {
            return Err(StateRefusal::ManifestRefcountMismatch {
                objects: recomputed.len(),
                refcounts: refcounts.len(),
            });
        }
        Ok(Some(PublishedManifest {
            manifest_hash: ContentHash::new(crate::canonical::schema(domain, 1)?, digest),
            objects,
            refcounts,
        }))
    }
}

/// The magic every manifest body starts with.
const MANIFEST_MAGIC: &[u8; 10] = b"TFMANIFEST";

/// One payload object, and everything the publication needs to know about it.
struct PlacedObject<'a> {
    logical: &'a str,
    physical: String,
    bytes: &'a [u8],
    hash: ContentHash,
}

impl PersistentTier {
    /// Tells the medium the space behind a name is free. Best effort, and **not** a deletion.
    ///
    /// Chapter 17.4 and chapter 33 both say it: `discard`/TRIM is an operational hint. It does not
    /// prove that anything is unreadable — the medium may ignore it, may defer it, and may have
    /// copies elsewhere — so it answers with nothing. There is no signature in this module that
    /// returns a [`DurabilityProof`] or any other proof from a discard, and a test reads this file
    /// to keep it that way.
    ///
    /// What makes data unreadable is destroying the key: `crate::tiering::aead::KeyRing::crypto_erase`.
    pub fn discard<S: BlockStore>(&self, store: &mut S, name: &str) -> StateResult<()> {
        store.remove(name)
    }
}

/// What a [`FileBlockStore`] has actually asked the kernel for.
///
/// Three counters, one per durability guarantee this store makes: the contents of a file are
/// synced, the directory's names are synced, and a name is installed by an atomic `rename`. Each
/// counter is advanced **inside the function that issues the syscall it counts**, and this module
/// has exactly one call site for each — `FileBlockStore::sync_file`, `sync_directory` and
/// `install_atomically`. A structural sweep
/// (`the_durability_syscalls_have_one_call_site_each`) reads this file to keep it that way,
/// because a counter that could be advanced without the syscall is two places that must agree.
///
/// **What a control against this ledger proves, and what it does not.** It proves the store issued
/// the durability calls, once per operation, in the order the publication sequence requires — so
/// deleting any one of them fails a test instead of passing silently, which is what was missing:
/// every one of the four could be removed and the suite stayed green. It does **not** prove the
/// bytes reached the medium. Only power loss shows that, no test in this workspace takes that
/// measurement, and the tmpfs the crash harness runs on cannot tell the difference at all.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DurabilityLedger {
    file_syncs: u64,
    directory_syncs: u64,
    atomic_installs: u64,
}

impl DurabilityLedger {
    /// How many times a file's contents were synced.
    #[must_use]
    pub const fn file_syncs(&self) -> u64 {
        self.file_syncs
    }

    /// How many times the directory's own entries were synced.
    #[must_use]
    pub const fn directory_syncs(&self) -> u64 {
        self.directory_syncs
    }

    /// How many names were installed atomically.
    #[must_use]
    pub const fn atomic_installs(&self) -> u64 {
        self.atomic_installs
    }
}

/// A store backed by files, with real barriers.
#[derive(Debug)]
pub struct FileBlockStore {
    root: PathBuf,
    ledger: DurabilityLedger,
}

impl FileBlockStore {
    /// Opens a store under a directory, creating it.
    pub fn open(root: &Path) -> StateResult<Self> {
        fs::create_dir_all(root).map_err(|error| StateRefusal::StoreIo { kind: error.kind() })?;
        Ok(Self {
            root: root.to_path_buf(),
            ledger: DurabilityLedger::default(),
        })
    }

    /// What this store has issued. See [`DurabilityLedger`] for what a control against it proves.
    #[must_use]
    pub const fn durability(&self) -> DurabilityLedger {
        self.ledger
    }

    fn path(&self, name: &str) -> PathBuf {
        self.root.join(name)
    }

    /// Deletes a staging name once the outcome is already decided.
    ///
    /// Its failure cannot change that outcome: what is left behind is a file under a name no reader
    /// parses, and turning it into a refusal would be a lie about a name that is installed. So it
    /// is dropped deliberately here, and nowhere else.
    fn discard_staging(path: &Path) {
        drop(fs::remove_file(path));
    }

    /// The one place this module makes a file's contents durable.
    fn sync_file(&mut self, file: &fs::File) -> StateResult<()> {
        file.sync_all()
            .map_err(|error| StateRefusal::StoreIo { kind: error.kind() })?;
        self.ledger.file_syncs = self.ledger.file_syncs.saturating_add(1);
        Ok(())
    }

    /// A handle on the directory that can be flushed. POSIX opens a directory like a file. Windows refuses
    /// `File::open` on one (`PermissionDenied`): it needs `FILE_FLAG_BACKUP_SEMANTICS` to get a handle at all
    /// and write access for `FlushFileBuffers`, which is what `sync_all` calls.
    #[cfg(windows)]
    fn open_directory(root: &Path) -> std::io::Result<fs::File> {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
        fs::OpenOptions::new()
            .read(true)
            .write(true)
            .custom_flags(FILE_FLAG_BACKUP_SEMANTICS)
            .open(root)
    }

    #[cfg(not(windows))]
    fn open_directory(root: &Path) -> std::io::Result<fs::File> {
        fs::File::open(root)
    }

    /// The one place this module makes the directory's names durable.
    fn sync_directory(&mut self) -> StateResult<()> {
        let directory = Self::open_directory(&self.root)
            .map_err(|error| StateRefusal::StoreIo { kind: error.kind() })?;
        directory
            .sync_all()
            .map_err(|error| StateRefusal::StoreIo { kind: error.kind() })?;
        self.ledger.directory_syncs = self.ledger.directory_syncs.saturating_add(1);
        Ok(())
    }

    /// The one place this module installs a name, and it installs it atomically.
    fn install_atomically(&mut self, temporary: &Path, target: &Path) -> StateResult<()> {
        fs::rename(temporary, target)
            .map_err(|error| StateRefusal::StoreIo { kind: error.kind() })?;
        self.ledger.atomic_installs = self.ledger.atomic_installs.saturating_add(1);
        Ok(())
    }
}

impl FileBlockStore {
    /// **[`BlockStore::publish`] for a body that is written in pieces**: `write` receives the staging file and
    /// writes the body into it, then the staging is synced and renamed over `name` as `publish` does. A refusal
    /// from `write` discards the staging and installs nothing, so a reader never sees a prefix of the body.
    ///
    /// # Errors
    /// The refusal of `write`, a sync or the rename, as a store I/O error.
    pub fn publish_with(
        &mut self,
        name: &str,
        write: impl FnOnce(&mut fs::File) -> std::io::Result<()>,
    ) -> StateResult<()> {
        let target = self.path(name);
        let temporary = self.path(&format!("{name}.publishing"));
        let mut file = fs::File::create(&temporary)
            .map_err(|error| StateRefusal::StoreIo { kind: error.kind() })?;
        let written = write(&mut file)
            .map_err(|error| StateRefusal::StoreIo { kind: error.kind() })
            .and_then(|()| self.sync_file(&file));
        drop(file);
        if let Err(refusal) = written {
            Self::discard_staging(&temporary);
            return Err(refusal);
        }
        match self.install_atomically(&temporary, &target) {
            Ok(()) => Ok(()),
            Err(refusal) => {
                // The rename did not happen, so the temporary is still the temporary and removing
                // it cannot take a name any reader holds.
                Self::discard_staging(&temporary);
                Err(refusal)
            }
        }
    }
}

impl BlockStore for FileBlockStore {
    fn write(&mut self, name: &str, bytes: &[u8]) -> StateResult<()> {
        let mut file = fs::File::create(self.path(name))
            .map_err(|error| StateRefusal::StoreIo { kind: error.kind() })?;
        file.write_all(bytes)
            .map_err(|error| StateRefusal::StoreIo { kind: error.kind() })?;
        // The contents are synced here, not left to the barrier. `barrier` syncs the *directory*,
        // which makes name entries durable and says nothing about the bytes inside a file — so a
        // durability proof was being issued for a WAL intent record and for object payloads that a
        // power loss could still take. A tmpfs run cannot tell the difference; a block device can.
        self.sync_file(&file)
    }

    fn barrier(&mut self) -> StateResult<()> {
        // The directory is synced as well as the files: on most filesystems a rename is durable
        // only once the directory entry is, and a barrier that synced only file contents would
        // publish a manifest whose name a crash could lose.
        self.sync_directory()
    }

    /// Write to a temporary and rename: a rename is the atomic install, and writing in place would
    /// make a reader able to see a prefix. A reader holding the previous file open keeps reading
    /// the previous bytes, which is what `a_publish_installs_a_name_atomically` observes and what a
    /// copy in place would break.
    ///
    /// Every exit after the temporary exists goes through [`Self::discard_staging`], which is what
    /// [`Self::install_if_absent`] already did on all four of its own. This one did not: it created
    /// `{name}.publishing` and could then refuse at the write, at the `fsync` or at the rename, and
    /// left the file behind each time. Bounded rather than unbounded — the staging name is
    /// deterministic, so the next publish of the same name truncates it, and no reader parses it —
    /// but a name a caller cannot see and cannot remove is a name a caller cannot account for, and
    /// the mechanism for removing it was already in this file.
    ///
    /// It is a compensation and not a reordering, unlike this crate's other repairs of the same
    /// class, because there is nothing to reorder: the staging file is what the rename installs, so
    /// the mutation cannot move behind the confirmation that needs it. [`Self::discard_staging`]
    /// answers `()`, so the compensation cannot refuse in place of the refusal that stopped the
    /// publish.
    fn publish(&mut self, name: &str, bytes: &[u8]) -> StateResult<()> {
        self.publish_with(name, |file| file.write_all(bytes))
    }

    fn remove(&mut self, name: &str) -> StateResult<()> {
        match fs::remove_file(self.path(name)) {
            Ok(()) => Ok(()),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(error) => Err(StateRefusal::StoreIo { kind: error.kind() }),
        }
    }

    fn read(&self, name: &str) -> StateResult<Option<Vec<u8>>> {
        match fs::read(self.path(name)) {
            Ok(bytes) => Ok(Some(bytes)),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(StateRefusal::StoreIo { kind: error.kind() }),
        }
    }

    fn description(&self) -> String {
        // The filesystem and its mount options, read from the kernel rather than assumed. A
        // crash-safety result is a result about a filesystem, and an artifact that did not say
        // which one would be a result about nothing.
        let path = self.root.display().to_string();
        let best = filesystem_of(&self.root);
        if best.is_empty() {
            format!("files under {path}")
        } else {
            format!("files under {path}: {best}")
        }
    }
}

/// The filesystem `path` lives on, as `<type> on <mount> from <device> (<options>)`, or an empty
/// string where the operating system says nothing: `/proc/mounts` on Linux.
#[cfg(not(any(target_os = "macos", windows)))]
fn filesystem_of(root: &Path) -> String {
    let path = root.display().to_string();
    let mounts = fs::read_to_string("/proc/mounts").unwrap_or_default();
    let mut best = String::new();
    let mut best_len = 0;
    for line in mounts.lines() {
        let mut fields = line.split_whitespace();
        let (Some(device), Some(mount), Some(kind), Some(options)) =
            (fields.next(), fields.next(), fields.next(), fields.next())
        else {
            continue;
        };
        if path.starts_with(mount) && mount.len() >= best_len {
            best_len = mount.len();
            best = format!("{kind} on {mount} from {device} ({options})");
        }
    }
    best
}

/// The same on Windows, which has no mount table to read: the volume of the path's drive letter, named by `Get-Volume` (the filesystem, the drive and its label as the "device").
#[cfg(windows)]
fn filesystem_of(root: &Path) -> String {
    let absolute = fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf());
    let text = absolute.display().to_string();
    let text = text.strip_prefix(r"\\?\").unwrap_or(&text);
    let Some(letter) = text.chars().next().filter(char::is_ascii_alphabetic) else {
        return String::new();
    };
    let output = std::process::Command::new("powershell")
        .args([
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            &format!(
                "$v = Get-Volume -DriveLetter {letter}; \"$($v.FileSystem)|$($v.FileSystemLabel)|$($v.DriveType)\""
            ),
        ])
        .output()
        .ok()
        .map(|output| String::from_utf8_lossy(&output.stdout).trim().to_owned())
        .unwrap_or_default();
    let mut fields = output.split('|');
    match (fields.next(), fields.next(), fields.next()) {
        (Some(kind), Some(label), Some(drive)) if !kind.is_empty() => {
            format!("{kind} on {letter}: from {label} ({drive})")
        }
        _ => String::new(),
    }
}

/// The same on macOS, which has no `/proc/mounts`: `df -P` names the device and the mount point
/// the path lives on (firmlinks included, which a prefix match of the mount table would miss) and
/// `mount` the type and options of that mount.
#[cfg(target_os = "macos")]
fn filesystem_of(root: &Path) -> String {
    let run = |program: &str, args: &[&std::ffi::OsStr]| {
        std::process::Command::new(program)
            .args(args)
            .output()
            .ok()
            .map(|output| String::from_utf8_lossy(&output.stdout).into_owned())
            .unwrap_or_default()
    };
    let listing = run("/bin/df", &["-P".as_ref(), root.as_os_str()]);
    let Some(line) = listing.lines().nth(1) else {
        return String::new();
    };
    let fields: Vec<&str> = line.split_whitespace().collect();
    let (Some(device), Some(mount)) = (fields.first(), fields.last()) else {
        return String::new();
    };
    let table = run("/sbin/mount", &[]);
    let prefix = format!("{device} on {mount} (");
    table
        .lines()
        .find_map(|entry| entry.strip_prefix(prefix.as_str()))
        .and_then(|rest| rest.strip_suffix(')'))
        .map(|options| {
            let kind = options.split(',').next().unwrap_or_default().trim();
            format!("{kind} on {mount} from {device} ({options})")
        })
        .unwrap_or_default()
}

/// A file store that can stop at any operation, so the interruption harness reaches a real medium.
///
/// [`RecordingStore`] can stop, but a restart of it is a cloned `BTreeMap` — the recovery reads a
/// structure that never left the process. This wrapper applies every operation to a real
/// [`FileBlockStore`] and then stops, so the recovery afterwards reads bytes off a directory that
/// was reopened. It is deliberately thin: it counts and refuses, and everything else is the file
/// store's.
#[derive(Debug)]
pub struct InterruptingFileStore {
    inner: FileBlockStore,
    applied: usize,
    stop_after: Option<usize>,
}

impl InterruptingFileStore {
    /// Opens a store under a directory, creating it.
    pub fn open(root: &Path) -> StateResult<Self> {
        Ok(Self {
            inner: FileBlockStore::open(root)?,
            applied: 0,
            stop_after: None,
        })
    }

    /// The same store, told to stop after `count` operations.
    #[must_use]
    pub const fn interrupting_after(mut self, count: usize) -> Self {
        self.stop_after = Some(count);
        self
    }

    /// How many operations were applied before the stop.
    #[must_use]
    pub const fn applied(&self) -> usize {
        self.applied
    }

    fn admit(&mut self) -> StateResult<()> {
        if let Some(limit) = self.stop_after
            && self.applied >= limit
        {
            return Err(StateRefusal::StoreInterrupted {
                after: self.applied,
            });
        }
        self.applied = self.applied.saturating_add(1);
        Ok(())
    }
}

impl BlockStore for InterruptingFileStore {
    fn write(&mut self, name: &str, bytes: &[u8]) -> StateResult<()> {
        self.admit()?;
        self.inner.write(name, bytes)
    }

    fn barrier(&mut self) -> StateResult<()> {
        self.admit()?;
        self.inner.barrier()
    }

    fn publish(&mut self, name: &str, bytes: &[u8]) -> StateResult<()> {
        self.admit()?;
        self.inner.publish(name, bytes)
    }

    fn remove(&mut self, name: &str) -> StateResult<()> {
        self.admit()?;
        self.inner.remove(name)
    }

    fn read(&self, name: &str) -> StateResult<Option<Vec<u8>>> {
        self.inner.read(name)
    }

    fn description(&self) -> String {
        self.inner.description()
    }
}

/// A store that keeps the ordering in memory and can stop at any operation.
///
/// The harness's half of the I/O boundary. It is not a mock in the "returns what the test wants"
/// sense: it applies every operation exactly as the file store would, in the same order, and the
/// only thing it adds is the ability to stop.
#[derive(Clone, Debug, Default)]
pub struct RecordingStore {
    files: BTreeMap<String, Vec<u8>>,
    operations: Vec<StoreOperation>,
    /// How many operations were applied: the length of `operations` when the history is kept.
    applied: usize,
    /// Whether the history is not kept ([`Self::unrecorded`]).
    unrecorded: bool,
    stop_after: Option<usize>,
}

impl RecordingStore {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The same store, told to stop after `count` operations.
    ///
    /// Stopping means refusing every operation after that point with
    /// [`StateRefusal::StoreInterrupted`] — which is what a process that died would look like from
    /// the caller's side, and what recovery then has to survive.
    #[must_use]
    pub fn interrupting_after(mut self, count: usize) -> Self {
        self.stop_after = Some(count);
        self
    }

    /// **The same medium without the history** (TF-P02-123): every operation is applied to the
    /// held names exactly as [`Self::new`]'s are, in the same order, interruptible the same way,
    /// and [`Self::restarted`] sees the same names and bytes; only the copy of each operation kept
    /// for [`Self::operations`] is not taken, so `operations` answers empty. For an owner that
    /// never reads the history — a request flow's submission journal, written several times a
    /// decode step — where the copy was a measurable share of the step's host time and memory.
    #[must_use]
    pub fn unrecorded() -> Self {
        Self {
            unrecorded: true,
            ..Self::default()
        }
    }

    /// The operations that were applied, in order; empty for an [`Self::unrecorded`] store.
    #[must_use]
    pub fn operations(&self) -> &[StoreOperation] {
        &self.operations
    }

    /// A store holding what this one holds, with no interruption and no history.
    ///
    /// This is what a restart sees: the medium as it was left, and nothing about how it got there.
    #[must_use]
    pub fn restarted(&self) -> Self {
        Self {
            files: self.files.clone(),
            operations: Vec::new(),
            applied: 0,
            unrecorded: self.unrecorded,
            stop_after: None,
        }
    }

    /// Admits one operation, built only when the history keeps it.
    fn admit(&mut self, operation: impl FnOnce() -> StoreOperation) -> StateResult<()> {
        if let Some(limit) = self.stop_after
            && self.applied >= limit
        {
            return Err(StateRefusal::StoreInterrupted {
                after: self.applied,
            });
        }
        self.applied += 1;
        if !self.unrecorded {
            self.operations.push(operation());
        }
        Ok(())
    }
}

impl BlockStore for RecordingStore {
    fn write(&mut self, name: &str, bytes: &[u8]) -> StateResult<()> {
        self.admit(|| StoreOperation::Write {
            name: name.to_owned(),
            bytes: bytes.to_vec(),
        })?;
        self.files.insert(name.to_owned(), bytes.to_vec());
        Ok(())
    }

    fn barrier(&mut self) -> StateResult<()> {
        self.admit(|| StoreOperation::Barrier)
    }

    fn publish(&mut self, name: &str, bytes: &[u8]) -> StateResult<()> {
        self.admit(|| StoreOperation::Publish {
            name: name.to_owned(),
            bytes: bytes.to_vec(),
        })?;
        // Installed whole: there is no state of this map in which half the bytes are present, which
        // is the property the file store gets from `rename`.
        self.files.insert(name.to_owned(), bytes.to_vec());
        Ok(())
    }

    fn remove(&mut self, name: &str) -> StateResult<()> {
        self.admit(|| StoreOperation::Remove {
            name: name.to_owned(),
        })?;
        self.files.remove(name);
        Ok(())
    }

    fn read(&self, name: &str) -> StateResult<Option<Vec<u8>>> {
        Ok(self.files.get(name).cloned())
    }

    fn description(&self) -> String {
        "in-memory recording store, ordering preserved, no medium".to_owned()
    }
}

impl ExclusiveNameMedium for FileBlockStore {
    /// Complete the content, sync it, then `link(2)`. The name appears only once the bytes behind
    /// it are whole and durable, and `EEXIST` is the kernel telling this caller that another holder
    /// of the directory got there first — atomically, which a read followed by a write is not.
    fn install_if_absent(&mut self, name: &str, bytes: &[u8]) -> StateResult<()> {
        let target = self.path(name);
        let staging = self.path(&format!(
            "{name}.staging-{}-{}",
            std::process::id(),
            STAGING_SEQUENCE.fetch_add(1, Ordering::Relaxed)
        ));

        let mut file = fs::File::create(&staging)
            .map_err(|error| StateRefusal::StoreIo { kind: error.kind() })?;
        let written = file
            .write_all(bytes)
            .map_err(|error| StateRefusal::StoreIo { kind: error.kind() })
            .and_then(|()| self.sync_file(&file));
        drop(file);
        if let Err(refusal) = written {
            Self::discard_staging(&staging);
            return Err(refusal);
        }

        match fs::hard_link(&staging, &target) {
            Ok(()) => {
                let synced = self.sync_directory();
                Self::discard_staging(&staging);
                synced?;
                Ok(())
            }
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                Self::discard_staging(&staging);
                Err(StateRefusal::NameAlreadyHeld {
                    name: name.to_owned(),
                })
            }
            Err(error) => {
                Self::discard_staging(&staging);
                Err(StateRefusal::StoreIo { kind: error.kind() })
            }
        }
    }

    fn names_with_prefix(&self, prefix: &str) -> StateResult<Vec<String>> {
        let entries = fs::read_dir(&self.root)
            .map_err(|error| StateRefusal::StoreIo { kind: error.kind() })?;
        let mut names = Vec::new();
        for entry in entries {
            let entry = entry.map_err(|error| StateRefusal::StoreIo { kind: error.kind() })?;
            let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
                continue;
            };
            if name.starts_with(prefix) {
                names.push(name);
            }
        }
        Ok(names)
    }

    fn exclusion_boundary(&self) -> ExclusionBoundary {
        ExclusionBoundary::OneDirectoryOnOneFilesystem
    }
}

impl ExclusiveNameMedium for InterruptingFileStore {
    fn install_if_absent(&mut self, name: &str, bytes: &[u8]) -> StateResult<()> {
        self.admit()?;
        self.inner.install_if_absent(name, bytes)
    }

    fn names_with_prefix(&self, prefix: &str) -> StateResult<Vec<String>> {
        self.inner.names_with_prefix(prefix)
    }

    fn exclusion_boundary(&self) -> ExclusionBoundary {
        self.inner.exclusion_boundary()
    }
}

impl ExclusiveNameMedium for RecordingStore {
    /// The same rule against a map: a name that is there is not replaced. It excludes the holders
    /// of *this value*, which is one process — [`ExclusionBoundary::OneProcess`] says so, and the
    /// key ring's own test asserts that boundary rather than assuming this store proves anything
    /// about two processes.
    fn install_if_absent(&mut self, name: &str, bytes: &[u8]) -> StateResult<()> {
        if self.files.contains_key(name) {
            return Err(StateRefusal::NameAlreadyHeld {
                name: name.to_owned(),
            });
        }
        self.publish(name, bytes)
    }

    fn names_with_prefix(&self, prefix: &str) -> StateResult<Vec<String>> {
        Ok(self
            .files
            .keys()
            .filter(|name| name.starts_with(prefix))
            .cloned()
            .collect())
    }

    fn exclusion_boundary(&self) -> ExclusionBoundary {
        ExclusionBoundary::OneProcess
    }
}
