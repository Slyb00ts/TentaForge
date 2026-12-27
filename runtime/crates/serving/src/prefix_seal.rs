// =============================================================================
// File: prefix_seal.rs
// Description: Seals what the prefix file tiers write: AES-256-GCM under one in-memory key per
//              security context, a per-key counter nonce, associated data naming the record, and
//              crypto-erase when a context's last sealed record goes or the process ends.
// Example: let (generation, body) = ring.seal(&identity, &cache_bytes)?;
// =============================================================================

//! **Why a prefix on a medium is sealed, and what the seal is.**
//!
//! A parked prefix is a function of a tenant's prompt: whoever reads its key and value cache can
//! reconstruct what was asked. Until slice N4 of `TF-P02-068` the disk tier wrote the tokens as
//! `u32` and the cache bytes in the clear, under a name that was a digest of the tokens, and left
//! the files behind for the next run to adopt. `CLAUDE.md` ("State encoding and tiering") asks for
//! AEAD on the NVMe tier and makes secure deletion crypto-erase, because a file unlinked from an SSD
//! is not reliably gone: TRIM is best-effort, wear levelling keeps old copies, snapshots keep more.
//!
//! What this module does, and the reason for each choice:
//!
//! - **Cipher.** AES-256-GCM from RustCrypto `aes-gcm` (`=0.11.1`, pure Rust, AES-NI and CLMUL
//!   picked at run time), the choice the lead accepted in
//!   `evidence/TF-P02-068/nvme-tier-disposition-2026-09-26.md` decision 5. Built with the `zeroize`
//!   feature, so the expanded AES key schedule and the GHASH key are overwritten when a cipher is
//!   dropped.
//! - **One key per security context**, keyed by the tenant and the context together, generated
//!   from the OS random source the first time that context seals a record and **held only in this
//!   process's memory**. The raw 32 bytes are read into a `Zeroizing` buffer that is overwritten
//!   once the cipher is built, and the cipher is boxed so it stays at one heap address for its life.
//!   **Not every copy is wiped:** the cipher's constructor and the move into the box leave transient
//!   stack copies of the key schedule that nothing overwrites, as any safe-Rust key handling does.
//!   They live only in this process's memory. No key is written, logged, formatted or put in a
//!   refusal.
//! - **Randomness.** `/dev/urandom` read through `std`, the source `tenta-security` already uses for
//!   installation entropy (`crates/security/src/authority.rs`). `tenta-rng` is a deterministic
//!   SplitMix64 for reproducible sampling and would make every key predictable; `RandomState` is a
//!   hash seed, not a key source. An all-zero read, a short read or an unreadable device is a
//!   refusal, and the record is then not written at all — there is no unsealed fallback.
//! - **Nonces are a per-key counter**, never random. A 96-bit random nonce has a birthday bound of
//!   about 2^48 messages and NIST SP 800-38D caps random-nonce use at 2^32 invocations per key; a
//!   counter is unique by construction and needs no bound argument. Each record sealed under a key
//!   takes the next **generation** (from one), and a record is sealed as [`SEGMENT_BYTES`] segments
//!   whose nonces are `segment index (32 bits, big-endian) ‖ generation (64 bits, big-endian)`, so
//!   no two segments of any two records under one key share a nonce (2^64 records, 2^32 segments
//!   each). The key never outlives the process, so the counter never has to survive a restart, and
//!   a new key (after a crypto-erase) starts a new counter under a new key. Segment zero's nonce is
//!   written in the record's header, and a header whose nonce is not the one the in-memory record
//!   expects is refused before the cipher is asked anything.
//! - **Segments** exist for speed and are bound like the record: one GCM pass runs on one core at
//!   3.6 GB/s here, so a 419 MB prefix cost 116 ms serially; segments are sealed and opened on up to
//!   eight scoped threads. Each segment's associated data is the record's followed by its index and
//!   the segment count, so segments cannot be reordered, dropped, repeated or moved between records.
//! - **Associated data** binds a body to where it may be read: this module's domain string, the
//!   framing magic, the tenant, the security context, the tier, the file name, the number of
//!   positions, the prefix digest (the `StateKv` key of the model, tokenizer and window hashed with
//!   the tokens), the generation and the plaintext length. None of it is stored; the reader rebuilds
//!   it from its own in-memory record, so a body copied to another name, another tier, another
//!   context, another prefix or back over a newer version of itself fails authentication.
//! - **A refusal is a miss.** [`SealRefusal`] is what [`PrefixKeyRing::open`] answers when anything
//!   is wrong, and every caller in `execute.rs` turns it into "this tier no longer holds the prefix",
//!   which is a full prefill. No path turns a refused body into cache bytes.
//! - **Crypto-erase.** A key is dropped — and with it the only copy of what could read its bodies —
//!   when the last sealed record of its context leaves the media, and every key goes when the
//!   runtime is dropped or the process ends. The files are then ciphertext under a key that does not
//!   exist anywhere. Unlinking them as well is hygiene, not the erase.
//! - **Nothing survives a restart**, by default (`StepDurabilityClass::Ephemeral`): a parked prefix
//!   is a cache of a cache, recomputable by prefill. The one exception is the opt-in persistent
//!   disk tier of `--prefix-cache-disk-persist` (ADR-0056), whose medium
//!   [`SealedMedium::open_persistent`] opens without the purge below and whose per-entry keys are
//!   kept wrapped under an operator's master key ([`crate::prefix_persist`]), never in the clear. A directory opened by [`SealedMedium::open`] is
//!   locked for the life of the process and every name a prefix tier writes
//!   ([`is_a_prefix_tier_name`]) is deleted unread — the sealed bodies of a previous run (no key
//!   exists for them) and the plaintext `TFPREFX1` files the builds before this one wrote. Reading
//!   those would be a compatibility layer for a defect; a leftover that cannot be deleted refuses
//!   the tier rather than leave plaintext on the medium behind a server that says it seals.
//!
//! **What the seal does not hide.** A body's length is the prefix's length plus 20 bytes and 16 per
//! segment, so the number of positions a record holds is visible to whoever can list the directory,
//! and so is the number of records. The file name is `prefix-` and two process-local counters (the
//! runtime and the record); it carries nothing of
//! the prompt. Keys are not `mlock`ed (this crate is `forbid(unsafe_code)`): on a machine that swaps
//! to disk, or that writes core dumps, a key can reach the medium that way, and an operator who
//! needs that closed disables core dumps and disk swap for the server.

use crate::execute::{PrefixTier, RequestIdentity};
use aes_gcm::Aes256Gcm;
use aes_gcm::aead::{AeadInOut, KeyInit};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::io::Read;
use std::path::{Path, PathBuf};
use tenta_state::tiering::persistent::{BlockStore, FileBlockStore};
use zeroize::Zeroizing;

/// The first bytes of every sealed prefix body.
///
/// Distinct from the plaintext framing (`TFPREFX1`) the builds before N4 wrote, so a body of either
/// is recognisably what it is to somebody reading a disk; neither is ever parsed across the other.
pub(crate) const SEALED_PREFIX_MAGIC: &[u8; 8] = b"TFPRFXS1";

/// AES-GCM's standard nonce.
const NONCE_BYTES: usize = 12;

/// AES-GCM's full-length tag. Short tags are not used.
pub(crate) const TAG_BYTES: usize = 16;

/// The magic and the record nonce, in front of the frames.
pub(crate) const HEADER_BYTES: usize = SEALED_PREFIX_MAGIC.len() + NONCE_BYTES;

/// Bytes a sealed body of one segment carries beside its plaintext: magic, nonce and tag. A body of
/// `n` segments carries `n − 1` more tags.
pub(crate) const SEAL_OVERHEAD: usize = HEADER_BYTES + TAG_BYTES;

/// **How much plaintext one GCM invocation seals.**
///
/// A prefix is hundreds of megabytes — 419 430 400 bytes for 2 560 positions of `bielik-7b` — and
/// one AES-256-GCM pass over it runs on one core at 3.6 GB/s on this machine (116 ms), which the
/// first card run measured as half of what the disk tier saves on that request. Sealing it as
/// independent 4 MiB segments lets the cores share it. Each segment has its own nonce, and its
/// associated data names its index and the segment count on top of the record's, so segments cannot
/// be reordered, dropped, repeated or moved between records.
pub(crate) const SEGMENT_BYTES: usize = 4 << 20;

/// **How much plaintext a window of a streamed seal or open carries**: a segment for each of the threads that seal
/// them, so one window keeps every core busy and a body never needs more than a window of buffer beside the
/// plaintext it is made from or opens to (32 MiB, the size of a prefix-transfer window).
pub(crate) const SEAL_WINDOW_BYTES: usize = SEAL_THREADS * SEGMENT_BYTES;

/// At most this many threads seal or open one body. A prefix is at most a few hundred segments, and
/// eight cores already put the cipher past the disk.
const SEAL_THREADS: usize = 8;

/// How many segments a plaintext of `length` bytes is sealed as: one for an empty plaintext, and at
/// most `2^32`, the width of the segment field in the nonce.
fn segment_count(length: usize) -> Result<usize, SealRefusal> {
    let count = length.div_ceil(SEGMENT_BYTES).max(1);
    if u32::try_from(count).is_err() {
        return Err(SealRefusal::Cipher);
    }
    Ok(count)
}

/// The plaintext's segments, one empty segment for an empty plaintext.
fn segments(plaintext: &[u8]) -> impl Iterator<Item = &[u8]> {
    let empty: &[u8] = &[];
    let whole = plaintext.chunks(SEGMENT_BYTES);
    let only_empty = plaintext.is_empty().then_some(empty);
    whole.chain(only_empty)
}

/// The same segments of a buffer being written.
fn segments_mut(plaintext: &mut [u8]) -> impl Iterator<Item = &mut [u8]> {
    let is_empty = plaintext.is_empty();
    let whole = plaintext.chunks_mut(SEGMENT_BYTES);
    whole.chain(is_empty.then(<&mut [u8]>::default))
}

/// Segment `index`'s nonce: the index in the first four bytes, the generation in the last eight.
/// Unique under one key for as long as generations are (a per-key counter) and indices are (below
/// `2^32`, which [`segment_count`] enforces); segment zero's is [`nonce_of`] the generation, the
/// value written in the header.
fn segment_nonce(generation: u64, index: usize) -> Result<[u8; NONCE_BYTES], SealRefusal> {
    let index = u32::try_from(index).map_err(|_| SealRefusal::Cipher)?;
    let mut nonce = nonce_of(generation);
    if let Some(head) = nonce.get_mut(..4) {
        head.copy_from_slice(&index.to_be_bytes());
    }
    Ok(nonce)
}

/// The associated data of segment `index` of `count`: the record's, then the two numbers.
fn segment_associated(record: &[u8], index: usize, count: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(record.len() + 16);
    out.extend_from_slice(record);
    out.extend_from_slice(&(index as u64).to_be_bytes());
    out.extend_from_slice(&(count as u64).to_be_bytes());
    out
}

/// Runs `job` over every item, on up to [`SEAL_THREADS`] scoped threads, and answers the first
/// refusal. One item runs on the calling thread.
fn in_parallel<T: Send>(
    items: &mut [T],
    job: impl Fn(&mut T) -> Result<(), SealRefusal> + Sync,
) -> Result<(), SealRefusal> {
    static CORES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    // **never every core** (AMD's note of 2026-11-17): the serve loop and the host's other work run beside a seal or an
    // open, so two cores stay theirs
    let threads = (*CORES.get_or_init(|| {
        std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get)
    }))
    .saturating_sub(2)
    .min(SEAL_THREADS)
    .min(items.len())
    .max(1);
    let total = items.len();
    if threads == 1 {
        return items.iter_mut().try_for_each(&job);
    }
    let per_thread = total.div_ceil(threads);
    // **Every item is counted as it completes**, and the answer is a refusal unless all of them
    // did: a group that no thread ran — whatever the reason — must not leave zeroes to be read as
    // plaintext by an open.
    let done = std::sync::atomic::AtomicUsize::new(0);
    let job = |item: &mut T| {
        job(item)?;
        done.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    };
    // One cell per group, borrowed shared by whichever thread runs it: a group whose thread the OS
    // will not create is still here to run on this thread, instead of a panic.
    let cells: Vec<std::sync::Mutex<&mut [T]>> = items
        .chunks_mut(per_thread)
        .map(std::sync::Mutex::new)
        .collect();
    let run = |cell: &std::sync::Mutex<&mut [T]>| {
        cell.lock().map_or(Err(SealRefusal::Cipher), |mut group| {
            group.iter_mut().try_for_each(&job)
        })
    };
    let run = &run;
    std::thread::scope(|scope| {
        let mut results: Vec<Result<(), SealRefusal>> = Vec::with_capacity(cells.len());
        let mut running = Vec::with_capacity(cells.len());
        for cell in &cells {
            match std::thread::Builder::new().spawn_scoped(scope, move || run(cell)) {
                Ok(thread) => running.push(thread),
                Err(_) => results.push(run(cell)),
            }
        }
        // Every thread is joined before any result is looked at, so a panic in one is a refusal
        // here and never escapes the scope.
        results.extend(
            running
                .into_iter()
                .map(|thread| thread.join().unwrap_or(Err(SealRefusal::Cipher))),
        );
        results.into_iter().collect::<Result<(), SealRefusal>>()
    })?;
    if done.load(std::sync::atomic::Ordering::Relaxed) != total {
        return Err(SealRefusal::Cipher);
    }
    Ok(())
}

/// The domain the associated data opens with, so a body sealed for another purpose under a key of
/// the same shape could never authenticate here.
const ASSOCIATED_DOMAIN: &[u8] = b"tenta-serving/sealed-prefix/v1";

/// The prefix of every name a prefix tier writes, its staging names included.
pub(crate) const PREFIX_NAME_PREFIX: &str = "prefix-";

/// The lock file that makes a directory one process's prefix tier.
pub(crate) const PREFIX_LOCK_NAME: &str = ".tenta-prefix.lock";

/// **Why a body was not opened, or a record was not sealed.**
///
/// Every variant is answered to the caller as a miss. The variants exist so a test can say which
/// guard stopped a body, and so a mutant that merges two guards is visible. None carries key
/// material, a nonce or a byte of the body.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SealRefusal {
    /// The OS random source could not give a key: unreadable, short, or all zeroes.
    Entropy,
    /// A key has issued every nonce it has. Unreachable in practice (2^64 records) and still a
    /// refusal rather than a wrap.
    NonceSpace,
    /// No key exists for the context: it was never created, or it was crypto-erased.
    NoKey,
    /// The body is not a sealed prefix at all: too short, or the wrong magic.
    Malformed,
    /// The body's nonce is not the one the in-memory record's generation names: an older or a
    /// foreign copy of the record.
    Generation,
    /// The tag does not verify: the ciphertext, the tag or anything the associated data binds
    /// differs from what was sealed.
    Authentication,
    /// The cipher refused to seal (a plaintext longer than GCM admits).
    Cipher,
    /// A key was installed into a slot that already holds one.
    KeyHeld,
}

impl fmt::Display for SealRefusal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Entropy => "the OS random source gave no usable key",
            Self::NonceSpace => "the context's key has no nonce left",
            Self::NoKey => "no key exists for the context (never made, or crypto-erased)",
            Self::Malformed => "the body is not a sealed prefix",
            Self::Generation => "the body is not the generation the record names",
            Self::Authentication => "the body does not authenticate",
            Self::Cipher => "the cipher refused the plaintext",
            Self::KeyHeld => "a key already exists for the slot",
        })
    }
}

/// **What a sealed body is bound to.** Rebuilt by the reader from its own record, never read off a
/// medium.
#[derive(Clone, Copy)]
pub(crate) struct SealIdentity<'a> {
    /// The tenant and security context that wrote the prefix. The key is chosen by this pair.
    pub(crate) wrote: RequestIdentity,
    /// The tier the body lives in.
    pub(crate) tier: PrefixTier,
    /// The file name the body is published under.
    pub(crate) name: &'a str,
    /// How many positions the cache bytes cover.
    pub(crate) positions: u64,
    /// The prefix digest: the `StateKv` key hashed with the prefix's tokens.
    pub(crate) prefix: &'a [u8; 32],
}

impl SealIdentity<'_> {
    /// The canonical associated data. Fixed-width fields, and the one variable field is
    /// length-prefixed, so no two identities encode to the same bytes.
    fn associated(&self, generation: u64, plaintext: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(ASSOCIATED_DOMAIN.len() + 128 + self.name.len());
        out.extend_from_slice(&(ASSOCIATED_DOMAIN.len() as u64).to_be_bytes());
        out.extend_from_slice(ASSOCIATED_DOMAIN);
        out.extend_from_slice(SEALED_PREFIX_MAGIC);
        out.extend_from_slice(&self.wrote.tenant.get().to_be_bytes());
        out.extend_from_slice(&self.wrote.context.get().to_be_bytes());
        out.push(tier_tag(self.tier));
        out.extend_from_slice(&(self.name.len() as u64).to_be_bytes());
        out.extend_from_slice(self.name.as_bytes());
        out.extend_from_slice(&self.positions.to_be_bytes());
        out.extend_from_slice(self.prefix);
        out.extend_from_slice(&generation.to_be_bytes());
        out.extend_from_slice(&(plaintext as u64).to_be_bytes());
        out
    }
}

/// The byte a tier is named by in the associated data.
const fn tier_tag(tier: PrefixTier) -> u8 {
    match tier {
        PrefixTier::HostMemory => 1,
        PrefixTier::LocalDisk => 2,
        PrefixTier::RemoteDisk => 3,
    }
}

/// The nonce a generation names: four zero bytes, then the generation big-endian.
fn nonce_of(generation: u64) -> [u8; NONCE_BYTES] {
    let mut nonce = [0u8; NONCE_BYTES];
    if let Some(tail) = nonce.get_mut(NONCE_BYTES - 8..) {
        tail.copy_from_slice(&generation.to_be_bytes());
    }
    nonce
}

/// **A body being sealed window by window** ([`PrefixKeyRing::begin_seal`]): the nonce counter's generation, the
/// associated data the segments are bound to and how far the plaintext has been sealed.
pub(crate) struct SealStream {
    slot: (u64, u64),
    generation: u64,
    count: usize,
    total: usize,
    left: usize,
    next: usize,
    associated: Vec<u8>,
}

impl SealStream {
    /// The body's first bytes: the magic and the record's nonce, written before any window's frames.
    pub(crate) fn header(&self) -> [u8; HEADER_BYTES] {
        let mut header = [0u8; HEADER_BYTES];
        let (magic, nonce) = header.split_at_mut(SEALED_PREFIX_MAGIC.len());
        magic.copy_from_slice(SEALED_PREFIX_MAGIC);
        nonce.copy_from_slice(&nonce_of(self.generation));
        header
    }

    /// The generation the body is sealed at.
    pub(crate) const fn generation(&self) -> u64 {
        self.generation
    }

    /// The body's whole length: header, plaintext and a tag a segment.
    pub(crate) const fn body_bytes(&self) -> u64 {
        (HEADER_BYTES + self.total + self.count * TAG_BYTES) as u64
    }
}

/// **A body being opened window by window** ([`PrefixKeyRing::begin_open`]).
pub(crate) struct OpenStream {
    slot: (u64, u64),
    generation: u64,
    count: usize,
    total: usize,
    left: usize,
    next: usize,
    associated: Vec<u8>,
}

impl OpenStream {
    /// The plaintext's whole length.
    pub(crate) const fn plaintext_bytes(&self) -> usize {
        self.total
    }

    /// **Moves a stream nothing was opened through yet to segment `segment`** (ABI 60: a disk window read alone), so the
    /// next window opens from there. Every segment is bound by its own index, the segment count and the record's whole
    /// plaintext length, so a window of whole segments authenticates alone and is the body's bytes there.
    ///
    /// # Errors
    /// A stream already opened past its start, or a segment past the body's.
    pub(crate) fn skip_to(&mut self, segment: usize) -> Result<(), SealRefusal> {
        let skipped = segment
            .checked_mul(SEGMENT_BYTES)
            .filter(|bytes| self.next == 0 && segment < self.count && *bytes < self.total)
            .ok_or(SealRefusal::Malformed)?;
        self.next = segment;
        self.left = self.total - skipped;
        Ok(())
    }

    /// How many plaintext bytes the next window opens to when it carries at most `most` (a multiple of
    /// [`SEGMENT_BYTES`]), and how many file bytes it is: whole segments and their tags.
    pub(crate) fn window_for(&self, most: usize) -> (usize, usize) {
        let plain = self.left.min(most);
        let segments = plain
            .div_ceil(SEGMENT_BYTES)
            .max(usize::from(self.total == 0));
        (plain, plain + segments * TAG_BYTES)
    }
}

/// Where a key's 32 bytes come from. A function pointer so a test can give a source that fails.
pub(crate) type EntropySource = fn(&mut [u8]) -> std::io::Result<()>;

/// The OS random source. See the module documentation for why this one.
pub(crate) fn os_entropy(buffer: &mut [u8]) -> std::io::Result<()> {
    tenta_device::plugin::exchange_link::fill_random(buffer)
}

/// One security context's key: the cipher, the last nonce issued, and the sealed copies it covers.
struct ContextKey {
    cipher: Aes256Gcm,
    /// The last generation handed out. Zero means none yet.
    issued: u64,
    /// Every sealed copy this key covers that is still on a medium, by tier and name. When it
    /// empties, the key is erased.
    holds: BTreeSet<(PrefixTier, String)>,
}

impl fmt::Debug for ContextKey {
    /// Never the key. The count of copies is all a report needs.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ContextKey")
            .field("issued", &self.issued)
            .field("holds", &self.holds.len())
            .finish_non_exhaustive()
    }
}

/// **The keys of every security context that has a sealed prefix on a medium.**
///
/// In memory only. Dropping the ring drops every key, which is the crypto-erase at the end of a
/// process; [`Self::forget`] is the one at the end of a context's last record.
pub(crate) struct PrefixKeyRing {
    /// Boxed so a key stays at one heap address for its life: a `BTreeMap` moves its values when
    /// it rebalances, and every move of an unboxed cipher would leave an un-zeroized copy of the
    /// expanded key schedule behind (whose first two round keys are the raw key).
    keys: BTreeMap<(u64, u64), Box<ContextKey>>,
    entropy: EntropySource,
    /// How many keys this ring has erased, for a report and a test.
    erased: u64,
}

impl fmt::Debug for PrefixKeyRing {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PrefixKeyRing")
            .field("keys", &self.keys.len())
            .field("erased", &self.erased)
            .finish_non_exhaustive()
    }
}

impl Default for PrefixKeyRing {
    fn default() -> Self {
        Self::with_entropy(os_entropy)
    }
}

impl PrefixKeyRing {
    /// A ring drawing its keys from `entropy`.
    pub(crate) fn with_entropy(entropy: EntropySource) -> Self {
        Self {
            keys: BTreeMap::new(),
            entropy,
            erased: 0,
        }
    }

    fn slot(wrote: RequestIdentity) -> (u64, u64) {
        (wrote.tenant.get(), wrote.context.get())
    }

    /// A fresh key for a context, or the refusal that says the OS gave none.
    fn fresh_key(&self) -> Result<Box<ContextKey>, SealRefusal> {
        let bytes = self.fresh_raw()?;
        Self::key_of(&bytes, 0, BTreeSet::new())
    }

    /// **32 fresh bytes from this ring's random source**, refused as [`SealRefusal::Entropy`] when
    /// the source fails or answers zeroes: the raw key a persistent entry is sealed under and that
    /// the persistent manifest wraps (ADR-0056).
    pub(crate) fn fresh_raw(&self) -> Result<Zeroizing<[u8; 32]>, SealRefusal> {
        let mut bytes = Zeroizing::new([0u8; 32]);
        (self.entropy)(bytes.as_mut_slice()).map_err(|_| SealRefusal::Entropy)?;
        if bytes.iter().all(|byte| *byte == 0) {
            return Err(SealRefusal::Entropy);
        }
        Ok(bytes)
    }

    /// The boxed cipher of `raw`, having issued `issued` generations and covering `holds`.
    fn key_of(
        raw: &[u8; 32],
        issued: u64,
        holds: BTreeSet<(PrefixTier, String)>,
    ) -> Result<Box<ContextKey>, SealRefusal> {
        let cipher = Aes256Gcm::new_from_slice(raw).map_err(|_| SealRefusal::Entropy)?;
        Ok(Box::new(ContextKey {
            cipher,
            issued,
            holds,
        }))
    }

    /// **Installs `raw` as `wrote`'s key**, as having issued `issued` generations and covering
    /// `holds` — a key a persistent manifest unwrapped at start, which covers its one file, or a
    /// fresh one about to seal its first. Refused when the slot already holds a key: two keys for
    /// one slot would reuse a counter's nonces.
    pub(crate) fn install(
        &mut self,
        wrote: RequestIdentity,
        raw: &[u8; 32],
        issued: u64,
        holds: Option<(PrefixTier, &str)>,
    ) -> Result<(), SealRefusal> {
        let slot = Self::slot(wrote);
        if self.keys.contains_key(&slot) {
            return Err(SealRefusal::KeyHeld);
        }
        if raw.iter().all(|byte| *byte == 0) {
            return Err(SealRefusal::Entropy);
        }
        let holds = holds
            .into_iter()
            .map(|(tier, name)| (tier, name.to_owned()))
            .collect();
        self.keys.insert(slot, Self::key_of(raw, issued, holds)?);
        Ok(())
    }

    /// **Seals `plaintext` for `identity`**, answering the generation it was sealed at and the body
    /// to publish. The copy is counted against the context's key from here on; a caller whose
    /// publish then fails calls [`Self::forget`] for it.
    ///
    /// The body is `magic ‖ nonce_of(generation) ‖ frame₀ ‖ … ‖ frameₙ₋₁`, each frame one
    /// [`SEGMENT_BYTES`] segment's ciphertext and its tag, sealed in parallel (see [`segments`]).
    /// It is [`Self::begin_seal`] and one [`Self::seal_window`] over the whole plaintext.
    pub(crate) fn seal(
        &mut self,
        identity: &SealIdentity<'_>,
        plaintext: &[u8],
    ) -> Result<(u64, Vec<u8>), SealRefusal> {
        let mut stream = self.begin_seal(identity, plaintext.len())?;
        let mut body = Vec::with_capacity(plaintext.len() + SEAL_OVERHEAD);
        body.extend_from_slice(&stream.header());
        let mut frames = Vec::new();
        if let Err(refusal) = self.seal_window(&mut stream, plaintext, &mut frames) {
            self.abandon_seal(identity);
            return Err(refusal);
        }
        body.extend_from_slice(&frames);
        Ok((stream.generation, body))
    }

    /// **Begins sealing a body of `plaintext_length` bytes for `identity`** that is then given window by window
    /// ([`Self::seal_window`]) and written as `stream.header()` followed by every window's frames: the body
    /// [`Self::seal`] answers, byte for byte. The generation is spent and the copy counted against the context's
    /// key from here on; a caller that does not finish the body calls [`Self::abandon_seal`].
    ///
    /// # Errors
    /// No key could be made, no nonce is left, or the length has more segments than a nonce names.
    pub(crate) fn begin_seal(
        &mut self,
        identity: &SealIdentity<'_>,
        plaintext_length: usize,
    ) -> Result<SealStream, SealRefusal> {
        let slot = Self::slot(identity.wrote);
        if !self.keys.contains_key(&slot) {
            let key = self.fresh_key()?;
            self.keys.insert(slot, key);
        }
        let begun = self.begin_seal_under(slot, identity, plaintext_length);
        // A refused seal that leaves a key covering no copy erases it: a key exists only while a
        // body sealed under it is on a medium. Not reachable by a test: a first seal under a fresh
        // key refuses only for a plaintext beyond 2^32 segments.
        if begun.is_err() && self.keys.get(&slot).is_some_and(|key| key.holds.is_empty()) {
            self.keys.remove(&slot);
            self.erased = self.erased.saturating_add(1);
        }
        begun
    }

    /// [`Self::begin_seal`] once the context has a key.
    fn begin_seal_under(
        &mut self,
        slot: (u64, u64),
        identity: &SealIdentity<'_>,
        plaintext_length: usize,
    ) -> Result<SealStream, SealRefusal> {
        let key = self.keys.get_mut(&slot).ok_or(SealRefusal::NoKey)?;
        let generation = key.issued.checked_add(1).ok_or(SealRefusal::NonceSpace)?;
        // **The generation is spent before the cipher runs.** A seal that refuses part-way has
        // already used some of this generation's nonces over this plaintext; taking the same
        // generation again for a different plaintext would reuse them. Nothing of a refused body is
        // published, and a spent number costs nothing.
        key.issued = generation;
        let count = segment_count(plaintext_length)?;
        key.holds.insert((identity.tier, identity.name.to_owned()));
        Ok(SealStream {
            slot,
            generation,
            count,
            total: plaintext_length,
            left: plaintext_length,
            next: 0,
            associated: identity.associated(generation, plaintext_length),
        })
    }

    /// **Seals the next `window` of the body `stream` began**, appending its frames to `frames` (cleared first).
    /// A window is whole segments ([`SEGMENT_BYTES`]) except the last one, which ends the plaintext; windows are
    /// given in order and the segments of one are sealed in parallel.
    ///
    /// # Errors
    /// A window that is not whole segments or runs past the plaintext, a key that is gone or a cipher refusal.
    pub(crate) fn seal_window(
        &self,
        stream: &mut SealStream,
        window: &[u8],
        frames: &mut Vec<u8>,
    ) -> Result<(), SealRefusal> {
        let key = self.keys.get(&stream.slot).ok_or(SealRefusal::NoKey)?;
        let last = window.len() == stream.left;
        if window.len() > stream.left
            || (!last && !window.len().is_multiple_of(SEGMENT_BYTES))
            || (window.is_empty() && !(stream.total == 0 && stream.next == 0))
        {
            return Err(SealRefusal::Cipher);
        }
        let count = stream.count;
        let first = stream.next;
        let generation = stream.generation;
        let associated = &stream.associated;
        let segments_here = segments(window).count();
        frames.clear();
        frames.resize(window.len() + segments_here * TAG_BYTES, 0);
        let cipher = &key.cipher;
        let mut work: Vec<(usize, &[u8], &mut [u8])> = segments(window)
            .zip(frames.chunks_mut(SEGMENT_BYTES + TAG_BYTES))
            .enumerate()
            .map(|(index, (clear, frame))| (first + index, clear, frame))
            .collect();
        in_parallel(&mut work, |(index, clear, frame)| {
            let (message, tag) = frame.split_at_mut(clear.len());
            message.copy_from_slice(clear);
            let sealed = cipher
                .encrypt_inout_detached(
                    &segment_nonce(generation, *index)?.into(),
                    &segment_associated(associated, *index, count),
                    message.into(),
                )
                .map_err(|_| SealRefusal::Cipher)?;
            tag.copy_from_slice(sealed.as_slice());
            Ok(())
        })?;
        drop(work);
        stream.next += segments_here;
        stream.left -= window.len();
        Ok(())
    }

    /// **A body begun and not finished (or not published) is given up**: the copy is forgotten, and the key with it
    /// when it covered no other.
    pub(crate) fn abandon_seal(&mut self, identity: &SealIdentity<'_>) {
        self.forget(identity.wrote, identity.tier, identity.name);
    }

    /// **Opens a body sealed for `identity` at `generation`**, or refuses. A segment's plaintext is
    /// kept only after its tag verified over its ciphertext and every field of the associated data,
    /// and the whole is answered only when every segment verified.
    pub(crate) fn open(
        &self,
        identity: &SealIdentity<'_>,
        generation: u64,
        body: &[u8],
    ) -> Result<Vec<u8>, SealRefusal> {
        if body.len() < HEADER_BYTES {
            return Err(SealRefusal::Malformed);
        }
        let (header, frames) = body.split_at(HEADER_BYTES);
        let mut stream = self.begin_open(identity, generation, header, body.len() as u64)?;
        let mut plaintext = vec![0u8; stream.total];
        self.open_window(&mut stream, frames, &mut plaintext)?;
        Ok(plaintext)
    }

    /// **Begins opening a body of `body_length` bytes whose first [`HEADER_BYTES`] are `header`**, sealed for
    /// `identity` at `generation`: the header and the length are checked before the cipher is asked anything, and
    /// the body is then given window by window ([`Self::open_window`]).
    ///
    /// # Errors
    /// No key, a header that is not a sealed prefix's or not the generation's, or a length no plaintext frames to.
    pub(crate) fn begin_open(
        &self,
        identity: &SealIdentity<'_>,
        generation: u64,
        header: &[u8],
        body_length: u64,
    ) -> Result<OpenStream, SealRefusal> {
        let slot = Self::slot(identity.wrote);
        self.keys.get(&slot).ok_or(SealRefusal::NoKey)?;
        let body_length = usize::try_from(body_length).map_err(|_| SealRefusal::Malformed)?;
        if body_length < SEAL_OVERHEAD || header.len() != HEADER_BYTES {
            return Err(SealRefusal::Malformed);
        }
        let (magic, nonce) = header.split_at(SEALED_PREFIX_MAGIC.len());
        if magic != SEALED_PREFIX_MAGIC {
            return Err(SealRefusal::Malformed);
        }
        if generation == 0 || nonce != nonce_of(generation) {
            return Err(SealRefusal::Generation);
        }
        // The frame count follows from the length: every frame but the last is a whole segment and
        // its tag. A length that no plaintext length frames to is refused; one that does is bound
        // through the associated data, so a truncated or extended body fails the tag instead.
        let frames = body_length - HEADER_BYTES;
        let count = frames.div_ceil(SEGMENT_BYTES + TAG_BYTES).max(1);
        let plaintext_length = frames
            .checked_sub(count * TAG_BYTES)
            .ok_or(SealRefusal::Malformed)?;
        if segment_count(plaintext_length)? != count {
            return Err(SealRefusal::Malformed);
        }
        Ok(OpenStream {
            slot,
            generation,
            count,
            total: plaintext_length,
            left: plaintext_length,
            next: 0,
            associated: identity.associated(generation, plaintext_length),
        })
    }

    /// **Opens the next window of the body `stream` began**: `frames` is the next whole frames of the file and
    /// `plaintext` the bytes they open to (see [`OpenStream::window_for`]). Nothing of `plaintext` is to be used
    /// unless every window of the body opened.
    ///
    /// # Errors
    /// A window that does not frame to `plaintext`, a key that is gone or a tag that does not verify.
    pub(crate) fn open_window(
        &self,
        stream: &mut OpenStream,
        frames: &[u8],
        plaintext: &mut [u8],
    ) -> Result<(), SealRefusal> {
        let key = self.keys.get(&stream.slot).ok_or(SealRefusal::NoKey)?;
        let segments_here = segments_mut(plaintext).count();
        let last = plaintext.len() == stream.left;
        if plaintext.len() > stream.left
            || (!last && !plaintext.len().is_multiple_of(SEGMENT_BYTES))
            || frames.len() != plaintext.len() + segments_here * TAG_BYTES
            || (plaintext.is_empty() && !(stream.total == 0 && stream.next == 0))
        {
            return Err(SealRefusal::Malformed);
        }
        let count = stream.count;
        let first = stream.next;
        let generation = stream.generation;
        let associated = &stream.associated;
        let cipher = &key.cipher;
        let mut work: Vec<(usize, &[u8], &mut [u8])> = frames
            .chunks(SEGMENT_BYTES + TAG_BYTES)
            .zip(segments_mut(plaintext))
            .enumerate()
            .map(|(index, (frame, clear))| (first + index, frame, clear))
            .collect();
        in_parallel(&mut work, |(index, frame, clear)| {
            let (ciphertext, tag) = frame.split_at(clear.len());
            let tag: [u8; TAG_BYTES] = tag.try_into().map_err(|_| SealRefusal::Malformed)?;
            clear.copy_from_slice(ciphertext);
            cipher
                .decrypt_inout_detached(
                    &segment_nonce(generation, *index)?.into(),
                    &segment_associated(associated, *index, count),
                    (*clear).into(),
                    &tag.into(),
                )
                .map_err(|_| SealRefusal::Authentication)
        })?;
        drop(work);
        stream.next += segments_here;
        stream.left -= plaintext.len();
        Ok(())
    }

    /// **[`Self::open_window`] over ciphertext already in its place** (the disk read back, AMD's pipeline of 2026-11-17):
    /// `plaintext` holds the window's ciphertext, each segment's where its plaintext goes, and `tags` its segments' tags
    /// in order; every segment is authenticated and decrypted in place, in parallel, so no frame is copied.
    pub(crate) fn open_window_in_place(
        &self,
        stream: &mut OpenStream,
        plaintext: &mut [u8],
        tags: &[[u8; TAG_BYTES]],
    ) -> Result<(), SealRefusal> {
        let key = self.keys.get(&stream.slot).ok_or(SealRefusal::NoKey)?;
        let segments_here = segments_mut(plaintext).count();
        let last = plaintext.len() == stream.left;
        if plaintext.len() > stream.left
            || (!last && !plaintext.len().is_multiple_of(SEGMENT_BYTES))
            || tags.len() != segments_here
            || (plaintext.is_empty() && !(stream.total == 0 && stream.next == 0))
        {
            return Err(SealRefusal::Malformed);
        }
        let count = stream.count;
        let first = stream.next;
        let generation = stream.generation;
        let associated = &stream.associated;
        let cipher = &key.cipher;
        let mut work: Vec<(usize, &[u8; TAG_BYTES], &mut [u8])> = tags
            .iter()
            .zip(segments_mut(plaintext))
            .enumerate()
            .map(|(index, (tag, clear))| (first + index, tag, clear))
            .collect();
        in_parallel(&mut work, |(index, tag, clear)| {
            cipher
                .decrypt_inout_detached(
                    &segment_nonce(generation, *index)?.into(),
                    &segment_associated(associated, *index, count),
                    (*clear).into(),
                    &(**tag).into(),
                )
                .map_err(|_| SealRefusal::Authentication)
        })?;
        drop(work);
        stream.next += segments_here;
        stream.left -= plaintext.len();
        Ok(())
    }

    /// **The copy `(tier, name)` of `wrote`'s context is gone.** When it was the context's last,
    /// the key is dropped: crypto-erase.
    pub(crate) fn forget(&mut self, wrote: RequestIdentity, tier: PrefixTier, name: &str) {
        let slot = Self::slot(wrote);
        let empty = self.keys.get_mut(&slot).is_some_and(|key| {
            key.holds.remove(&(tier, name.to_owned()));
            key.holds.is_empty()
        });
        if empty {
            // Dropping the cipher overwrites the AES round keys and the GHASH key (`zeroize`).
            self.keys.remove(&slot);
            self.erased = self.erased.saturating_add(1);
        }
    }

    /// How many contexts hold a key right now.
    pub(crate) fn live_keys(&self) -> usize {
        self.keys.len()
    }

    /// How many keys this ring has erased.
    pub(crate) const fn erased_keys(&self) -> u64 {
        self.erased
    }
}

/// **A directory this process holds as a prefix tier**: the exclusive lock on
/// [`PREFIX_LOCK_NAME`], and what opening it deleted.
///
/// Shared by every runtime of this process that names the same directory — a server of several
/// models builds one runtime per model over one directory — and released when
/// the last of them is dropped. Another **process** is refused the directory while it is held: its
/// bodies would be sealed under keys this process can never have, and the purge at its open would
/// delete this process's bodies from under it without either being told.
#[derive(Debug)]
struct HeldDirectory {
    /// Held for its lock, released by the drop.
    lock: std::fs::File,
    /// Prefix-tier names found and deleted when this process first opened the directory.
    purged: usize,
}

impl Drop for HeldDirectory {
    /// Unlocks before the file closes. The lock belongs to the open file, not to this descriptor of it: a child process
    /// another thread is starting holds a copy of every descriptor until it runs its program, and a close alone leaves
    /// the directory locked until then.
    fn drop(&mut self) {
        let _ = fs2::FileExt::unlock(&self.lock);
    }
}

/// **Deletes what earlier runs left of ephemeral prefix tiers under `root`** (the review of 61a57bea9, its Low 2: since each
/// served model's tier sits in its own directory, a crashed run's files in the old root, or under a model no longer served,
/// were never purged): `root` and each directory directly under it, as [`SealedMedium`]'s open purges its own (locked for
/// the purge, prefix-tier names only), skipping a directory this process holds, one another process holds (its lock
/// refused) and a persistent tier's (its manifest's rows are its own). Answers how many files went.
pub(crate) fn purge_left_tiers(root: &Path) -> usize {
    let mut directories = vec![root.to_path_buf()];
    if let Ok(entries) = std::fs::read_dir(root) {
        directories.extend(
            entries
                .flatten()
                .filter(|entry| entry.file_type().is_ok_and(|kind| kind.is_dir()))
                .map(|entry| entry.path()),
        );
    }
    let held = HELD
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .iter()
        .filter(|(_, weak)| weak.strong_count() > 0)
        .map(|(path, _)| path.clone())
        .collect::<Vec<_>>();
    let mut purged = 0;
    for directory in directories {
        let Ok(canonical) = std::fs::canonicalize(&directory) else {
            continue;
        };
        if held.contains(&canonical)
            || canonical
                .join(crate::prefix_persist::MANIFEST_NAME)
                .exists()
        {
            continue;
        }
        if let Ok(left) = SealedMedium::hold(&canonical) {
            purged += left.purged;
        }
    }
    purged
}

/// The directories this process holds, by canonical path. A `Weak` so the last runtime to drop its
/// medium releases the lock.
static HELD: std::sync::Mutex<BTreeMap<PathBuf, std::sync::Weak<HeldDirectory>>> =
    std::sync::Mutex::new(BTreeMap::new());

/// The next runtime identity a medium's names are prefixed with, unique in this process.
static NEXT_WRITER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// **Whether `name` is one a prefix tier writes**, by any build: this one's
/// `prefix-{writer:016x}-{handle:016x}`, the content-addressed `prefix-{64 hex}` of the builds from
/// 2026-08-28 to N4, and the `prefix-{handle:016x}` before that, each optionally with the
/// `.publishing` staging suffix. Anything else in the directory — `prefix-notes.txt` of the
/// operator's own — is not this tier's and is never deleted (the third N4 critic).
pub(crate) fn is_a_prefix_tier_name(name: &str) -> bool {
    let Some(rest) = name.strip_prefix(PREFIX_NAME_PREFIX) else {
        return false;
    };
    let stem = rest.strip_suffix(".publishing").unwrap_or(rest);
    let hex = |part: &str, width: usize| {
        part.len() == width && part.bytes().all(|byte| byte.is_ascii_hexdigit())
    };
    match stem.split_once('-') {
        Some((writer, handle)) => hex(writer, 16) && hex(handle, 16),
        None => hex(stem, 16) || hex(stem, 64),
    }
}

/// A fresh writer identity for one runtime's media. See [`SealedMedium::open`].
///
/// A per-process random base plus a counter, so two processes whose directory lock does not exclude
/// each other (a filesystem whose `flock` is local to one host) still do not write the same names
/// with near certainty; the base falls back to the process id when the random source fails.
pub(crate) fn next_writer() -> u64 {
    static BASE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let base = *BASE.get_or_init(|| {
        let mut bytes = [0u8; 8];
        if os_entropy(&mut bytes).is_ok() {
            u64::from_be_bytes(bytes)
        } else {
            u64::from(std::process::id()) << 32
        }
    });
    base.wrapping_add(NEXT_WRITER.fetch_add(1, std::sync::atomic::Ordering::Relaxed))
}

/// **One runtime's view of a directory it writes sealed bodies into.**
///
/// The first runtime of this process to open a directory locks it and deletes every name a prefix
/// tier writes in it, unread: the sealed bodies of a previous run (no key for them exists anywhere) and the
/// plaintext files the builds before slice N4 wrote. Every runtime writes its bodies under
/// `prefix-{writer}-…`, and dropping its medium deletes exactly those.
#[derive(Debug)]
pub(crate) struct SealedMedium {
    store: FileBlockStore,
    directory: PathBuf,
    /// `Some` for the value's whole life; taken in `Drop` under [`HELD`], so the last runtime of a
    /// directory closes its lock before another thread of this process can look the directory up.
    held: Option<std::sync::Arc<HeldDirectory>>,
    /// `prefix-{writer:016x}-`: the names this runtime owns in the directory.
    own: String,
    /// **A persistent medium** (ADR-0056): opened without the purge and
    /// dropped without deleting anything — its files outlive the process, and the manifest beside
    /// them says which are whose.
    persistent: bool,
}

impl SealedMedium {
    /// Opens `directory` for the runtime `writer` (from [`next_writer`]). A refusal names the
    /// directory and the reason, never a key.
    pub(crate) fn open(directory: &Path, writer: u64) -> Result<Self, String> {
        std::fs::create_dir_all(directory)
            .map_err(|error| format!("{} cannot be created: {error}", directory.display()))?;
        let canonical = std::fs::canonicalize(directory)
            .map_err(|error| format!("{} cannot be resolved: {error}", directory.display()))?;
        // Before the table is locked: every way `open` can refuse after `hold` succeeds is gone, so
        // a freshly held directory is never released outside the table's lock.
        let store = FileBlockStore::open(&canonical).map_err(|error| format!("{error:?}"))?;
        let held = {
            let mut table = HELD
                .lock()
                .map_err(|_| "the table of held prefix directories is poisoned".to_owned())?;
            match table.get(&canonical).and_then(std::sync::Weak::upgrade) {
                Some(held) => held,
                None => {
                    let held = std::sync::Arc::new(Self::hold(&canonical)?);
                    table.insert(canonical.clone(), std::sync::Arc::downgrade(&held));
                    held
                }
            }
        };
        Ok(Self {
            store,
            directory: canonical,
            held: Some(held),
            own: format!("{PREFIX_NAME_PREFIX}{writer:016x}-"),
            persistent: false,
        })
    }

    /// **Opens `directory` as a persistent medium** (`--prefix-cache-disk-persist`, ADR-0054
    /// amendment of 2026-10-25): created owner-only (`0700`) where it does not exist and made so
    /// where it does, locked to this process like any prefix tier's directory, and **nothing in it
    /// is deleted** — what an earlier run left is the manifest's to judge
    /// ([`crate::prefix_persist`]). A refusal names the directory and the reason, never a key.
    pub(crate) fn open_persistent(directory: &Path, writer: u64) -> Result<Self, String> {
        crate::osfs::create_private_dir(directory, true)
            .map_err(|error| format!("{} cannot be created: {error}", directory.display()))?;
        crate::osfs::restrict_dir(directory).map_err(|error| {
            format!("{} cannot be made owner-only: {error}", directory.display())
        })?;
        let canonical = std::fs::canonicalize(directory)
            .map_err(|error| format!("{} cannot be resolved: {error}", directory.display()))?;
        let store = FileBlockStore::open(&canonical).map_err(|error| format!("{error:?}"))?;
        let held = {
            let mut table = HELD
                .lock()
                .map_err(|_| "the table of held prefix directories is poisoned".to_owned())?;
            if table
                .get(&canonical)
                .and_then(std::sync::Weak::upgrade)
                .is_some()
            {
                return Err(format!(
                    "{} is already a persistent prefix tier of this process: each served model \
                     keeps its own",
                    canonical.display()
                ));
            }
            let held = std::sync::Arc::new(Self::lock(&canonical)?);
            table.insert(canonical.clone(), std::sync::Arc::downgrade(&held));
            held
        };
        Ok(Self {
            store,
            directory: canonical,
            held: Some(held),
            own: format!("{PREFIX_NAME_PREFIX}{writer:016x}-"),
            persistent: true,
        })
    }

    /// The directory this medium writes into.
    pub(crate) fn directory(&self) -> &Path {
        &self.directory
    }

    /// **Every name in the directory a prefix tier writes** ([`is_a_prefix_tier_name`]), its
    /// staging names included, or `None` when the directory cannot be listed.
    pub(crate) fn tier_names(&self) -> Option<Vec<String>> {
        let entries = std::fs::read_dir(&self.directory).ok()?;
        Some(
            entries
                .flatten()
                .filter_map(|entry| entry.file_name().into_string().ok())
                .filter(|name| is_a_prefix_tier_name(name))
                .collect(),
        )
    }

    /// The length of the regular file published under `name` (a link is not followed), or `None`.
    pub(crate) fn file_length(&self, name: &str) -> Option<u64> {
        let metadata = std::fs::symlink_metadata(self.directory.join(name)).ok()?;
        metadata.file_type().is_file().then_some(metadata.len())
    }

    /// Locks `directory` for this process, deleting nothing.
    fn lock(directory: &Path) -> Result<HeldDirectory, String> {
        let lock_path = directory.join(PREFIX_LOCK_NAME);
        let lock = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&lock_path)
            .map_err(|error| format!("{} cannot be opened: {error}", lock_path.display()))?;
        fs2::FileExt::try_lock_exclusive(&lock).map_err(|error| {
            format!(
                "{} cannot be locked for this process ({error}): another process holds it, or the \
                 filesystem does not lock; give each server its own directory",
                directory.display()
            )
        })?;
        Ok(HeldDirectory { lock, purged: 0 })
    }

    /// Locks `directory` for this process and deletes what a previous run left.
    fn hold(directory: &Path) -> Result<HeldDirectory, String> {
        let mut held = Self::lock(directory)?;
        let (purged, unremoved) = Self::purge(directory, PREFIX_NAME_PREFIX).ok_or_else(|| {
            format!(
                "{} cannot be listed to delete what an earlier run left",
                directory.display()
            )
        })?;
        if unremoved > 0 {
            // A leftover this process cannot delete may be a plaintext `TFPREFX1` file of a build
            // before N4. Serving over it would leave a prompt readable on the medium behind a
            // server that says it seals, so the tier is refused and the operator told.
            return Err(format!(
                "{} holds {unremoved} prefix file(s) left by an earlier run that cannot be \
                 deleted; they may hold prompts in the clear. Remove them, or give the tier \
                 another directory",
                directory.display()
            ));
        }
        held.purged = purged;
        Ok(held)
    }

    /// Deletes every entry of `directory` whose name starts with `prefix` and is a name a prefix tier
    /// writes ([`is_a_prefix_tier_name`]), without reading it.
    /// Answers how many went and how many could not be removed.
    fn purge(directory: &Path, prefix: &str) -> Option<(usize, usize)> {
        let entries = std::fs::read_dir(directory).ok()?;
        let mut purged = 0;
        let mut unremoved = 0;
        for entry in entries.flatten() {
            let name = entry.file_name();
            if !name
                .to_str()
                .is_some_and(|name| name.starts_with(prefix) && is_a_prefix_tier_name(name))
            {
                continue;
            }
            // `symlink_metadata`: a link named `prefix-*` is removed as a link, and whatever it
            // points at is not followed, read or touched. A directory of that name is left and
            // counted, since removing it would mean walking into it.
            let is_directory = std::fs::symlink_metadata(entry.path())
                .is_ok_and(|metadata| metadata.file_type().is_dir());
            if !is_directory && std::fs::remove_file(entry.path()).is_ok() {
                purged += 1;
            } else {
                unremoved += 1;
            }
        }
        Some((purged, unremoved))
    }

    /// The bytes published under `name` when it is a regular file of exactly `length` bytes, or
    /// nothing. A link is not followed and never more than `length + 1` bytes are read, so a body
    /// replaced by a larger file, a link to a device or anything but what was published is a miss.
    pub(crate) fn read_exact_length(&self, name: &str, length: u64) -> Option<Vec<u8>> {
        let path = self.directory.join(name);
        let metadata = std::fs::symlink_metadata(&path).ok()?;
        if !metadata.file_type().is_file() || metadata.len() != length {
            return None;
        }
        let mut body = Vec::with_capacity(usize::try_from(length).ok()?);
        std::fs::File::open(&path)
            .ok()?
            .take(length.saturating_add(1))
            .read_to_end(&mut body)
            .ok()?;
        (body.len() as u64 == length).then_some(body)
    }

    /// Publishes under `name` atomically, and makes it durable, the body `write` puts into the staging file piece
    /// by piece: a refusal of `write` installs nothing.
    pub(crate) fn publish_with(
        &mut self,
        name: &str,
        write: impl FnOnce(&mut std::fs::File) -> std::io::Result<()>,
    ) -> bool {
        self.store.publish_with(name, write).is_ok() && self.store.barrier().is_ok()
    }

    /// Publishes `body` under `name` atomically and makes it durable.
    pub(crate) fn publish(&mut self, name: &str, body: &[u8]) -> bool {
        self.publish_with(name, |file| std::io::Write::write_all(file, body))
    }

    /// Removes `name`. A name that is not there is not an error.
    pub(crate) fn remove(&mut self, name: &str) -> bool {
        self.store.remove(name).is_ok()
    }

    /// How many leftover prefix-tier names this process's first open of the directory deleted.
    pub(crate) fn purged(&self) -> usize {
        self.held.as_ref().map_or(0, |held| held.purged)
    }
}

/// **The file published under `name` in `directory`, opened for reading**, when it is a regular file of exactly `length`
/// bytes (a link is not followed): the body is then read in windows, never more than `length` bytes of it. It needs only
/// the directory, so the disk worker serves reads with it while a stream holds the medium.
pub(crate) fn open_exact_length_in(
    directory: &std::path::Path,
    name: &str,
    length: u64,
) -> Option<std::fs::File> {
    let path = directory.join(name);
    let metadata = std::fs::symlink_metadata(&path).ok()?;
    if !metadata.file_type().is_file() || metadata.len() != length {
        return None;
    }
    std::fs::File::open(&path).ok()
}

impl Drop for SealedMedium {
    /// Every body this runtime wrote is already unreadable once its key ring is gone; this unlinks
    /// them as well, while the lock still says the directory is this process's.
    fn drop(&mut self) {
        if !self.persistent {
            let _ = Self::purge(&self.directory, &self.own);
        }
        match HELD.lock() {
            Ok(table) => {
                drop(self.held.take());
                drop(table);
            }
            Err(_) => drop(self.held.take()),
        }
    }
}

#[cfg(test)]
mod tests {
    //! The seal alone, without a driver: every guard [`PrefixKeyRing::open`] has, one at a time.
    //! The same guards through the serving driver and a real directory are in `crate::tests`.

    use super::*;
    use tenta_core_types::{SecurityContextId, TenantId};

    fn who(tenant: u64, context: u64) -> RequestIdentity {
        RequestIdentity {
            tenant: TenantId::new(tenant).expect("a tenant"),
            context: SecurityContextId::new(context).expect("a context"),
        }
    }

    const PREFIX: [u8; 32] = [7u8; 32];
    const OTHER_PREFIX: [u8; 32] = [8u8; 32];

    fn identity<'a>(
        wrote: RequestIdentity,
        name: &'a str,
        prefix: &'a [u8; 32],
    ) -> SealIdentity<'a> {
        SealIdentity {
            wrote,
            tier: PrefixTier::LocalDisk,
            name,
            positions: 512,
            prefix,
        }
    }

    /// A plaintext that is recognisable anywhere it lands: a marker, then a counting pattern.
    fn plaintext() -> Vec<u8> {
        let mut bytes = b"MARKER-PROMPT-TOKENS-0123456789".to_vec();
        bytes.extend((0..4096u32).flat_map(u32::to_le_bytes));
        bytes
    }

    /// A plaintext of `segments` whole segments and a tail, every byte distinct enough to notice a misplaced one.
    fn streamed_plaintext(segments: usize, tail: usize) -> Vec<u8> {
        (0..segments * SEGMENT_BYTES + tail)
            .map(|at| (at.wrapping_mul(31) >> 3) as u8)
            .collect()
    }

    /// A body sealed window by window under one key is the same length as the whole seal and opens, window by
    /// window, to the same plaintext; the whole open of the streamed body agrees.
    #[test]
    fn a_body_sealed_in_windows_opens_in_windows_and_whole() {
        for (segments, tail, window_segments) in [
            (0, 0, 1),
            (0, 100, 1),
            (2, 0, 1),
            (2, 77, 1),
            (5, 123, 2),
            (9, 1, 8),
        ] {
            let clear = streamed_plaintext(segments, tail);
            let mut ring = PrefixKeyRing::default();
            let id = identity(who(1, 1), "prefix-0000000000000002", &PREFIX);
            let mut stream = ring.begin_seal(&id, clear.len()).expect("begun");
            let mut body = stream.header().to_vec();
            let mut frames = Vec::new();
            let mut from = 0;
            loop {
                let to = (from + window_segments * SEGMENT_BYTES).min(clear.len());
                ring.seal_window(&mut stream, &clear[from..to], &mut frames)
                    .expect("a window");
                body.extend_from_slice(&frames);
                from = to;
                if from == clear.len() {
                    break;
                }
            }
            assert_eq!(body.len() as u64, stream.body_bytes());
            let generation = stream.generation();
            assert_eq!(ring.open(&id, generation, &body).expect("whole"), clear);
            let mut opening = ring
                .begin_open(&id, generation, &body[..HEADER_BYTES], body.len() as u64)
                .expect("begun");
            let mut opened = vec![0u8; opening.plaintext_bytes()];
            let (mut at, mut file_at) = (0, HEADER_BYTES);
            loop {
                let (plain, file) = opening.window_for(window_segments * SEGMENT_BYTES);
                ring.open_window(
                    &mut opening,
                    &body[file_at..file_at + file],
                    &mut opened[at..at + plain],
                )
                .expect("a window opens");
                at += plain;
                file_at += file;
                if at == opened.len() {
                    break;
                }
            }
            assert_eq!(file_at, body.len());
            assert_eq!(opened, clear);
        }
    }

    /// **What unsealing costs alone** (a measurement, not a gate: `cargo test --release -p tenta-serving --lib --features
    /// fixture -- --ignored unsealing_costs --nocapture`): a 2 GiB body sealed in memory, then opened window by window
    /// (`SEAL_WINDOW_BYTES`, its segments in parallel) into a buffer touched beforehand, and the zeroed allocation of that
    /// buffer alone.
    #[test]
    #[ignore = "a measurement"]
    fn unsealing_costs() {
        let gib = |bytes: usize, took: std::time::Duration| {
            bytes as f64 / took.as_secs_f64() / f64::from(1 << 30)
        };
        let clear: Vec<u8> = (0..(2_usize << 30)).map(|at| at as u8).collect();
        let mut ring = PrefixKeyRing::default();
        let id = identity(who(1, 1), "prefix-0000000000000009", &PREFIX);
        let mut stream = ring.begin_seal(&id, clear.len()).expect("begun");
        let mut body = stream.header().to_vec();
        let mut frames = Vec::new();
        let started = std::time::Instant::now();
        for window in clear.chunks(SEAL_WINDOW_BYTES) {
            ring.seal_window(&mut stream, window, &mut frames)
                .expect("a window");
            body.extend_from_slice(&frames);
        }
        eprintln!("seal {:.2} GiB/s", gib(clear.len(), started.elapsed()));
        let generation = stream.generation();
        for round in 0..3 {
            let started = std::time::Instant::now();
            let mut opened = vec![0u8; clear.len()];
            opened.iter_mut().step_by(4096).for_each(|byte| *byte = 1);
            let zeroed = started.elapsed();
            let mut opening = ring
                .begin_open(&id, generation, &body[..HEADER_BYTES], body.len() as u64)
                .expect("begun");
            let started = std::time::Instant::now();
            let (mut at, mut file_at) = (0, HEADER_BYTES);
            while at < opened.len() {
                let (plain, file) = opening.window_for(SEAL_WINDOW_BYTES);
                ring.open_window(
                    &mut opening,
                    &body[file_at..file_at + file],
                    &mut opened[at..at + plain],
                )
                .expect("a window opens");
                at += plain;
                file_at += file;
            }
            let unsealed = started.elapsed();
            assert!(opened == clear);
            eprintln!(
                "round {round}: unseal {:.2} GiB/s ({:.0} ms), allocation touched {:.0} ms",
                gib(clear.len(), unsealed),
                unsealed.as_secs_f64() * 1e3,
                zeroed.as_secs_f64() * 1e3
            );
        }
    }

    /// The streamed body is the whole seal's, byte for byte, under a key that gives the same nonces.
    #[test]
    fn a_streamed_body_has_the_framing_of_the_whole_seal() {
        let clear = streamed_plaintext(3, 50);
        let id = identity(who(1, 1), "prefix-0000000000000003", &PREFIX);
        let mut whole_ring = PrefixKeyRing::default();
        let (generation, whole) = whole_ring.seal(&id, &clear).expect("whole");
        let mut stream = whole_ring.begin_seal(&id, clear.len()).expect("begun");
        let mut streamed = stream.header().to_vec();
        let mut frames = Vec::new();
        whole_ring
            .seal_window(&mut stream, &clear, &mut frames)
            .expect("one window");
        streamed.extend_from_slice(&frames);
        assert_eq!(streamed.len(), whole.len());
        assert_eq!(stream.generation(), generation + 1);
        // the second body is another generation: only its nonce field and ciphertext differ in length-preserving ways
        assert_eq!(
            &streamed[..SEALED_PREFIX_MAGIC.len()],
            &whole[..SEALED_PREFIX_MAGIC.len()]
        );
    }

    /// A window opened out of order, with a flipped byte, or from a body of another length is refused, and a window
    /// that is not whole segments is refused before the cipher runs.
    #[test]
    fn a_windowed_open_refuses_what_a_whole_open_refuses() {
        let clear = streamed_plaintext(2, 10);
        let mut ring = PrefixKeyRing::default();
        let id = identity(who(1, 1), "prefix-0000000000000004", &PREFIX);
        let (generation, body) = ring.seal(&id, &clear).expect("sealed");
        let open_all = |ring: &PrefixKeyRing, body: &[u8]| -> Result<(), SealRefusal> {
            let mut opening =
                ring.begin_open(&id, generation, &body[..HEADER_BYTES], body.len() as u64)?;
            let mut out = vec![0u8; opening.plaintext_bytes()];
            let (mut at, mut file_at) = (0, HEADER_BYTES);
            while at < out.len() {
                let (plain, file) = opening.window_for(SEGMENT_BYTES);
                ring.open_window(
                    &mut opening,
                    &body[file_at..file_at + file],
                    &mut out[at..at + plain],
                )?;
                at += plain;
                file_at += file;
            }
            Ok(())
        };
        assert_eq!(open_all(&ring, &body), Ok(()));
        let mut flipped = body.clone();
        flipped[HEADER_BYTES + SEGMENT_BYTES + TAG_BYTES + 5] ^= 1;
        assert_eq!(open_all(&ring, &flipped), Err(SealRefusal::Authentication));
        assert!(matches!(
            open_all(&ring, &body[..body.len() - 1]),
            Err(SealRefusal::Authentication | SealRefusal::Malformed)
        ));
        let mut opening = ring
            .begin_open(&id, generation, &body[..HEADER_BYTES], body.len() as u64)
            .expect("begun");
        let mut out = vec![0u8; SEGMENT_BYTES - 1];
        assert_eq!(
            ring.open_window(
                &mut opening,
                &body[HEADER_BYTES..HEADER_BYTES + SEGMENT_BYTES - 1 + TAG_BYTES],
                &mut out
            ),
            Err(SealRefusal::Malformed)
        );
        // segments swapped: the second segment's frame where the first is expected
        let mut opening = ring
            .begin_open(&id, generation, &body[..HEADER_BYTES], body.len() as u64)
            .expect("begun");
        let second = HEADER_BYTES + SEGMENT_BYTES + TAG_BYTES;
        let mut out = vec![0u8; SEGMENT_BYTES];
        assert_eq!(
            ring.open_window(
                &mut opening,
                &body[second..second + SEGMENT_BYTES + TAG_BYTES],
                &mut out
            ),
            Err(SealRefusal::Authentication)
        );
    }

    #[test]
    fn a_sealed_body_opens_to_what_was_sealed_and_carries_none_of_it() {
        let mut ring = PrefixKeyRing::default();
        let id = identity(who(1, 1), "prefix-0000000000000001", &PREFIX);
        let (generation, body) = ring.seal(&id, &plaintext()).expect("sealed");
        assert_eq!(body.len(), plaintext().len() + SEAL_OVERHEAD);
        assert_eq!(
            ring.open(&id, generation, &body).expect("opened"),
            plaintext()
        );
        // No 8-byte window of the plaintext survives anywhere in the body.
        let clear = plaintext();
        for window in clear.windows(8) {
            assert!(
                !body.windows(8).any(|candidate| candidate == window),
                "a window of the plaintext is in the sealed body"
            );
        }
    }

    /// **Every byte of the body is covered**: magic and nonce by the framing checks, ciphertext and
    /// tag by the tag. Flipping any one of them refuses.
    #[test]
    fn a_flipped_byte_anywhere_in_the_body_is_refused() {
        let mut ring = PrefixKeyRing::default();
        let id = identity(who(1, 1), "prefix-0000000000000001", &PREFIX);
        let (generation, body) = ring.seal(&id, &plaintext()[..64]).expect("sealed");
        for index in 0..body.len() {
            let mut tampered = body.clone();
            tampered[index] ^= 0x01;
            let refused = ring.open(&id, generation, &tampered);
            let expected = if index < SEALED_PREFIX_MAGIC.len() {
                SealRefusal::Malformed
            } else if index < SEALED_PREFIX_MAGIC.len() + NONCE_BYTES {
                SealRefusal::Generation
            } else {
                SealRefusal::Authentication
            };
            assert_eq!(refused, Err(expected), "byte {index} flipped");
        }
        // A truncated body and an extended one are refused too.
        assert_eq!(
            ring.open(&id, generation, &body[..body.len() - 1]),
            Err(SealRefusal::Authentication)
        );
        let mut longer = body.clone();
        longer.push(0);
        assert_eq!(
            ring.open(&id, generation, &longer),
            Err(SealRefusal::Authentication)
        );
        assert_eq!(
            ring.open(&id, generation, &body[..SEAL_OVERHEAD - 1]),
            Err(SealRefusal::Malformed)
        );
    }

    /// **Every field of the associated data is bound**: the same body opened under an identity that
    /// differs in any one field is refused before a byte of plaintext exists.
    #[test]
    fn every_field_of_the_associated_data_is_bound() {
        let mut ring = PrefixKeyRing::default();
        let wrote = who(1, 1);
        let name = "prefix-0000000000000001";
        let id = identity(wrote, name, &PREFIX);
        let (generation, body) = ring.seal(&id, &plaintext()).expect("sealed");
        // The same tenant and context, so the same key: only the associated data differs.
        let variants: Vec<(&str, SealIdentity<'_>)> = vec![
            (
                "tier",
                SealIdentity {
                    tier: PrefixTier::RemoteDisk,
                    ..id
                },
            ),
            (
                "name",
                SealIdentity {
                    name: "prefix-0000000000000002",
                    ..id
                },
            ),
            (
                "positions",
                SealIdentity {
                    positions: 511,
                    ..id
                },
            ),
            (
                "prefix digest",
                SealIdentity {
                    prefix: &OTHER_PREFIX,
                    ..id
                },
            ),
        ];
        for (field, variant) in variants {
            assert_eq!(
                ring.open(&variant, generation, &body),
                Err(SealRefusal::Authentication),
                "a body opened with another {field} was not refused"
            );
        }
        // The generation names the nonce, and a body of generation `g` is not generation `g + 1`.
        assert_eq!(
            ring.open(&id, generation + 1, &body),
            Err(SealRefusal::Generation)
        );
        assert_eq!(ring.open(&id, 0, &body), Err(SealRefusal::Generation));
        // The control: the identity it was sealed for opens it.
        assert!(ring.open(&id, generation, &body).is_ok());
    }

    /// **The tenant and the context are bound twice**: they choose the key, and they are in the
    /// associated data. Another context has another key, so its open refuses on the key; the
    /// associated-data binding is shown by giving a second context the first one's key slot.
    #[test]
    fn a_body_of_one_context_does_not_open_as_another() {
        let mut ring = PrefixKeyRing::default();
        let name = "prefix-0000000000000001";
        let first = identity(who(1, 1), name, &PREFIX);
        let second = identity(who(1, 2), name, &PREFIX);
        let other_tenant = identity(who(2, 1), name, &PREFIX);
        let (generation, body) = ring.seal(&first, &plaintext()).expect("sealed");
        assert_eq!(
            ring.open(&second, generation, &body),
            Err(SealRefusal::NoKey),
            "a context with no key opened another context's body"
        );
        // Now the second context has a key of its own, and the first body still does not open.
        let (_, _) = ring
            .seal(
                &SealIdentity {
                    name: "prefix-0000000000000002",
                    ..second
                },
                b"x",
            )
            .expect("sealed");
        assert_eq!(
            ring.open(&second, generation, &body),
            Err(SealRefusal::Authentication)
        );
        assert_eq!(
            ring.open(&other_tenant, generation, &body),
            Err(SealRefusal::NoKey)
        );
        // Associated data alone: a ring whose key for (1, 2) is the key for (1, 1).
        let moved = ring.keys.remove(&(1, 1)).expect("the first key");
        ring.keys.insert((1, 2), moved);
        assert_eq!(
            ring.open(&second, generation, &body),
            Err(SealRefusal::Authentication),
            "the context is not bound into the associated data"
        );
    }

    /// **A copy of a record put back over a newer one is refused**: the replay of an older
    /// generation into the same name, tier and context.
    #[test]
    fn an_older_generation_of_the_same_record_is_refused() {
        let mut ring = PrefixKeyRing::default();
        let id = identity(who(1, 1), "prefix-0000000000000001", &PREFIX);
        let (old, old_body) = ring.seal(&id, &plaintext()).expect("sealed");
        let (new, new_body) = ring.seal(&id, &plaintext()).expect("sealed again");
        assert!(new > old);
        assert_ne!(
            old_body, new_body,
            "two seals of one plaintext are one ciphertext"
        );
        assert_eq!(ring.open(&id, new, &old_body), Err(SealRefusal::Generation));
        // The nonce in the header is not trusted: a replayed body with its nonce rewritten to the
        // new generation still fails on the tag.
        let mut rewritten = old_body.clone();
        rewritten[SEALED_PREFIX_MAGIC.len()..SEALED_PREFIX_MAGIC.len() + NONCE_BYTES]
            .copy_from_slice(&nonce_of(new));
        assert_eq!(
            ring.open(&id, new, &rewritten),
            Err(SealRefusal::Authentication)
        );
        assert!(ring.open(&id, new, &new_body).is_ok());
    }

    /// **Nonces are unique per key**: ten thousand seals of the same plaintext under one key use ten
    /// thousand distinct nonces, strictly increasing, and no two bodies are equal.
    #[test]
    fn every_seal_under_one_key_uses_a_new_nonce() {
        let mut ring = PrefixKeyRing::default();
        let id = identity(who(1, 1), "prefix-0000000000000001", &PREFIX);
        let mut nonces = BTreeSet::new();
        let mut bodies = BTreeSet::new();
        let mut last = 0;
        for _ in 0..10_000 {
            let (generation, body) = ring.seal(&id, b"the same plaintext").expect("sealed");
            assert!(generation > last, "a generation did not move forward");
            last = generation;
            let nonce =
                body[SEALED_PREFIX_MAGIC.len()..SEALED_PREFIX_MAGIC.len() + NONCE_BYTES].to_vec();
            assert!(nonces.insert(nonce), "a nonce was used twice under one key");
            assert!(bodies.insert(body), "a body repeated under one key");
        }
    }

    /// **Two contexts have two keys**: the same plaintext, name and generation seal to different
    /// bodies, which is what a context sharing another's key would not give.
    #[test]
    fn two_contexts_seal_under_two_keys() {
        let mut ring = PrefixKeyRing::default();
        let name = "prefix-0000000000000001";
        let (first_generation, first) = ring
            .seal(&identity(who(1, 1), name, &PREFIX), &plaintext())
            .expect("sealed");
        // Associated data equal but for the context; the bodies differ in the ciphertext, not only
        // in the tag, which only a different key stream gives.
        let (second_generation, second) = ring
            .seal(&identity(who(1, 2), name, &PREFIX), &plaintext())
            .expect("sealed");
        assert_eq!(first_generation, second_generation);
        assert_ne!(
            first[SEAL_OVERHEAD - TAG_BYTES..first.len() - TAG_BYTES],
            second[SEAL_OVERHEAD - TAG_BYTES..second.len() - TAG_BYTES]
        );
        assert_eq!(ring.live_keys(), 2);
    }

    /// **Crypto-erase**: when a context's last copy is forgotten its key goes, and a body sealed
    /// under it never opens again — not even after the context seals something new.
    #[test]
    fn forgetting_the_last_copy_erases_the_key_and_the_body_stays_unreadable() {
        let mut ring = PrefixKeyRing::default();
        let wrote = who(1, 1);
        let first = identity(wrote, "prefix-0000000000000001", &PREFIX);
        let second = identity(wrote, "prefix-0000000000000002", &PREFIX);
        let (generation, body) = ring.seal(&first, &plaintext()).expect("sealed");
        let (_, _) = ring.seal(&second, &plaintext()).expect("sealed");
        ring.forget(wrote, PrefixTier::LocalDisk, "prefix-0000000000000001");
        assert_eq!(
            ring.live_keys(),
            1,
            "the key went while a copy was still held"
        );
        ring.forget(wrote, PrefixTier::LocalDisk, "prefix-0000000000000002");
        assert_eq!(ring.live_keys(), 0, "the last copy went and the key stayed");
        assert_eq!(ring.erased_keys(), 1);
        assert_eq!(
            ring.open(&first, generation, &body),
            Err(SealRefusal::NoKey)
        );
        // A new key for the same context: the old body still does not open, and the new counter
        // starts again under a key that never sealed that nonce.
        let (again, _) = ring.seal(&first, &plaintext()).expect("sealed");
        assert_eq!(again, 1);
        assert_eq!(
            ring.open(&first, generation, &body),
            Err(SealRefusal::Authentication)
        );
    }

    /// **A process that ends takes every key with it**: a ring dropped and a new one made is the
    /// restart, and nothing the first sealed opens under the second.
    #[test]
    fn a_new_ring_cannot_open_what_an_old_one_sealed() {
        let id = identity(who(1, 1), "prefix-0000000000000001", &PREFIX);
        let (generation, body) = {
            let mut ring = PrefixKeyRing::default();
            ring.seal(&id, &plaintext()).expect("sealed")
        };
        let mut restarted = PrefixKeyRing::default();
        assert_eq!(
            restarted.open(&id, generation, &body),
            Err(SealRefusal::NoKey)
        );
        let (_, _) = restarted.seal(&id, b"anything").expect("sealed");
        assert_eq!(
            restarted.open(&id, generation, &body),
            Err(SealRefusal::Authentication)
        );
    }

    fn failing_entropy(_: &mut [u8]) -> std::io::Result<()> {
        Err(std::io::Error::other("no entropy in this test"))
    }

    fn zero_entropy(buffer: &mut [u8]) -> std::io::Result<()> {
        buffer.fill(0);
        Ok(())
    }

    /// **No key, no body**: a random source that fails or answers zeroes is a refusal, and there is
    /// no unsealed fallback for the caller to take.
    #[test]
    fn a_ring_without_entropy_seals_nothing() {
        let id = identity(who(1, 1), "prefix-0000000000000001", &PREFIX);
        for source in [failing_entropy as EntropySource, zero_entropy] {
            let mut ring = PrefixKeyRing::with_entropy(source);
            assert_eq!(ring.seal(&id, &plaintext()), Err(SealRefusal::Entropy));
            assert_eq!(ring.live_keys(), 0);
        }
    }

    /// **A key never reaches a formatted string**: the ring's and the key's `Debug`, and every
    /// refusal's `Display`, are checked against the key's own bytes and their hex.
    #[test]
    fn no_key_byte_reaches_a_formatted_string() {
        fn fixed(buffer: &mut [u8]) -> std::io::Result<()> {
            for (index, byte) in buffer.iter_mut().enumerate() {
                *byte = 0xA0 ^ index as u8;
            }
            Ok(())
        }
        let mut ring = PrefixKeyRing::with_entropy(fixed);
        let id = identity(who(1, 1), "prefix-0000000000000001", &PREFIX);
        let (_, _) = ring.seal(&id, b"x").expect("sealed");
        let mut key = [0u8; 32];
        fixed(&mut key).expect("the fixed key");
        let hex: String = key.iter().map(|byte| format!("{byte:02x}")).collect();
        let decimal = format!("{:?}", &key[..4]);
        let mut rendered = vec![format!("{ring:?}")];
        rendered.extend(ring.keys.values().map(|key| format!("{key:?}")));
        for refusal in [
            SealRefusal::Entropy,
            SealRefusal::NonceSpace,
            SealRefusal::NoKey,
            SealRefusal::Malformed,
            SealRefusal::Generation,
            SealRefusal::Authentication,
            SealRefusal::Cipher,
            SealRefusal::KeyHeld,
        ] {
            rendered.push(format!("{refusal} {refusal:?}"));
        }
        for text in rendered {
            assert!(!text.contains(&hex[..16]), "{text}");
            assert!(!text.contains(decimal.trim_matches(['[', ']'])), "{text}");
        }
    }

    /// A plaintext of two and a half segments, distinct in every segment.
    fn long_plaintext() -> Vec<u8> {
        (0..(SEGMENT_BYTES * 5 / 2) as u32)
            .map(|index| (index.wrapping_mul(2_654_435_761) >> 13) as u8)
            .collect()
    }

    /// **A body of several segments opens whole, and every segment is bound to its place**: a
    /// segment's ciphertext or tag flipped, two segments swapped, the last one dropped, one
    /// repeated, or a segment of another body of the same key put in its place, and the body is
    /// refused.
    #[test]
    fn a_body_of_several_segments_is_bound_segment_by_segment() {
        let mut ring = PrefixKeyRing::default();
        let id = identity(who(1, 1), "prefix-0000000000000001", &PREFIX);
        let clear = long_plaintext();
        let (generation, body) = ring.seal(&id, &clear).expect("sealed");
        let frame = SEGMENT_BYTES + TAG_BYTES;
        assert_eq!(segment_count(clear.len()), Ok(3));
        assert_eq!(body.len(), HEADER_BYTES + clear.len() + 3 * TAG_BYTES);
        assert_eq!(ring.open(&id, generation, &body).expect("opened"), clear);

        // A flipped byte in each segment's ciphertext and each segment's tag.
        for at in [
            HEADER_BYTES + 5,
            HEADER_BYTES + frame - 1,
            HEADER_BYTES + frame + 7,
            HEADER_BYTES + 2 * frame - 1,
            HEADER_BYTES + 2 * frame + 3,
            body.len() - 1,
        ] {
            let mut tampered = body.clone();
            tampered[at] ^= 0x80;
            assert_eq!(
                ring.open(&id, generation, &tampered),
                Err(SealRefusal::Authentication),
                "byte {at} flipped"
            );
        }
        let header = &body[..HEADER_BYTES];
        let first = &body[HEADER_BYTES..HEADER_BYTES + frame];
        let second = &body[HEADER_BYTES + frame..HEADER_BYTES + 2 * frame];
        let last = &body[HEADER_BYTES + 2 * frame..];
        let swapped = [header, second, first, last].concat();
        assert_eq!(
            ring.open(&id, generation, &swapped),
            Err(SealRefusal::Authentication)
        );
        let dropped = [header, first, second].concat();
        assert_eq!(
            ring.open(&id, generation, &dropped),
            Err(SealRefusal::Authentication)
        );
        let repeated = [header, first, first, last].concat();
        assert_eq!(
            ring.open(&id, generation, &repeated),
            Err(SealRefusal::Authentication)
        );
        // A segment of another body under the same key, at the same index.
        let (other_generation, other) = ring.seal(&id, &clear).expect("sealed again");
        let spliced = [
            header,
            &other[HEADER_BYTES..HEADER_BYTES + frame],
            second,
            last,
        ]
        .concat();
        assert_eq!(
            ring.open(&id, generation, &spliced),
            Err(SealRefusal::Authentication)
        );
        assert!(ring.open(&id, other_generation, &other).is_ok());
    }

    /// **A body with a trailing empty frame is refused**: two whole segments and sixteen more
    /// bytes, which a reader that derived the frame count loosely would read as a third, empty
    /// segment and ignore. (The second N4 critic: removing both the frame-count check and the
    /// segment count from the associated data passed every other test.)
    #[test]
    fn a_body_with_a_trailing_empty_frame_is_refused() {
        let mut ring = PrefixKeyRing::default();
        let id = identity(who(1, 1), "prefix-0000000000000001", &PREFIX);
        let clear = vec![0x5Au8; 2 * SEGMENT_BYTES];
        let (generation, body) = ring.seal(&id, &clear).expect("sealed");
        assert_eq!(body.len(), HEADER_BYTES + 2 * (SEGMENT_BYTES + TAG_BYTES));
        let mut extended = body.clone();
        extended.extend_from_slice(&[0u8; TAG_BYTES]);
        assert!(ring.open(&id, generation, &extended).is_err());
        assert_eq!(ring.open(&id, generation, &body).expect("opened"), clear);
    }

    /// **No two segments of any two bodies under one key share a nonce**: the segment index and the
    /// generation are both in it.
    #[test]
    fn segment_nonces_are_unique_across_segments_and_generations() {
        let mut seen = BTreeSet::new();
        for generation in 1..=64u64 {
            for index in 0..64usize {
                assert!(
                    seen.insert(segment_nonce(generation, index).expect("a nonce")),
                    "generation {generation} segment {index} repeats a nonce"
                );
            }
        }
        assert_eq!(segment_nonce(9, 0), Ok(nonce_of(9)));
        assert!(segment_nonce(1, 1 << 32).is_err());
    }

    /// **An empty plaintext is one empty segment**, and it still authenticates.
    #[test]
    fn an_empty_plaintext_seals_to_one_tag() {
        let mut ring = PrefixKeyRing::default();
        let id = identity(who(1, 1), "prefix-0000000000000001", &PREFIX);
        let (generation, body) = ring.seal(&id, &[]).expect("sealed");
        assert_eq!(body.len(), SEAL_OVERHEAD);
        assert_eq!(ring.open(&id, generation, &body), Ok(Vec::new()));
        let mut tampered = body.clone();
        tampered[HEADER_BYTES] ^= 1;
        assert_eq!(
            ring.open(&id, generation, &tampered),
            Err(SealRefusal::Authentication)
        );
    }

    /// **Only names a prefix tier writes are purged**: this build's, the two earlier builds', and
    /// their staging names; an operator's `prefix-notes.txt` is not one.
    #[test]
    fn only_names_a_prefix_tier_writes_are_its_own() {
        for ours in [
            "prefix-0000000000000001-00000000000000a2",
            "prefix-0000000000000001-00000000000000a2.publishing",
            "prefix-29a3f2fd9e35570c327eaba6c9e8d6d317576e59556ba7c4fbe0953a0fef6aa3",
            "prefix-29a3f2fd9e35570c327eaba6c9e8d6d317576e59556ba7c4fbe0953a0fef6aa3.publishing",
            "prefix-00000000000000ff",
        ] {
            assert!(is_a_prefix_tier_name(ours), "{ours}");
        }
        for theirs in [
            "prefix-notes.txt",
            "prefix-",
            "prefix-0000000000000001-",
            "prefix-0000000000000001-00000000000000a2.bak",
            "prefix-000000000000001",
            "prefix-0000000000000001-00000000000000a2-00",
            ".tenta-prefix.lock",
            "notes-0000000000000001",
        ] {
            assert!(!is_a_prefix_tier_name(theirs), "{theirs}");
        }
    }

    /// **A directory let go is free at once, a copy of its descriptor open elsewhere or not.** The copy stands for the one a
    /// child process holds between its start and its program: other tests start children beside
    /// this one, and a tier opened again in that moment was refused its own directory.
    ///
    /// **Mutation.** Drop the unlock from `HeldDirectory`'s drop: the second hold is refused.
    #[test]
    fn a_directory_let_go_is_free_though_a_child_holds_its_descriptor() {
        let directory =
            std::env::temp_dir().join(format!("tenta-let-go-test-{}", std::process::id()));
        std::fs::create_dir_all(&directory).expect("the directory");
        let held = SealedMedium::hold(&directory).expect("the first hold");
        let the_childs = held.lock.try_clone().expect("a copy of the descriptor");
        assert!(SealedMedium::hold(&directory).is_err(), "held twice");
        drop(held);
        SealedMedium::hold(&directory).expect("a directory let go was still locked");
        drop(the_childs);
        let _ = std::fs::remove_dir_all(&directory);
    }

    /// **A key that has issued every nonce refuses instead of wrapping.**
    #[test]
    fn a_key_with_no_nonce_left_refuses() {
        let mut ring = PrefixKeyRing::default();
        let wrote = who(1, 1);
        let id = identity(wrote, "prefix-0000000000000001", &PREFIX);
        let (_, _) = ring.seal(&id, b"x").expect("sealed");
        if let Some(key) = ring.keys.get_mut(&(1, 1)) {
            key.issued = u64::MAX;
        }
        assert_eq!(ring.seal(&id, b"x"), Err(SealRefusal::NonceSpace));
    }
}
