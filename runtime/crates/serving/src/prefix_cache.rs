// =============================================================================
// File: prefix_cache.rs
// Description: The serving road's prefix cache (ADR-0052): which published prompt prefix a request
//              attaches, where on the chunk grid, which one a request publishes, and which ones go
//              back under pressure.
// Example: let hit = cache.lookup(scope, &tokens, chunk);
// =============================================================================

//! The rules here are arithmetic and bookkeeping, kept apart from the runtime that calls the
//! backend so a test reaches every one of them without a seat:
//!
//! - [`hit_positions`]: a hit is the matched whole blocks, capped one token below the prompt and
//!   rounded **down to the chunk grid**, and at least one chunk — so the prompt's remaining chunks
//!   start exactly where a cold prefill's would (fp8-cache-invariance §2).
//! - [`publish_positions`]: a request publishes the part of its prompt the prompt kernels wrote on
//!   the chunk grid from position zero, rounded down to the grid, and at least one chunk.
//! - [`GridFrontier`]: how much of a seat that is, carried from one request on a seat to the next.
//! - [`PrefixScope`]: whose prefixes a request may reach, ADR-0009's three policies.
//! - [`SharedPrefixes`]: the tree, the handle numbers, the pins and the counters.
//! - [`BlockKey`], [`root_key`], [`block_keys`]: **every block is content-addressed from the
//!   first day** — a chain digest of the prefix's tokens over a root that names the model, its
//!   processors, its configuration (for a tensor group `composition::composed_versions`, which
//!   carries the group's composition), its window and the scope (tenant, context). A tier below the
//!   device names a block by this and nothing else.
//! - [`PrefixBlockTier`]: the interface every tier below the device shares (ADR-0052 decision 9,
//!   ADR-0054): a prefix's transfer image leaving the device is demoted to it, and a lookup that
//!   misses the device asks it. Host memory (L2) and a local disk (L3) are
//!   [`crate::prefix_tiers::HostTiers`]; [`DropTier`] is a deployment that keeps nothing below the
//!   device; a remote cache server (L4) is one more implementation (design only).

use crate::execute::{PrefixSharing, RequestIdentity};
use sha2::{Digest, Sha256};
use std::sync::Arc;
use tenta_cache::BlockRadix;
use tenta_device::plugin::repr::PrefixShareRepr;
use tenta_request_runtime::intake::PinnedVersions;

/// **A block's content address**: SHA-256 over its scope's root and every token of its path.
pub type BlockKey = [u8; 32];

/// **The root of every chain of one scope under one set of pins.** Two models, two tokenizers, two
/// configurations (a tensor group's composition included), two windows or two scopes never share a
/// root, so their blocks never share an address.
#[must_use]
pub fn root_key(versions: &PinnedVersions, scope: PrefixScope) -> BlockKey {
    let mut hasher = Sha256::new();
    hasher.update(b"tenta-prefix-block-root-v3\0");
    hasher.update(versions.model().digest());
    hasher.update(versions.processors().digest());
    hasher.update(versions.configuration().digest());
    hasher.update((versions.context_window() as u64).to_le_bytes());
    match scope {
        PrefixScope::Context { tenant, context } => {
            hasher.update([0]);
            hasher.update(tenant.to_le_bytes());
            hasher.update(context.to_le_bytes());
        }
        PrefixScope::Tenant { tenant } => {
            hasher.update([1]);
            hasher.update(tenant.to_le_bytes());
        }
        PrefixScope::All => hasher.update([2]),
    }
    hasher.finalize().into()
}

/// **The content address of every whole block of `tokens`**, chained: block `i`'s key is the digest
/// of block `i - 1`'s key and its own tokens, so a key names the whole prefix up to it.
#[must_use]
pub fn block_keys(root: &BlockKey, tokens: &[u32]) -> Vec<BlockKey> {
    let mut previous = *root;
    tokens
        // Whole blocks only: the remainder that does not fill a block has no address.
        .chunks(SHARED_BLOCK_TOKENS)
        .take(tokens.len() / SHARED_BLOCK_TOKENS)
        .map(|block| {
            let mut hasher = Sha256::new();
            hasher.update(b"tenta-prefix-block-v1\0");
            hasher.update(previous);
            for token in block {
                hasher.update(token.to_le_bytes());
            }
            previous = hasher.finalize().into();
            previous
        })
        .collect()
}

/// **What a tier below the device keeps an image under** (ADR-0054): the chain key of the prefix's
/// deepest block, the scope and its root the key was chained over, the whole blocks of tokens the
/// prefix holds, and whether its image carries a recurrent snapshot page.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TierEntry {
    pub key: BlockKey,
    pub scope: PrefixScope,
    pub root: BlockKey,
    pub tokens: Vec<u32>,
    pub snapshot: bool,
}

impl TierEntry {
    /// The positions the entry's image holds.
    #[must_use]
    pub fn positions(&self) -> usize {
        self.tokens.len()
    }
}

/// **How a tier takes an image as it leaves the device** ([`PrefixBlockTier::begin_demotion`]).
pub enum Demotion {
    /// Nothing is read: the tier keeps nothing of an image this size.
    Decline,
    /// The whole image is handed over, once read ([`PrefixBlockTier::demote`]): a tier that keeps it in memory.
    Whole,
    /// The image is handed over window by window as it is read, and never held whole by the caller.
    Stream(Box<dyn ImageStream>),
}

/// **An image given to a tier in windows**, in order, the last one ending it. Dropping the stream before
/// [`Self::finish`] gives the image up: the tier keeps nothing of it.
pub trait ImageStream {
    /// The next bytes of the image; `false` when the tier gave the image up (the caller stops reading).
    fn window(&mut self, bytes: &[u8]) -> bool;

    /// The image is complete; `false` when the tier could not take it.
    fn finish(self: Box<Self>) -> bool;
}

/// **An image given to a tier as windows a move pool exported** (ABI 55: a prefix larger than the memory tier leaves the
/// device window by window, each in the pool's registered chunks, and the disk worker seals each as it comes), in order,
/// the last one ending it. Nothing waits: a window is handed over whole and its chunks go back to the pool when the worker
/// is done with them. Dropping the stream before [`Self::finish`] gives the image up: the tier keeps nothing of it.
pub trait ChunkStream {
    /// The next window of the image; `false` when the tier gave the image up.
    fn push(&mut self, window: Arc<TierBytes>) -> bool;

    /// The image is complete; `false` when the tier could not take it.
    fn finish(self: Box<Self>) -> bool;
}

/// **Where a tier entry's image is now.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TierPlace {
    /// In this process's memory (L2): an import can take it at once.
    Memory,
    /// Only on the local disk (L3): a prefetch has to read it into memory first.
    Disk,
    /// Being read from the disk into memory now.
    Moving,
}

/// **A lower tier's hit**: which entry, the positions it ends at, and where its image is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TierHit {
    pub entry: u64,
    pub positions: usize,
    pub place: TierPlace,
}

/// **An image a tier below the device keeps** (ADR-0054; ABI 54): its bytes in this process's heap, or in host regions
/// registered for asynchronous moves (group 44), parts of chunks in order with the last one used in part. Every reader
/// (the serve loop's import, the disk worker's seal, the remote tier's worker) walks it in windows
/// ([`Self::windows`]), so a region-backed image is never copied to be read; a window that would cross two regions is
/// put together in a buffer of its own.
pub struct TierBytes {
    parts: ImageParts,
    len: usize,
}

enum ImageParts {
    Heap(Vec<u8>),
    Regions(Vec<Arc<tenta_device::plugin::ffi::RegionPart>>),
}

impl std::fmt::Debug for TierBytes {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let regions = match &self.parts {
            ImageParts::Heap(_) => 0,
            ImageParts::Regions(regions) => regions.len(),
        };
        formatter
            .debug_struct("TierBytes")
            .field("len", &self.len)
            .field("regions", &regions)
            .finish()
    }
}

impl TierBytes {
    /// An image in the heap.
    #[must_use]
    pub fn heap(bytes: Vec<u8>) -> Self {
        Self {
            len: bytes.len(),
            parts: ImageParts::Heap(bytes),
        }
    }

    /// **An image of `len` bytes in `regions`, in order**, or `None` when they cannot hold it or one of them would hold
    /// none of it.
    #[must_use]
    pub fn in_regions(
        regions: Vec<Arc<tenta_device::plugin::ffi::RegionPart>>,
        len: usize,
    ) -> Option<Self> {
        let mut left = len;
        for region in &regions {
            let size = usize::try_from(region.len()).ok()?;
            if left == 0 || size == 0 {
                return None;
            }
            left = left.saturating_sub(size);
        }
        (left == 0).then_some(Self {
            parts: ImageParts::Regions(regions),
            len,
        })
    }

    /// The image's length.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether the image holds no byte.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// **The host memory the image holds**: its length in the heap, every part of a region it lives in whole (the last one's
    /// unused tail included), which is what the memory tier charges under its budget.
    #[must_use]
    pub fn held_bytes(&self) -> usize {
        match &self.parts {
            ImageParts::Heap(_) => self.len,
            ImageParts::Regions(regions) => regions
                .iter()
                .map(|region| usize::try_from(region.len()).unwrap_or(usize::MAX))
                .fold(0_usize, usize::saturating_add),
        }
    }

    /// Whether the image lives in registered regions (moved asynchronously, ABI 54).
    #[must_use]
    pub const fn in_regions_held(&self) -> bool {
        matches!(self.parts, ImageParts::Regions(_))
    }

    /// The regions the image lives in, in order (none for a heap image).
    #[must_use]
    pub fn regions(&self) -> &[Arc<tenta_device::plugin::ffi::RegionPart>] {
        match &self.parts {
            ImageParts::Heap(_) => &[],
            ImageParts::Regions(regions) => regions,
        }
    }

    /// The image's contiguous pieces, in order.
    fn pieces(&self) -> impl Iterator<Item = &[u8]> {
        let mut left = self.len;
        let regions: &[Arc<tenta_device::plugin::ffi::RegionPart>] = match &self.parts {
            ImageParts::Heap(_) => &[],
            ImageParts::Regions(regions) => regions,
        };
        let heap = match &self.parts {
            ImageParts::Heap(bytes) => Some(bytes.as_slice()),
            ImageParts::Regions(_) => None,
        };
        heap.into_iter().chain(regions.iter().map(move |region| {
            let bytes = region.bytes();
            let take = left.min(bytes.len());
            left -= take;
            bytes.get(..take).unwrap_or(&[])
        }))
    }

    /// **The image in windows of `most` bytes each but the last**, in order: borrowed where a window lies inside one
    /// piece, put together where it crosses two. An empty image is one empty window.
    pub fn windows(&self, most: usize) -> impl Iterator<Item = std::borrow::Cow<'_, [u8]>> {
        Windows {
            pieces: Box::new(self.pieces()),
            current: &[],
            most: most.max(1),
            left: self.len,
            empty: self.len == 0,
        }
    }

    /// The image's bytes in one buffer (a copy for a region-backed image).
    #[must_use]
    pub fn to_vec(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(self.len);
        for piece in self.pieces() {
            bytes.extend_from_slice(piece);
        }
        bytes
    }

    /// The image's bytes as one owned buffer: the heap buffer itself, or a copy of a region-backed image.
    #[must_use]
    pub fn into_vec(self) -> Vec<u8> {
        match self.parts {
            ImageParts::Heap(bytes) => bytes,
            ImageParts::Regions(_) => self.to_vec(),
        }
    }
}

struct Windows<'a> {
    pieces: Box<dyn Iterator<Item = &'a [u8]> + 'a>,
    current: &'a [u8],
    most: usize,
    left: usize,
    empty: bool,
}

impl<'a> Iterator for Windows<'a> {
    type Item = std::borrow::Cow<'a, [u8]>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.empty {
            self.empty = false;
            return Some(std::borrow::Cow::Borrowed(&[]));
        }
        if self.left == 0 {
            return None;
        }
        let want = self.most.min(self.left);
        while self.current.is_empty() {
            self.current = self.pieces.next()?;
        }
        if self.current.len() >= want {
            let (window, rest) = self.current.split_at(want);
            self.current = rest;
            self.left -= want;
            return Some(std::borrow::Cow::Borrowed(window));
        }
        let mut window = Vec::with_capacity(want);
        while window.len() < want {
            while self.current.is_empty() {
                self.current = self.pieces.next()?;
            }
            let take = (want - window.len()).min(self.current.len());
            let (part, rest) = self.current.split_at(take);
            window.extend_from_slice(part);
            self.current = rest;
        }
        self.left -= want;
        Some(std::borrow::Cow::Owned(window))
    }
}

impl PartialEq for TierBytes {
    fn eq(&self, other: &Self) -> bool {
        self.len == other.len && self.windows(1 << 20).eq(other.windows(1 << 20))
    }
}

impl Eq for TierBytes {}

/// **What asking a tier for an entry's image answers.**
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TierFetch {
    /// The image, in memory.
    Ready(std::sync::Arc<TierBytes>),
    /// A prefetch from below is under way; ask again.
    Pending,
    /// The tier no longer holds the entry, or could not read it back: a miss.
    Gone,
}

/// **What the tiers below the device did, summed over one runtime** (ADR-0054).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TierCounts {
    /// Images a tier took as they left the device.
    pub demoted: u64,
    /// Of those, the seat images (ABI 49 group 43) of idle seats that cannot rewind, and the images taken in windows
    /// straight to the disk, never held whole in host memory.
    pub seat_images: u64,
    pub streamed: u64,
    /// Evictions a tier already held the image of, so nothing was exported.
    pub kept: u64,
    /// Images a tier declined (larger than every budget, or no tier at all).
    pub declined: u64,
    /// Lookups that found an entry in memory, and on the disk.
    pub memory_hits: u64,
    pub disk_hits: u64,
    /// Images written to the disk, and writes that failed.
    pub spilled: u64,
    pub spill_failed: u64,
    /// Images read back from the disk, and reads that failed (a miss, never wrong bytes).
    pub loaded: u64,
    pub load_failed: u64,
    /// Images dropped from memory with no disk copy, and files erased (crypto-erase).
    pub memory_dropped: u64,
    /// **Memory copies given up because a durable copy is on the disk** (nothing lost), images kept in memory past its
    /// budget because the disk was taking every image it may (moved down once one lands, never dropped), and heap
    /// images copied into a move pool's chunks off the loop for their import.
    pub memory_released: u64,
    pub held_back: u64,
    pub restaged: u64,
    pub disk_erased: u64,
    /// Imports that landed in a seat, and imports the backend answered as a miss.
    pub imported: u64,
    pub import_missed: u64,
    /// Microseconds the serve loop spent exporting images from the device, and importing them.
    pub export_micros: u64,
    pub import_micros: u64,
    /// Opens that waited at the head of the queue for a prefetch from the disk while other
    /// requests ran (`PrefixPrefetching`).
    pub prefetch_waits: u64,
    /// Bytes held in memory and on the disk now, and the entries held.
    pub memory_bytes: u64,
    pub disk_bytes: u64,
    pub entries: u64,
    /// **A persistent disk tier's start** (ADR-0056): rows restored, rows
    /// dropped with their files (another model's pins, or a row or file that did not check), and
    /// files no row named, deleted.
    pub restored: u64,
    pub restore_dropped: u64,
    pub restore_orphans: u64,
    /// Persisted rows past a disk image bound this run's yield set ([`crate::prefix_tiers::TierBudgets::disk_bound_yielded`]):
    /// kept on the disk and in the manifest for a later run, never offered in this one.
    pub restore_kept_unusable: u64,
    /// Restored files the worker authenticated in full since, and those that did not authenticate
    /// (dropped: a miss, never an answer).
    pub verified: u64,
    pub verify_failed: u64,
    /// **The remote tier** (L4): images written to the cache server and writes that failed or
    /// were refused, lookups that found an entry there, images fetched and fetches that failed
    /// (a miss, never wrong bytes), calls skipped because the circuit breaker was open, and the
    /// bytes each way.
    pub remote_puts: u64,
    pub remote_put_failed: u64,
    pub remote_hits: u64,
    pub remote_fetched: u64,
    pub remote_fetch_failed: u64,
    pub remote_skipped: u64,
    pub remote_put_bytes: u64,
    pub remote_fetch_bytes: u64,
}

/// **The tier a cached prefix leaving the device is offered to, and a lower-tier lookup asks.**
///
/// The interface every tier below the device shares (ADR-0052 decision 9, ADR-0054): host memory
/// (L2) and a local disk (L3) are [`crate::prefix_tiers::HostTiers`]; a remote cache server (L4) is
/// one more implementation (design only). A tier holds **transfer images** — a prefix handle's
/// key/value bytes and, for a model whose seats cannot rewind, its snapshot page, as ABI 28's
/// `export_prefix` writes them — under the chain key of the prefix's deepest block, and never
/// interprets them. [`DropTier`] is the tier of a deployment that keeps nothing below the device.
/// A remote tier's frames must be sealed with AEAD — the tensor exchange link's frames are
/// authenticated and not encrypted, which is not enough for a cache of another context's key/value
/// bytes.
pub trait PrefixBlockTier: std::fmt::Debug {
    /// The tier's name, for the operator's lines.
    fn tier(&self) -> &'static str;

    /// **Whether this tier keeps anything at all**: a tier that keeps nothing is offered nothing,
    /// so no image is exported for it.
    fn accepts(&self) -> bool {
        false
    }

    /// **The host memory this tier may keep images in** (zero for a tier that keeps none in memory): what a move pool
    /// whose chunks become this tier's images is held under (ABI 54).
    fn memory_budget(&self) -> u64 {
        0
    }

    /// Counts the time one export from the device took (the serve loop's share of a demotion).
    fn note_export(&mut self, _took: std::time::Duration) {}

    /// Counts an open that waits at the head of its queue for a prefetch from below.
    fn note_prefetch_wait(&mut self) {}

    /// **Whether a prefix of `positions` positions is worth exporting to this tier** (critic M4):
    /// `false` once an image at least that long was declined as larger than every budget, so the
    /// serve loop does not copy out what the tier will refuse.
    fn offered(&self, _positions: usize) -> bool {
        true
    }

    /// **Whether this tier already keeps the chain `key` names**, marking it used: an eviction then
    /// exports nothing.
    fn holds(&mut self, _key: &BlockKey) -> bool {
        false
    }

    /// **Gives the images in memory nobody used since `after` before `now` to the disk** (the owner's order of 2026-11-17:
    /// a session idle in RAM moves on to the NVMe), answering how many began their way; the memory each held goes once its
    /// copy there is durable, and answering the positions of each. Nothing where no disk is configured. The default moves
    /// nothing.
    fn spill_idle(&mut self, _now: std::time::Instant, _after: std::time::Duration) -> Vec<usize> {
        Vec::new()
    }

    /// **The earliest last use, later than `since`, of an image [`Self::spill_idle`] would give to the disk once idle**:
    /// where the memory tier's idle timer ends next. The default, a tier that moves nothing, has none.
    fn next_idle_use(&self, _since: Option<std::time::Instant>) -> Option<std::time::Instant> {
        None
    }

    /// **Whether an image [`Self::spill_idle`] would give to the disk at `now` waits only for a spill in flight** (the
    /// disk takes a bounded number at once): the idle pass is asked again when one lands. The default has no disk.
    fn idle_spills_wait(&mut self, _now: std::time::Instant, _after: std::time::Duration) -> bool {
        false
    }

    /// **Whether this tier would keep `entry`'s image of `image_bytes` whole in memory**, asked without effect (nothing
    /// counted, nothing inserted): an asynchronous move's question before it moves anything (ABI 54). A tier that would
    /// stream it to the disk, decline it or holds it already answers `false`. The default keeps nothing.
    fn keeps_whole(&mut self, _entry: &TierEntry, _image_bytes: u64) -> bool {
        false
    }

    /// **Whether this tier would stream `entry`'s image of `image_bytes` to the disk**, asked without effect: an image
    /// past the memory tier that the disk keeps and the tier does not hold already. The default streams nothing.
    fn streams_to_disk(&mut self, _entry: &TierEntry, _image_bytes: u64) -> bool {
        false
    }

    /// **Begins taking `entry`'s image of `image_bytes` as windows a move pool exports** ([`ChunkStream`], ABI 55), the disk
    /// worker sealing each as it comes; `None` where the tier would not stream it. The default takes none.
    fn begin_chunk_demotion(
        &mut self,
        _entry: &TierEntry,
        _image_bytes: u64,
    ) -> Option<Box<dyn ChunkStream>> {
        None
    }

    /// **Whether this tier would keep `entry`'s image of `image_bytes` at all**, in memory or on the disk, once a move can
    /// take it, asked without effect: a cached prefix no move takes now that the tier would keep waits for a move rather
    /// than leaving the device unkept (AMD's rerun of 2026-11-17: a 226K and a 32K context dropped while the disk was
    /// taking two others). The default keeps nothing.
    fn would_keep(&mut self, _entry: &TierEntry, _image_bytes: u64) -> bool {
        false
    }

    /// **Whether the disk is taking every image it may at once** (`SPILLS_IN_FLIGHT`): an image that would need it now
    /// waits for one to land instead of being declined. The default has no disk.
    fn disk_busy(&mut self) -> bool {
        false
    }

    /// **The host memory a move pool reserves at start for this tier's moves** (owner decision of 2026-11-18): its memory
    /// budget, and never less than a stream to its disk needs where it has one (AMD's rerun of 2026-11-17: under a memory
    /// tier of nothing a disk stream could take no chunk, and the prefixes it would have kept were dropped). The default is
    /// the memory budget.
    fn move_room(&self) -> u64 {
        self.memory_budget()
    }

    /// **Cuts the memory budget to `bytes`** (never raised): the move pool reserved at start could not hold the tier's whole
    /// share, so the memory tier keeps no more than the pool's chunks hold. The default keeps nothing in memory.
    fn cut_memory_budget(&mut self, _bytes: u64) {}

    /// **No move takes `entry`'s image of `bytes` now** ([`Self::load_wanted`], [`Self::restage_wanted`]): the move pool
    /// has too few free chunks, so the request waits, and the tier makes room for the image's chunks
    /// ([`Self::make_room_for`]), keeping `entry`'s own image while it waits. A lend takes whole chunks, which images share
    /// (ADR-0052 amendment of 2026-12-26): `short` bytes of them are given too, those on their way to the disk counted. The
    /// default makes the room.
    fn chunks_short(&mut self, _entry: u64, bytes: u64, _short: u64) {
        self.make_room_for(bytes);
    }

    /// **Makes room in memory ahead of an image of `bytes`**: the least recently used images go to the disk (or out where
    /// no disk can take them), so the memory they hold, a move pool's chunks among it, is free for the image's move. The
    /// default holds nothing.
    fn make_room_for(&mut self, _bytes: u64) {}

    /// **Whether memory has a place of `bytes` for the image of a prompt nobody came back for yet** (ADR-0052 amendment of
    /// 2026-12-26), made at once where it has none: only the images of other such prompts go for it, the least recently used
    /// first, never one somebody came back for. Nothing goes where they do not make the place. The default has none.
    fn place_for_a_first_turn(&mut self, _bytes: u64) -> bool {
        false
    }

    /// **The image kept under `key` is one of a prompt nobody came back for** ([`Self::place_for_a_first_turn`]), until a
    /// request reads it.
    fn kept_a_first_turn(&mut self, _key: &BlockKey) {}

    /// **Lets go of `bytes` of whole chunks of the move pool at once, for an image exported on the loop**: only images that
    /// live in the pool's chunks are asked (an image in the heap frees no chunk, so it stays), every image of the chunk
    /// used longest ago first, each leaving as [`Self::make_room_for`]'s do. What the tier cannot give at once (an image going down to
    /// the disk gives its chunks when its write lands) is not waited for. The default holds no chunk.
    fn give_chunks(&mut self, _bytes: u64) {}

    /// **The bytes of `entry`'s image where it is in memory in the heap** (not in a move pool's registered chunks), so
    /// the caller can lend chunks and have it copied there off the serve loop ([`Self::fetch_into`]) before its import,
    /// which is then a move (AMD's rerun of 2026-11-17: a heap image's import ran on the loop and stalled the other
    /// client 1.9 s); `None` otherwise. The default copies nothing.
    fn restage_wanted(&mut self, _entry: u64) -> Option<u64> {
        None
    }

    /// **[`Self::keeps_whole`] for a seat image** (`memory` false keeps no host copy).
    fn keeps_seat_whole(&mut self, _entry: &TierEntry, _image_bytes: u64, _memory: bool) -> bool {
        false
    }

    /// **Begins taking the image of `entry`, `image_bytes` long, as the prefix leaves the device**, before any of it
    /// is read: the tier declines it, takes it whole ([`Self::demote`]) or takes it in windows.
    fn begin_demotion(&mut self, _entry: &TierEntry, _image_bytes: u64) -> Demotion {
        Demotion::Whole
    }

    /// **Offers `image` under `entry` as the prefix leaves the device**; `true` when kept.
    fn demote(&mut self, entry: TierEntry, image: Vec<u8>) -> bool;

    /// **[`Self::demote`] for an image that is already shared** (the stacked remote tier hands
    /// the same bytes to two tiers): a tier that keeps the image shared takes it without a copy.
    fn demote_shared(&mut self, entry: TierEntry, image: std::sync::Arc<TierBytes>) -> bool {
        self.demote(
            entry,
            Arc::try_unwrap(image).map_or_else(|shared| shared.to_vec(), TierBytes::into_vec),
        )
    }

    /// **The deepest entry of `scope` ending on `tokens`' path**, at most one token below it, on
    /// a grid of `chunk`, or `None`.
    fn lookup(
        &mut self,
        _key: (PrefixScope, BlockKey),
        _tokens: &[u32],
        _chunk: usize,
    ) -> Option<TierHit> {
        None
    }

    /// **The bytes of `entry`'s image where a read from below would land it in memory now** (on the disk, not in memory,
    /// not being read, and kept whole by the memory budget), so the caller can lend the read registered chunks
    /// ([`Self::fetch_into`]); `None` otherwise. The default reads nothing.
    fn load_wanted(&mut self, _entry: u64) -> Option<u64> {
        None
    }

    /// **The bytes of `entry`'s image where it can be read window by window now** (ABI 60, an import in windows): a file on
    /// the disk with no copy in memory, or a copy in memory in the heap (not in a move pool's chunks, which is imported
    /// whole as it stands), neither being read; `None` otherwise. Asked without effect. The default reads none.
    fn windowed_source(&mut self, _entry: u64) -> Option<u64> {
        None
    }

    /// **Lends `chunks` to the reads of `entry`'s image in windows of `window` bytes** (ABI 60, an import in windows): each
    /// set of chunks the room of one window, the first the window from `from`, each next one the window after it (the last
    /// cut to the image's end). The reads run on their own off the serve loop, one after another, each landing for
    /// [`Self::window_read`] as soon as it is read (AMD's 226K disk restore of 2026-11-18: read only as the host asked,
    /// once a turn of the other client's decode, a window took 103 ms against 53 ms of disk): the disk tier's reader reads
    /// a chain's windows back to back into the sets lent to it, taking the sets lent since before each window, one window
    /// a chain in turn; a copying thread copies a heap copy's. The entry is kept meanwhile ([`Self::windows_done`] gives
    /// it up). `false` where no read began (the chunks are given back). The default reads none.
    fn read_windows_into(
        &mut self,
        _entry: u64,
        _from: (u64, u64),
        _chunks: Vec<Vec<tenta_device::plugin::ffi::RegionWriter>>,
    ) -> bool {
        false
    }

    /// **A window read begun by [`Self::read_windows_into`]**: its bytes in the lent chunks once it landed (taken, so
    /// asked once), [`TierFetch::Pending`] while it runs, [`TierFetch::Gone`] where it failed or none began. The default
    /// has none.
    fn window_read(&mut self, _entry: u64, _offset: u64) -> TierFetch {
        TierFetch::Gone
    }

    /// **`entry`'s import in windows ended** (landed, missed or given up): every window still held or being read is given
    /// back and the entry is no longer kept for it. The default holds none.
    fn windows_done(&mut self, _entry: u64) {}

    /// **[`Self::fetch`], the read from below landing in `chunks`** (ABI 54: a move pool's chunks lent to the disk worker,
    /// so the image comes back in registered memory and its import is a move, never the serve loop's). The default reads
    /// into the heap as [`Self::fetch`] does and drops the chunks.
    fn fetch_into(
        &mut self,
        entry: u64,
        _chunks: Vec<tenta_device::plugin::ffi::RegionWriter>,
    ) -> TierFetch {
        self.fetch(entry)
    }

    /// **`entry`'s image when it is in memory**; otherwise a prefetch from below is started (or
    /// still running), or the entry is gone.
    fn fetch(&mut self, _entry: u64) -> TierFetch {
        TierFetch::Gone
    }

    /// **[`Self::fetch`], waiting up to `patience` for a prefetch to land.**
    fn wait(&mut self, entry: u64, _patience: std::time::Duration) -> TierFetch {
        self.fetch(entry)
    }

    /// **`entry`'s image was imported** (landed on the device): the copy a hit pinned for its asker may go. The default
    /// keeps nothing to unpin.
    fn import_landed(&mut self, _entry: u64) {}

    /// Forgets `entry`: its image was refused by the backend (not this model's layout).
    fn forget(&mut self, _entry: u64) {}

    /// **Begins taking a seat image** (ABI 49 group 43): an idle seat that cannot rewind leaving the device whole,
    /// `entry` keyed by [`seat_image_key`] and holding the seat's every token (any length, not only whole blocks),
    /// `image_bytes` long, before any of it is read. It is reached only by its key ([`Self::seat_entry`]), never by
    /// [`Self::lookup`]. `memory` false keeps no host copy (a unified-memory device, where a park to host frees
    /// nothing): the image goes to the disk in windows or not at all. A tier that keeps no seat images declines.
    fn begin_seat_demotion(
        &mut self,
        _entry: &TierEntry,
        _image_bytes: u64,
        _memory: bool,
    ) -> Demotion {
        Demotion::Decline
    }

    /// **Keeps a seat image read whole** ([`Self::begin_seat_demotion`] answered [`Demotion::Whole`]); `true` when
    /// kept.
    fn demote_seat(&mut self, _entry: TierEntry, _image: Vec<u8>) -> bool {
        false
    }

    /// **[`Self::demote_seat`] for an image already shared** (ABI 54: a seat image in a move pool's chunks), kept without
    /// a copy where the tier keeps images shared.
    fn demote_seat_shared(&mut self, entry: TierEntry, image: std::sync::Arc<TierBytes>) -> bool {
        self.demote_seat(
            entry,
            Arc::try_unwrap(image).map_or_else(|shared| shared.to_vec(), TierBytes::into_vec),
        )
    }

    /// **The entry a seat image of `key` is kept under**, or `None` when no tier holds it (never kept, or given up
    /// by the tiers' own LRU). Its image is then asked with [`Self::fetch`] or [`Self::wait`].
    fn seat_entry(&mut self, _key: &BlockKey) -> Option<u64> {
        None
    }

    /// Counts an import of an entry's image into a seat: landed, or answered a miss, and the time
    /// the import took on the serve loop.
    fn imported(&mut self, _landed: bool, _took: std::time::Duration) {}

    /// Collects what the tier's worker finished.
    fn settle(&mut self) {}

    /// **Waits up to `patience` until nothing is moving between the tier's levels**, for a test or
    /// a measurement that must see the tier settled.
    fn quiesce(&mut self, _patience: std::time::Duration) {}

    /// What the tier did and holds now.
    fn counts(&self) -> TierCounts {
        TierCounts::default()
    }
}

/// **A recurrent snapshot's content address** (ADR-0053 decision 7): a tag over the block chain key
/// of its position, which already names the model, processors, configuration (a tensor group's
/// composition included), window, scope and every token before it. A tier that holds snapshots
/// outside the executor must add the cache encoding and the card count to it.
#[must_use]
pub fn snapshot_key(chain: &BlockKey) -> BlockKey {
    let mut hasher = Sha256::new();
    hasher.update(b"tenta-prefix-snapshot-v1\0");
    hasher.update(chain);
    hasher.finalize().into()
}

/// **A seat image's content address** (ABI 49 group 43): the scope's root (which names the model, processors,
/// configuration, window and scope) and every token the seat holds, in order, whatever their count. Two seats
/// holding the same tokens of one scope are one image; any other pair never shares an address, and no prefix
/// handle's chain key is ever a seat image's.
#[must_use]
pub fn seat_image_key(root: &BlockKey, tokens: &[u32]) -> BlockKey {
    let mut hasher = Sha256::new();
    hasher.update(b"tenta-seat-image-v1\0");
    hasher.update(root);
    hasher.update((tokens.len() as u64).to_le_bytes());
    for token in tokens {
        hasher.update(token.to_le_bytes());
    }
    hasher.finalize().into()
}

/// **The tier below the device in this build: nothing.** Every demotion is a drop.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DropTier;

impl PrefixBlockTier for DropTier {
    fn tier(&self) -> &'static str {
        "none"
    }

    fn demote(&mut self, _entry: TierEntry, _image: Vec<u8>) -> bool {
        false
    }
}

/// **What a backend's recurrent snapshot store holds** (ABI 27 group 29, ADR-0053): one page's host
/// bytes summed over every card, the pages its budget holds, and the grid a snapshot stands on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SnapshotStore {
    pub page_bytes: u64,
    pub pages: usize,
    /// **The grid a snapshot stands on, for this load.** A whole number of sixteen-position blocks dividing the
    /// chunk, or it is not used. **Stating a grid finer than the chunk promises nothing about cuts**: backends
    /// stated one long before the host could cut on it (the Apple hybrid store answers 16 with no snapshot in a
    /// pass), so a finer grid alone moves nothing; see [`Self::cut_exact`].
    pub grid: usize,
    /// A seat may be snapshotted at every multiple of `grid` inside the last prompt pass it ran
    /// (ABI 34), so `grid` may be narrower than the pass. Without it a snapshot is taken only where the seat
    /// stands, at a chunk's end.
    pub in_pass: bool,
    /// **The backend's explicit promise, for this load, that a prompt cut at any multiple of `grid` answers the
    /// uncut prompt's bits, row for row**, backed by a permanent test of that backend. Only under it does the host
    /// end a prompt's last chunk on the grid ([`crate::execute::PREFIX_END_CUT_WORTH`]) and look prefixes up on it
    /// without snapshots in a pass: whether that cut is made depends on load (the publish rule's verdict), so
    /// without the promise it would move bits by load, against the one-path rule (the review of 4b366670c: on the
    /// Apple hybrid engine a tail pass under 32 tokens takes other product kernels than the uncut chunk's).
    /// ABI 63's `SnapshotStoreRepr::FLAG_STANDING_CUT_EXACT`, which names the test that proves it; per load
    /// (AMD's exact prompt mode, never its FP8 prompt mode; never Apple's `w8a8`).
    pub cut_exact: bool,
    /// **The store of a recurrence that folds its rows one by one** (a GDP model's, with [`Self::in_pass`] and
    /// [`Self::cut_exact`]). Inside a pass it keeps one snapshot alone, at [`tenta_schedule::nemochonk::kept_snapshot`] of the
    /// prompt's end, until it is published or the seat takes another prompt: the host asks for that one, and for the ends of
    /// chunks where the seat stands. A prompt may start at any position, so a warm seat goes on where its last answer ended
    /// when the next prompt begins with all it holds. A delta recurrence folds in groups of
    /// [`tenta_schedule::DELTA_GROUP_TOKENS`] from an origin, and its passes start there alone.
    pub row_by_row: bool,
}

/// **The tokens one block of the backend's cache holds**, which is the unit a prefix is shared in.
/// Every backend that offers group 28 today cuts its cache in blocks of sixteen positions; a chunk
/// grid is always a whole number of them.
pub const SHARED_BLOCK_TOKENS: usize = 16;

/// **How many prefix handles one model's tree keeps at most.** Past it the handle used longest ago
/// is given back, so the tree's own memory and the backend's table stay bounded whatever the
/// traffic. Below the AMD backend's own table (4,096).
pub const MAX_SHARED_PREFIXES: usize = 1024;

/// **How many grid points of prompts a tree of snapshots remembers having seen** (TF-P02-133):
/// one 32-byte chain key and two words each, about 3 MiB at the bound. Past it the points seen
/// longest ago are forgotten first, so the record stays bounded whatever the traffic; a point
/// forgotten only costs its next reuse one publication more.
pub const SEEN_PROMPT_POINTS: usize = 1 << 16;

/// **The prompts noted on arrival and not yet opened that one tree remembers** (TF-P02-133): a
/// request refused or cancelled before it opened leaves its note behind, so the record is cleared
/// past this many rather than kept for ever.
const SEEN_PENDING_MAX: usize = 4096;

/// **What one tree of snapshots has seen of prompts** (TF-P02-133, ADR-0053 amendment of
/// 2026-10-28): for every grid point of every prompt noted, by the chain key naming the prompt's
/// tokens up to it, how many prompts could attach a snapshot there (the point lies at most one
/// token short of the prompt) and when it was last noted; and the prompts noted when they arrived
/// that have not opened yet, so an open does not count a prompt twice.
///
/// A publication is only worth its copy when another prompt will attach it. A prompt that shares a
/// point with another prompt noted before it — one still queued, one prefilling beside it, or one
/// answered earlier — is that evidence; a prompt nobody shares anything with is not, and on such
/// a workload (every prompt distinct) the cache publishes nothing.
#[derive(Debug, Default)]
struct SeenPrompts {
    /// Per grid-point chain key: the prompts that could attach there, and the tick last noted.
    points: std::collections::HashMap<BlockKey, (u32, u64)>,
    /// The points that are some prompt's deepest: how many prompts end so, and how many of them wait to be opened.
    ends: std::collections::HashMap<BlockKey, (u32, u32)>,
    /// Prompts noted on arrival and not yet opened, by [`prompt_fingerprint`]: how many, and the
    /// tick of the last note (the oldest go first past [`SEEN_PENDING_MAX`]).
    pending: std::collections::HashMap<(BlockKey, usize), (u32, u64)>,
    /// Whole prompts noted, by [`prompt_fingerprint`]: how many, and the tick of the last note;
    /// bounded as `pending` is.
    whole: std::collections::HashMap<(BlockKey, usize), (u32, u64)>,
    tick: u64,
}

impl SeenPrompts {
    /// Counts one prompt of `keys` (its whole blocks' chain keys) and `prompt` tokens at every
    /// multiple of `grid` it could attach a snapshot at.
    fn count(&mut self, keys: &[BlockKey], prompt: usize, grid: usize, waits: bool) {
        if grid == 0 || !grid.is_multiple_of(SHARED_BLOCK_TOKENS) {
            return;
        }
        if let Some(end) = Self::deepest(keys, prompt, grid) {
            let ends = self.ends.entry(end).or_insert((0, 0));
            *ends = (ends.0.saturating_add(1), ends.1 + u32::from(waits));
        }
        self.tick = self.tick.wrapping_add(1);
        let tick = self.tick;
        let mut point = grid;
        while point < prompt {
            let Some(key) = keys.get(point / SHARED_BLOCK_TOKENS - 1) else {
                break;
            };
            let entry = self.points.entry(*key).or_insert((0, tick));
            entry.0 = entry.0.saturating_add(1);
            entry.1 = tick;
            point += grid;
        }
        if self.points.len() > SEEN_PROMPT_POINTS {
            // The eighth seen longest ago goes, in one sweep, so the sort is paid rarely.
            let mut ticks: Vec<u64> = self.points.values().map(|(_, at)| *at).collect();
            ticks.sort_unstable();
            let cut = ticks
                .get(SEEN_PROMPT_POINTS / 8)
                .copied()
                .unwrap_or(u64::MAX);
            self.points.retain(|_, (_, at)| *at > cut);
            self.ends.retain(|key, _| self.points.contains_key(key));
        }
    }

    /// The deepest point of `grid` a prompt could attach at, at most one token short of it.
    fn deepest(keys: &[BlockKey], prompt: usize, grid: usize) -> Option<BlockKey> {
        let blocks = prompt.saturating_sub(1) / grid * grid / SHARED_BLOCK_TOKENS;
        keys.get(blocks.checked_sub(1)?).copied()
    }

    /// **Whether one prompt alone ended at the point `key` names, and was opened since**: the turn before, where a
    /// prompt goes on past it.
    fn one_answered_ends(&self, key: Option<&BlockKey>) -> bool {
        key.and_then(|key| self.ends.get(key)) == Some(&(1, 0))
    }

    /// **Counts one whole prompt**, by its fingerprint.
    fn count_whole(&mut self, fingerprint: (BlockKey, usize)) {
        if self.whole.len() >= SEEN_PENDING_MAX {
            let mut ticks: Vec<u64> = self.whole.values().map(|(_, at)| *at).collect();
            ticks.sort_unstable();
            let cut = ticks.get(SEEN_PENDING_MAX / 8).copied().unwrap_or(u64::MAX);
            self.whole.retain(|_, (_, at)| *at > cut);
        }
        let tick = self.tick;
        let entry = self.whole.entry(fingerprint).or_insert((0, tick));
        entry.0 = entry.0.saturating_add(1);
        entry.1 = tick;
    }

    /// How many times the whole prompt `fingerprint` names was noted.
    fn wholes(&self, fingerprint: (BlockKey, usize)) -> u32 {
        self.whole.get(&fingerprint).map_or(0, |(count, _)| *count)
    }

    /// How many prompts noted could attach at the point `key` names.
    fn at(&self, key: Option<&BlockKey>) -> u32 {
        key.and_then(|key| self.points.get(key))
            .map_or(0, |(count, _)| *count)
    }
}

/// **The fingerprint a prompt noted on arrival is found by when it opens**: the chain key of its
/// last whole block (its root when it has none) and its length.
fn prompt_fingerprint(root: &BlockKey, keys: &[BlockKey], prompt: usize) -> (BlockKey, usize) {
    (*keys.last().unwrap_or(root), prompt)
}

/// **How long a leader may write nothing and still hold its followers** (TF-P02-120): a leader whose prompt has not
/// advanced for this long holds no newcomer back (it is dropped as a leader, which moves the epoch, so its followers are
/// asked again and seated). **Counted from its last progress, not from its seating** (2026-12-09: eight questions on one
/// 64K document on Gemma 4 31B, whose prompt takes 54 s on one R9700: two followers were let go 30 s after the leader was
/// seated, wrote the whole document again beside it and answered at 124 and 187 s where the others attached at 55 s). A
/// follower holds while its leader writes, and its leader lands no later than its own prefill would end
/// ([`worth_waiting`]). Well below the queue's own patience (`crate::drain::DRAIN_STALL_LIMIT`, 120 s).
pub const PREFIX_LEADER_PATIENCE: std::time::Duration = std::time::Duration::from_secs(30);

/// **The share of its own remaining prefill a newcomer must save before it waits for a leader**,
/// in percent (TF-P02-120b).
pub const LEADER_MIN_SHARE_PERCENT: usize = 40;

/// **Whether a newcomer waits for a leader's publication** (TF-P02-120b): it saves `gain`
/// positions of the `remaining` its own prefill would write, and the leader has `left` positions to
/// write before the publication lands, on a reuse grid of `grid`.
///
/// - The saving is at least one grid unit and at least [`LEADER_MIN_SHARE_PERCENT`] of the
///   newcomer's remaining prefill: a small share is not worth a wait.
/// - The publication lands **no later than the newcomer's own prefill would end behind the
///   leader**: `left` at most `remaining`, or at most `gain` and one grid unit. The prefill slice is
///   shared by the seats still prefilling, shortest first and ties in seating order, so a newcomer
///   with at least as much to write as the leader has left is written after the leader anyway, and
///   prefilling beside it only halves the leader's rate and writes the shared positions twice;
///   waiting lets the leader land at full rate and the newcomer write only its tail. A newcomer with
///   less to write would go first, so it waits only when the leader is about to land.
///
/// `left` is what the leader writes before the publication lands: its whole remaining prompt for a
/// tree of blocks, which is what the slice order sorts it by, but only as far as the point for a
/// tree of snapshots, where a branch point can land before the leader's prompt ends. There a
/// newcomer with less to write than the leader's whole prompt may wait up to `left` it would not
/// have waited, to save `gain` of the shared slice: a trade-off taken for the shared work.
///
/// The protection this keeps: a short prompt sharing a system message with a 64k-token prompt, or a
/// prompt sharing a long beginning with a much longer one (a dense prompt publishes only at its
/// end), has far less to write than the leader has left, and does not wait.
#[must_use]
pub fn worth_waiting(gain: usize, remaining: usize, left: usize, grid: usize) -> bool {
    gain > 0
        && gain >= grid
        && gain.saturating_mul(100) >= LEADER_MIN_SHARE_PERCENT.saturating_mul(remaining)
        && left <= remaining.max(gain.saturating_add(grid))
}

/// **A request still prefilling whose prompt will be published** (TF-P02-120): the tokens it
/// publishes, the positions it still owes, where its prompt stands and when it was seated. A
/// newcomer whose prompt shares enough of it waits for the publication instead of prefilling the
/// same positions beside it.
#[derive(Debug, Clone)]
struct PrefixLeader {
    id: u64,
    key: (PrefixScope, BlockKey),
    tokens: Vec<u32>,
    /// The publication points still owed, ascending.
    owed: Vec<usize>,
    /// **Where the owed points are published**: the prompt's end for a tree of blocks (a dense
    /// prompt publishes when its last chunk lands), `None` for a tree of snapshots (each point is
    /// published the moment the chunk ending there lands).
    lands_at: Option<usize>,
    /// The positions of its prompt written so far.
    written: usize,
    /// **When its prompt last advanced** (its seating, then every position it writes): [`PREFIX_LEADER_PATIENCE`]'s clock.
    progressed: std::time::Instant,
    /// **The owed points a newcomer was put off for** (TF-P02-133): published when they land,
    /// whatever the tree has seen of prompts, because a request is waiting for them; and the most positions one gains.
    wanted: Vec<(usize, usize)>,
}

/// **A leader whose prompt a newcomer waits for, as [`SharedPrefixes::lead`] registers it.**
#[derive(Debug, Clone, Copy)]
pub(crate) struct LeaderPlan<'a> {
    /// The tokens it publishes: its prompt's first, as far as the furthest owed point.
    pub(crate) tokens: &'a [u32],
    /// The points it will publish at, ascending.
    pub(crate) owed: &'a [usize],
    /// Where the owed points are published: the prompt's end for a tree of blocks, `None` for a
    /// tree of snapshots (each at itself).
    pub(crate) lands_at: Option<usize>,
    /// What its seat holds before its first chunk.
    pub(crate) written: usize,
}

/// **Why a snapshot point is published, or not** (TF-P02-133).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Weight {
    /// Not published.
    Skip,
    /// A prompt seen or a held follower asks for it.
    Wanted,
    /// Nothing but the prompt's own repeat asks for it (ADR-0053 amendment of 2026-11-14): published
    /// all the same.
    FirstSight,
}

/// **One snapshot point a request may publish, as [`SharedPrefixes::wanted_snapshot`] weighs it**
/// (TF-P02-133).
#[derive(Debug, Clone, Copy)]
pub(crate) struct SnapshotWant<'a> {
    /// The scope and its root.
    pub(crate) key: (PrefixScope, BlockKey),
    /// The prompt's whole blocks' chain keys, [`block_keys`] over the root.
    pub(crate) keys: &'a [BlockKey],
    /// The prompt's first tokens, at least as far as `point`.
    pub(crate) tokens: &'a [u32],
    /// The whole prompt's length.
    pub(crate) prompt: usize,
    /// The point whose chunk just landed.
    pub(crate) point: usize,
    /// The grid prompts are counted on.
    pub(crate) chunk: usize,
    /// The next point this prompt could publish at: one unit of the grid on, or further where a store takes no snapshot
    /// between.
    pub(crate) next: usize,
    /// The prompt's last grid point.
    pub(crate) end: usize,
    /// The request's number among the in-flight leaders.
    pub(crate) leader: u64,
}

/// **Whose prefixes a request may reach**: the tree a lookup and a publication run in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PrefixScope {
    /// One security context of one tenant (`--share-prefixes none`, the default).
    Context { tenant: u64, context: u64 },
    /// One tenant (`--share-prefixes tenant`).
    Tenant { tenant: u64 },
    /// The whole deployment (`--share-prefixes all`).
    All,
}

impl PrefixScope {
    /// The scope a request runs in under the deployment's policy.
    #[must_use]
    pub fn of(sharing: PrefixSharing, asking: RequestIdentity) -> Self {
        match sharing {
            PrefixSharing::Disabled => Self::Context {
                tenant: asking.tenant.get(),
                context: asking.context.get(),
            },
            PrefixSharing::WithinTenant => Self::Tenant {
                tenant: asking.tenant.get(),
            },
            PrefixSharing::AcrossContexts => Self::All,
        }
    }

    /// **A requester this scope admits** — the tenant and context words a backend's scope check
    /// passes for a handle published under this scope: the context itself under `none`, any context
    /// of the tenant under `tenant`, anyone under `all`. What a demotion's export names, since no
    /// request is asking.
    #[must_use]
    pub const fn asking(self) -> (u64, u64) {
        match self {
            Self::Context { tenant, context } => (tenant, context),
            Self::Tenant { tenant } => (tenant, 1),
            Self::All => (1, 1),
        }
    }

    /// The scope word the backend holds an attach to (`PrefixShareRepr::scope`).
    #[must_use]
    pub const fn word(self) -> u32 {
        match self {
            Self::Context { .. } => PrefixShareRepr::SCOPE_CONTEXT,
            Self::Tenant { .. } => PrefixShareRepr::SCOPE_TENANT,
            Self::All => PrefixShareRepr::SCOPE_ALL,
        }
    }
}

/// **How far a seat holds positions the prompt kernels wrote on the chunk grid from position zero.**
///
/// A cold prefill and a prefill after a cache hit write every chunk on the grid, so their frontier
/// is the whole prompt. A warm-seat reuse at `R` keeps it only if `R` is on the grid and within
/// what the previous request's frontier covered; otherwise the grid stops at the smaller of the two.
/// A parked restore and a graft bring bytes this layer did not watch being written: nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GridFrontier {
    /// Every position the request's prompt holds.
    WholePrompt,
    /// At most this many positions.
    AtMost(usize),
}

impl GridFrontier {
    /// The frontier of a request that reuses `reused` positions of a seat whose previous request
    /// left `previous` (in positions of that request's prompt), on a grid of `chunk`.
    #[must_use]
    pub fn after_warm_reuse(reused: usize, previous: usize, chunk: usize) -> Self {
        if chunk == 0 {
            return Self::AtMost(0);
        }
        if reused.is_multiple_of(chunk) && reused <= previous {
            Self::WholePrompt
        } else {
            Self::AtMost(reused.min(previous))
        }
    }

    /// **The frontier a request opens with** (ADR-0052 decision 4), the one rule `open` applies:
    /// a parked restore or a graft brought bytes this layer did not watch being written
    /// (`AtMost(0)`); no reuse is a prompt written whole on the grid; a warm-seat reuse is
    /// [`Self::after_warm_reuse`] of what the seat's record kept.
    #[must_use]
    pub fn on_opening(
        restored: bool,
        grafted: bool,
        reused: usize,
        previous: usize,
        chunk: usize,
    ) -> Self {
        if restored || grafted {
            return Self::AtMost(0);
        }
        if reused == 0 {
            return Self::WholePrompt;
        }
        Self::after_warm_reuse(reused, previous, chunk)
    }

    /// The positions this frontier covers of a prompt of `prompt` tokens.
    #[must_use]
    pub fn of_prompt(self, prompt: usize) -> usize {
        match self {
            Self::WholePrompt => prompt,
            Self::AtMost(positions) => positions.min(prompt),
        }
    }
}

/// **The positions a hit attaches**: `matched_blocks` whole blocks capped one token below the prompt
/// (a chunk always runs to decide the first token, ADR-0009 point 6) and rounded down to the chunk
/// grid, or zero when that is less than one chunk.
#[must_use]
pub fn hit_positions(matched_blocks: usize, prompt: usize, chunk: usize) -> usize {
    if chunk == 0 || prompt < 2 || !chunk.is_multiple_of(SHARED_BLOCK_TOKENS) {
        return 0;
    }
    let matched = matched_blocks
        .saturating_mul(SHARED_BLOCK_TOKENS)
        .min(prompt - 1);
    let positions = matched - matched % chunk;
    if positions >= chunk { positions } else { 0 }
}

/// **The positions a request publishes** when its prompt's last chunk lands: what its frontier
/// covers of the prompt, rounded down to the chunk grid, or zero when that is less than one chunk.
#[must_use]
pub fn publish_positions(frontier: GridFrontier, prompt: usize, chunk: usize) -> usize {
    if chunk == 0 || !chunk.is_multiple_of(SHARED_BLOCK_TOKENS) {
        return 0;
    }
    let covered = frontier.of_prompt(prompt);
    let positions = covered - covered % chunk;
    if positions >= chunk { positions } else { 0 }
}

/// **What the prefix cache did, summed over every request of one runtime.**
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PrefixCacheCounts {
    /// Requests whose prompt was looked up.
    pub lookups: u64,
    /// Requests that attached a published prefix.
    pub hits: u64,
    /// Prompt tokens those requests did not prefill.
    pub reused_tokens: u64,
    /// Seatings put off to wait for an in-flight leader's publication (TF-P02-120); one request
    /// may be put off at several passes.
    pub leader_waits: u64,
    /// Prefixes published.
    pub published: u64,
    /// Handles given back because a newer one holds their whole path.
    pub subsumed: u64,
    /// Handles given back for room: a reservation that was short, or the tree's bound.
    pub evicted: u64,
    /// Handles the tree holds now.
    pub live: u64,
    /// Snapshot handles published at a branch point rather than at a prompt's end (ADR-0053).
    pub branch_published: u64,
    /// Snapshot handles given back because the snapshot store was full (ADR-0053).
    pub snapshot_evicted: u64,
    /// **Snapshot points a request could have published and did not** (TF-P02-133): no other
    /// prompt seen shared them, nobody waited for them, and the store had no spare page.
    pub publish_skipped: u64,
    /// **Publications the device was asked for and missed**, after the retry over a page given back: it holds no state at
    /// the point, or had no room to keep one. A served chat that never attaches shows here why.
    pub publish_missed: u64,
}

/// **The prefix cache of one served model**: its tree, the next handle number, the pins and the
/// counters. The runtime owns one and lends it to every request's backend.
#[derive(Debug)]
pub struct SharedPrefixes {
    /// Keyed by the scope and its pins' root, so a set of pins never meets another.
    tree: BlockRadix<(PrefixScope, BlockKey)>,
    next_handle: u64,
    counts: PrefixCacheCounts,
    /// The tier a chain leaving the device is offered to (ADR-0052 decision 9).
    below: Box<dyn PrefixBlockTier>,
    /// **The snapshot store's pages and one page's bytes, when every handle of this tree carries a
    /// recurrent snapshot** (ADR-0053): the tree of a model whose seats cannot rewind. `None` for every
    /// other tree: the page budget is group 29's alone.
    snapshots: Option<(usize, u64)>,
    /// **Every handle of this tree attaches only at its own end** (ADR-0053 decision 4; ADR-0013 amendment of 2026-12-05
    /// on handles at their own end): a tree of snapshots, or of a ring's handles. Publications at the chunk that ends
    /// there, lookups at a handle's end, prompts weighed where they will attach. `false` is ADR-0052's tree of blocks.
    at_own_end: bool,
    /// Handles whose drop the backend refused, asked again before the next publication or eviction.
    parked_drops: Vec<u64>,
    /// **The requests still prefilling a prompt they will publish** (TF-P02-120), registered by
    /// their publisher and gone with it.
    leaders: Vec<PrefixLeader>,
    next_leader: u64,
    /// **Whether the last publication the backend was asked for landed** (TF-P02-120), `None`
    /// before the first: a model whose publications miss (one the backend shares nothing on, or a
    /// pool too tight to keep a prefix) holds no newcomer for a leader until one lands again.
    last_publication: Option<bool>,
    /// **Moves whenever a held newcomer could fare differently**: a publication landed or missed,
    /// a leader went. A server retries a put-off request only once it moved.
    leader_epoch: u64,
    /// **Leaders whose publisher went while this tree was borrowed** (TF-P02-132b): its drop
    /// could not unregister them, so it leaves their numbers here and the next mutable use of the
    /// tree ([`Self::reap_departed`]) does, moving the epoch. Without it a newcomer held for such a
    /// leader waited until the leader's whole request ended or its own patience ran out.
    departed: std::rc::Rc<std::cell::RefCell<Vec<u64>>>,
    /// **The device's one use clock and each handle's last use on it** (the room road across a device's models, the Mac's
    /// broker run of 2026-11-16): a model whose idle room is only cached prefixes offers the oldest of them no request holds,
    /// stamped by the clock its seats are stamped by, so the device gives back oldest first whichever model holds it.
    used: Option<(
        crate::device_room::RoomClock,
        std::collections::BTreeMap<u64, u64>,
    )>,
    /// **The seat each handle was published from** (TF-P02-120b), for the room a cached prefix
    /// and its idle seat free together.
    writers: std::collections::BTreeMap<u64, u32>,
    /// **The handles some request came back for** ([`Self::seen_once`]): attached at least once; published by a
    /// request whose open reused any earlier context ([`Self::came_back`]); standing on a prompt such a request opened
    /// over ([`Self::returned`]); or published over a chain that carries the mark (the holder of its deepest shared
    /// node, or a handle it subsumed).
    reattached: std::collections::BTreeSet<u64>,
    /// **Handles requests were put off for, and when one last came for them** (a published handle a queued request will
    /// attach is held as if attached): [`Self::room_candidates`] leaves them out until [`PREFIX_LEADER_PATIENCE`] passes
    /// with no attach (2026-12-09: a 64K document published for eight questions on Gemma 4 31B was demoted at the
    /// watermark while its followers were still queued behind the pool, and two of them wrote it again).
    awaited_handles: std::collections::BTreeMap<u64, std::time::Instant>,
    /// **When each handle was last published or attached**, the clock idle demotion counts from.
    used_at: std::collections::BTreeMap<u64, std::time::Instant>,
    /// **What this tree has seen of prompts** (TF-P02-133): a tree of snapshots publishes a point
    /// only when another prompt was seen sharing it, a request waits for it, or a page is spare.
    seen: SeenPrompts,
}

impl Default for SharedPrefixes {
    fn default() -> Self {
        Self::new()
    }
}

impl SharedPrefixes {
    /// An empty cache over the backend's sixteen-position blocks.
    #[must_use]
    pub fn new() -> Self {
        Self {
            // `SHARED_BLOCK_TOKENS` is not zero, so the tree's only refusal cannot happen; an empty
            // tree of one-token blocks would still be correct, only slower to walk.
            tree: BlockRadix::new(SHARED_BLOCK_TOKENS)
                .unwrap_or_else(|_| BlockRadix::new(1).unwrap_or_else(|_| unreachable_tree())),
            next_handle: 1,
            counts: PrefixCacheCounts::default(),
            below: Box::new(DropTier),
            snapshots: None,
            at_own_end: false,
            parked_drops: Vec::new(),
            leaders: Vec::new(),
            next_leader: 1,
            last_publication: None,
            leader_epoch: 0,
            departed: std::rc::Rc::default(),
            writers: std::collections::BTreeMap::new(),
            reattached: std::collections::BTreeSet::new(),
            awaited_handles: std::collections::BTreeMap::new(),
            used_at: std::collections::BTreeMap::new(),
            seen: SeenPrompts::default(),
            used: None,
        }
    }

    /// **Stamps this tree's handles by the device's one use clock** (the room road across a device's models).
    pub(crate) fn use_device_clock(&mut self, clock: crate::device_room::RoomClock) {
        self.used = Some((clock, std::collections::BTreeMap::new()));
    }

    /// Marks `handle` used now on the device's clock, where the tree stamps by one.
    fn stamp(&mut self, handle: u64) {
        if let Some((clock, used)) = &mut self.used {
            used.insert(handle, clock.tick());
        }
        self.used_at.insert(handle, std::time::Instant::now());
    }

    /// **Moves every handle's last use `by` into the past**, for a test of the idle timers.
    #[cfg(test)]
    pub(crate) fn age_uses(&mut self, by: std::time::Duration) {
        for at in self.used_at.values_mut() {
            *at = at.checked_sub(by).unwrap_or(*at);
        }
    }

    /// **The earliest last use, later than `since`, of a handle no live request holds**: where the device's idle timer
    /// ends next ([`Self::idle_handles`] takes a handle once its use is `after` old). `None` with no such handle.
    #[must_use]
    pub fn next_idle_use(&self, since: Option<std::time::Instant>) -> Option<std::time::Instant> {
        self.tree
            .unpinned_by_age()
            .into_iter()
            .filter_map(|handle| self.used_at.get(&handle).copied())
            .filter(|at| since.is_none_or(|since| *at > since))
            .min()
    }

    /// **The handles no live request holds and nobody used since `after` before `now`** (the owner's idle demotion of
    /// 2026-11-17), longest unused first.
    #[must_use]
    pub fn idle_handles(&self, now: std::time::Instant, after: std::time::Duration) -> Vec<u64> {
        self.tree
            .unpinned_by_age()
            .into_iter()
            .filter(|handle| {
                self.used_at
                    .get(handle)
                    .is_some_and(|at| now.saturating_duration_since(*at) >= after)
            })
            .collect()
    }

    /// **The device-clock stamp of the oldest handle no live request holds**, the one a give-back for room takes first
    /// ([`Self::room_candidates`]); `None` without the device's clock or such a handle.
    #[must_use]
    pub fn oldest_unheld_stamp(&self) -> Option<u64> {
        let (_, used) = self.used.as_ref()?;
        self.tree
            .unpinned_by_age()
            .iter()
            .find_map(|handle| used.get(handle).copied())
    }

    /// **Registers a request that will publish `tokens` at the points `owed`** (TF-P02-120), and
    /// answers its leader number. Its publisher calls [`Self::leader_owes`] as it publishes and
    /// [`Self::leader_gone`] when it is dropped, whatever ended it.
    pub(crate) fn lead(
        &mut self,
        key: (PrefixScope, BlockKey),
        plan: LeaderPlan<'_>,
        since: std::time::Instant,
    ) -> u64 {
        self.reap_departed();
        let id = self.next_leader;
        self.next_leader = self.next_leader.saturating_add(1).max(1);
        // A leader past its patience holds nobody, and its going moves the epoch as any going does.
        let before = self.leaders.len();
        self.leaders.retain(|leader| {
            since.saturating_duration_since(leader.progressed) < PREFIX_LEADER_PATIENCE
        });
        if self.leaders.len() != before {
            self.leader_epoch = self.leader_epoch.wrapping_add(1);
        }
        if !plan.owed.is_empty() {
            self.leaders.push(PrefixLeader {
                id,
                key,
                tokens: plan.tokens.to_vec(),
                owed: plan.owed.to_vec(),
                lands_at: plan.lands_at,
                written: plan.written,
                progressed: since,
                wanted: Vec::new(),
            });
        }
        id
    }

    /// Leader `id`'s prompt is written through `through` at `now`: a position past what it held is progress.
    pub fn leader_wrote(&mut self, id: u64, through: usize, now: std::time::Instant) {
        if let Some(leader) = self.leaders.iter_mut().find(|leader| leader.id == id)
            && through > leader.written
        {
            leader.written = through;
            leader.progressed = leader.progressed.max(now);
        }
    }

    /// **Drops the leaders that wrote nothing for [`PREFIX_LEADER_PATIENCE`] by `now`**, moving the epoch where one went,
    /// so the requests put off for them are asked again (and seated: no stalled leader holds them).
    pub fn reap_stalled(&mut self, now: std::time::Instant) {
        let before = self.leaders.len();
        self.leaders.retain(|leader| {
            now.saturating_duration_since(leader.progressed) < PREFIX_LEADER_PATIENCE
        });
        if self.leaders.len() != before {
            self.leader_epoch = self.leader_epoch.wrapping_add(1);
        }
    }

    /// **A publication the backend was asked for missed** (TF-P02-120): no newcomer waits for a
    /// leader until one lands again.
    pub fn publication_missed(&mut self) {
        self.last_publication = Some(false);
        self.counts.publish_missed = self.counts.publish_missed.saturating_add(1);
        self.leader_epoch = self.leader_epoch.wrapping_add(1);
    }

    /// The number that moves whenever a held newcomer could fare differently.
    #[must_use]
    pub const fn leader_epoch(&self) -> u64 {
        self.leader_epoch
    }

    /// **What leader `id` still owes**: the points it has not published yet; none ends it.
    pub fn leader_owes(&mut self, id: u64, owed: &[usize]) {
        if owed.is_empty() {
            self.leader_gone(id);
            return;
        }
        if let Some(leader) = self.leaders.iter_mut().find(|leader| leader.id == id) {
            leader.owed = owed.to_vec();
        }
    }

    /// **Where a publisher that finds this tree borrowed leaves its leader's number**
    /// (TF-P02-132b), for [`Self::reap_departed`].
    pub(crate) fn departures(&self) -> std::rc::Rc<std::cell::RefCell<Vec<u64>>> {
        std::rc::Rc::clone(&self.departed)
    }

    /// **Unregisters the leaders whose publisher went while this tree was borrowed**
    /// (TF-P02-132b), each as [`Self::leader_gone`] does.
    pub fn reap_departed(&mut self) {
        let gone = self
            .departed
            .try_borrow_mut()
            .map(|mut departed| std::mem::take(&mut *departed))
            .unwrap_or_default();
        for id in gone {
            self.leader_gone(id);
        }
    }

    /// A seating put off for a leader, counted.
    pub fn leader_waited(&mut self) {
        self.counts.leader_waits = self.counts.leader_waits.saturating_add(1);
    }

    /// Leader `id` publishes nothing more: its prompt is written, it failed, or it was cancelled.
    pub fn leader_gone(&mut self, id: u64) {
        let before = self.leaders.len();
        self.leaders.retain(|leader| leader.id != id);
        if self.leaders.len() != before {
            self.leader_epoch = self.leader_epoch.wrapping_add(1);
        }
    }

    /// How many requests are registered as leaders now.
    #[must_use]
    pub fn leaders(&self) -> usize {
        self.leaders.len()
    }

    /// **The positions a prompt of `scope` would attach, on a grid of `chunk`, once a leader it is
    /// worth waiting for has published what it still owes** (TF-P02-120), or zero. The rule is
    /// [`Self::lookup`]'s, applied to the leaders' owed points as if they were in the tree: a tree
    /// of blocks attaches any whole number of a handle's blocks the prompt shares, a tree of
    /// snapshots only a handle's own end. Counts nothing.
    ///
    /// A point is worth waiting for under [`worth_waiting`]: what it gains over `have` (what the
    /// prompt gets now) against the prompt's remaining prefill past `have`, and what the leader has
    /// left to write before it publishes it. Only leaders that progressed within [`PREFIX_LEADER_PATIENCE`]
    /// of `now` count, and none while the last publication missed.
    #[must_use]
    pub fn awaited(
        &self,
        (scope, root): (PrefixScope, BlockKey),
        tokens: &[u32],
        chunk: usize,
        have: usize,
        now: std::time::Instant,
    ) -> usize {
        if self.last_publication == Some(false) {
            return 0;
        }
        let remaining = tokens.len().saturating_sub(have);
        let mut best = 0;
        for leader in &self.leaders {
            if leader.key != (scope, root)
                || now.saturating_duration_since(leader.progressed) >= PREFIX_LEADER_PATIENCE
            {
                continue;
            }
            let common = tokens
                .iter()
                .zip(&leader.tokens)
                .take_while(|(mine, theirs)| mine == theirs)
                .count();
            for &owed in &leader.owed {
                let positions = if self.at_own_end {
                    let most = tokens.len().saturating_sub(1) / SHARED_BLOCK_TOKENS;
                    let on_grid = chunk > 0 && owed.is_multiple_of(chunk) && owed >= chunk;
                    let reachable = owed <= common
                        && owed.is_multiple_of(SHARED_BLOCK_TOKENS)
                        && owed / SHARED_BLOCK_TOKENS <= most;
                    if on_grid && reachable { owed } else { 0 }
                } else {
                    hit_positions(owed.min(common) / SHARED_BLOCK_TOKENS, tokens.len(), chunk)
                };
                let Some(gain) = positions.checked_sub(have) else {
                    continue;
                };
                let left = leader
                    .lands_at
                    .unwrap_or(owed)
                    .saturating_sub(leader.written);
                if worth_waiting(gain, remaining, left, chunk) {
                    best = best.max(positions);
                }
            }
        }
        best
    }

    /// **The positions a lookup would attach now**, without counting it (TF-P02-120): what a
    /// newcomer already gets, against which a leader's publication is weighed.
    #[must_use]
    pub fn hit_now(&self, key: (PrefixScope, BlockKey), tokens: &[u32], chunk: usize) -> usize {
        self.find(key, tokens, chunk)
            .map_or(0, |(_, positions)| positions)
    }

    /// **This tree's handles carry recurrent snapshots**, `pages` of `page_bytes` each at most
    /// (ADR-0053): lookups take only a handle's own end, a handle subsumes only its own end, and a
    /// publication into a full store gives back the handle used longest ago first.
    pub fn holding_snapshots(&mut self, pages: usize, page_bytes: u64) {
        self.snapshots = Some((pages, page_bytes));
        self.at_own_end = true;
    }

    /// The bytes of one handle's recurrent page ([`Self::holding_snapshots`]), zero for a tree of blocks alone.
    #[must_use]
    pub fn snapshot_page_bytes(&self) -> u64 {
        self.snapshots.map_or(0, |(_, bytes)| bytes)
    }

    /// **This tree's handles attach only at their own end and hold no page** (ABI 73, ADR-0013 amendment of 2026-12-05
    /// on handles at their own end): a ring's handles, whose sliding lanes keep only the window behind their end. The
    /// rule of [`Self::holding_snapshots`] with no page budget: a handle's blocks are the pool's, given back by the
    /// tree's ordinary eviction.
    pub fn attaching_at_own_end(&mut self) {
        self.at_own_end = true;
    }

    /// Whether this tree's handles attach only at their own end: recurrent snapshots or a ring's handles.
    #[must_use]
    pub const fn at_own_end(&self) -> bool {
        self.at_own_end
    }

    /// **The handles whose page one more snapshot of `scope` may take, used longest ago first**: none while the store
    /// has a free page or for a tree of blocks alone; otherwise the snapshots (attached or not, an attached request's
    /// state is in its own seat) of the scopes holding more pages than `scope` does, and `scope`'s own (critic L6). One
    /// tenant therefore never evicts another below what it holds itself: two scopes filling the store end with equal
    /// shares, and a scope holding every page gives back its own. Empty when no handle qualifies, and the publication is
    /// then a miss. The caller takes one ([`Self::page_to_take`]), drops it on the backend, then [`Self::snapshot_evicted`]
    /// and [`Self::forget`]s it.
    #[must_use]
    pub fn snapshot_room(&self, scope: PrefixScope) -> Vec<u64> {
        let Some((pages, _)) = self.snapshots else {
            return Vec::new();
        };
        if self.tree.handles() < pages || pages == 0 {
            return Vec::new();
        }
        let (by_age, held) = self.pages_by_age();
        let mine = held.get(&scope).copied().unwrap_or(0);
        { by_age.into_iter() }
            .filter(|(_, owner)| *owner == scope || held.get(owner).copied().unwrap_or(0) > mine)
            .map(|(handle, _)| handle)
            .collect()
    }

    /// Every handle with its scope, used longest ago first, and how many each scope holds.
    fn pages_by_age(
        &self,
    ) -> (
        Vec<(u64, PrefixScope)>,
        std::collections::BTreeMap<PrefixScope, usize>,
    ) {
        let by_age: Vec<(u64, PrefixScope)> = { self.tree.all_by_age().into_iter() }
            .filter_map(|handle| Some((handle, self.tree.scope_of(handle)?.0)))
            .collect();
        let mut held: std::collections::BTreeMap<PrefixScope, usize> =
            std::collections::BTreeMap::new();
        for (_, owner) in &by_age {
            *held.entry(*owner).or_default() += 1;
        }
        (by_age, held)
    }

    /// **The handle whose page a publication of `scope` takes in a full snapshot store** (ADR-0053 amendment of
    /// 2026-12-25), of [`Self::snapshot_room`]'s: the first whose image a tier below holds, copied there ahead of need;
    /// else the first prompt nobody came back for (the rule of ADR-0052's amendment of 2026-12-11); else the first that
    /// no tier below would take. `None` leaves the new snapshot unpublished: every page is a prefix somebody came back
    /// for that would be lost. `moving` names a handle a move is reading, which no drop gives back.
    pub(crate) fn page_to_take(
        &mut self,
        scope: PrefixScope,
        moving: impl Fn(u64) -> bool,
    ) -> Option<u64> {
        let mut victims = self.snapshot_room(scope);
        victims.retain(|handle| !moving(*handle));
        let copied = { victims.iter().copied() }.find(|handle| self.copied_below(*handle));
        copied
            .or_else(|| {
                { victims.iter().copied() }
                    .find(|handle| self.seen_once(*handle, std::time::Duration::ZERO))
            })
            .or_else(|| { victims.iter().copied() }.find(|handle| !self.kept_below(*handle)))
    }

    /// Whether a tier below holds `handle`'s image, so that giving it back loses nothing.
    pub(crate) fn copied_below(&mut self, handle: u64) -> bool {
        self.demotion(handle)
            .is_some_and(|entry| self.below.holds(&entry.key))
    }

    /// Whether a tier below takes images as long as `handle`'s.
    fn kept_below(&self, handle: u64) -> bool {
        self.below.accepts()
            && self
                .positions_of(handle)
                .is_some_and(|positions| self.below.offered(positions))
    }

    /// **The handles whose pages go next, used longest ago first, and how many of them are to be copied below now** so
    /// that `ahead` publications find a page at once: zero while that many are free. Of the scopes holding the most
    /// pages, whose handles make room for every other scope's and their own ([`Self::snapshot_room`]).
    pub(crate) fn pages_going_next(&self, ahead: usize) -> (usize, Vec<u64>) {
        let short = match self.snapshots {
            Some((pages, _)) if pages > 0 => (self.tree.handles() + ahead)
                .saturating_sub(pages)
                .min(ahead),
            _ => 0,
        };
        if short == 0 {
            return (0, Vec::new());
        }
        let (by_age, held) = self.pages_by_age();
        let most = held.values().copied().max().unwrap_or(0);
        let next = { by_age.into_iter() }
            .filter(|(_, owner)| held.get(owner) == Some(&most))
            .map(|(handle, _)| handle)
            .collect();
        (short, next)
    }

    /// **Whether the snapshot store has a page no handle holds** (ADR-0053): a publication that must evict
    /// nothing lands only then. `true` for a tree at its own end with no page budget (a ring's handles), `false` for a
    /// tree of blocks alone.
    #[must_use]
    pub(crate) fn spare_page(&self) -> bool {
        match self.snapshots {
            Some((pages, _)) => self.tree.handles() < pages,
            None => self.at_own_end,
        }
    }

    /// **A handle whose drop the backend refused**, kept to ask again (critic L5): it has left the
    /// tree, so no lookup reaches it, and its blocks and page are still the backend's.
    pub fn park_drop(&mut self, handle: u64) {
        if !self.parked_drops.contains(&handle) {
            self.parked_drops.push(handle);
        }
    }

    /// The drops to ask again, taken out.
    pub fn take_parked_drops(&mut self) -> Vec<u64> {
        std::mem::take(&mut self.parked_drops)
    }

    /// A snapshot handle given back for a page, counted. Its image was offered to the tier below
    /// first ([`Self::demotion`]).
    pub fn snapshot_evicted(&mut self, _handle: u64) {
        self.counts.snapshot_evicted = self.counts.snapshot_evicted.saturating_add(1);
    }

    /// **A prompt arrived** (TF-P02-133): counted at every point of `grid` it could attach a
    /// snapshot at, before it is seated, so a request prefilling the same beginning publishes it
    /// for this one. `keys` are the prompt's whole blocks' chain keys ([`block_keys`] over `root`).
    /// Its open finds the note and does not count it again ([`Self::opened_prompt`]). Nothing for a
    /// tree of blocks alone.
    pub fn note_prompt(
        &mut self,
        (_, root): (PrefixScope, BlockKey),
        keys: &[BlockKey],
        prompt: usize,
        grid: usize,
    ) {
        if !self.at_own_end {
            return;
        }
        self.seen.count(keys, prompt, grid, true);
        self.seen
            .count_whole(prompt_fingerprint(&root, keys, prompt));
        if self.seen.pending.len() >= SEEN_PENDING_MAX {
            // A note no open consumed (a request refused, cancelled or moved while queued) goes,
            // oldest first, an eighth at a time.
            let mut ticks: Vec<u64> = self.seen.pending.values().map(|(_, at)| *at).collect();
            ticks.sort_unstable();
            let cut = ticks.get(SEEN_PENDING_MAX / 8).copied().unwrap_or(u64::MAX);
            self.seen.pending.retain(|_, (_, at)| *at > cut);
        }
        let tick = self.seen.tick;
        let pending = self
            .seen
            .pending
            .entry(prompt_fingerprint(&root, keys, prompt))
            .or_insert((0, tick));
        pending.0 = pending.0.saturating_add(1);
        pending.1 = tick;
    }

    /// **A prompt opened on a seat** (TF-P02-133): counted as [`Self::note_prompt`] counts it,
    /// unless its arrival was noted already.
    pub fn opened_prompt(
        &mut self,
        (_, root): (PrefixScope, BlockKey),
        keys: &[BlockKey],
        prompt: usize,
        grid: usize,
    ) {
        if !self.at_own_end {
            return;
        }
        let fingerprint = prompt_fingerprint(&root, keys, prompt);
        if let Some((pending, _)) = self.seen.pending.get_mut(&fingerprint) {
            *pending -= 1;
            if *pending == 0 {
                self.seen.pending.remove(&fingerprint);
            }
            let end = (grid > 0).then(|| SeenPrompts::deepest(keys, prompt, grid));
            if let Some((_, waiting)) = end.flatten().and_then(|end| self.seen.ends.get_mut(&end)) {
                *waiting = waiting.saturating_sub(1);
            }
            return;
        }
        self.seen.count(keys, prompt, grid, false);
        self.seen.count_whole(fingerprint);
    }

    /// **How many tokens of a prompt this tree has seen a prompt noted share**, on the grid it
    /// notes on (TF-P02-133): the deepest such point, or zero. A replica router weighs it beside
    /// [`Self::peek`], so the second copy of a prompt goes where the first was seen and publishes
    /// there. Counts and moves nothing.
    #[must_use]
    pub fn seen_tokens(&self, keys: &[BlockKey], prompt: usize, grid: usize) -> usize {
        if !self.at_own_end || grid == 0 || !grid.is_multiple_of(SHARED_BLOCK_TOKENS) {
            return 0;
        }
        let mut deepest = 0;
        let mut point = grid;
        while point < prompt {
            let Some(key) = keys.get(point / SHARED_BLOCK_TOKENS - 1) else {
                break;
            };
            if self.seen.at(Some(key)) == 0 {
                break;
            }
            deepest = point;
            point += grid;
        }
        deepest
    }

    /// **Whether a request publishes its snapshot at `point`** now that the chunk ending there
    /// landed (TF-P02-133, ADR-0053 amendment of 2026-10-28). `keys` are its prompt's whole blocks'
    /// chain keys, `prompt` its length, `chunk` its grid and `end` its last grid point; `leader`
    /// is its number among the in-flight leaders. Always for a tree of blocks alone. For a tree of
    /// snapshots, never where a handle already ends, and otherwise when:
    ///
    /// - a newcomer was put off for this point ([`Self::want_from_leaders`]); or
    /// - **another prompt seen attaches here deepest**: more prompts other than this one could
    ///   attach at `point` than at the next point this prompt publishes, so at least one of them shares this prompt to
    ///   `point` and no further — a copy of the prompt, the next of a shared system message, a
    ///   prompt beside it in the queue. **Not where that one alone ended there and this prompt goes on**: it is the
    ///   turn before of the same conversation, and the turn after attaches where this prompt ends (ADR-0053 amendment
    ///   of 2026-12-25); or
    /// - `point` is the prompt's end and the prompt shares at least one chunk with another prompt
    ///   seen that is not this prompt again (a conversation's next turn extends it); or
    /// - it is a first sight: the point a repeat of the prompt attaches, into a spare page.
    ///
    /// Counts nothing; the caller counts a point not published ([`Self::publication_skipped`]).
    #[must_use]
    pub(crate) fn wanted_snapshot(&self, want: SnapshotWant<'_>) -> bool {
        self.weigh(want) != Weight::Skip
    }

    /// **Whether `want` is published for its own repeat alone** (no other prompt seen or follower
    /// asks for it): what the tests tell apart from the points others ask for.
    #[cfg(test)]
    fn first_sight(&self, want: SnapshotWant<'_>) -> bool {
        self.weigh(want) == Weight::FirstSight
    }

    /// [`Self::wanted_snapshot`]'s weighing, and why.
    fn weigh(&self, want: SnapshotWant<'_>) -> Weight {
        let SnapshotWant {
            key: (scope, root),
            keys,
            tokens,
            prompt,
            point,
            chunk,
            next,
            end,
            leader,
        } = want;
        if !self.at_own_end {
            return Weight::Wanted;
        }
        if chunk == 0 || point == 0 || !point.is_multiple_of(SHARED_BLOCK_TOKENS) {
            return Weight::Skip;
        }
        let ends_here = tokens.get(..point).is_some_and(|path| {
            self.tree
                .longest_ending(&(scope, root), path, point / SHARED_BLOCK_TOKENS)
                .is_some_and(|hit| hit.blocks * SHARED_BLOCK_TOKENS == point)
        });
        if ends_here {
            return Weight::Skip;
        }
        if self
            .leaders
            .iter()
            .any(|held| held.id == leader && held.wanted.iter().any(|(at, _)| *at == point))
        {
            return Weight::Wanted;
        }
        // What other prompts than this one could attach at `at`: this one is counted wherever it
        // could attach itself, a point at most one token short of it.
        let key_at = |at: usize| {
            (at / SHARED_BLOCK_TOKENS)
                .checked_sub(1)
                .and_then(|index| keys.get(index))
        };
        let others = |at: usize| -> u32 {
            { self.seen.at(key_at(at)) }.saturating_sub(u32::from(at < prompt))
        };
        let repeat = prompt.saturating_sub(1) / chunk * chunk;
        let here = others(point).saturating_sub(others(next));
        let turn_before = here == 1
            && point < repeat
            && (point..next.max(point + 1))
                .step_by(chunk)
                .any(|at| self.seen.one_answered_ends(key_at(at)));
        if here > 0 && !turn_before {
            return Weight::Wanted;
        }
        // **The next turn of a conversation extends a prompt**: an end shared to at least one
        // chunk with another prompt seen is published, unless that prompt is this one again (a
        // repeat attaches one grid unit short of its end, the first sight's point below).
        if point == end
            && others(chunk) > 0
            && self.seen.wholes(prompt_fingerprint(&root, keys, prompt)) <= 1
        {
            return Weight::Wanted;
        }
        // The first sight stands where the same prompt sent again attaches: the deepest grid
        // point at most one token short of it (the end itself for a prompt not on the grid).
        if point != repeat.min(end) {
            return Weight::Skip;
        }
        // **A first sight is published** (ADR-0053 amendment of 2026-11-14): into a free page, or
        // where there is none by giving the least recently used snapshot back to the tier below
        // ([`Self::snapshot_room`]); nothing is dropped but by the tiers' own LRU.
        Weight::FirstSight
    }

    /// A snapshot point not published, counted (TF-P02-133).
    pub fn publication_skipped(&mut self) {
        self.counts.publish_skipped = self.counts.publish_skipped.saturating_add(1);
    }

    /// **A point is not published because its seat was written past it**: a request may have been put off for it while the
    /// run lay on the device, so the epoch moves and it is asked again.
    pub fn publication_passed(&mut self) {
        self.publication_skipped();
        self.leader_epoch = self.leader_epoch.wrapping_add(1);
    }

    /// **Marks `positions` wanted of every in-flight leader of `scope` that owes it and shares it
    /// with `tokens`** (TF-P02-133): a newcomer was put off for it, so the leader publishes it when
    /// it lands whatever else the tree has seen. `gain` are the positions the newcomer has not got without it.
    pub fn want_from_leaders(
        &mut self,
        (scope, root): (PrefixScope, BlockKey),
        tokens: &[u32],
        (positions, gain): (usize, usize),
    ) {
        for leader in &mut self.leaders {
            if leader.key != (scope, root) || !leader.owed.contains(&positions) {
                continue;
            }
            let shares = tokens.get(..positions).is_some_and(|mine| {
                leader
                    .tokens
                    .get(..positions)
                    .is_some_and(|theirs| theirs == mine)
            });
            if !shares {
                continue;
            }
            match leader.wanted.iter_mut().find(|(at, _)| *at == positions) {
                Some((_, most)) => *most = gain.max(*most),
                None => leader.wanted.push((positions, gain)),
            }
        }
    }

    /// **What a newcomer gains that was put off for a point leader `id` still owes** past `from` and short of `through`
    /// ([`Self::want_from_leaders`]): the most of them, zero where nobody waits for one there.
    #[must_use]
    pub(crate) fn put_off_inside(&self, id: u64, from: usize, through: usize) -> usize {
        let leader = self.leaders.iter().find(|leader| leader.id == id);
        leader.map_or(0, |leader| {
            let inside = leader.wanted.iter().filter(|(point, _)| {
                *point > from && *point < through && leader.owed.contains(point)
            });
            inside.map(|(_, gain)| *gain).max().unwrap_or(0)
        })
    }

    /// A branch-point publication landed.
    pub fn branch_published(&mut self) {
        self.counts.branch_published = self.counts.branch_published.saturating_add(1);
    }

    /// The tier below the device, by name.
    #[must_use]
    pub fn below(&self) -> &'static str {
        self.below.tier()
    }

    /// **The tier below the device**, for a demotion, a lookup or a prefetch (ADR-0054).
    pub fn below_mut(&mut self) -> &mut dyn PrefixBlockTier {
        self.below.as_mut()
    }

    /// **Offers what leaves the device to `below` from now on** (ADR-0054): host memory and a disk,
    /// or [`DropTier`].
    pub fn set_tier(&mut self, below: Box<dyn PrefixBlockTier>) {
        self.below = below;
    }

    /// **The positions `handle` holds**, `None` for a handle the tree does not hold.
    #[must_use]
    pub fn positions_of(&self, handle: u64) -> Option<usize> {
        let blocks = self.tree.blocks_of(handle)?;
        Some(blocks.saturating_mul(self.tree.block_tokens()))
    }

    /// **The request `handle`'s scope admits**, as a word naming no request asks for it (a demotion's export, a spill into
    /// the host store, ABI 59); `None` for a handle the tree does not hold.
    #[must_use]
    pub fn asking_of(&self, handle: u64) -> Option<(u64, u64)> {
        self.tree.scope_of(handle).map(|(scope, _)| scope.asking())
    }

    /// **What a tier below the device would keep `handle` under**: its chain key, scope and root,
    /// the tokens of its whole path, and whether it carries a snapshot; `None` for a handle the
    /// tree does not hold or never keyed.
    #[must_use]
    pub fn demotion(&self, handle: u64) -> Option<TierEntry> {
        let key = self.tree.key_of(handle)?;
        let (scope, root) = *self.tree.scope_of(handle)?;
        let tokens = self.tree.path_of(handle)?;
        Some(TierEntry {
            key,
            scope,
            root,
            tokens,
            snapshot: self.snapshots.is_some(),
        })
    }

    /// **The content address of `handle`'s whole chain**, for a tier below the device.
    #[must_use]
    pub fn key_of(&self, handle: u64) -> Option<BlockKey> {
        self.tree.key_of(handle)
    }

    /// **The handle and the positions a prompt of `scope` attaches**, on a grid of `chunk`, or
    /// `None` for a miss. Counts the lookup; the hit is counted when it lands ([`Self::attached`]).
    pub fn lookup(
        &mut self,
        (scope, root): (PrefixScope, BlockKey),
        tokens: &[u32],
        chunk: usize,
    ) -> Option<(u64, usize)> {
        self.counts.lookups = self.counts.lookups.saturating_add(1);
        self.find((scope, root), tokens, chunk)
    }

    /// [`Self::lookup`] without counting it.
    fn find(
        &self,
        (scope, root): (PrefixScope, BlockKey),
        tokens: &[u32],
        chunk: usize,
    ) -> Option<(u64, usize)> {
        let (handle, blocks) = self.longest((scope, root), tokens)?;
        if self.at_own_end {
            // (its end is on the grid by construction; it is checked anyway)
            let positions = blocks * SHARED_BLOCK_TOKENS;
            let on_grid = chunk > 0 && positions.is_multiple_of(chunk) && positions >= chunk;
            return on_grid.then_some((handle, positions));
        }
        let positions = hit_positions(blocks, tokens.len(), chunk);
        (positions > 0).then_some((handle, positions))
    }

    /// The handle holding most of `tokens` and how many whole blocks of them, on no grid. In a tree of snapshots **only a
    /// handle's own end** counts (ADR-0053 decision 4): its snapshot stands there and nowhere else.
    fn longest(&self, key: (PrefixScope, BlockKey), tokens: &[u32]) -> Option<(u64, usize)> {
        let hit = if self.at_own_end {
            let most = tokens.len().saturating_sub(1) / SHARED_BLOCK_TOKENS;
            self.tree.longest_ending(&key, tokens, most)?
        } else {
            self.tree.longest(&key, tokens)?
        };
        Some((hit.handle, hit.blocks))
    }

    /// **The handle a prompt of `scope` would attach if it were seated now**, on whatever grid its seat writes: it counts no
    /// lookup, pins nothing and moves no age.
    #[must_use]
    pub fn would_attach(&self, key: (PrefixScope, BlockKey), tokens: &[u32]) -> Option<u64> {
        self.longest(key, tokens).map(|(handle, _)| handle)
    }

    /// **A number that moves whenever [`Self::would_attach`] could answer otherwise** ([`BlockRadix::changes`]).
    #[must_use]
    pub const fn changes(&self) -> u64 {
        self.tree.changes()
    }

    /// **How many tokens of a prompt this cache holds for `scope`, without touching it** (data-
    /// parallel replicas, TF-P02-109): the longest cached run of whole blocks, counting no lookup,
    /// pinning nothing and moving no age. A replica router reads it to prefer the replica whose
    /// cache holds most of a prompt; the lookup that later attaches is [`Self::lookup`]'s, on the
    /// chunk grid, so this is an upper bound of what attaches and a score, not a promise. A tree of
    /// snapshots counts only a handle's own end, as its lookups do.
    #[must_use]
    pub fn peek(&self, key: (PrefixScope, BlockKey), tokens: &[u32]) -> usize {
        self.longest(key, tokens)
            .map_or(0, |(_, blocks)| blocks * SHARED_BLOCK_TOKENS)
    }

    /// An attach of `handle` landed: one more live request holds it, `positions` were not
    /// prefilled.
    pub fn attached(&mut self, handle: u64, positions: usize) {
        self.reattached.insert(handle);
        if let Some(came) = self.awaited_handles.get_mut(&handle) {
            *came = std::time::Instant::now();
        }
        self.tree.pin(handle);
        self.tree.touch(handle);
        self.stamp(handle);
        self.counts.hits = self.counts.hits.saturating_add(1);
        self.counts.reused_tokens = self.counts.reused_tokens.saturating_add(positions as u64);
    }

    /// **Whether `handle` is a prompt seen once that nobody came back for any part of**, and has stood `settled` since
    /// its request ended: it carries no mark ([`Self::reattached`]) and its last use is at least `settled` old. The
    /// last use is its publication, an attach, the release of an attach, **and the end of the request that published
    /// it** ([`Self::ended`]): the grace is for the user's reply, so it runs from the finished answer, not from the
    /// prompt (the review of 0f2e1b1a6: a first turn that generated for a minute had none left when it ended). An
    /// unstamped handle is never one. The cheapest thing a cache can lose (owner decision of 2026-11-19: what a
    /// drafter ring's room may drop where nothing can move a prefix off the loop).
    ///
    /// **The mark is wider than a handle's own chain**: a publication inherits it from the most recently used holder
    /// of the deepest node it shares, which may be a sibling sharing only its beginning. Under a common system prompt,
    /// once any prompt was come back for, every later publication carries the mark and nothing is seen once: the
    /// ring's drop gives nothing there. The safe direction, said so that an inert ring road is read rightly.
    #[must_use]
    pub fn seen_once(&self, handle: u64, settled: std::time::Duration) -> bool {
        !self.reattached.contains(&handle)
            && self
                .used_at
                .get(&handle)
                .is_some_and(|at| at.elapsed() >= settled)
    }

    /// **The request that published `handle` opened over earlier context**: a warm seat's positions, an attached
    /// prefix, an import from a lower tier, a seat image (the review of 0f2e1b1a6: a conversation's next turn
    /// normally reuses its own warm seat and attaches nothing, so by attaches alone its newest prefix was a prompt
    /// seen once). Its publication is not one.
    pub fn came_back(&mut self, handle: u64) {
        if self.tree.holds(handle) {
            self.reattached.insert(handle);
        }
    }

    /// **A request opened over earlier context on the prompt `tokens`**: the handle already standing deepest on that
    /// prompt was come back for, whether or not the request publishes anything new.
    pub fn returned(&mut self, key: (PrefixScope, BlockKey), tokens: &[u32]) {
        if let Some(hit) = self.tree.longest(&key, tokens) {
            self.reattached.insert(hit.handle);
        }
    }

    /// **The request that published `handles` is over** (answered, abandoned or its client gone): each still held is
    /// stamped, so what has settled is counted from here.
    pub fn ended(&mut self, handles: &[u64]) {
        for handle in handles {
            if self.tree.holds(*handle) {
                self.stamp(*handle);
            }
        }
    }

    /// The request that attached `handle` is over.
    pub fn released(&mut self, handle: u64) {
        self.tree.unpin(handle);
        self.stamp(handle);
    }

    /// **A fresh handle number.** Never zero, never reused within one runtime.
    pub fn mint(&mut self) -> u64 {
        let handle = self.next_handle;
        self.next_handle = self.next_handle.saturating_add(1).max(1);
        handle
    }

    /// **The handle the next publication will be minted**: every handle published from here on is this one or later.
    #[must_use]
    pub const fn next_handle(&self) -> u64 {
        self.next_handle
    }

    /// **Records a publication the backend took**, and answers the handles to give back: those it
    /// subsumes, and the oldest past [`MAX_SHARED_PREFIXES`]. The caller drops each on the backend
    /// and then [`Self::forget`]s it.
    pub fn published(
        &mut self,
        (scope, root): (PrefixScope, BlockKey),
        tokens: &[u32],
        handle: u64,
    ) -> Vec<u64> {
        let keys = block_keys(&root, tokens);
        // **a publication over a chain somebody came back for is not a first sight** (the review of 2982c71e1: a
        // conversation's newest publication is never attached itself, so by the handle alone the next turn's prefix,
        // the most valuable entry, was the one a ring's room would drop): the deepest handle already on its chain
        let came_back = self
            .tree
            .longest(&(scope, root), tokens)
            .is_some_and(|hit| self.reattached.contains(&hit.handle));
        let inserted = if self.at_own_end {
            self.tree
                .insert_ending(&(scope, root), tokens, &keys, handle)
        } else {
            self.tree
                .insert_keyed(&(scope, root), tokens, &keys, handle)
        };
        let Ok(mut gone) = inserted else {
            return vec![handle];
        };
        // a point a request was put off for: held for it until it comes ([`Self::awaited_handles`])
        let point = tokens.len();
        if self.leaders.iter().any(|leader| {
            leader.key == (scope, root)
                && leader.wanted.iter().any(|(at, _)| *at == point)
                && leader.tokens.get(..point) == Some(tokens)
        }) {
            self.awaited_handles
                .insert(handle, std::time::Instant::now());
        }
        if came_back || gone.iter().any(|old| self.reattached.contains(old)) {
            self.reattached.insert(handle);
        }
        self.last_publication = Some(true);
        self.stamp(handle);
        self.leader_epoch = self.leader_epoch.wrapping_add(1);
        self.counts.published = self.counts.published.saturating_add(1);
        self.counts.subsumed = self.counts.subsumed.saturating_add(gone.len() as u64);
        let mut over = self.tree.handles().saturating_sub(gone.len());
        while over > MAX_SHARED_PREFIXES {
            let Some(victim) = self.tree.victim().filter(|victim| *victim != handle) else {
                break;
            };
            if !gone.contains(&victim) {
                gone.push(victim);
                self.counts.evicted = self.counts.evicted.saturating_add(1);
            }
            over -= 1;
            // `victim` answers the same handle until it is forgotten, so it is forgotten here; the
            // caller's later `forget` of it is a no-op.
            let _forgotten = self.tree.remove(victim);
        }
        gone
    }

    /// **The handles a host may give back for room, in the order it weighs them**: attached by no
    /// live request, used longest ago first. Which of them frees a block is the backend's answer
    /// (`get_prefix_holding`), asked by the caller.
    #[must_use]
    pub fn room_candidates(&self) -> Vec<u64> {
        self.room_candidates_at(std::time::Instant::now())
    }

    /// [`Self::room_candidates`] at `now`: a handle requests were put off for stays out of them until
    /// [`PREFIX_LEADER_PATIENCE`] passed since one last came for it.
    #[must_use]
    pub fn room_candidates_at(&self, now: std::time::Instant) -> Vec<u64> {
        let mut candidates = self.tree.unpinned_by_age();
        candidates.retain(|handle| {
            self.awaited_handles
                .get(handle)
                .is_none_or(|came| now.saturating_duration_since(*came) >= PREFIX_LEADER_PATIENCE)
        });
        candidates
    }

    /// **A chain weighing over this tree** whose seats' paths are `mapped` (`BlockRadix::weigh_chain`): what giving a
    /// chain of handles back together frees, where no one of them is the last holder of a conversation's earlier turns,
    /// grown one handle at a time by [`Self::weigh_into`].
    #[must_use]
    pub fn weigh_chain(
        &self,
        mapped: &[((PrefixScope, BlockKey), &[u32])],
    ) -> tenta_cache::ChainWeighing {
        let mapped: Vec<(&(PrefixScope, BlockKey), &[u32])> =
            mapped.iter().map(|(key, tokens)| (key, *tokens)).collect();
        self.tree.weigh_chain(&mapped)
    }

    /// **`handle` joins `weighing`'s chain**: the positions no handle but the chain's holds now, less what the seats'
    /// paths reach (`BlockRadix::weigh_into`).
    pub fn weigh_into(&self, weighing: &mut tenta_cache::ChainWeighing, handle: u64) -> usize {
        self.tree
            .weigh_into(weighing, handle)
            .saturating_mul(self.tree.block_tokens())
    }

    /// **`handle` was published from the seat `slot`** (TF-P02-120b): the seat shares the handle's
    /// blocks until it is cut back or reused.
    pub fn wrote(&mut self, handle: u64, slot: u32) {
        self.writers.insert(handle, slot);
    }

    /// **The seat `handle` was published from**, where one was noted ([`Self::wrote`]).
    #[must_use]
    pub fn writer_of(&self, handle: u64) -> Option<u32> {
        self.writers.get(&handle).copied()
    }

    /// **The seats that wrote a handle no live request holds**, each once (TF-P02-120b): the only
    /// idle seats whose shared blocks a give-back together with their prefix could free.
    #[must_use]
    pub fn cached_writers(&self) -> Vec<u32> {
        let mut seats: Vec<u32> = self
            .tree
            .unpinned_by_age()
            .into_iter()
            .filter_map(|handle| self.writers.get(&handle).copied())
            .collect();
        seats.sort_unstable();
        seats.dedup();
        seats
    }

    /// **Gives `handle` up for room**, counting the eviction only when it freed `freed` blocks. Its
    /// image was offered to the tier below first ([`Self::demotion`], ADR-0052 decision 9: demote
    /// instead of drop). The caller drops it on the backend and then [`Self::forget`]s it.
    pub fn evict(&mut self, _handle: u64, freed: usize) {
        if freed > 0 {
            self.counts.evicted = self.counts.evicted.saturating_add(1);
        }
    }

    /// Forgets a handle the backend gave back (or never took).
    pub fn forget(&mut self, handle: u64) {
        let _forgotten = self.tree.remove(handle);
        self.writers.remove(&handle);
        self.reattached.remove(&handle);
        self.awaited_handles.remove(&handle);
        self.used_at.remove(&handle);
        if let Some((_, used)) = &mut self.used {
            used.remove(&handle);
        }
    }

    /// Whether the tree holds `handle`.
    #[must_use]
    pub fn holds(&self, handle: u64) -> bool {
        self.tree.holds(handle)
    }

    /// What the cache did, and how many handles it holds now.
    #[must_use]
    pub fn counts(&self) -> PrefixCacheCounts {
        PrefixCacheCounts {
            live: self.tree.handles() as u64,
            ..self.counts
        }
    }
}

/// A tree that cannot be built is a defect of this file, not a request's; this is never reached.
fn unreachable_tree() -> BlockRadix<(PrefixScope, BlockKey)> {
    // `BlockRadix::new` refuses only zero, and both callers pass a positive count.
    #[allow(clippy::panic)]
    {
        panic!("a block radix of a positive block size is always built")
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]
mod tests {
    use super::*;

    /// **An image in regions reads as the same bytes in any window** (ABI 54): three regions of 8 KiB holding 20,000
    /// bytes give, in windows of 4,096, 3,000 and 20,000 bytes, exactly the bytes laid into them, a window crossing two
    /// regions put together, and every window but the last full; regions that cannot hold the image, or one left
    /// holding none of it, are refused.
    ///
    /// **Mutation.** Let a window stop at a region's end instead of crossing it, or count the last region whole: a row
    /// below moves.
    #[test]
    fn an_image_in_regions_reads_as_its_bytes_in_any_window() {
        use tenta_device::plugin::ffi::{RegionPart, TransferRegion};
        let bytes: Vec<u8> = (0..20_000_u32).map(|at| (at % 251) as u8).collect();
        let regions: Vec<Arc<RegionPart>> = bytes
            .chunks(8192)
            .map(|part| {
                let mut region = TransferRegion::zeroed(8192).expect("a region");
                region.bytes_mut()[..part.len()].copy_from_slice(part);
                Arc::new(RegionPart::whole(region))
            })
            .collect();
        let image = TierBytes::in_regions(regions.clone(), bytes.len()).expect("an image");
        assert_eq!(image.len(), 20_000);
        assert!(image.in_regions_held());
        assert_eq!(image.to_vec(), bytes);
        for most in [4096, 3000, 20_000, 1 << 20] {
            let windows: Vec<Vec<u8>> = image.windows(most).map(|window| window.to_vec()).collect();
            assert_eq!(windows.concat(), bytes, "windows of {most}");
            let (last, rest) = windows.split_last().expect("a window");
            assert!(
                rest.iter().all(|window| window.len() == most),
                "windows of {most}"
            );
            assert!(!last.is_empty() && last.len() <= most);
        }
        assert_eq!(image, TierBytes::heap(bytes.clone()));
        assert!(TierBytes::in_regions(regions.clone(), 30_000).is_none());
        assert!(TierBytes::in_regions(regions, 8_000).is_none());
        let empty = TierBytes::heap(Vec::new());
        assert_eq!(empty.windows(4096).count(), 1);
    }

    /// **A hit starts the prompt on its own chunk grid.** Matched blocks are capped one token below
    /// the prompt and rounded down to the chunk, so the remaining chunks start where a cold
    /// prefill's do.
    ///
    /// **Mutation.** Round to the block instead of the chunk, or drop the `prompt - 1` cap: a row
    /// below moves.
    #[test]
    fn a_hit_is_rounded_down_to_the_chunk_grid_and_leaves_a_chunk() {
        // 64 blocks (1,024 tokens) matched of a 2,000-token prompt, grid 256: 1,024.
        assert_eq!(hit_positions(64, 2000, 256), 1024);
        // 70 blocks (1,120 tokens): down to 1,024, never 1,120.
        assert_eq!(hit_positions(70, 2000, 256), 1024);
        // The whole prompt matched (1,024 tokens): capped at 1,023, so 768.
        assert_eq!(hit_positions(64, 1024, 256), 768);
        // Less than one chunk: a miss.
        assert_eq!(hit_positions(15, 2000, 256), 0);
        assert_eq!(hit_positions(16, 257, 256), 256);
        assert_eq!(hit_positions(16, 256, 256), 0);
        // The FP8 cache's grid.
        assert_eq!(hit_positions(300, 8000, 2048), 4096);
        // A grid that is not whole blocks shares nothing.
        assert_eq!(hit_positions(64, 2000, 100), 0);
        assert_eq!(hit_positions(64, 2000, 0), 0);
    }

    /// **A request publishes its prompt's grid-written part, rounded down to the grid.**
    #[test]
    fn a_publication_is_the_grid_written_part_of_the_prompt() {
        assert_eq!(
            publish_positions(GridFrontier::WholePrompt, 2000, 256),
            1792
        );
        assert_eq!(
            publish_positions(GridFrontier::WholePrompt, 2048, 256),
            2048
        );
        assert_eq!(publish_positions(GridFrontier::WholePrompt, 255, 256), 0);
        assert_eq!(publish_positions(GridFrontier::AtMost(700), 2000, 256), 512);
        assert_eq!(publish_positions(GridFrontier::AtMost(0), 2000, 256), 0);
        assert_eq!(
            publish_positions(GridFrontier::WholePrompt, 5000, 2048),
            4096
        );
    }

    /// **A warm-seat reuse keeps the grid only on the grid and within the previous frontier.**
    #[test]
    fn a_warm_reuse_keeps_the_grid_only_on_the_grid() {
        assert_eq!(
            GridFrontier::after_warm_reuse(512, 1000, 256),
            GridFrontier::WholePrompt
        );
        // Off the grid (the live grid is 128): the grid stops at the reuse.
        assert_eq!(
            GridFrontier::after_warm_reuse(640, 1000, 256),
            GridFrontier::AtMost(640)
        );
        // Past what the previous prompt wrote on the grid (decode-written positions): stops there.
        assert_eq!(
            GridFrontier::after_warm_reuse(1024, 900, 256),
            GridFrontier::AtMost(900)
        );
    }

    /// A scope under the fixture's pins, as the runtime keys the tree.
    fn keyed(scope: PrefixScope) -> (PrefixScope, BlockKey) {
        (scope, root_key(&pins(1), scope))
    }

    fn pins(model: u8) -> PinnedVersions {
        let hash = |seed: u8| {
            tenta_core_types::ContentHash::new(
                tenta_core_types::SchemaId::new("prefix-cache-test", 1).unwrap(),
                [seed; 32],
            )
        };
        PinnedVersions::pin(hash(model), hash(2), hash(3), 8192)
    }

    /// **A block's address names its whole prefix and its pins**: the same tokens under another
    /// model, another scope or after another earlier block have another address; the same ones the
    /// same.
    ///
    /// **Mutation.** Drop the previous key from the chain, or the scope from the root: a row moves.
    #[test]
    fn a_block_key_names_the_whole_prefix_its_pins_and_its_scope() {
        let scope = PrefixScope::Context {
            tenant: 1,
            context: 2,
        };
        let root = root_key(&pins(1), scope);
        assert_eq!(root, root_key(&pins(1), scope));
        assert_ne!(root, root_key(&pins(9), scope), "another model");
        assert_ne!(root, root_key(&pins(1), PrefixScope::Tenant { tenant: 1 }));
        assert_ne!(
            root,
            root_key(
                &pins(1),
                PrefixScope::Context {
                    tenant: 1,
                    context: 3
                }
            ),
            "another security context"
        );
        let first: Vec<u32> = (0..48).collect();
        let mut second = first.clone();
        second[0] = 99;
        let keys = block_keys(&root, &first);
        assert_eq!(keys.len(), 3, "whole blocks only");
        let other = block_keys(&root, &second);
        assert_ne!(
            keys[2], other[2],
            "a different first block changes every later address"
        );
        assert_eq!(block_keys(&root, &first[..32]), keys[..2].to_vec());
        assert_eq!(block_keys(&root, &first[..15]), Vec::<BlockKey>::new());
    }

    /// **The three frontier rules a request opens with** (review M2): a parked restore and a graft
    /// publish nothing they did not watch being written, and a warm reuse past what the seat's
    /// previous request wrote on the grid keeps only that much.
    ///
    /// **Mutation.** Drop `restored` or `grafted` from the first test of `on_opening`, or pass
    /// `usize::MAX` for `previous`: a row moves.
    #[test]
    fn a_request_opens_with_the_frontier_its_bytes_were_written_with() {
        assert_eq!(
            GridFrontier::on_opening(true, false, 512, 2048, 256),
            GridFrontier::AtMost(0),
            "a parked restore"
        );
        assert_eq!(
            GridFrontier::on_opening(false, true, 512, 2048, 256),
            GridFrontier::AtMost(0),
            "a graft"
        );
        assert_eq!(
            GridFrontier::on_opening(false, false, 0, 0, 256),
            GridFrontier::WholePrompt
        );
        assert_eq!(
            GridFrontier::on_opening(false, false, 1024, 512, 256),
            GridFrontier::AtMost(512),
            "a reuse past the previous request's grid-written prompt"
        );
        assert_eq!(
            GridFrontier::on_opening(false, false, 512, 1024, 256),
            GridFrontier::WholePrompt
        );
    }

    fn identity(tenant: u64, context: u64) -> RequestIdentity {
        RequestIdentity {
            tenant: tenta_core_types::TenantId::new(tenant).unwrap(),
            context: tenta_core_types::SecurityContextId::new(context).unwrap(),
        }
    }

    /// **A scope is ADR-0009's policy applied to the request**, and the backend's word for it.
    #[test]
    fn a_scope_is_the_policy_applied_to_the_request() {
        let asking = identity(3, 5);
        assert_eq!(
            PrefixScope::of(PrefixSharing::Disabled, asking),
            PrefixScope::Context {
                tenant: 3,
                context: 5
            }
        );
        assert_eq!(
            PrefixScope::of(PrefixSharing::WithinTenant, asking),
            PrefixScope::Tenant { tenant: 3 }
        );
        assert_eq!(
            PrefixScope::of(PrefixSharing::AcrossContexts, asking),
            PrefixScope::All
        );
        assert_eq!(
            PrefixScope::of(PrefixSharing::Disabled, asking).word(),
            PrefixShareRepr::SCOPE_CONTEXT
        );
        assert_eq!(PrefixScope::All.word(), PrefixShareRepr::SCOPE_ALL);
    }

    /// **A peek counts nothing and stays inside its scope** (TF-P02-109): the replica router asks
    /// every replica how much of a prompt it caches, and asking must not change a replica's
    /// counters, pins or ages.
    #[test]
    fn a_peek_reads_the_cached_run_and_changes_nothing() {
        let mut cache = SharedPrefixes::new();
        let tokens: Vec<u32> = (0..600).collect();
        let mine = keyed(PrefixScope::of(PrefixSharing::Disabled, identity(1, 1)));
        let theirs = keyed(PrefixScope::of(PrefixSharing::Disabled, identity(1, 2)));
        assert_eq!(cache.peek(mine, &tokens), 0);
        let handle = cache.mint();
        cache.published(mine, &tokens[..512], handle);
        assert_eq!(cache.peek(mine, &tokens), 512);
        assert_eq!(cache.peek(mine, &tokens[..100]), 96);
        assert_eq!(cache.peek(theirs, &tokens), 0);
        let counts = cache.counts();
        assert_eq!((counts.lookups, counts.hits), (0, 0));
    }

    /// **A prompt of another context never reaches a prefix it did not publish under `none`.**
    #[test]
    fn a_lookup_never_crosses_its_scope() {
        let mut cache = SharedPrefixes::new();
        let tokens: Vec<u32> = (0..600).collect();
        let mine = keyed(PrefixScope::of(PrefixSharing::Disabled, identity(1, 1)));
        let theirs = keyed(PrefixScope::of(PrefixSharing::Disabled, identity(1, 2)));
        let handle = cache.mint();
        assert!(cache.published(mine, &tokens[..512], handle).is_empty());
        assert_eq!(cache.lookup(mine, &tokens, 256), Some((handle, 512)));
        assert_eq!(cache.lookup(theirs, &tokens, 256), None);
        // Under `tenant` both contexts of tenant 1 share one tree.
        let shared = keyed(PrefixScope::of(PrefixSharing::WithinTenant, identity(1, 1)));
        let other = keyed(PrefixScope::of(PrefixSharing::WithinTenant, identity(1, 2)));
        let tenant_handle = cache.mint();
        cache.published(shared, &tokens[..512], tenant_handle);
        assert_eq!(
            cache.lookup(other, &tokens, 256),
            Some((tenant_handle, 512))
        );
        assert_eq!(cache.counts().lookups, 3);
        // The same tokens under another model's pins are another tree.
        let other_model = (mine.0, root_key(&pins(9), mine.0));
        assert_eq!(cache.lookup(other_model, &tokens, 256), None);
        // A published chain is named by its content address.
        let root = mine.1;
        assert_eq!(
            cache.key_of(handle),
            block_keys(&root, &tokens[..512]).last().copied()
        );
    }

    /// **A tree on a device's clock offers the stamp of the oldest handle no request holds** (the Mac's broker run of
    /// 2026-11-16: a model whose idle room was only cached prefixes offered nothing to the device's other model): stamps come
    /// from the device's one clock at publication, attach and release, an attached handle is never offered, a forgotten
    /// one is gone, and a tree off any clock offers nothing.
    ///
    /// **Mutation.** Stamp from the tree's own age, offer an attached handle, or keep a forgotten one: this fails.
    #[test]
    fn a_tree_on_the_devices_clock_offers_its_oldest_unheld_prefix() {
        let room = crate::device_room::DeviceRoom::new();
        let other = room.join();
        let mut cache = SharedPrefixes::new();
        let scope = keyed(PrefixScope::All);
        let first = cache.mint();
        cache.published(scope, &[1; 256], first);
        assert_eq!(cache.oldest_unheld_stamp(), None, "off the device's clock");
        cache.use_device_clock(room.clock());
        let second = cache.mint();
        let third = cache.mint();
        let before = other.tick();
        cache.published(scope, &[2; 256], second);
        cache.published(scope, &[3; 256], third);
        // the oldest unheld handle (`first`, published before the clock) has no stamp, so `second` is offered
        let offered = cache.oldest_unheld_stamp().expect("a stamp");
        assert!(offered > before, "stamped by the device's one clock");
        cache.attached(second, 256);
        let third_stamp = cache.oldest_unheld_stamp().expect("the third");
        assert!(third_stamp > offered);
        cache.released(second);
        assert_eq!(
            cache.oldest_unheld_stamp(),
            Some(third_stamp),
            "a release is a use: the third is now the oldest"
        );
        cache.forget(third);
        cache.forget(second);
        assert_eq!(
            cache.oldest_unheld_stamp(),
            None,
            "`first` alone, stamped by no clock"
        );
        cache.forget(first);
    }

    /// **What a prompt would attach is the handle its lookup answers**, in a tree of snapshots and in one without, and asking
    /// counts nothing, pins nothing and moves no age; with that handle gone it is the shorter one of the same chain.
    ///
    /// **Mutation.** Take the longest chain for a handle's own end in a tree of snapshots: the row of 300 tokens moves.
    #[test]
    fn what_a_prompt_would_attach_is_what_its_lookup_answers() {
        for own_ends in [false, true] {
            let mut cache = SharedPrefixes::new();
            if own_ends {
                cache.attaching_at_own_end();
            }
            let scope = keyed(PrefixScope::All);
            let tokens: Vec<u32> = (0..600).collect();
            let (short, long) = (cache.mint(), cache.mint());
            for (handle, end) in [(short, 256), (long, 512)] {
                for subsumed in cache.published(scope, &tokens[..end], handle) {
                    cache.forget(subsumed);
                }
            }
            let (counts, order) = (cache.counts(), cache.room_candidates());
            assert_eq!(cache.would_attach(scope, &tokens), Some(long));
            let partial = cache.would_attach(scope, &tokens[..300]);
            assert_eq!(partial, Some(if own_ends { short } else { long }));
            assert_eq!(cache.would_attach(scope, &[7; 600]), None);
            assert_eq!(cache.counts(), counts);
            assert_eq!(cache.room_candidates(), order);
            for end in [300, 600] {
                let asked = cache.would_attach(scope, &tokens[..end]);
                let found = cache.lookup(scope, &tokens[..end], 256);
                assert_eq!(asked, found.map(|(handle, _)| handle));
            }
            cache.forget(long);
            let left = own_ends.then_some(short);
            assert_eq!(cache.would_attach(scope, &tokens), left);
        }
    }

    /// **Room is weighed over the unattached handles used longest ago first, never an attached
    /// one, and an eviction counts only when it freed a block.**
    #[test]
    fn room_candidates_skip_attached_handles_and_evictions_count_only_freed_blocks() {
        let mut cache = SharedPrefixes::new();
        let scope = keyed(PrefixScope::All);
        let first = cache.mint();
        let second = cache.mint();
        cache.published(scope, &[1; 256], first);
        cache.published(scope, &[2; 256], second);
        cache.attached(first, 256);
        assert_eq!(cache.room_candidates(), vec![second]);
        cache.evict(second, 0);
        cache.forget(second);
        assert_eq!(
            cache.counts().evicted,
            0,
            "a drop that freed nothing is no eviction"
        );
        assert!(
            cache.room_candidates().is_empty(),
            "the only handle is attached"
        );
        cache.released(first);
        assert_eq!(cache.room_candidates(), vec![first]);
        cache.evict(first, 16);
        assert_eq!(cache.counts().evicted, 1);
    }

    /// **A tree of snapshots hits only a handle's own end, on the grid** (ADR-0053 decision 4).
    ///
    /// **Mutation.** Take the block-only `longest` in snapshot mode: the 1,000-token prompt hits
    /// 768 of the 1,024-token handle, where no snapshot stands.
    #[test]
    fn a_tree_of_snapshots_hits_only_a_handles_own_end() {
        let mut cache = SharedPrefixes::new();
        cache.holding_snapshots(8, 150 << 20);
        let scope = keyed(PrefixScope::All);
        let tokens: Vec<u32> = (0..2000).collect();
        let long = cache.mint();
        assert!(cache.published(scope, &tokens[..1024], long).is_empty());
        // A prompt reaching past the handle's end attaches its end.
        assert_eq!(
            cache.lookup(scope, &tokens[..1500], 256),
            Some((long, 1024))
        );
        // One that ends inside the handle has no snapshot to attach.
        assert_eq!(cache.lookup(scope, &tokens[..1000], 256), None);
        // A shorter handle on the same path is kept beside it, and attaches where it ends.
        let short = cache.mint();
        assert!(cache.published(scope, &tokens[..512], short).is_empty());
        assert!(cache.holds(long));
        assert_eq!(
            cache.lookup(scope, &tokens[..1000], 256),
            Some((short, 512))
        );
        // The whole prompt as its own end is capped one token below: no hit at 1,024 of 1,024.
        assert_eq!(
            cache.lookup(scope, &tokens[..1024], 256),
            Some((short, 512))
        );
    }

    /// **A ring's tree takes the same end rule with no page budget** (ABI 73, ADR-0013 amendment of 2026-12-05 on
    /// handles at their own end): a lookup attaches only a handle's own end, a publication always finds a spare page
    /// and no handle is ever chosen to give one back; the tree of blocks beside it still attaches inside a handle.
    ///
    /// **Mutation.** Leave `attaching_at_own_end` unset, or answer `spare_page` `false` with no budget: a row flips.
    #[test]
    fn a_rings_tree_hits_only_a_handles_own_end_and_counts_no_pages() {
        let scope = keyed(PrefixScope::All);
        let tokens: Vec<u32> = (0..2000).collect();
        let mut blocks = SharedPrefixes::new();
        let handle = blocks.mint();
        assert!(blocks.published(scope, &tokens[..1024], handle).is_empty());
        assert_eq!(
            blocks.lookup(scope, &tokens[..1000], 256),
            Some((handle, 768)),
            "a tree of blocks attaches inside a handle"
        );
        let mut ring = SharedPrefixes::new();
        ring.attaching_at_own_end();
        assert!(ring.at_own_end());
        let long = ring.mint();
        assert!(ring.published(scope, &tokens[..1024], long).is_empty());
        assert_eq!(ring.lookup(scope, &tokens[..1500], 256), Some((long, 1024)));
        assert_eq!(ring.lookup(scope, &tokens[..1000], 256), None);
        for at in [256, 512, 768] {
            let handle = ring.mint();
            assert!(ring.published(scope, &tokens[..at], handle).is_empty());
        }
        assert!(ring.spare_page(), "a ring's handles hold blocks, not pages");
        assert!(ring.snapshot_room(PrefixScope::All).is_empty());
    }

    /// The weighing of one point of `tokens`, a prompt opened as leader `leader`: whether it is
    /// published for a reason other than a spare page of the store (a first sight is
    /// `a_first_sight_is_published_only_into_a_free_page`'s).
    fn want(
        cache: &SharedPrefixes,
        key: (PrefixScope, BlockKey),
        keys: &[BlockKey],
        tokens: &[u32],
        point: usize,
        leader: u64,
    ) -> bool {
        let end = publish_positions(GridFrontier::WholePrompt, tokens.len(), 256);
        let want = SnapshotWant {
            key,
            keys,
            tokens,
            prompt: tokens.len(),
            point,
            chunk: 256,
            next: point + 256,
            end,
            leader,
        };
        cache.wanted_snapshot(want) && !cache.first_sight(want)
    }

    /// **A tree of snapshots publishes a point only where another prompt seen attaches deepest**
    /// (TF-P02-133): a prompt nobody shares publishes nothing; the second copy of a prompt (the
    /// first was seen) publishes its end; the second prompt of a shared beginning publishes the
    /// shared part's last grid point, and its end because it shares a chunk; a point a handle
    /// already ends at is never published again; a tree of blocks alone is unchanged.
    ///
    /// **Mutation.** Drop the self term (`at < prompt`) from `others`, compare `>=` for `>`, drop
    /// the `ends_here` test, the conversation clause `others(chunk) > 0` or its `wholes` test: a
    /// row below flips.
    #[test]
    fn a_snapshot_point_is_published_only_where_another_prompt_seen_attaches() {
        let key = keyed(PrefixScope::All);
        let mut cache = SharedPrefixes::new();
        let first: Vec<u32> = (0..1100).collect();
        let first_keys = block_keys(&key.1, &first);
        let end = publish_positions(GridFrontier::WholePrompt, first.len(), 256);
        assert_eq!(end, 1024);
        // A tree of blocks alone weighs nothing: every point is published as before.
        assert!(want(&cache, key, &first_keys, &first, 1024, 0));
        cache.holding_snapshots(8, 150 << 20);
        // Alone: nothing at any point, before or after its own open is counted.
        for point in [256, 512, 768, 1024] {
            assert!(!want(&cache, key, &first_keys, &first, point, 0), "{point}");
        }
        cache.opened_prompt(key, &first_keys, first.len(), 256);
        for point in [256, 512, 768, 1024] {
            assert!(!want(&cache, key, &first_keys, &first, point, 0), "{point}");
        }
        // Its copy, seen on arrival: the first publishes its end only, where the copy attaches.
        cache.note_prompt(key, &first_keys, first.len(), 256);
        assert!(want(&cache, key, &first_keys, &first, 1024, 0));
        for point in [256, 512, 768] {
            assert!(!want(&cache, key, &first_keys, &first, point, 0), "{point}");
        }
        // A third prompt sharing 600 tokens and going on: the shared part's last grid point (512)
        // is where it attaches deepest, so 512 is published too.
        let mut branching = first.clone();
        branching[600] = 99_999;
        let branching_keys = block_keys(&key.1, &branching);
        cache.note_prompt(key, &branching_keys, branching.len(), 256);
        assert!(want(&cache, key, &first_keys, &first, 512, 0));
        assert!(!want(&cache, key, &first_keys, &first, 768, 0));
        // The branching prompt itself: 512 (the others attach there deepest on its path), and its
        // end because it shares a chunk with another prompt (the next turn of a conversation).
        assert!(want(&cache, key, &branching_keys, &branching, 512, 0));
        assert!(!want(&cache, key, &branching_keys, &branching, 768, 0));
        assert!(want(&cache, key, &branching_keys, &branching, 1024, 0));
        // Where a handle already ends, nothing is published again.
        let handle = cache.mint();
        assert!(cache.published(key, &first[..512], handle).is_empty());
        assert!(!want(&cache, key, &first_keys, &first, 512, 0));
        assert!(!want(&cache, key, &branching_keys, &branching, 512, 0));
        // An open after its arrival note is not counted twice: the copy opening leaves the counts.
        cache.opened_prompt(key, &first_keys, first.len(), 256);
        assert!(want(&cache, key, &first_keys, &first, 1024, 0));
        let unrelated: Vec<u32> = (5_000..6_100).collect();
        let unrelated_keys = block_keys(&key.1, &unrelated);
        cache.opened_prompt(key, &unrelated_keys, unrelated.len(), 256);
        assert!(!want(&cache, key, &unrelated_keys, &unrelated, 1024, 0));
        assert_eq!(cache.seen_tokens(&first_keys, first.len(), 256), 1024);
        assert_eq!(
            cache.seen_tokens(&unrelated_keys, unrelated.len(), 256),
            1024
        );
        let fresh: Vec<u32> = (9_000..10_100).collect();
        let fresh_keys = block_keys(&key.1, &fresh);
        assert_eq!(cache.seen_tokens(&fresh_keys, fresh.len(), 256), 0);
        // A prompt exactly on the grid sent again: its copy attaches at 256, so 256 is wanted and
        // its own end is not (the same prompt again is no next turn).
        let exact: Vec<u32> = (40_000..40_512).collect();
        let exact_keys = block_keys(&key.1, &exact);
        cache.opened_prompt(key, &exact_keys, exact.len(), 256);
        cache.opened_prompt(key, &exact_keys, exact.len(), 256);
        assert!(want(&cache, key, &exact_keys, &exact, 256, 0));
        assert!(!want(&cache, key, &exact_keys, &exact, 512, 0));
    }

    /// Prompts asked of one tree of snapshots, on a grid of 256 tokens with a page for every snapshot.
    struct Talks {
        cache: SharedPrefixes,
        key: (PrefixScope, BlockKey),
    }

    impl Talks {
        fn new() -> Self {
            let mut cache = SharedPrefixes::new();
            cache.holding_snapshots(64, 150 << 20);
            let key = keyed(PrefixScope::All);
            Self { cache, key }
        }

        /// `length` tokens: `kept` of `before`, then tokens nobody else sends, told apart by `own`.
        fn on(before: &[u32], kept: usize, own: u32, length: usize) -> Vec<u32> {
            let mut prompt = before[..kept].to_vec();
            prompt.extend((kept..length).map(|at| own * 10_000 + at as u32));
            prompt
        }

        /// **The prompts arrive together and are written one after another**, as the host has equal beginnings wait for
        /// each other: where each attached, and the points it published behind that.
        fn ask(&mut self, prompts: &[&[u32]]) -> Vec<(usize, Vec<usize>)> {
            for prompt in prompts {
                let keys = block_keys(&self.key.1, prompt);
                self.cache.note_prompt(self.key, &keys, prompt.len(), 256);
            }
            prompts.iter().map(|prompt| self.write(prompt)).collect()
        }

        fn write(&mut self, prompt: &[u32]) -> (usize, Vec<usize>) {
            let (key, keys) = (self.key, block_keys(&self.key.1, prompt));
            self.cache.opened_prompt(key, &keys, prompt.len(), 256);
            let hit = self.cache.lookup(key, prompt, 256);
            let attached = hit.map_or(0, |(_, positions)| positions);
            let end = publish_positions(GridFrontier::WholePrompt, prompt.len(), 256);
            let mut published = Vec::new();
            for point in (attached + 256..=end).step_by(256) {
                let want = SnapshotWant {
                    key,
                    keys: &keys,
                    tokens: prompt,
                    prompt: prompt.len(),
                    point,
                    chunk: 256,
                    next: point + 256,
                    end,
                    leader: 0,
                };
                if self.cache.wanted_snapshot(want) {
                    let handle = self.cache.mint();
                    assert!({ self.cache.published(key, &prompt[..point], handle) }.is_empty());
                    published.push(point);
                }
            }
            (attached, published)
        }

        /// The snapshot at the first `point` tokens of `prompt` is given back and no tier keeps it.
        fn lose(&mut self, prompt: &[u32], point: usize) {
            let hit = self.cache.lookup(self.key, &prompt[..point + 1], 256);
            let (handle, positions) = hit.expect("a snapshot to lose");
            assert_eq!(positions, point);
            self.cache.forget(handle);
        }
    }

    /// **A chat of four turns alone** (ADR-0053 amendment of 2026-12-25): each turn attaches where the one before ended and
    /// publishes its own end. A snapshot lost in the middle is not published again: the turn behind it attaches a turn
    /// further back, and the next one is as warm as before. With every snapshot lost, one cold turn publishes one.
    ///
    /// **Mutation.** Drop `turn_before` from `weigh`: the turn behind a lost snapshot publishes the turns before it again.
    #[test]
    fn a_chat_publishes_each_turns_own_end_also_behind_a_lost_snapshot() {
        let chat = Talks::on(&[], 0, 1, 1700);
        let [first, second, third, fourth, fifth] =
            [600, 850, 1100, 1400, 1700].map(|length| &chat[..length]);
        let mut talks = Talks::new();
        assert_eq!(talks.ask(&[first]), [(0, vec![512])]);
        assert_eq!(talks.ask(&[second]), [(512, vec![768])]);
        assert_eq!(talks.ask(&[third]), [(768, vec![1024])]);
        assert_eq!(talks.ask(&[fourth]), [(1024, vec![1280])]);

        let mut talks = Talks::new();
        talks.ask(&[first]);
        talks.ask(&[second]);
        talks.lose(second, 768);
        assert_eq!(talks.ask(&[third]), [(512, vec![1024])]);
        assert_eq!(talks.ask(&[fourth]), [(1024, vec![1280])]);
        talks.lose(first, 512);
        talks.lose(third, 1024);
        talks.lose(fourth, 1280);
        assert_eq!(talks.ask(&[fifth]), [(0, vec![1536])]);
    }

    /// **Two chats sharing a system message** of 600 tokens: the second publishes the message's last grid point beside its
    /// own end, and the third chat attaches there; neither chat's turns are any colder for it.
    ///
    /// **Mutation.** Take any one prompt that shares a beginning for a turn before (drop `one_answered_ends`): the second
    /// chat publishes no system message, and the third is cold.
    #[test]
    fn chats_sharing_a_system_message_publish_it_once() {
        let system = Talks::on(&[], 0, 1, 600);
        let [one, two, three] = [2, 3, 4].map(|own| Talks::on(&system, 600, own, 1100));
        let mut talks = Talks::new();
        assert_eq!(talks.ask(&[&one[..850]]), [(0, vec![768])]);
        assert_eq!(talks.ask(&[&two[..850]]), [(0, vec![512, 768])]);
        assert_eq!(talks.ask(&[&three[..850]]), [(512, vec![768])]);
        for chat in [&one, &two, &three] {
            assert_eq!(talks.ask(&[chat]), [(768, vec![1024])]);
        }
    }

    /// **A turn asked for again, with another answer**: the same prompt attaches at its own end and publishes nothing; the
    /// turn after it goes on from there whichever answer it holds; a question written anew goes on from the turn before.
    #[test]
    fn a_turn_asked_again_and_gone_on_from_differently_stays_warm() {
        let chat = Talks::on(&[], 0, 1, 1100);
        let mut talks = Talks::new();
        talks.ask(&[&chat[..600]]);
        talks.ask(&[&chat[..850]]);
        assert_eq!(talks.ask(&[&chat[..850]]), [(768, vec![])]);
        let other_answer = Talks::on(&chat, 850, 2, 1100);
        assert_eq!(talks.ask(&[&other_answer]), [(768, vec![1024])]);
        assert_eq!(talks.ask(&[&chat]), [(768, vec![1024])]);
        let other_question = Talks::on(&chat, 700, 3, 850);
        assert_eq!(talks.ask(&[&other_question]), [(512, vec![768])]);
    }

    /// **Two people going on from one shared turn** both attach at its end. **The rule's cost**: where that snapshot is
    /// lost, the first is taken for the turn after and publishes its own end alone; the second is cold too and publishes the
    /// shared turn's, and the third finds it.
    ///
    /// **Mutation.** Take two prompts that go on from a point for one (`here <= 2`): the third is cold.
    #[test]
    fn people_going_on_from_one_shared_turn_attach_at_its_end() {
        let shared = Talks::on(&[], 0, 1, 600);
        let [one, two, three] = [2, 3, 4].map(|own| Talks::on(&shared, 600, own, 850));
        let mut talks = Talks::new();
        talks.ask(&[&shared]);
        assert_eq!(talks.ask(&[&one]), [(512, vec![768])]);
        assert_eq!(talks.ask(&[&two]), [(512, vec![768])]);

        let mut talks = Talks::new();
        talks.ask(&[&shared]);
        talks.lose(&shared, 512);
        assert_eq!(talks.ask(&[&one]), [(0, vec![768])]);
        assert_eq!(talks.ask(&[&two]), [(0, vec![512, 768])]);
        assert_eq!(talks.ask(&[&three]), [(512, vec![768])]);
    }

    /// **An agent that sends the same history three times at once**: one writes it and the two others attach at its end,
    /// also where the snapshot of the turn before is lost. Three different continuations sent at once are told apart from
    /// a turn after: the first publishes the lost turn's end for the two behind it.
    ///
    /// **Mutation.** Take a prompt that still waits for a turn before (`Some(&(1, 1))` in `one_answered_ends`): the first
    /// turn behind the second is cold.
    #[test]
    fn an_agents_requests_at_once_share_what_the_first_writes() {
        let history = Talks::on(&[], 0, 1, 850);
        for lost in [false, true] {
            let mut talks = Talks::new();
            talks.ask(&[&history[..600]]);
            if lost {
                talks.lose(&history, 512);
            }
            let warm = if lost { 0 } else { 512 };
            assert_eq!(
                talks.ask(&[&history, &history, &history]),
                [(warm, vec![768]), (768, vec![]), (768, vec![])],
                "lost {lost}"
            );
        }
        let tasks = [2, 3, 4].map(|own| Talks::on(&history, 600, own, 850));
        let mut talks = Talks::new();
        talks.ask(&[&history[..600]]);
        talks.lose(&history, 512);
        assert_eq!(
            talks.ask(&[&tasks[0], &tasks[1], &tasks[2]]),
            [(0, vec![512, 768]), (512, vec![768]), (512, vec![768])]
        );
        // The first turn waits behind the second of its own chat, asked again with its snapshot lost or never answered
        // before: published for it.
        for asked_before in [true, false] {
            let mut talks = Talks::new();
            if asked_before {
                talks.ask(&[&history[..600]]);
                talks.lose(&history, 512);
            }
            assert_eq!(
                talks.ask(&[&history, &history[..600]]),
                [(0, vec![512, 768]), (512, vec![])],
                "asked before {asked_before}"
            );
        }
    }

    /// **A first sight is published at its repeat point whatever the store holds, and a run of them
    /// never stops** (ADR-0053 amendment of 2026-11-14, superseding TF-P02-133's free-page rule and
    /// its unattached-run stop): an end nobody was seen sharing is published at the point its repeat
    /// attaches, into a free page or, in a full store, over the least recently used snapshot, which
    /// goes to the tier below.
    ///
    /// **Mutation.** Skip a first sight in a full store, stop after a store's worth went unattached,
    /// or stand it at the end instead of the repeat point: a row below flips.
    #[test]
    fn a_first_sight_is_published_at_its_repeat_point_whatever_the_store_holds() {
        let key = keyed(PrefixScope::All);
        let mut cache = SharedPrefixes::new();
        cache.holding_snapshots(2, 1);
        let sight = |cache: &mut SharedPrefixes, seed: u32| {
            let prompt: Vec<u32> = (seed * 10_000..seed * 10_000 + 600).collect();
            let keys = block_keys(&key.1, &prompt);
            cache.opened_prompt(key, &keys, prompt.len(), 256);
            let at = |cache: &SharedPrefixes, point: usize| {
                cache.first_sight(SnapshotWant {
                    key,
                    keys: &keys,
                    tokens: &prompt,
                    prompt: prompt.len(),
                    point,
                    chunk: 256,
                    next: point + 256,
                    end: 512,
                    leader: 0,
                })
            };
            assert!(!at(cache, 256), "the repeat point only");
            let wanted = at(cache, 512);
            let handle = cache.mint();
            if wanted {
                let _gone = cache.published(key, &prompt[..512], handle);
            }
            wanted
        };
        for seed in 1..=20_u32 {
            assert!(sight(&mut cache, seed), "first sight {seed}");
            for victim in cache.snapshot_room(PrefixScope::All).into_iter().take(1) {
                cache.snapshot_evicted(victim);
                cache.forget(victim);
            }
        }
        // A prompt exactly on the grid: its copy attaches one grid unit short of it, so the first
        // sight stands there, not at the prompt's own end.
        let exact: Vec<u32> = (50_000..50_512).collect();
        let exact_keys = block_keys(&key.1, &exact);
        let mut fresh = SharedPrefixes::new();
        fresh.holding_snapshots(2, 1);
        fresh.opened_prompt(key, &exact_keys, exact.len(), 256);
        let at = |point: usize| {
            fresh.wanted_snapshot(SnapshotWant {
                key,
                keys: &exact_keys,
                tokens: &exact,
                prompt: exact.len(),
                point,
                chunk: 256,
                next: point + 256,
                end: 512,
                leader: 0,
            })
        };
        assert!(at(256), "the repeat point of a 512-token prompt is 256");
        assert!(!at(512), "and not its end");
    }

    /// **A full store gives back its least recently used snapshot, a hit renews one, and a cyclic
    /// burst larger than the store hits nothing on the device** (ADR-0053 amendment of
    /// 2026-11-14): the burst is what the tier below holds, and a returning prompt comes back from
    /// it. 32 prompts into 26 pages twice hit nothing the second time; the room road's candidates
    /// are in plain age order.
    ///
    /// **Mutation.** Give back the newest first (the retired probation order), or do not renew a
    /// hit's age in `attached`: the first rows fail.
    #[test]
    fn a_full_store_gives_back_the_least_recently_used_snapshot() {
        let key = keyed(PrefixScope::All);
        let mut cache = SharedPrefixes::new();
        cache.holding_snapshots(2, 1);
        let a: Vec<u32> = (0..512).collect();
        let b: Vec<u32> = (1_000..1_512).collect();
        let first = cache.mint();
        assert!(cache.published(key, &a, first).is_empty());
        let second = cache.mint();
        assert!(cache.published(key, &b, second).is_empty());
        assert_eq!(cache.snapshot_room(PrefixScope::All), [first, second]);
        assert_eq!(cache.room_candidates(), vec![first, second]);
        // A hit on the older one renews it: the other is now the one to go.
        cache.attached(first, 256);
        cache.released(first);
        assert_eq!(cache.snapshot_room(PrefixScope::All), [second, first]);
        assert_eq!(cache.room_candidates(), vec![second, first]);

        // The scripted cyclic workload: 32 distinct prompts, 26 pages, twice.
        let mut cache = SharedPrefixes::new();
        cache.holding_snapshots(26, 1);
        let prompts: Vec<Vec<u32>> = (0..32_u32)
            .map(|index| (index * 10_000..index * 10_000 + 600).collect())
            .collect();
        let mut hits = [0_usize; 2];
        let mut given_back = 0_usize;
        for hits_of_pass in &mut hits {
            for prompt in &prompts {
                let keys = block_keys(&key.1, prompt);
                if let Some((handle, positions)) = cache.lookup(key, prompt, 256) {
                    cache.attached(handle, positions);
                    cache.released(handle);
                    *hits_of_pass += 1;
                    continue;
                }
                cache.opened_prompt(key, &keys, prompt.len(), 256);
                assert!(cache.wanted_snapshot(SnapshotWant {
                    key,
                    keys: &keys,
                    tokens: prompt,
                    prompt: prompt.len(),
                    point: 512,
                    chunk: 256,
                    next: 768,
                    end: 512,
                    leader: 0,
                }));
                for victim in cache.snapshot_room(PrefixScope::All).into_iter().take(1) {
                    cache.snapshot_evicted(victim);
                    cache.forget(victim);
                    given_back += 1;
                }
                let handle = cache.mint();
                assert!(cache.published(key, &prompt[..512], handle).is_empty());
            }
        }
        assert_eq!(
            hits,
            [0, 0],
            "a cycle larger than the store hits nothing on the device"
        );
        assert_eq!(
            given_back,
            64 - 26,
            "every publication past the 26th gave one back"
        );
    }

    /// **The seen record keeps scopes apart and stays bounded** (TF-P02-133): another tenant's copy
    /// of a prompt does not make it published (the chain keys are over the scope's root), and
    /// neither the points nor the unconsumed arrival notes grow past their bounds.
    ///
    /// **Mutation.** Drop the eviction sweep from `SeenPrompts::count` or from `note_prompt`: a
    /// bound below is passed.
    #[test]
    fn the_seen_record_keeps_scopes_apart_and_stays_bounded() {
        let alice = keyed(PrefixScope::Tenant { tenant: 1 });
        let bob = keyed(PrefixScope::Tenant { tenant: 2 });
        let mut cache = SharedPrefixes::new();
        cache.holding_snapshots(8, 1);
        let prompt: Vec<u32> = (0..600).collect();
        let alice_keys = block_keys(&alice.1, &prompt);
        let bob_keys = block_keys(&bob.1, &prompt);
        cache.opened_prompt(alice, &alice_keys, prompt.len(), 256);
        cache.note_prompt(bob, &bob_keys, prompt.len(), 256);
        assert!(!want(&cache, alice, &alice_keys, &prompt, 512, 0));
        cache.note_prompt(alice, &alice_keys, prompt.len(), 256);
        assert!(want(&cache, alice, &alice_keys, &prompt, 512, 0));
        // Unconsumed arrival notes (requests refused while queued) stay bounded.
        for value in 0..(SEEN_PENDING_MAX as u32 + 100) {
            let short = vec![value; 20];
            let keys = block_keys(&alice.1, &short);
            cache.note_prompt(alice, &keys, short.len(), 256);
        }
        assert!(cache.seen.pending.len() <= SEEN_PENDING_MAX);
        // The points stay bounded: one point a prompt of 257 tokens, keys made up.
        let mut keys = vec![[0_u8; 32]; 16];
        for value in 0..(SEEN_PROMPT_POINTS as u32 + 100) {
            keys[15][..4].copy_from_slice(&value.to_le_bytes());
            cache.seen.count(&keys, 257, 256, false);
        }
        assert!(cache.seen.points.len() <= SEEN_PROMPT_POINTS);
        assert!(
            cache.seen.points.len() > SEEN_PROMPT_POINTS / 2,
            "the newest are kept"
        );
    }

    /// **A point a newcomer was put off for is published** (TF-P02-133), only by the leader it
    /// waits for and only while that leader is there.
    ///
    /// **Mutation.** Skip the leader's `wanted` test: a row below flips.
    #[test]
    fn a_wanted_point_is_published_by_its_leader() {
        let key = keyed(PrefixScope::All);
        let mut cache = SharedPrefixes::new();
        cache.holding_snapshots(8, 150 << 20);
        let prompt: Vec<u32> = (0..600).collect();
        let keys = block_keys(&key.1, &prompt);
        cache.opened_prompt(key, &keys, prompt.len(), 256);
        let plan = LeaderPlan {
            tokens: &prompt[..512],
            owed: &[256, 512],
            lands_at: None,
            written: 0,
        };
        let id = cache.lead(key, plan, std::time::Instant::now());
        assert!(!want(&cache, key, &keys, &prompt, 512, id));
        cache.want_from_leaders(key, &prompt, (512, 512));
        assert!(want(&cache, key, &keys, &prompt, 512, id));
        assert!(!want(&cache, key, &keys, &prompt, 256, id));
        // Another leader's number is not this one's.
        assert!(!want(&cache, key, &keys, &prompt, 512, id + 1));
        cache.leader_gone(id);
        assert!(!want(&cache, key, &keys, &prompt, 512, id));
    }

    /// **A snapshot handle off the lookup's grid is no hit** (critic L4): a store that took one
    /// at 768 is not attached by a prompt prefilled on a grid of 512.
    ///
    /// **Mutation.** Drop the `on_grid` test in `lookup`: the 768 is answered.
    #[test]
    fn a_snapshot_off_the_lookup_grid_is_no_hit() {
        let mut cache = SharedPrefixes::new();
        cache.holding_snapshots(8, 1);
        let scope = keyed(PrefixScope::All);
        let tokens: Vec<u32> = (0..2000).collect();
        let handle = cache.mint();
        cache.published(scope, &tokens[..768], handle);
        assert_eq!(cache.lookup(scope, &tokens, 256), Some((handle, 768)));
        assert_eq!(cache.lookup(scope, &tokens, 512), None);
    }

    /// **A full store's victim is fair between scopes** (critic L6): a scope holding nothing may
    /// evict the scope holding every page, but two scopes at equal shares each give back their own.
    ///
    /// **Mutation.** Take the oldest handle of any scope: the equal-shares row evicts the other
    /// scope's snapshot.
    #[test]
    fn a_full_store_evicts_fairly_between_scopes() {
        let mut cache = SharedPrefixes::new();
        cache.holding_snapshots(2, 1);
        let alice = PrefixScope::Tenant { tenant: 1 };
        let bob = PrefixScope::Tenant { tenant: 2 };
        let a1 = cache.mint();
        let a2 = cache.mint();
        cache.published(keyed(alice), &[1; 256], a1);
        cache.published(keyed(alice), &[2; 256], a2);
        // Bob holds nothing: Alice's oldest goes.
        assert_eq!(cache.snapshot_room(bob), [a1, a2]);
        cache.forget(a1);
        let b1 = cache.mint();
        cache.published(keyed(bob), &[3; 256], b1);
        // One each: Bob gives back his own, never Alice's.
        assert_eq!(cache.snapshot_room(bob), [b1]);
        assert_eq!(cache.snapshot_room(alice), [a2]);
    }

    /// **The tree keeps at most [`MAX_SHARED_PREFIXES`] handles.**
    #[test]
    fn the_tree_is_bounded() {
        let mut cache = SharedPrefixes::new();
        let mut given_back = 0;
        for index in 0..(MAX_SHARED_PREFIXES as u32 + 10) {
            let handle = cache.mint();
            let tokens = vec![index; 16];
            let gone = cache.published(keyed(PrefixScope::All), &tokens, handle);
            for victim in gone {
                assert_ne!(victim, handle, "the newest handle is never its own victim");
                cache.forget(victim);
                given_back += 1;
            }
        }
        assert_eq!(cache.counts().live, MAX_SHARED_PREFIXES as u64);
        assert_eq!(given_back, 10);
    }

    /// **What a newcomer would attach once a leader publishes, when the wait is worth it**
    /// (TF-P02-120): a tree of blocks attaches the whole blocks the prompts share up to the
    /// leader's point, on the grid and one token short of the prompt; a tree of snapshots only the
    /// leader's point itself, when the prompt shares it. A point counts only when
    /// [`worth_waiting`] says so of what it gains, what the prompt has left to write and what the
    /// leader has left to write before publishing it. Another scope, a leader past its patience, a gone
    /// leader and a tree whose last publication missed hold nobody.
    ///
    /// **Mutation.** Drop the patience test, the scope test, `owed.min(common)`, the
    /// `worth_waiting` call, the missed-publication test from `awaited`, or the `owed <= common` test
    /// of the snapshot rule: a row below moves.
    #[test]
    fn a_leader_is_awaited_for_what_its_publication_would_attach() {
        let scope = PrefixScope::All;
        let key = keyed(scope);
        let leader: Vec<u32> = (0..512).collect();
        let since = std::time::Instant::now();
        let mut blocks = SharedPrefixes::new();
        let plan = LeaderPlan {
            tokens: &leader,
            owed: &[512],
            lands_at: Some(512),
            written: 0,
        };
        let id = blocks.lead(key, plan, since);
        assert_eq!(blocks.leaders(), 1);
        // The same prompt and more: 512 shared, the prompt longer.
        let longer: Vec<u32> = (0..700).collect();
        assert_eq!(blocks.awaited(key, &longer, 128, 0, since), 512);
        // The same prompt exactly: one token short of it, on the grid.
        assert_eq!(blocks.awaited(key, &leader, 128, 0, since), 384);
        // What the prompt has already is not gained: 128 more, and the leader lands too late.
        assert_eq!(blocks.awaited(key, &longer, 128, 384, since), 0);
        // 300 shared: 256 on the 128 grid, but the leader has 512 to write first; once it wrote
        // 256 the wait is worth it.
        let partial: Vec<u32> = (0..300).chain(1_000..1_200).collect();
        assert_eq!(blocks.awaited(key, &partial, 128, 0, since), 0);
        blocks.leader_wrote(id, 256, since);
        assert_eq!(blocks.awaited(key, &partial, 128, 0, since), 256);
        // Another scope's leader is nobody's to wait for.
        let other = keyed(PrefixScope::Tenant { tenant: 3 });
        assert_eq!(blocks.awaited(other, &longer, 128, 0, since), 0);
        // Past its patience a leader holds nobody back.
        let late = since + PREFIX_LEADER_PATIENCE;
        assert_eq!(blocks.awaited(key, &longer, 128, 0, late), 0);
        let early = since + PREFIX_LEADER_PATIENCE - std::time::Duration::from_millis(1);
        assert_eq!(blocks.awaited(key, &longer, 128, 0, early), 512);
        // **A leader that writes holds on**: its patience counts from its last position written, not its seating, and
        // one that stops is dropped by the reap, which moves the epoch (a 64K document's leader writes for 54 s)
        blocks.leader_wrote(id, 320, early);
        let writing = early + PREFIX_LEADER_PATIENCE - std::time::Duration::from_millis(1);
        assert_eq!(blocks.awaited(key, &longer, 128, 0, writing), 512);
        blocks.reap_stalled(writing);
        assert_eq!(blocks.leaders(), 1);
        let epoch = blocks.leader_epoch();
        blocks.reap_stalled(early + PREFIX_LEADER_PATIENCE);
        assert_eq!(blocks.leaders(), 0);
        assert_ne!(blocks.leader_epoch(), epoch);
        let id = blocks.lead(key, plan, since);
        blocks.leader_wrote(id, 256, since);
        // A missed publication holds nobody until one lands; each moves the epoch.
        let epoch = blocks.leader_epoch();
        blocks.publication_missed();
        assert_eq!(blocks.counts.publish_missed, 1);
        assert_eq!(blocks.awaited(key, &longer, 128, 0, since), 0);
        assert_ne!(blocks.leader_epoch(), epoch);
        let epoch = blocks.leader_epoch();
        let handle = blocks.mint();
        let _gone = blocks.published(key, &leader[..256], handle);
        assert_eq!(blocks.awaited(key, &longer, 128, 0, since), 512);
        assert_ne!(blocks.leader_epoch(), epoch);
        let epoch = blocks.leader_epoch();
        blocks.leader_gone(id);
        assert_eq!(blocks.awaited(key, &longer, 128, 0, since), 0);
        assert_ne!(blocks.leader_epoch(), epoch);
        assert_eq!(blocks.counts().lookups, 0, "nothing was counted");

        let mut snapshots = SharedPrefixes::new();
        snapshots.holding_snapshots(4, 1);
        let plan = LeaderPlan {
            tokens: &leader[..384],
            owed: &[256, 384],
            lands_at: None,
            written: 0,
        };
        let id = snapshots.lead(key, plan, since);
        assert_eq!(snapshots.awaited(key, &longer, 128, 0, since), 384);
        // 300 shared: only the snapshot at 256 is reachable.
        assert_eq!(snapshots.awaited(key, &partial, 128, 0, since), 256);
        // Once 256 is published only 384 is owed, which the partial prompt cannot reach.
        snapshots.leader_owes(id, &[384]);
        assert_eq!(snapshots.awaited(key, &partial, 128, 0, since), 0);
        assert_eq!(snapshots.awaited(key, &longer, 128, 0, since), 384);
        // Owing nothing more ends it.
        snapshots.leader_owes(id, &[]);
        assert_eq!(snapshots.leaders(), 0);
    }

    /// **A leader whose publisher went while the tree was borrowed is not left holding anyone**
    /// (TF-P02-132b): its number is reaped at the tree's next mutable use and the epoch moves, so a
    /// newcomer held for it is offered a seat again; a leader past its patience that `lead` prunes
    /// moves the epoch too. **Mutation.** Drop the reap, or prune without moving the epoch: this
    /// fails.
    #[test]
    fn a_leader_whose_publisher_went_while_the_tree_was_borrowed_is_reaped() {
        let key = keyed(PrefixScope::All);
        let tokens: Vec<u32> = (0..512).collect();
        let since = std::time::Instant::now();
        let mut tree = SharedPrefixes::new();
        let plan = LeaderPlan {
            tokens: &tokens,
            owed: &[512],
            lands_at: Some(512),
            written: 0,
        };
        let id = tree.lead(key, plan, since);
        // what `PromptPublisher::drop` does when it finds the tree borrowed
        tree.departures().borrow_mut().push(id);
        assert_eq!(tree.leaders(), 1);
        let epoch = tree.leader_epoch();
        tree.reap_departed();
        assert_eq!(tree.leaders(), 0);
        assert_ne!(tree.leader_epoch(), epoch);
        assert_eq!(tree.awaited(key, &tokens, 128, 0, since), 0);
        // a stale leader pruned by the next lead moves the epoch
        let _stale = tree.lead(key, plan, since);
        let epoch = tree.leader_epoch();
        let _next = tree.lead(key, plan, since + PREFIX_LEADER_PATIENCE);
        assert_ne!(tree.leader_epoch(), epoch);
        assert_eq!(tree.leaders(), 1);
    }

    /// **A handle requests were put off for is held for them** (2026-12-09: a 64K document's handle demoted at the
    /// watermark while its eight questions still queued): out of the room candidates from its publication until
    /// [`PREFIX_LEADER_PATIENCE`] passes with nobody coming; an attach renews it, and a handle nobody waited for is a
    /// candidate at once.
    ///
    /// **Mutation caught:** a published handle not held for the point wanted, or the hold never ending.
    #[test]
    fn a_handle_requests_wait_for_is_held_for_them() {
        let key = keyed(PrefixScope::All);
        let document: Vec<u32> = (0..512).collect();
        let mut tree = SharedPrefixes::new();
        let plan = LeaderPlan {
            tokens: &document,
            owed: &[512],
            lands_at: Some(512),
            written: 0,
        };
        let start = std::time::Instant::now();
        let _leader = tree.lead(key, plan, start);
        let question: Vec<u32> = (0..512).chain(9_000..9_040).collect();
        tree.want_from_leaders(key, &question, (512, 512));
        let held = tree.mint();
        let gone = tree.published(key, &document, held);
        assert!(gone.is_empty());
        let other = tree.mint();
        let elsewhere: Vec<u32> = (20_000..20_256).collect();
        let _gone = tree.published(key, &elsewhere, other);
        let now = std::time::Instant::now();
        assert_eq!(tree.room_candidates_at(now), vec![other]);
        assert_eq!(
            tree.room_candidates_at(now + PREFIX_LEADER_PATIENCE),
            vec![held, other]
        );
        tree.forget(held);
        assert_eq!(tree.room_candidates_at(now), vec![other]);
    }

    /// **Only the seats that wrote a handle no live request holds are joint candidates**
    /// (TF-P02-120b): a handle an in-flight request attached frees nothing, so its writer is not
    /// one, and a forgotten handle's writer goes with it.
    ///
    /// **Mutation.** Read every writer in `cached_writers` (not only unpinned handles'): the second
    /// row answers the seat.
    #[test]
    fn a_joint_candidate_wrote_an_unheld_prefix() {
        let key = keyed(PrefixScope::All);
        let tokens: Vec<u32> = (0..256).collect();
        let mut cache = SharedPrefixes::new();
        let handle = cache.mint();
        let _gone = cache.published(key, &tokens, handle);
        cache.wrote(handle, 3);
        assert_eq!(cache.cached_writers(), vec![3]);
        cache.attached(handle, 128);
        assert!(
            cache.cached_writers().is_empty(),
            "an attached handle frees nothing"
        );
        cache.released(handle);
        assert_eq!(cache.cached_writers(), vec![3]);
        cache.forget(handle);
        assert!(cache.cached_writers().is_empty());
    }

    /// **When a wait is worth it** (TF-P02-120b): a saving of at least a grid unit and 40 % of the
    /// newcomer's remaining prefill, from a leader that lands before the newcomer's own prefill
    /// would end behind it.
    ///
    /// **Mutation.** Drop any one clause of `worth_waiting`: a row below flips.
    #[test]
    fn a_wait_is_worth_it_for_a_large_share_from_a_leader_landing_in_time() {
        // Equal 512-token prompts on the 256 grid: half saved, the leader's whole prompt to write.
        assert!(worth_waiting(256, 512, 512, 256));
        // Equal 2k prompts.
        assert!(worth_waiting(2048, 2100, 2100, 256));
        // Less than a grid unit, or under 40 % of what the newcomer writes.
        assert!(!worth_waiting(128, 200, 100, 256));
        assert!(!worth_waiting(256, 1000, 100, 256));
        assert!(worth_waiting(400, 1000, 100, 256));
        // A short prompt behind a 64k-token leader sharing its system message.
        assert!(!worth_waiting(768, 1000, 64_000, 256));
        // A long shared beginning of a much longer leader (published only at its end).
        assert!(!worth_waiting(2048, 2100, 32_000, 256));
        // A shorter newcomer waits only for a leader about to land.
        assert!(worth_waiting(1024, 1100, 1280, 256));
        // A newcomer with more to write than the leader has left waits for it however long.
        assert!(worth_waiting(400, 1000, 900, 256));
        assert!(!worth_waiting(400, 1000, 1001, 256));
        assert!(!worth_waiting(1024, 1100, 1281, 256));
        assert!(!worth_waiting(0, 0, 0, 256));
    }
}
