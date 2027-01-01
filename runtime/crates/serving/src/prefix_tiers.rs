// =============================================================================
// File: prefix_tiers.rs
// Description: The prefix cache's tiers below the device (ADR-0054): host memory (L2) and a local
//              disk (L3), holding the transfer images of prefix handles L1 gave back, keyed by
//              their content address, least recently used first under a budget each, the disk's
//              files sealed with AES-256-GCM under one key per entry and moved by a worker thread.
// Example: let tiers = HostTiers::open(TierBudgets::memory(4 << 30))?;
// =============================================================================

//! **What an entry is.** One prefix handle's transfer image, as ABI 28's `export_prefix` wrote it
//! (its key/value bytes and, for a model whose seats cannot rewind, its snapshot page), under the
//! chain key of the prefix's deepest block. The image is opaque here: this module keys, budgets,
//! seals and moves it, and the backend's import is what checks it is this model's.
//!
//! **Where it hits.** Only at its own end ([`BlockRadix::longest_ending`]), at most one token below
//! the prompt and on the prompt's chunk grid: an import is the whole image, and a hit anywhere else
//! would start the prompt off the cold run's grid.
//!
//! **Memory, then the disk.** An image demoted from the device lands in memory. Past the memory
//! budget the least recently used images are handed to the worker, which seals and writes them to
//! the disk and gives the memory back once the file is durable; with no disk they are dropped. Past
//! the disk budget the least recently used file is erased. A disk hit asks the worker to read the
//! file back into memory (a prefetch); the import into the card is the serve loop's.
//!
//! **Bounded while moving.** At most [`SPILLS_IN_FLIGHT`] images are on their way to the disk at
//! once; memory may exceed its budget by those images until they land, and an image that would need
//! a third is dropped instead.
//!
//! **Sealed, per entry, and gone with the process** — by default. Every file is
//! [`crate::prefix_seal::PrefixKeyRing::seal`]ed under a key of its own, generated from the OS random
//! source when it is written and held only in the worker's memory; the associated data binds the
//! file's name, the entry's positions and its content address (which names the scope and every
//! token). Erasing an entry drops its key — crypto-erase — and unlinks the file as hygiene. The
//! directory is locked to this process and emptied of every prefix-tier name at open
//! ([`crate::prefix_seal::SealedMedium::open`]); nothing survives a restart.
//!
//! **Or kept across restarts** (`--prefix-cache-disk-persist`, ADR-0056):
//! each served model writes into a directory of its own under the cache directory, every entry's
//! key is also kept **wrapped under the operator's master key** in an SQLite manifest beside the
//! files ([`crate::prefix_persist`]), and a start restores every row that is still this model's —
//! the same pins (model, processors, configuration, window), its scope's root under them, a
//! wrapped key that opens over the row's every field, tokens that chain to its content address, a
//! file of the length sealed — and drops the rest with their files. Every restored file is then
//! authenticated in full by the worker behind every other job, and every read authenticates it
//! again, so a file that was changed is a miss and never an answer. An entry the backend refuses
//! at import (another cache encoding, another card count, a drafter on or off: the image header is
//! the backend's to compare) is forgotten and erased.

use crate::prefix_cache::{ChunkStream, TierBytes};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, OnceLock, Weak};
use std::time::{Duration, Instant};

use tenta_cache::BlockRadix;
use tenta_core_types::{SecurityContextId, TenantId};

use tenta_request_runtime::PinnedVersions;

use crate::execute::{PrefixTier, RequestIdentity};
use crate::prefix_cache::{
    BlockKey, Demotion, ImageStream, PrefixBlockTier, PrefixScope, SHARED_BLOCK_TOKENS, TierCounts,
    TierEntry, TierFetch, TierHit, TierPlace,
};
use crate::prefix_persist::{Manifest, MasterKey, Persistence, Row};
use crate::prefix_seal::{
    HEADER_BYTES, PrefixKeyRing, SEAL_WINDOW_BYTES, SealIdentity, SealStream, SealedMedium,
};

/// **How many images may be on their way to the disk at once.** Memory may hold this many beyond
/// its budget until their files are durable.
pub const SPILLS_IN_FLIGHT: usize = 2;

/// **How many entries the tiers keep at most**, whatever the budgets: the index's own memory stays
/// bounded whatever the traffic.
pub const MAX_TIER_ENTRIES: usize = 4096;

/// **How long a prefetch may run before an entry counts as gone.** A read of a few hundred
/// megabytes takes a fraction of a second; one that has not landed in this long is a medium in
/// trouble, and the prompt is prefilled instead.
pub const PREFETCH_PATIENCE: Duration = Duration::from_secs(10);

/// **When an idle session leaves a tier** (the owner's order of 2026-11-17): a cached prefix or an idle warm seat no
/// request used for `to_ram` moves from the device to host memory, and an image no request used for `to_disk` after it
/// arrived there moves on to the disk; `None` leaves it where it is (`--demote-to-ram-after`, `--demote-to-disk-after`,
/// `off`). A use resets its clock; a session brought back to the device starts again at zero.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IdleDemotion {
    pub to_ram: Option<Duration>,
    pub to_disk: Option<Duration>,
}

impl IdleDemotion {
    /// **The owner's defaults**: thirty minutes on the device, thirty more in host memory.
    pub const DEFAULT: Self = Self {
        to_ram: Some(Duration::from_secs(30 * 60)),
        to_disk: Some(Duration::from_secs(30 * 60)),
    };
}

/// **What the tiers may hold**: host memory, and a directory and its bound.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TierBudgets {
    /// Bytes of images kept in this process's memory; zero switches memory off.
    pub memory: u64,
    /// The directory the disk tier writes sealed files into, and the bytes it may hold.
    pub disk: Option<(PathBuf, u64)>,
    /// **Whether the disk tier persists across restarts**, and under which master key and model
    /// name (`--prefix-cache-disk-persist`); `None` is the ephemeral tier.
    pub persist: Option<Persistence>,
    /// **The remote cache server below the disk** (`--prefix-cache-remote`, ADR-0054 decision 7).
    pub remote: Option<crate::prefix_remote_tier::RemoteConfig>,
    /// **The fewest bytes a position of the served model's image takes** (its key/value bytes, the
    /// header and the snapshot page left out), zero where the host did not say: a prefix whose image
    /// is larger than every budget at that rate is declined before it is exported, so the backend
    /// never stages an image no tier keeps (the GB10's 16 GiB staging of a 262,144-position window
    /// beside a 4 GiB memory tier, 2026-11-13). Zero keeps learning it from the first decline.
    pub image_bytes_per_position: u64,
    /// **The largest image the disk tier takes**, zero for no bound: the staging a backend that moves a whole image at once
    /// stages it through (the coordinator's ruling of 2026-11-21: a disk image is staged through the move pool's bounded
    /// chunks, [`crate::tier_moves::DISK_STAGING_CHUNKS`], never a whole window charged up front; a backend that brings an
    /// image back only whole has the tier decline one larger than the staging, as an image no tier keeps is declined).
    pub disk_image_most: u64,
    /// **Whether that bound comes from this run's yield** of the staging to streamed weights, not from the operator's own
    /// figures (the review of ae8fccec6, its second High: a streamed start dropped every persisted row as past a bound of
    /// one byte, deleting the whole cache): a persisted row past it is kept for a later run and only not offered in this one.
    pub disk_bound_yielded: bool,
    /// **When an idle session leaves a tier** ([`IdleDemotion`]); none by default here, the serving binary's flags set it.
    pub idle: IdleDemotion,
}

impl TierBudgets {
    /// Memory alone.
    #[must_use]
    pub const fn memory(bytes: u64) -> Self {
        Self {
            memory: bytes,
            disk: None,
            persist: None,
            remote: None,
            image_bytes_per_position: 0,
            disk_image_most: 0,
            disk_bound_yielded: false,
            idle: IdleDemotion {
                to_ram: None,
                to_disk: None,
            },
        }
    }

    /// The same budgets, the disk tier taking no image larger than `bytes` ([`Self::disk_image_most`]).
    #[must_use]
    pub const fn disk_images_at_most(mut self, bytes: u64) -> Self {
        self.disk_image_most = bytes;
        self
    }

    /// The same budgets, their disk image bound one this run's yield set ([`Self::disk_bound_yielded`]).
    #[must_use]
    pub const fn disk_bound_from_a_yield(mut self) -> Self {
        self.disk_bound_yielded = true;
        self
    }

    /// The same budgets, an idle session leaving its tier as `idle` says.
    #[must_use]
    pub const fn idling(mut self, idle: IdleDemotion) -> Self {
        self.idle = idle;
        self
    }

    /// The same budgets, a position of the served model's image taking at least `bytes`
    /// ([`Self::image_bytes_per_position`]).
    #[must_use]
    pub const fn imaging_at(mut self, bytes: u64) -> Self {
        self.image_bytes_per_position = bytes;
        self
    }

    /// The same budgets with the remote cache server `config` names below the others.
    #[must_use]
    pub fn with_remote_cache(mut self, config: crate::prefix_remote_tier::RemoteConfig) -> Self {
        self.remote = Some(config);
        self
    }

    /// The same budgets with a disk tier in `directory` holding at most `bytes`.
    #[must_use]
    pub fn with_disk(mut self, directory: PathBuf, bytes: u64) -> Self {
        self.disk = Some((directory, bytes));
        self
    }

    /// The same budgets, the disk tier kept across restarts under `persist`.
    #[must_use]
    pub fn persisting(mut self, persist: Persistence) -> Self {
        self.persist = Some(persist);
        self
    }

    /// **Deletes what earlier runs left of ephemeral prefix tiers under `root`** (`prefix_seal::purge_left_tiers`): `root`
    /// and every directory directly under it not held by this process or another, nor a persistent tier's. Answers how many
    /// files went.
    #[must_use]
    pub fn purge_left_disk_tiers(root: &std::path::Path) -> usize {
        crate::prefix_seal::purge_left_tiers(root)
    }

    /// The same budgets for the served model `label`: a persistent tier keeps its files in a
    /// directory of that model's own.
    #[must_use]
    pub fn for_model(mut self, label: &str) -> Self {
        if let Some(persist) = self.persist.as_mut() {
            label.clone_into(&mut persist.label);
        }
        self
    }

    /// **The bytes the move pool of tiers opened with these budgets reserves at start** under no registered bound
    /// ([`Self::move_share`] in whole chunks): the memory tier's budget and, beside a disk, a stream's two chunks, in
    /// whole chunks; zero where a remote tier is stacked below (the stack keeps no images in this process's chunks) or
    /// nothing is kept in host memory or on a disk. The host writes it before the load as the plan role `move-pool`
    /// (ADR-0050 amendment of 2026-11-18), and the reservation after the load never passes it.
    #[must_use]
    pub fn move_pool_bytes(&self) -> u64 {
        crate::tier_moves::whole_chunks(self.move_share())
    }

    /// **The share the tiers opened with these budgets ask of their move pool** (their `move_room`,
    /// [`crate::tier_moves::move_share`]): the memory tier's budget and, beside a disk, a stream's two chunks; zero where a
    /// remote tier is stacked below or nothing is kept in host memory or on a disk. What a model's pool reserved right
    /// after its load asks ([`crate::execute::reserve_move_pool_after_load`]), before the tiers are open.
    #[must_use]
    pub fn move_share(&self) -> u64 {
        if self.remote.is_some() {
            return 0;
        }
        let disk = self.disk.as_ref().is_some_and(|(_, bytes)| *bytes > 0);
        crate::tier_moves::move_share(self.memory, disk)
    }

    /// Whether any tier is on.
    #[must_use]
    pub fn any(&self) -> bool {
        self.memory > 0
            || self.disk.as_ref().is_some_and(|(_, bytes)| *bytes > 0)
            || self.remote.is_some()
    }
}

/// One entry: its address, its size, and where its image is.
#[derive(Debug)]
struct Entry {
    key: BlockKey,
    scope: PrefixScope,
    /// The root its key was chained over, and (on a persistent tier only) its tokens and whether
    /// its image carries a snapshot: what the manifest's row records.
    root: BlockKey,
    tokens: Vec<u32>,
    snapshot: bool,
    /// The file its image is (or will be) published under.
    name: String,
    positions: usize,
    bytes: u64,
    /// The image in memory.
    memory: Option<Arc<TierBytes>>,
    /// The sealed file's generation and length, once durable.
    disk: Option<(u64, u64)>,
    /// On its way to the disk now.
    spilling: bool,
    /// Being read back from the disk since then.
    loading: Option<Instant>,
    /// Read back for a fetch that has not taken it yet: kept in memory whatever the budget, so a
    /// prefetch that landed is not dropped again before the request that asked for it reads it —
    /// for [`PREFETCH_PATIENCE`] at most, so an asker that went away pins nothing for long.
    awaited: Option<Instant>,
    used: u64,
    /// **When it was last used** (made, hit or read back): the clock idle demotion to the disk counts from.
    touched_at: Instant,
    /// **A seat image** (ABI 49 group 43) rather than a prefix handle's: kept under its key alone, never in the
    /// index, of any length, and never written into a persistent tier's manifest (it does not outlive the process).
    seat: bool,
}

/// **The scope word a sealed body's key slot carries**, so an entry's key slot is its own.
const fn scope_tag(scope: PrefixScope) -> u64 {
    match scope {
        PrefixScope::Context { .. } => 1,
        PrefixScope::Tenant { .. } => 2,
        PrefixScope::All => 3,
    }
}

/// **The identity one entry's file is sealed under**: the entry's own number as the key slot's
/// first half, so every entry has a key of its own and erasing it erases that key alone.
pub(crate) fn sealed_as(entry: u64, scope: PrefixScope) -> Option<RequestIdentity> {
    Some(RequestIdentity {
        tenant: TenantId::new(entry).ok()?,
        context: SecurityContextId::new(scope_tag(scope)).ok()?,
    })
}

/// **Whether a disk tier of `budget` bytes taking images of at most `most` bytes takes an image of `bytes`**
/// ([`HostTiers::disk_fits`], the one admission of every road into the disk).
fn disk_fits_in(budget: u64, most: u64, bytes: u64) -> bool {
    sealed_bytes(bytes) <= budget && bytes <= most
}

/// **The bytes a sealed file of an image of `bytes` occupies**: the image, the header and one tag a
/// segment ([`crate::prefix_seal`]).
pub(crate) fn sealed_bytes(bytes: u64) -> u64 {
    let segments = bytes
        .div_ceil(crate::prefix_seal::SEGMENT_BYTES as u64)
        .max(1);
    bytes
        .saturating_add(crate::prefix_seal::SEAL_OVERHEAD as u64)
        .saturating_add((segments - 1).saturating_mul(16))
}

/// **What a persistent spill writes into the manifest beside the file**: the facts of the entry's
/// row that only the host knows.
#[derive(Debug)]
struct RowFacts {
    root: BlockKey,
    tokens: Vec<u32>,
    snapshot: bool,
    used: u64,
}

/// **What became of an image asked to leave memory** ([`HostTiers::leave_memory`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Left {
    /// Its memory is free now: released over a durable copy, or dropped where no disk takes it.
    Gone,
    /// It goes down to the disk: its memory is free when the write lands.
    OnItsWay,
    /// The disk could take it but is taking every image it may: it is kept.
    HeldBack,
    /// No such entry.
    Unknown,
}

/// **Where the bytes of an image on its way to the disk come from**: the copy the memory tier holds, or the windows
/// the serve loop reads from the device and hands over as it reads them (so the image is never held whole).
enum ImageSource {
    Memory(Arc<TierBytes>),
    /// Windows a move pool exported, each in registered chunks (ABI 55): sealed as they come, each window's chunks given
    /// back to the pool once sealed.
    Chunks {
        /// The image's whole length.
        total: u64,
        windows: mpsc::Receiver<Arc<TierBytes>>,
    },
    Windows {
        /// The image's whole length.
        total: u64,
        full: mpsc::Receiver<Vec<u8>>,
        /// Where a window's buffer goes back to be filled again.
        recycle: mpsc::Sender<Vec<u8>>,
    },
}

impl ImageSource {
    /// The image's length.
    fn len(&self) -> usize {
        match self {
            Self::Memory(image) => image.len(),
            Self::Windows { total, .. } | Self::Chunks { total, .. } => {
                usize::try_from(*total).unwrap_or(usize::MAX)
            }
        }
    }

    /// Calls `body` with every window of the image in order ([`SEAL_WINDOW_BYTES`] each but the last); a
    /// streamed window's buffer is given back for reuse after `body`. An image that ends early (the serve loop
    /// gave it up) is a refusal.
    fn for_each_window(
        &mut self,
        mut body: impl FnMut(&[u8]) -> std::io::Result<()>,
    ) -> std::io::Result<()> {
        use std::io::{Error, ErrorKind};
        match self {
            Self::Memory(image) => image
                .windows(SEAL_WINDOW_BYTES)
                .try_for_each(|window| body(&window)),
            Self::Windows {
                total,
                full,
                recycle,
            } => {
                let mut left = *total;
                while left > 0 {
                    let window = full
                        .recv()
                        .map_err(|_| Error::new(ErrorKind::BrokenPipe, "the image was given up"))?;
                    left = left.checked_sub(window.len() as u64).ok_or_else(|| {
                        Error::new(ErrorKind::InvalidData, "an image past its length")
                    })?;
                    body(&window)?;
                    let _returned = recycle.send(window);
                }
                Ok(())
            }
            // a window's pieces are sealed in place where they fall on the seal grid (a move pool's chunks are a whole
            // number of seal windows), and gathered into one seal window where a window ends off it
            Self::Chunks { total, windows } => {
                let mut left = *total;
                let mut carry: Vec<u8> = Vec::new();
                while left > 0 {
                    // a read a request waits for never waits behind this stream: reads run on their own worker
                    // ([`run_reader`])
                    let window = windows
                        .recv()
                        .map_err(|_| Error::new(ErrorKind::BrokenPipe, "the image was given up"))?;
                    left = left.checked_sub(window.len() as u64).ok_or_else(|| {
                        Error::new(ErrorKind::InvalidData, "an image past its length")
                    })?;
                    for piece in window.windows(SEAL_WINDOW_BYTES) {
                        if carry.is_empty() && piece.len() == SEAL_WINDOW_BYTES {
                            body(&piece)?;
                            continue;
                        }
                        let mut piece: &[u8] = &piece;
                        while !piece.is_empty() {
                            let room = SEAL_WINDOW_BYTES - carry.len();
                            let (now, later) = piece.split_at(room.min(piece.len()));
                            carry.extend_from_slice(now);
                            piece = later;
                            if carry.len() == SEAL_WINDOW_BYTES {
                                body(&carry)?;
                                carry.clear();
                            }
                        }
                    }
                    // the window's chunks go back to the pool here
                    drop(window);
                }
                if !carry.is_empty() {
                    body(&carry)?;
                }
                Ok(())
            }
        }
    }
}

/// A job for the worker. Every job names the entry's file, which the host chose.
enum Job {
    Spill {
        entry: u64,
        scope: PrefixScope,
        positions: usize,
        key: BlockKey,
        name: String,
        image: ImageSource,
        /// `Some` on a persistent tier: the row the manifest records once the file is durable.
        row: Option<RowFacts>,
    },
    Load {
        entry: u64,
        scope: PrefixScope,
        positions: usize,
        key: BlockKey,
        name: String,
        sealed: (u64, u64),
        /// The registered chunks the image is read into (ABI 54), or `None` for the heap.
        into: Option<Vec<tenta_device::plugin::ffi::RegionWriter>>,
        /// When the read was asked, for its `disk_read` line's wait.
        asked: Instant,
    },
    /// **Windows of a file lent to the reader's chain of `entry`** (ABI 60, an import in windows): each the plaintext from
    /// its offset, as much as its chunks hold or the rest of the image, read after the windows lent before them, one
    /// window a chain in turn ([`ReadChains`]).
    ReadWindows {
        file: ChainFile,
        windows: Vec<LentWindow>,
    },
    /// **The chain of `entry` is over** (its import landed, missed or was given up): the windows lent to it and not read
    /// yet give their chunks back unread.
    WindowsDone { entry: u64 },
    /// **Authenticate a persisted file in full**, without handing its bytes anywhere: the check a
    /// restart runs over every entry it restored, behind every other job.
    Verify {
        entry: u64,
        scope: PrefixScope,
        positions: usize,
        key: BlockKey,
        name: String,
        sealed: (u64, u64),
    },
    Erase {
        entry: u64,
        scope: PrefixScope,
        name: String,
    },
    /// Record when each file was last used (a persistent tier's eviction order across restarts).
    Touch(Vec<(String, u64)>),
}

/// **The sealed file a chain of window reads reads** ([`Job::ReadWindows`]): the entry, the identity it is sealed under
/// and its generation and length.
#[derive(Clone, Debug)]
struct ChainFile {
    entry: u64,
    scope: PrefixScope,
    positions: usize,
    key: BlockKey,
    name: String,
    sealed: (u64, u64),
}

/// **The answer of one window read**, written once by its reader: the bytes in the lent chunks, or `None` for a read that
/// failed. The tier holds it while the window is awaited and the reader only points at it, so an answer nobody waits for
/// ends with the read, its chunks given back, whoever collects the signal and whenever.
type WindowAnswer = OnceLock<Option<Arc<TierBytes>>>;

/// **One window lent to a chain of reads**: its offset in the plaintext, the bytes asked, the chunks it is read into, when
/// it was lent (its `disk_read` line's wait) and the answer that waits for it.
#[derive(Debug)]
struct LentWindow {
    offset: u64,
    length: u64,
    into: Vec<tenta_device::plugin::ffi::RegionWriter>,
    asked: Instant,
    awaited: Weak<WindowAnswer>,
}

/// **Answers a window read**: the bytes go to the read that waits for them, or end here with nobody waiting. Nothing of the
/// answer is held when this returns, so the signal sent next finds the tier its only holder.
fn answer_window(awaited: &Weak<WindowAnswer>, image: Option<TierBytes>) {
    if let Some(awaited) = awaited.upgrade() {
        // the window's one reader writes it once
        let _written = awaited.set(image.map(Arc::new));
    }
}

/// **The reader's chains of window reads** (ABI 60): the windows lent to each entry's chain, in order, and the chains in
/// the order they read, so a chain whose windows were lent ahead reads them back to back with no ask between them, and
/// two chains read one window each in turn (one never holds the reader while the other waits).
#[derive(Debug, Default)]
struct ReadChains {
    chains: std::collections::VecDeque<(ChainFile, std::collections::VecDeque<LentWindow>)>,
}

impl ReadChains {
    /// Lends `windows` to `file`'s chain, after those lent to it before; a chain with none left begins again at the back.
    fn lend(&mut self, file: ChainFile, windows: Vec<LentWindow>) {
        if windows.is_empty() {
            return;
        }
        match self
            .chains
            .iter_mut()
            .find(|(held, _)| held.entry == file.entry)
        {
            Some((_, lent)) => lent.extend(windows),
            None => self.chains.push_back((file, windows.into())),
        }
    }

    /// Ends `entry`'s chain: its windows not read go, their chunks given back.
    fn end(&mut self, entry: u64) {
        self.chains.retain(|(file, _)| file.entry != entry);
    }

    /// Whether a window waits to be read.
    fn waiting(&self) -> bool {
        !self.chains.is_empty()
    }

    /// **The next window to read**: the first chain's first window, the chain then going to the back (or out, with
    /// nothing left lent to it).
    fn next_window(&mut self) -> Option<(ChainFile, LentWindow)> {
        let (file, mut lent) = self.chains.pop_front()?;
        let window = lent.pop_front()?;
        let read = (file.clone(), window);
        if !lent.is_empty() {
            self.chains.push_back((file, lent));
        }
        Some(read)
    }
}

/// What the worker finished.
#[derive(Debug)]
enum Done {
    /// A file is durable at this generation and length, or the write failed.
    Spilled {
        entry: u64,
        sealed: Option<(u64, u64)>,
    },
    /// A file was read back and opened, or could not be.
    Loaded {
        entry: u64,
        image: Option<TierBytes>,
    },
    /// A window of a file was read back into its chunks, or could not be (ABI 60): a signal alone, its bytes are in its
    /// [`WindowAnswer`].
    LoadedWindow,
    /// A persisted file of this generation and length authenticated in full, or did not.
    Verified {
        entry: u64,
        sealed: (u64, u64),
        intact: bool,
    },
}

/// **A persistent tier's custody, the worker's alone**: the manifest (and through it the master
/// key) and the pins digest every row of this model carries.
#[derive(Debug)]
struct Custody {
    manifest: Manifest,
    pins: [u8; 32],
}

/// **The key ring the two workers share**: the writer changes it (a seal begun, a copy forgotten), and both read it,
/// each read taking it for one call only, so a read never holds a write back for longer than one window's unseal.
type SharedKeys = std::sync::RwLock<PrefixKeyRing>;

/// The ring to read. A holder that panicked leaves it whole: every change of the ring is one map operation.
fn keys_read(ring: &SharedKeys) -> std::sync::RwLockReadGuard<'_, PrefixKeyRing> {
    ring.read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// The ring to change, as [`keys_read`].
fn keys_write(ring: &SharedKeys) -> std::sync::RwLockWriteGuard<'_, PrefixKeyRing> {
    ring.write()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// **The disk tier's two worker threads and their channels**: the writer (spills, erases, touches and a restart's
/// verifications, in order) and the reader (every read a request waits for, in order), so a read never waits for a write
/// (AMD's 226K disk restore of 2026-11-18: 29 window reads waited 2.9 s for a 5.34 GB spill, the first starting 16 ms
/// after it ended). Both answer on one channel.
#[derive(Debug)]
struct Worker {
    jobs: Option<mpsc::Sender<Job>>,
    reads: Option<mpsc::Sender<Job>>,
    done: mpsc::Receiver<Done>,
    thread: Option<std::thread::JoinHandle<()>>,
    reader: Option<std::thread::JoinHandle<()>>,
    /// Set when the shutdown flush ran out of time: jobs still waiting are dropped, not run.
    abandon: Arc<AtomicBool>,
}

impl Worker {
    /// Starts the workers over a medium this process holds, with the keys it already has (a
    /// persistent tier's unwrapped at open) and, persistent, the writer's custody.
    fn start(
        medium: SealedMedium,
        keys: PrefixKeyRing,
        custody: Option<Custody>,
    ) -> Result<Self, String> {
        let (jobs, inbox) = mpsc::channel::<Job>();
        let (reads, reads_inbox) = mpsc::channel::<Job>();
        let (outbox, done) = mpsc::channel::<Done>();
        let abandon = Arc::new(AtomicBool::new(false));
        let keys = Arc::new(SharedKeys::new(keys));
        let directory = medium.directory().to_path_buf();
        // the reader reads the directory alone: the medium (its staging and its deletions) is the writer's
        let reader = std::thread::Builder::new()
            .name("tenta-prefix-reads".to_owned())
            .spawn({
                let abandon = Arc::clone(&abandon);
                let keys = Arc::clone(&keys);
                let outbox = outbox.clone();
                move || run_reader(&directory, &keys, &reads_inbox, &outbox, &abandon)
            })
            .map_err(|error| format!("the prefix tier reader cannot start: {error}"))?;
        let thread = std::thread::Builder::new()
            .name("tenta-prefix-tiers".to_owned())
            .spawn({
                let abandon = Arc::clone(&abandon);
                move || run_worker(medium, &keys, custody.as_ref(), &inbox, &outbox, &abandon)
            })
            .map_err(|error| format!("the prefix tier worker cannot start: {error}"))?;
        Ok(Self {
            jobs: Some(jobs),
            reads: Some(reads),
            done,
            thread: Some(thread),
            reader: Some(reader),
            abandon,
        })
    }

    /// Sends a job, a read to the reader and every other to the writer; `false` when that worker is gone.
    fn send(&self, job: Job) -> bool {
        let to = match job {
            Job::Load { .. } | Job::ReadWindows { .. } | Job::WindowsDone { .. } => {
                self.reads.as_ref()
            }
            _ => self.jobs.as_ref(),
        };
        to.is_some_and(|jobs| jobs.send(job).is_ok())
    }
}

impl Drop for Worker {
    /// Closing the job channels ends the workers' loops; they are joined so the medium (which deletes
    /// this process's files, ephemeral) and the keys (crypto-erase) are dropped before the runtime
    /// is.
    fn drop(&mut self) {
        drop(self.jobs.take());
        drop(self.reads.take());
        for thread in [self.thread.take(), self.reader.take()]
            .into_iter()
            .flatten()
        {
            let _joined = thread.join();
        }
    }
}

/// The name an entry's file is published under: this tier's own prefix and the entry's number.
fn file_name(writer: u64, entry: u64) -> String {
    format!(
        "{}{writer:016x}-{entry:016x}",
        crate::prefix_seal::PREFIX_NAME_PREFIX
    )
}

/// **The writer's loop**: one job at a time, until the job channel closes, a verification only
/// when no other job waits. It owns the medium and the manifest, so nothing else can write a file or
/// a row; the keys it shares with the reader ([`SharedKeys`]).
fn run_worker(
    mut medium: SealedMedium,
    keys: &SharedKeys,
    custody: Option<&Custody>,
    inbox: &mpsc::Receiver<Job>,
    outbox: &mpsc::Sender<Done>,
    abandon: &AtomicBool,
) {
    let mut waiting: std::collections::VecDeque<Job> = std::collections::VecDeque::new();
    while let Some(job) = next_job(inbox, &mut waiting) {
        // A stop that gave up waiting: only the bookkeeping of what is already on disk still runs.
        if abandon.load(Ordering::SeqCst)
            && matches!(
                job,
                Job::Spill { .. } | Job::Load { .. } | Job::ReadWindows { .. } | Job::Verify { .. }
            )
        {
            continue;
        }
        if let Some(done) = run_job(&mut medium, keys, custody, job)
            && outbox.send(done).is_err()
        {
            return;
        }
    }
}

/// **The reader's loop**, from the directory alone, until its channel closes: every job waiting is taken first (a whole
/// read run as it comes, the windows lent to a chain queued on it, a chain ended), and then one window of the chains in
/// turn is read ([`ReadChains`]) and answered as soon as it is read, so a chain whose windows were lent ahead reads them
/// back to back with no ask of the host between them (AMD's 226K disk restore of 2026-11-18: windows read only as the host
/// asked, once a turn of the other client's decode, came 103 ms apart against 53 ms of disk). It waits only with no
/// window lent. A stop that gave up waiting reads nothing more. A read of an entry is asked only once its file is durable
/// (a load names the sealed generation and length the writer answered), so no read races its own entry's write.
fn run_reader(
    directory: &std::path::Path,
    keys: &SharedKeys,
    inbox: &mpsc::Receiver<Job>,
    outbox: &mpsc::Sender<Done>,
    abandon: &AtomicBool,
) {
    let mut chains = ReadChains::default();
    loop {
        let job = if chains.waiting() {
            match inbox.try_recv() {
                Ok(job) => Some(job),
                Err(mpsc::TryRecvError::Empty) => None,
                Err(mpsc::TryRecvError::Disconnected) => return,
            }
        } else {
            match inbox.recv() {
                Ok(job) => Some(job),
                Err(_) => return,
            }
        };
        if abandon.load(Ordering::SeqCst) {
            chains = ReadChains::default();
            continue;
        }
        let done = match job {
            Some(Job::ReadWindows { file, windows }) => {
                chains.lend(file, windows);
                continue;
            }
            Some(Job::WindowsDone { entry }) => {
                chains.end(entry);
                continue;
            }
            Some(job) => run_load(directory, keys, job),
            None => chains
                .next_window()
                .map(|(file, window)| read_chain_window(directory, keys, &file, window)),
        };
        if let Some(done) = done
            && outbox.send(done).is_err()
        {
            return;
        }
    }
}

/// **The writer's next job**: any job but a verification as it arrives, a verification only once
/// nothing else is waiting; `None` once the channel closed.
fn next_job(
    inbox: &mpsc::Receiver<Job>,
    waiting: &mut std::collections::VecDeque<Job>,
) -> Option<Job> {
    loop {
        let arrived = match inbox.try_recv() {
            Ok(job) => job,
            Err(mpsc::TryRecvError::Disconnected) => return None,
            Err(mpsc::TryRecvError::Empty) => {
                if let Some(job) = waiting.pop_front() {
                    return Some(job);
                }
                inbox.recv().ok()?
            }
        };
        match arrived {
            job @ Job::Verify { .. } => waiting.push_back(job),
            job => return Some(job),
        }
    }
}

/// The identity a file of `entry` is sealed under, `name` its file.
fn seal_identity<'a>(
    entry: u64,
    scope: PrefixScope,
    name: &'a str,
    positions: usize,
    key: &'a BlockKey,
) -> Option<SealIdentity<'a>> {
    Some(SealIdentity {
        wrote: sealed_as(entry, scope)?,
        tier: PrefixTier::LocalDisk,
        name,
        positions: positions as u64,
        prefix: key,
    })
}

/// **One job**, answering what the host is told (an erase and a touch answer nothing).
fn run_job(
    medium: &mut SealedMedium,
    keys: &SharedKeys,
    custody: Option<&Custody>,
    job: Job,
) -> Option<Done> {
    match job {
        Job::Spill {
            entry,
            scope,
            positions,
            key,
            name,
            mut image,
            row,
        } => {
            let started = Instant::now();
            let bytes = image.len();
            let sealed = match (custody, row) {
                (Some(custody), Some(row)) => spill_persistent(
                    medium,
                    keys,
                    custody,
                    (entry, scope, positions, &key, &name),
                    &mut image,
                    row,
                ),
                _ => spill(
                    medium,
                    keys,
                    (entry, scope, positions, &key, &name),
                    &mut image,
                ),
            };
            drop(image);
            // **every write of the disk tier said** (AMD's disk restore of 2026-11-18, 0.25 GB/s against the disk's 4.5)
            println!(
                "tenta serve disk_write entry={entry} class=spill bytes={bytes} write_ms={:.1} sealed={}",
                started.elapsed().as_secs_f64() * 1e3,
                sealed.is_some()
            );
            Some(Done::Spilled { entry, sealed })
        }
        // a read is the reader's ([`Worker::send`]); one sent here is still read, in turn
        job @ Job::Load { .. } => run_load(medium.directory(), keys, job),
        // a chain of window reads is the reader's alone ([`Worker::send`] never sends it here): what it lent goes back
        Job::ReadWindows { .. } | Job::WindowsDone { .. } => None,
        Job::Verify {
            entry,
            scope,
            positions,
            key,
            name,
            sealed: (generation, length),
        } => {
            let intact =
                seal_identity(entry, scope, &name, positions, &key).is_some_and(|identity| {
                    open_file(
                        medium.directory(),
                        keys,
                        &identity,
                        (&name, generation, length),
                        false,
                    )
                    .is_some()
                });
            Some(Done::Verified {
                entry,
                sealed: (generation, length),
                intact,
            })
        }
        Job::Erase { entry, scope, name } => {
            // The wrapped key first (persistent), then the key in memory: once both are gone the
            // body is unreadable whatever the unlink does.
            if let Some(custody) = custody {
                let _deleted = custody.manifest.delete(&name);
                custody.manifest.checkpoint();
            }
            if let Some(wrote) = sealed_as(entry, scope) {
                keys_write(keys).forget(wrote, PrefixTier::LocalDisk, &name);
            }
            let _removed = medium.remove(&name);
            None
        }
        Job::Touch(files) => {
            if let Some(custody) = custody {
                let _recorded = custody.manifest.touch(&files);
            }
            None
        }
    }
}

/// **One window of a chain read** ([`run_reader`]): the plaintext from the window's offset into its chunks, answered as
/// it lands.
fn read_chain_window(
    directory: &std::path::Path,
    keys: &SharedKeys,
    file: &ChainFile,
    window: LentWindow,
) -> Done {
    let started = Instant::now();
    let (generation, sealed_bytes) = file.sealed;
    let image = seal_identity(
        file.entry,
        file.scope,
        &file.name,
        file.positions,
        &file.key,
    )
    .and_then(|identity| {
        open_file_window_into(
            directory,
            keys,
            &identity,
            (&file.name, generation, sealed_bytes),
            (window.offset, window.length),
            window.into,
        )
    });
    said_read(
        file.entry,
        "window",
        (window.asked, started),
        image.as_ref().map(TierBytes::len),
    );
    answer_window(&window.awaited, image);
    Done::LoadedWindow
}

/// **One whole read of a sealed image** (a `Job::Load`), from `directory` alone: the reader's ([`run_reader`]). A
/// persistent tier's row is told of the use by the writer once the read lands ([`HostTiers::finish`]): the manifest is
/// the writer's.
fn run_load(directory: &std::path::Path, keys: &SharedKeys, job: Job) -> Option<Done> {
    let Job::Load {
        entry,
        scope,
        positions,
        key,
        name,
        sealed: (generation, length),
        into,
        asked,
    } = job
    else {
        return None;
    };
    let started = Instant::now();
    let class = if into.is_some() { "chunks" } else { "heap" };
    let image = seal_identity(entry, scope, &name, positions, &key).and_then(|identity| {
        match into {
            // read straight into the lent chunks: the image comes back in registered memory (ABI 54)
            Some(chunks) => open_file_into(
                directory,
                keys,
                &identity,
                (&name, generation, length),
                chunks,
            ),
            None => open_file(
                directory,
                keys,
                &identity,
                (&name, generation, length),
                true,
            )?
            .map(TierBytes::heap),
        }
    });
    said_read(
        entry,
        class,
        (asked, started),
        image.as_ref().map(TierBytes::len),
    );
    Some(Done::Loaded { entry, image })
}

/// **Says one read of the disk tier** (AMD's disk restore of 2026-11-18, 0.25 GB/s against the disk's 4.5): how long it
/// waited for the reader (`queued_ms`, from its ask to its start) and how long the read and unseal took (`read_ms`),
/// the bytes it brought back (zero for a miss), by where it lands (`heap`, `chunks` or an ABI 60 `window`).
fn said_read(entry: u64, class: &str, (asked, started): (Instant, Instant), bytes: Option<usize>) {
    println!(
        "tenta serve disk_read entry={entry} class={class} queued_ms={:.1} read_ms={:.1} bytes={} landed={}",
        started.saturating_duration_since(asked).as_secs_f64() * 1e3,
        started.elapsed().as_secs_f64() * 1e3,
        bytes.unwrap_or(0),
        bytes.is_some()
    );
}

/// An entry's number, scope, positions, content address and file name.
type Naming<'a> = (u64, PrefixScope, usize, &'a BlockKey, &'a str);

/// **Seals an image under `identity` into the staging file of `name`**, window by window
/// ([`SEAL_WINDOW_BYTES`]): the body [`PrefixKeyRing::seal`] would answer, never held whole in memory. `frames` is
/// the buffer one window's frames are made in. The ring is read for each window alone.
fn seal_into_file(
    keys: &SharedKeys,
    stream: &mut SealStream,
    image: &mut ImageSource,
    frames: &mut Vec<u8>,
    file: &mut std::fs::File,
) -> std::io::Result<()> {
    use std::io::{Error, ErrorKind, Write};
    file.write_all(&stream.header())?;
    image.for_each_window(|window| {
        let sealed = keys_read(keys).seal_window(stream, window, frames);
        sealed.map_err(|_| Error::new(ErrorKind::InvalidData, "a window refused by the seal"))?;
        file.write_all(frames)
    })
}

/// **Seals and publishes an image under a key held only in memory** (the ephemeral tier).
fn spill(
    medium: &mut SealedMedium,
    keys: &SharedKeys,
    (entry, scope, positions, key, name): Naming<'_>,
    image: &mut ImageSource,
) -> Option<(u64, u64)> {
    let identity = seal_identity(entry, scope, name, positions, key)?;
    let begun = keys_write(keys).begin_seal(&identity, image.len());
    let mut stream = begun.ok()?;
    let mut frames = Vec::new();
    let sealed = (stream.generation(), stream.body_bytes());
    let published = medium.publish_with(name, |file| {
        seal_into_file(keys, &mut stream, &mut *image, &mut frames, file)
    });
    if published {
        Some(sealed)
    } else {
        // A body that did not land is forgotten at once: its key goes.
        let _removed = medium.remove(name);
        keys_write(keys).abandon_seal(&identity);
        None
    }
}

/// **Seals and publishes an image under a fresh key the manifest keeps wrapped** (the persistent
/// tier): the key and the tokens sealed, the file published and made durable, and only then the
/// row committed. A failure at any step forgets the key and removes what was written.
fn spill_persistent(
    medium: &mut SealedMedium,
    keys: &SharedKeys,
    custody: &Custody,
    (entry, scope, positions, key, name): Naming<'_>,
    image: &mut ImageSource,
    facts: RowFacts,
) -> Option<(u64, u64)> {
    let identity = seal_identity(entry, scope, name, positions, key)?;
    let fresh = keys_read(keys).fresh_raw();
    let raw = fresh.ok()?;
    let tokens = crate::prefix_persist::seal_tokens(
        &raw,
        &facts.tokens,
        &Row::tokens_bound(name, key, positions as u64),
    )?;
    let installed = keys_write(keys).install(identity.wrote, &raw, 0, None);
    installed.ok()?;
    let forget =
        |keys: &SharedKeys| keys_write(keys).forget(identity.wrote, PrefixTier::LocalDisk, name);
    let begun = keys_write(keys).begin_seal(&identity, image.len());
    let Ok(mut stream) = begun else {
        forget(keys);
        return None;
    };
    let (generation, sealed_bytes) = (stream.generation(), stream.body_bytes());
    let mut row = Row {
        entry,
        file: name.to_owned(),
        scope,
        root: facts.root,
        key: *key,
        pins: custody.pins,
        positions: positions as u64,
        image_bytes: image.len() as u64,
        sealed_bytes,
        generation,
        snapshot: facts.snapshot,
        nonce: Vec::new(),
        wrapped: Vec::new(),
        tokens,
        used: facts.used,
    };
    let Ok((nonce, wrapped)) =
        custody
            .manifest
            .master()
            .wrap(&raw, &row.bound(), crate::prefix_seal::os_entropy)
    else {
        forget(keys);
        return None;
    };
    drop(raw);
    row.nonce = nonce.to_vec();
    row.wrapped = wrapped;
    let mut frames = Vec::new();
    if medium.publish_with(name, |file| {
        seal_into_file(keys, &mut stream, &mut *image, &mut frames, file)
    }) && custody.manifest.insert(&row).is_ok()
    {
        Some((generation, sealed_bytes))
    } else {
        let _deleted = custody.manifest.delete(name);
        let _removed = medium.remove(name);
        forget(keys);
        None
    }
}

/// **Opens the file `name` of `length` bytes sealed for `identity` at `generation`**, window by window
/// ([`SEAL_WINDOW_BYTES`]), and answers its plaintext (`keep`) or only whether every segment authenticated: the
/// body is never held whole in memory beside the plaintext. A file that is not exactly what was published (a link,
/// another length, bytes past the end) is a miss.
fn open_file(
    directory: &std::path::Path,
    keys: &SharedKeys,
    identity: &SealIdentity<'_>,
    (name, generation, length): (&str, u64, u64),
    keep: bool,
) -> Option<Option<Vec<u8>>> {
    use std::io::Read;
    let mut file = crate::prefix_seal::open_exact_length_in(directory, name, length)?;
    let mut header = [0u8; HEADER_BYTES];
    file.read_exact(&mut header).ok()?;
    let begun = keys_read(keys).begin_open(identity, generation, &header, length);
    let mut stream = begun.ok()?;
    let mut image = Vec::new();
    if keep {
        image.try_reserve_exact(stream.plaintext_bytes()).ok()?;
        image.resize(stream.plaintext_bytes(), 0);
        // the image kept: read and unsealed in a pipeline, straight into place
        let windows: Vec<&mut [u8]> = if image.is_empty() {
            vec![&mut image[..]]
        } else {
            image.chunks_mut(READ_BACK_WINDOW).collect()
        };
        read_and_unseal(&mut file, keys, &mut stream, windows, true)?;
        return Some(Some(image));
    }
    let mut scratch = Vec::new();
    let mut frames = Vec::new();
    let mut at = 0;
    loop {
        let (plain, on_file) = stream.window_for(SEAL_WINDOW_BYTES);
        frames.resize(on_file, 0);
        file.read_exact(&mut frames).ok()?;
        let opened = if keep {
            let into = image.get_mut(at..at + plain)?;
            keys_read(keys).open_window(&mut stream, &frames, into)
        } else {
            scratch.resize(plain, 0);
            keys_read(keys).open_window(&mut stream, &frames, &mut scratch)
        };
        opened.ok()?;
        at += plain;
        if at == stream.plaintext_bytes() {
            break;
        }
    }
    // Nothing past the end: a body replaced by a longer file is a miss.
    let mut more = [0u8; 1];
    (file.read(&mut more).ok()? == 0).then_some(keep.then_some(image))
}

/// **[`open_file`] into registered chunks** (ABI 54): the plaintext of each window written into the chunk it falls in,
/// every chunk whole but the last (a window never crosses two: a chunk is a whole number of windows), and answered as an
/// image in those chunks, given back as readers' handles. A file that does not open, or chunks that cannot hold it, is a
/// miss (the chunks are given back as they are).
/// **Copies a heap image into chunks lent for it** (a restage thread, AMD's rerun of 2026-11-17), answering the image in
/// the chunks it reaches, or `None` where they cannot hold it.
fn restage_into(
    image: &TierBytes,
    mut chunks: Vec<tenta_device::plugin::ffi::RegionWriter>,
) -> Option<TierBytes> {
    let chunk = usize::try_from(chunks.first()?.len()).ok()?;
    let total = image.len();
    if chunk == 0 || total == 0 || total > chunk.checked_mul(chunks.len())? {
        return None;
    }
    let used = total.div_ceil(chunk);
    let mut windows = image.windows(chunk);
    for writer in chunks.iter_mut().take(used) {
        let window = windows.next()?;
        writer
            .bytes_mut()
            .get_mut(..window.len())?
            .copy_from_slice(&window);
    }
    chunks.truncate(used);
    let regions = chunks
        .into_iter()
        .map(tenta_device::plugin::ffi::RegionWriter::into_shared)
        .collect();
    TierBytes::in_regions(regions, total)
}

/// **How much of an image one turn of the read-back pipeline reads and unseals**: four sealing windows, so the unseal
/// of one runs its segments in parallel while the reader fills the next.
const READ_BACK_WINDOW: usize = 4 * SEAL_WINDOW_BYTES;

/// **Reads an image back and unseals it, the reading one window ahead of the unsealing** (AMD's pipeline of 2026-11-17: a
/// disk restore costs about the disk's time, not disk plus unseal plus copy): `windows` are the destination's consecutive
/// pieces, whole segments each but the last; a reader thread reads each piece's segment ciphertexts straight into place
/// (and their tags beside) and hands it on, while this thread unseals the one before ([`PrefixKeyRing::open_window_in_place`]);
/// the reader is at most one piece ahead. `None` on any short read, a piece the stream refuses, or (`to_end`, the pieces
/// reaching the body's end) bytes past the end.
fn read_and_unseal(
    file: &mut std::fs::File,
    keys: &SharedKeys,
    stream: &mut crate::prefix_seal::OpenStream,
    windows: Vec<&mut [u8]>,
    to_end: bool,
) -> Option<()> {
    use std::io::Read;
    type Piece<'a> = (&'a mut [u8], Vec<[u8; crate::prefix_seal::TAG_BYTES]>);
    std::thread::scope(|scope| {
        let (filled_tx, filled_rx) = mpsc::sync_channel::<Option<Piece<'_>>>(1);
        let reader = scope.spawn(move || {
            for window in windows {
                let mut tags = Vec::with_capacity(
                    window
                        .len()
                        .div_ceil(crate::prefix_seal::SEGMENT_BYTES)
                        .max(1),
                );
                let mut whole = true;
                // an empty image is one empty segment and its tag
                if window.is_empty() {
                    let mut tag = [0u8; crate::prefix_seal::TAG_BYTES];
                    whole = file.read_exact(&mut tag).is_ok();
                    tags.push(tag);
                }
                for segment in window.chunks_mut(crate::prefix_seal::SEGMENT_BYTES) {
                    let mut tag = [0u8; crate::prefix_seal::TAG_BYTES];
                    if file.read_exact(segment).is_err() || file.read_exact(&mut tag).is_err() {
                        whole = false;
                        break;
                    }
                    tags.push(tag);
                }
                if !whole {
                    let _ = filled_tx.send(None);
                    return None;
                }
                if filled_tx.send(Some((window, tags))).is_err() {
                    return None;
                }
            }
            // nothing past the end: a body replaced by a longer file is a miss
            if !to_end {
                return Some(());
            }
            let mut more = [0u8; 1];
            (file.read(&mut more).ok()? == 0).then_some(())
        });
        let mut unsealed = Some(());
        while let Ok(piece) = filled_rx.recv() {
            let Some((window, tags)) = piece else {
                unsealed = None;
                break;
            };
            let opened = keys_read(keys).open_window_in_place(stream, window, &tags);
            if opened.is_err() {
                unsealed = None;
                break;
            }
        }
        // the reader stops at its next send once this side is gone
        drop(filled_rx);
        let read = reader.join().ok().flatten();
        unsealed.and(read)
    })
}

fn open_file_into(
    directory: &std::path::Path,
    keys: &SharedKeys,
    identity: &SealIdentity<'_>,
    (name, generation, length): (&str, u64, u64),
    mut chunks: Vec<tenta_device::plugin::ffi::RegionWriter>,
) -> Option<TierBytes> {
    use std::io::Read;
    let chunk = usize::try_from(chunks.first()?.len()).ok()?;
    if chunk == 0 || !chunk.is_multiple_of(SEAL_WINDOW_BYTES) {
        return None;
    }
    let mut file = crate::prefix_seal::open_exact_length_in(directory, name, length)?;
    let mut header = [0u8; HEADER_BYTES];
    file.read_exact(&mut header).ok()?;
    let begun = keys_read(keys).begin_open(identity, generation, &header, length);
    let mut stream = begun.ok()?;
    let total = stream.plaintext_bytes();
    if total == 0 || total > chunk.checked_mul(chunks.len())? {
        return None;
    }
    // each chunk in pieces of the read-back window where it is a whole number of them, else of the sealing window
    let piece = if chunk.is_multiple_of(READ_BACK_WINDOW) {
        READ_BACK_WINDOW
    } else {
        SEAL_WINDOW_BYTES
    };
    let mut left = total;
    let mut windows = Vec::new();
    for writer in &mut chunks {
        if left == 0 {
            break;
        }
        let bytes = writer.bytes_mut();
        let here = left.min(bytes.len());
        for window in bytes.get_mut(..here)?.chunks_mut(piece) {
            windows.push(window);
        }
        left -= here;
    }
    read_and_unseal(&mut file, keys, &mut stream, windows, true)?;
    // only the chunks the image reaches, given back as readers' handles
    let used = total.div_ceil(chunk);
    chunks.truncate(used);
    let regions = chunks
        .into_iter()
        .map(tenta_device::plugin::ffi::RegionWriter::into_shared)
        .collect();
    TierBytes::in_regions(regions, total)
}

/// **One window of a sealed file read into registered chunks** (ABI 60: an image larger than the move pool's free chunks
/// comes back window by window, each imported as it lands): the plaintext bytes `[offset, offset + window)` of the body,
/// `window` the length asked cut to the chunks' room and the rest of the image, read from the window's first segment and authenticated segment by
/// segment (every segment is bound by its index, the segment count and the body's length, so a window of whole segments
/// authenticates alone), and answered as an image of the window's bytes in the chunks it reaches. A window off the
/// segment grid (an offset, or an end short of the image's, that is not a whole number of segments), a file that does not
/// open, or chunks that cannot hold a segment, is a miss.
fn open_file_window_into(
    directory: &std::path::Path,
    keys: &SharedKeys,
    identity: &SealIdentity<'_>,
    (name, generation, length): (&str, u64, u64),
    (offset, asked): (u64, u64),
    mut chunks: Vec<tenta_device::plugin::ffi::RegionWriter>,
) -> Option<TierBytes> {
    use crate::prefix_seal::{SEGMENT_BYTES, TAG_BYTES};
    let asked = usize::try_from(asked).ok()?;
    use std::io::{Read, Seek, SeekFrom};
    let chunk = usize::try_from(chunks.first()?.len()).ok()?;
    let offset = usize::try_from(offset).ok()?;
    if chunk == 0 || !chunk.is_multiple_of(SEGMENT_BYTES) || !offset.is_multiple_of(SEGMENT_BYTES) {
        return None;
    }
    let mut file = crate::prefix_seal::open_exact_length_in(directory, name, length)?;
    let mut header = [0u8; HEADER_BYTES];
    file.read_exact(&mut header).ok()?;
    let begun = keys_read(keys).begin_open(identity, generation, &header, length);
    let mut stream = begun.ok()?;
    let total = stream.plaintext_bytes();
    if offset >= total {
        return None;
    }
    let window = (total - offset)
        .min(chunk.checked_mul(chunks.len())?)
        .min(asked);
    // a window short of the image's end is whole segments, so the next one starts on a segment
    if window == 0 || (offset + window < total && !window.is_multiple_of(SEGMENT_BYTES)) {
        return None;
    }
    let first = offset / SEGMENT_BYTES;
    stream.skip_to(first).ok()?;
    let at = HEADER_BYTES.checked_add(first.checked_mul(SEGMENT_BYTES + TAG_BYTES)?)?;
    file.seek(SeekFrom::Start(u64::try_from(at).ok()?)).ok()?;
    let piece = if chunk.is_multiple_of(READ_BACK_WINDOW) {
        READ_BACK_WINDOW
    } else {
        SEAL_WINDOW_BYTES.min(chunk)
    };
    let mut left = window;
    let mut windows = Vec::new();
    for writer in &mut chunks {
        if left == 0 {
            break;
        }
        let bytes = writer.bytes_mut();
        let here = left.min(bytes.len());
        for part in bytes.get_mut(..here)?.chunks_mut(piece) {
            windows.push(part);
        }
        left -= here;
    }
    read_and_unseal(
        &mut file,
        keys,
        &mut stream,
        windows,
        offset + window == total,
    )?;
    let used = window.div_ceil(chunk);
    chunks.truncate(used);
    let regions = chunks
        .into_iter()
        .map(tenta_device::plugin::ffi::RegionWriter::into_shared)
        .collect();
    TierBytes::in_regions(regions, window)
}

/// **One window of a heap image copied into chunks lent for it** (ABI 60, a window-reading thread): the bytes `[offset,
/// offset + window)` of `image`, `window` the length asked cut to the chunks' room and the rest of the image, answered as an
/// image of the window's bytes in the chunks it reaches; `None` where the offset is past the image or nothing is asked.
fn window_into(
    image: &TierBytes,
    (offset, length): (u64, u64),
    mut chunks: Vec<tenta_device::plugin::ffi::RegionWriter>,
) -> Option<TierBytes> {
    let chunk = usize::try_from(chunks.first()?.len()).ok()?;
    let offset = usize::try_from(offset).ok()?;
    let length = usize::try_from(length).ok()?;
    let total = image.len();
    if chunk == 0 || length == 0 || offset >= total {
        return None;
    }
    let window = (total - offset)
        .min(chunk.checked_mul(chunks.len())?)
        .min(length);
    let used = window.div_ceil(chunk);
    let mut skip = offset;
    let mut written = 0_usize;
    let mut writers = chunks.iter_mut().take(used);
    let mut writer = writers.next()?;
    let mut place = 0_usize;
    for piece in image.windows(SEAL_WINDOW_BYTES) {
        let mut piece: &[u8] = &piece;
        if skip >= piece.len() {
            skip -= piece.len();
            continue;
        }
        piece = piece.get(skip..)?;
        skip = 0;
        while !piece.is_empty() && written < window {
            if place == chunk {
                writer = writers.next()?;
                place = 0;
            }
            let take = piece.len().min(chunk - place).min(window - written);
            writer
                .bytes_mut()
                .get_mut(place..place + take)?
                .copy_from_slice(piece.get(..take)?);
            piece = piece.get(take..)?;
            place += take;
            written += take;
        }
        if written == window {
            break;
        }
    }
    chunks.truncate(used);
    let regions = chunks
        .into_iter()
        .map(tenta_device::plugin::ffi::RegionWriter::into_shared)
        .collect();
    (written == window).then_some(())?;
    TierBytes::in_regions(regions, window)
}

/// **Why a persisted row was not restored**, for the operator's counters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Dropped {
    /// The row's pins are not this model's now: another model, configuration or window.
    Pins,
    /// Its root is not its scope's under these pins: a scope that does not match its row.
    Root,
    /// A count no image of this tier has, or a file name it does not write.
    Shape,
    /// The wrapped key does not open under the master key over the row's fields.
    Key,
    /// The tokens do not open, or are not the row's positions.
    Tokens,
    /// The tokens do not chain to the row's content address.
    Chain,
    /// The file is missing, not a regular file, or another length.
    File,
    /// Past [`MAX_TIER_ENTRIES`], oldest first.
    Bound,
    /// **An image larger than the disk tier now takes** ([`TierBudgets::disk_image_most`]: the staging a whole-image
    /// backend moves it through, the review of 72a27db6c, its second High): a run of a larger memory tier wrote it, and read
    /// back whole it would be staged past what this run charges.
    PastStaging,
}

/// **Checks one persisted row against this model and the directory**, answering its tokens and
/// its unwrapped key, or why it is dropped. Nothing of the file's body is read here: that is the
/// worker's [`Job::Verify`], and every read authenticates the whole body again.
fn verify_row(
    row: &Row,
    master: &MasterKey,
    versions: &PinnedVersions,
    pins: &[u8; 32],
    medium: &SealedMedium,
) -> Result<(Vec<u32>, zeroize::Zeroizing<[u8; 32]>), Dropped> {
    if row.pins != *pins {
        return Err(Dropped::Pins);
    }
    if row.root != crate::prefix_cache::root_key(versions, row.scope) {
        return Err(Dropped::Root);
    }
    let positions = usize::try_from(row.positions).map_err(|_| Dropped::Shape)?;
    if positions == 0
        || !positions.is_multiple_of(SHARED_BLOCK_TOKENS)
        || row.image_bytes == 0
        || row.sealed_bytes != sealed_bytes(row.image_bytes)
        || row.generation == 0
        || !crate::prefix_seal::is_a_prefix_tier_name(&row.file)
        || row.file.ends_with(".publishing")
        || sealed_as(row.entry, row.scope).is_none()
    {
        return Err(Dropped::Shape);
    }
    let raw = master
        .unwrap_key(&row.nonce, &row.wrapped, &row.bound())
        .ok_or(Dropped::Key)?;
    let tokens = crate::prefix_persist::open_tokens(
        &raw,
        &row.tokens,
        &Row::tokens_bound(&row.file, &row.key, row.positions),
    )
    .filter(|tokens| tokens.len() == positions)
    .ok_or(Dropped::Tokens)?;
    if crate::prefix_cache::block_keys(&row.root, &tokens).last() != Some(&row.key) {
        return Err(Dropped::Chain);
    }
    if medium.file_length(&row.file) != Some(row.sealed_bytes) {
        return Err(Dropped::File);
    }
    Ok((tokens, raw))
}

/// **The digest of the pins a persisted row carries**: everything the block root hashes but the
/// scope, so a row of another model, configuration or window is told apart before its root is —
/// and what computed it ([`crate::prefix_persist::computation_identity`]: the executable, the
/// computing flags and the numeric environment), which the pins do not name.
#[must_use]
pub fn pins_digest(versions: &PinnedVersions, computation: &[u8; 32]) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    let mut hasher = Sha256::new();
    hasher.update(b"tenta-serving/prefix-persist-pins/v4\0");
    hasher.update(computation);
    hasher.update(versions.model().digest());
    hasher.update(versions.processors().digest());
    hasher.update(versions.configuration().digest());
    hasher.update((versions.context_window() as u64).to_le_bytes());
    hasher.finalize().into()
}

/// **What a persistent tier found at open**, for the operator's counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Restored {
    /// Rows restored as disk entries, and rows dropped (each with its file).
    pub restored: u64,
    pub dropped: u64,
    /// Of the dropped: the pins were another model's or configuration's, the row or its file
    /// did not authenticate or match.
    pub dropped_pins: u64,
    pub dropped_corrupt: u64,
    /// Files in the directory no row named (a write a kill interrupted), deleted.
    pub orphans: u64,
    /// Rows past a bound this run's yield set, kept for a later run ([`TierBudgets::disk_bound_yielded`]).
    pub kept_unusable: u64,
    /// The manifest could not be trusted and was recreated empty, or was another master key's.
    pub recreated: bool,
    pub other_master: bool,
}

/// **A restage thread's answer**: the entry, and its image in the lent chunks, or `None`.
type Restaged = (u64, Option<TierBytes>);

/// **A window-copying thread's signal** (ABI 60) that a window ended: it names none and holds no bytes, which are in the
/// window's [`WindowAnswer`].
#[derive(Debug)]
struct WindowRead;

/// **Host memory (L2) and a local disk (L3) below the device** (ADR-0054).
#[derive(Debug)]
pub struct HostTiers {
    /// **The chunks the next load reads into** (ABI 54, [`PrefixBlockTier::fetch_into`]), set for one fetch only.
    lent: Option<Vec<tenta_device::plugin::ffi::RegionWriter>>,
    /// Every entry, by the scope and root it was keyed in, under its own number.
    index: BlockRadix<(PrefixScope, BlockKey)>,
    entries: BTreeMap<u64, Entry>,
    by_key: BTreeMap<BlockKey, u64>,
    next: u64,
    tick: u64,
    memory_budget: u64,
    disk_budget: u64,
    worker: Option<Worker>,
    /// The writer identity this open names new files with.
    writer: u64,
    /// The directory the disk tier writes into, for the operator's line.
    directory: Option<PathBuf>,
    /// Whether the disk tier persists across restarts (ADR-0056).
    persistent: bool,
    /// What a persistent open restored and dropped.
    restored: Restored,
    in_flight: usize,
    /// **The entries whose image the worker takes as windows a move pool exports** (ABI 55), until their spill is done. A
    /// read is lent chunks while one is open (AMD's rerun of 2026-11-17: a read given none came back in the heap and its
    /// import stalled the loop); a window the pool cannot take then is enqueued at the next boundary.
    chunk_streams: std::collections::BTreeSet<u64>,
    /// **Heap images being copied into a move pool's chunks off the loop** ([`PrefixBlockTier::restage_wanted`]): each copy
    /// answers its entry and the image in the chunks, or `None`; and the entries whose copy failed, never copied again.
    restaged: (mpsc::Sender<Restaged>, mpsc::Receiver<Restaged>),
    no_restage: std::collections::BTreeSet<u64>,
    /// The images of prompts nobody came back for yet ([`PrefixBlockTier::kept_a_first_turn`]).
    first_turns: std::collections::BTreeSet<u64>,
    /// **The windows of images being read for an import in windows** (ABI 60), by (entry, offset): each the answer its
    /// reader writes (the worker for a file, a copying thread for a heap image), until the caller takes it
    /// ([`PrefixBlockTier::window_read`]) or gives it up ([`PrefixBlockTier::windows_done`]).
    windows: BTreeMap<(u64, u64), Arc<WindowAnswer>>,
    /// The copying threads' signals, which [`Self::quiesce_now`] waits on.
    window_copies: (mpsc::Sender<WindowRead>, mpsc::Receiver<WindowRead>),
    /// Restored entries whose files the worker has not authenticated in full yet.
    verifying: usize,
    /// Entries forgotten while their file was being written, by number and file: the file is
    /// erased when the write lands.
    doomed: BTreeMap<u64, (PrefixScope, String)>,
    /// The fewest positions of an image declined as larger than every budget: a longer prefix's
    /// image is at least as large, so it is not exported.
    too_large_from: usize,
    /// The largest image the disk tier takes ([`TierBudgets::disk_image_most`]), `u64::MAX` for no bound.
    disk_image_most: u64,
    /// Whether that bound is this run's yield's ([`TierBudgets::disk_bound_yielded`]).
    disk_bound_yielded: bool,
    counts: TierCounts,
}

impl HostTiers {
    /// **Opens the tiers `budgets` declares**, ephemeral. The disk's directory is locked to this
    /// process and emptied of every prefix-tier name; a refusal names the directory and the reason.
    pub fn open(budgets: TierBudgets) -> Result<Self, String> {
        Self::open_for(budgets, None)
    }

    /// **Opens the tiers `budgets` declares, for a model serving under `versions`.** A persistent
    /// disk tier ([`TierBudgets::persist`]) needs the pins: it opens the model's own directory and
    /// manifest, restores every row whose pins, scope root, wrapped key, tokens, content address
    /// and file check out, drops (and deletes) every other, deletes every file no row names, and
    /// hands each restored file to the worker to authenticate in full. Without persistence this is
    /// [`Self::open`].
    pub fn open_for(
        budgets: TierBudgets,
        versions: Option<&PinnedVersions>,
    ) -> Result<Self, String> {
        let writer = crate::prefix_seal::next_writer();
        let image_bytes_per_position = budgets.image_bytes_per_position;
        let mut tiers = Self {
            // `SHARED_BLOCK_TOKENS` is not zero, so the tree's one refusal cannot happen.
            index: BlockRadix::new(SHARED_BLOCK_TOKENS).map_err(|refusal| refusal.to_string())?,
            entries: BTreeMap::new(),
            by_key: BTreeMap::new(),
            next: 1,
            tick: 0,
            memory_budget: budgets.memory,
            lent: None,
            disk_budget: 0,
            worker: None,
            writer,
            directory: None,
            persistent: false,
            restored: Restored::default(),
            in_flight: 0,
            chunk_streams: std::collections::BTreeSet::new(),
            restaged: mpsc::channel(),
            no_restage: std::collections::BTreeSet::new(),
            first_turns: std::collections::BTreeSet::new(),
            windows: BTreeMap::new(),
            window_copies: mpsc::channel(),
            verifying: 0,
            doomed: BTreeMap::new(),
            too_large_from: usize::MAX,
            disk_image_most: if budgets.disk_image_most == 0 {
                u64::MAX
            } else {
                budgets.disk_image_most
            },
            disk_bound_yielded: budgets.disk_bound_yielded,
            counts: TierCounts::default(),
        };
        let Some((path, bytes)) = budgets.disk.filter(|(_, bytes)| *bytes > 0) else {
            tiers.decline_past_every_budget(image_bytes_per_position);
            return Ok(tiers);
        };
        match budgets.persist {
            None => {
                let medium = SealedMedium::open(&path, writer)?;
                tiers.worker = Some(Worker::start(medium, PrefixKeyRing::default(), None)?);
                tiers.directory = Some(path);
            }
            Some(persist) => {
                let versions = versions.ok_or_else(|| {
                    "a persistent prefix tier needs the pins of the model it serves".to_owned()
                })?;
                tiers.open_persistent(&path, &persist, versions)?;
            }
        }
        tiers.disk_budget = bytes;
        tiers.make_disk_room();
        tiers.decline_past_every_budget(image_bytes_per_position);
        Ok(tiers)
    }

    /// **No prefix is offered whose image passes every budget** at `per_position` bytes a position
    /// (zero: nothing known, the first decline teaches it): its image is at least that long, so it
    /// would be staged by the backend only to be declined.
    fn decline_past_every_budget(&mut self, per_position: u64) {
        if per_position == 0 {
            return;
        }
        let disk = if self.worker.is_some() {
            self.disk_budget.min(self.disk_image_most)
        } else {
            0
        };
        let largest = self.memory_budget.max(disk);
        let first = usize::try_from(largest / per_position)
            .unwrap_or(usize::MAX)
            .saturating_add(1);
        self.too_large_from = self.too_large_from.min(first);
    }

    /// [`Self::open_for`]'s persistent half.
    fn open_persistent(
        &mut self,
        cache: &std::path::Path,
        persist: &Persistence,
        versions: &PinnedVersions,
    ) -> Result<(), String> {
        std::fs::create_dir_all(cache)
            .map_err(|error| format!("{} cannot be created: {error}", cache.display()))?;
        let master = MasterKey::load(&persist.key, cache)?;
        let directory = crate::prefix_persist::model_directory(cache, &persist.label);
        let medium = SealedMedium::open_persistent(&directory, self.writer)?;
        let (manifest, rows, opened) = Manifest::open(medium.directory(), master)?;
        let pins = pins_digest(versions, &persist.computation);
        let mut keys = PrefixKeyRing::default();
        let mut restored = Restored {
            recreated: opened.recreated,
            other_master: opened.other_master,
            ..Restored::default()
        };
        let mut kept: Vec<(Row, Vec<u32>)> = Vec::new();
        let mut dropped: Vec<(String, Dropped)> = Vec::new();
        let mut unusable: Vec<String> = Vec::new();
        // The newest `MAX_TIER_ENTRIES` rows only (`rows` is oldest first).
        let skip = rows.len().saturating_sub(MAX_TIER_ENTRIES);
        for (index, row) in rows.into_iter().enumerate() {
            if index < skip {
                dropped.push((row.file, Dropped::Bound));
                continue;
            }
            // (the disk budget is set once the restore is done: the bound alone here; a bound this run's yield set keeps the
            // row for a later run, unoffered in this one, its file named so the sweep below leaves it)
            if row.image_bytes > self.disk_image_most {
                if self.disk_bound_yielded {
                    restored.kept_unusable = restored.kept_unusable.saturating_add(1);
                    self.next = self.next.max(row.entry.saturating_add(1));
                    unusable.push(row.file);
                } else {
                    dropped.push((row.file, Dropped::PastStaging));
                }
                continue;
            }
            match verify_row(&row, manifest.master(), versions, &pins, &medium) {
                Ok((tokens, raw)) => {
                    let installed = sealed_as(row.entry, row.scope).is_some_and(|wrote| {
                        keys.install(
                            wrote,
                            &raw,
                            row.generation,
                            Some((PrefixTier::LocalDisk, &row.file)),
                        )
                        .is_ok()
                    });
                    if installed {
                        kept.push((row, tokens));
                    } else {
                        dropped.push((row.file, Dropped::Key));
                    }
                }
                Err(why) => dropped.push((row.file, why)),
            }
        }
        for (file, why) in &dropped {
            let _deleted = manifest.delete(file);
            match why {
                Dropped::Pins | Dropped::Root | Dropped::Bound | Dropped::PastStaging => {
                    restored.dropped_pins = restored.dropped_pins.saturating_add(1);
                }
                _ => restored.dropped_corrupt = restored.dropped_corrupt.saturating_add(1),
            }
        }
        restored.dropped = dropped.len() as u64;
        let others = dropped
            .iter()
            .filter(|(_, why)| *why == Dropped::Pins)
            .count();
        if others > 0 {
            eprintln!(
                "tenta serve: {others} prefixes kept on the disk were made by another build, model file or                  configuration, or before a file's digest was over its leaves; they are deleted and the disk cache fills anew"
            );
        }
        manifest.checkpoint();
        let mut medium = medium;
        // **Every file no restored row names goes**: a dropped row's, a write a kill interrupted
        // before its row (or a staging name), anything of another build.
        let names: std::collections::BTreeSet<&str> = kept
            .iter()
            .map(|(row, _)| row.file.as_str())
            .chain(unusable.iter().map(String::as_str))
            .collect();
        for name in medium.tier_names().unwrap_or_default() {
            if !names.contains(name.as_str()) && medium.remove(&name) {
                let was_dropped = dropped.iter().any(|(file, _)| *file == name);
                if !was_dropped {
                    restored.orphans = restored.orphans.saturating_add(1);
                }
            }
        }
        // The worker first, so an entry given up while the index is rebuilt (a row the index cannot
        // place, an older one ending at the same node) is erased — row, key and file — like any.
        let directory = medium.directory().to_path_buf();
        self.worker = Some(Worker::start(
            medium,
            keys,
            Some(Custody { manifest, pins }),
        )?);
        let mut verifications = Vec::with_capacity(kept.len());
        for (row, tokens) in kept {
            let Ok(positions) = usize::try_from(row.positions) else {
                self.erase_file(row.entry, row.scope, row.file);
                continue;
            };
            let Ok(same_end) =
                self.index
                    .insert_ending(&(row.scope, row.root), &tokens, &[], row.entry)
            else {
                self.erase_file(row.entry, row.scope, row.file);
                continue;
            };
            for older in same_end {
                if older != row.entry {
                    self.remove(older);
                }
            }
            self.tick = self.tick.max(row.used);
            self.next = self.next.max(row.entry.saturating_add(1));
            self.by_key.insert(row.key, row.entry);
            verifications.push(Job::Verify {
                entry: row.entry,
                scope: row.scope,
                positions,
                key: row.key,
                name: row.file.clone(),
                sealed: (row.generation, row.sealed_bytes),
            });
            self.entries.insert(
                row.entry,
                Entry {
                    key: row.key,
                    scope: row.scope,
                    root: row.root,
                    tokens,
                    snapshot: row.snapshot,
                    name: row.file,
                    positions,
                    bytes: row.image_bytes,
                    memory: None,
                    disk: Some((row.generation, row.sealed_bytes)),
                    spilling: false,
                    loading: None,
                    awaited: None,
                    touched_at: Instant::now(),
                    used: row.used,
                    seat: false,
                },
            );
            restored.restored = restored.restored.saturating_add(1);
        }
        self.verifying = 0;
        for job in verifications {
            if self.worker.as_ref().is_some_and(|worker| worker.send(job)) {
                self.verifying += 1;
            }
        }
        self.directory = Some(directory);
        self.persistent = true;
        self.restored = restored;
        Ok(())
    }

    /// The disk tier's directory, when one is open (a persistent tier's model directory).
    #[must_use]
    pub fn directory(&self) -> Option<&std::path::Path> {
        self.directory.as_deref()
    }

    /// The memory and disk budgets.
    #[must_use]
    pub const fn budgets(&self) -> (u64, u64) {
        (self.memory_budget, self.disk_budget)
    }

    /// Whether the disk tier persists across restarts.
    #[must_use]
    pub const fn persistent(&self) -> bool {
        self.persistent
    }

    /// What a persistent open restored and dropped.
    #[must_use]
    pub const fn restored(&self) -> Restored {
        self.restored
    }

    /// **A request reads `entry`**: a use, and somebody came back for it. The cache's own questions ([`PrefixBlockTier::holds`],
    /// asked of an image every time its page may go) are uses alone: they made every first turn's image one that stays, and a
    /// full tier took no other (found by `a_full_tier_gives_its_oldest_image_for_the_next_pages_copy`).
    fn read(&mut self, entry: u64) {
        self.first_turns.remove(&entry);
        self.touch(entry);
    }

    fn touch(&mut self, entry: u64) {
        self.tick = self.tick.saturating_add(1);
        let tick = self.tick;
        if let Some(held) = self.entries.get_mut(&entry) {
            held.used = tick;
            held.touched_at = Instant::now();
        }
        self.index.touch(entry);
    }

    fn memory_used(&self) -> u64 {
        self.entries
            .values()
            .filter(|held| held.memory.is_some())
            .map(|held| held.bytes)
            .sum()
    }

    /// Memory that stays: what is not on its way to the disk.
    fn memory_staying(&self) -> u64 {
        self.entries
            .values()
            .filter(|held| held.memory.is_some() && !held.spilling)
            // an image in a move pool's chunks holds them whole (ABI 54)
            .map(|held| {
                held.memory
                    .as_ref()
                    .map_or(held.bytes, |image| image.held_bytes() as u64)
            })
            .sum()
    }

    fn disk_used(&self) -> u64 {
        self.entries
            .values()
            .filter_map(|held| held.disk.map(|(_, length)| length))
            .sum()
    }

    /// **Forgets an entry everywhere**: its index node, its key, its memory and its file (and, on a
    /// persistent tier, its row).
    fn remove(&mut self, entry: u64) {
        let Some(held) = self.entries.remove(&entry) else {
            return;
        };
        let _removed = self.index.remove(entry);
        self.first_turns.remove(&entry);
        if self.by_key.get(&held.key) == Some(&entry) {
            self.by_key.remove(&held.key);
        }
        if held.disk.is_some() {
            self.erase_file(entry, held.scope, held.name.clone());
        }
        if held.spilling {
            self.doomed.insert(entry, (held.scope, held.name));
        }
    }

    fn erase_file(&mut self, entry: u64, scope: PrefixScope, name: String) {
        if let Some(worker) = &self.worker
            && worker.send(Job::Erase { entry, scope, name })
        {
            self.counts.disk_erased = self.counts.disk_erased.saturating_add(1);
        }
    }

    /// The entry used longest ago among those `pick` admits.
    fn oldest(&self, pick: impl Fn(&Entry) -> bool) -> Option<u64> {
        self.entries
            .iter()
            .filter(|(_, held)| pick(held))
            .min_by_key(|(_, held)| held.used)
            .map(|(entry, _)| *entry)
    }

    /// **Brings memory back under its budget**: the least recently used images go to the disk
    /// (dropped from memory once a copy there is durable), or are dropped where no disk can take
    /// them. **An image the disk could take while it is taking every image it may is kept** (AMD's rerun of 2026-11-17:
    /// a 32K context was dropped while two others were being written): memory stays past its budget until a write lands,
    /// and the landing brings it back ([`Self::finish`]).
    fn make_memory_room(&mut self) {
        self.make_memory_room_under(self.memory_budget);
    }

    /// [`Self::make_memory_room`] down to `target` bytes.
    fn make_memory_room_under(&mut self, target: u64) {
        for _ in 0..=self.entries.len() {
            if self.memory_staying() <= target {
                return;
            }
            let Some(victim) = self.oldest(|held| {
                held.memory.is_some()
                    && !held.spilling
                    && held
                        .awaited
                        .is_none_or(|since| since.elapsed() > PREFETCH_PATIENCE)
            }) else {
                return;
            };
            match self.leave_memory(victim) {
                Left::Gone | Left::OnItsWay => {}
                Left::HeldBack => {
                    // what is already on the disk gives its memory first
                    let _under = self.free_a_released_copy(target);
                    return;
                }
                Left::Unknown => return,
            }
        }
    }

    /// **Asks one image to leave memory** ([`Left`]): its memory goes at once where a durable copy is below; else it
    /// goes down to the disk where the disk takes it and may take another write now; it is kept where the disk could
    /// take it but is taking every image it may; and it is dropped where no disk can take it.
    fn leave_memory(&mut self, victim: u64) -> Left {
        let persistent = self.persistent;
        let Some(held) = self.entries.get_mut(&victim) else {
            return Left::Unknown;
        };
        if held.disk.is_some() {
            // A durable copy is already below: memory goes, the entry stays.
            held.memory = None;
            self.counts.memory_released = self.counts.memory_released.saturating_add(1);
            return Left::Gone;
        }
        let disk_takes = self.worker.is_some()
            && disk_fits_in(self.disk_budget, self.disk_image_most, held.bytes);
        if disk_takes && self.in_flight >= SPILLS_IN_FLIGHT {
            // kept, not dropped: it goes down once a write lands
            self.counts.held_back = self.counts.held_back.saturating_add(1);
            return Left::HeldBack;
        }
        let spillable = disk_takes && self.in_flight < SPILLS_IN_FLIGHT;
        if let (true, Some(worker), Some(image)) =
            (spillable, self.worker.as_ref(), held.memory.clone())
        {
            let job = Job::Spill {
                entry: victim,
                scope: held.scope,
                positions: held.positions,
                key: held.key,
                name: held.name.clone(),
                image: ImageSource::Memory(image),
                row: (persistent && !held.seat).then(|| RowFacts {
                    root: held.root,
                    tokens: held.tokens.clone(),
                    snapshot: held.snapshot,
                    used: held.used,
                }),
            };
            if worker.send(job) {
                held.spilling = true;
                self.in_flight += 1;
                return Left::OnItsWay;
            }
        }
        self.counts.memory_dropped = self.counts.memory_dropped.saturating_add(1);
        self.remove(victim);
        Left::Gone
    }

    /// **Lets go of `bytes` of a move pool's whole chunks, where the images that hold them can leave memory**
    /// ([`PrefixBlockTier::give_chunks`]). Images share a chunk (ADR-0052 amendment of 2026-12-26), and one comes back whole
    /// only with its last image: the chunk whose latest use lies furthest back gives all of its images, then the next one,
    /// never a chunk with an image awaited by a read. Each image is asked to leave as the budget's own room-making asks it;
    /// an image the disk holds back ends the giving. `coming` counts a chunk whose images are all on their way to the disk
    /// as given (a read that waits); else it is not, since it comes when the writes land, and the next chunk is asked.
    fn give_chunks_now(&mut self, bytes: u64, coming: bool) {
        #[derive(Default)]
        struct Chunk {
            length: u64,
            used: u64,
            awaited: bool,
            images: Vec<u64>,
        }
        let chunks = |tiers: &Self| {
            let mut chunks: BTreeMap<usize, Chunk> = BTreeMap::new();
            for (entry, held) in &tiers.entries {
                let Some(image) = held.memory.as_ref() else {
                    continue;
                };
                for part in image.regions() {
                    let (key, length) = part.home();
                    let chunk = chunks.entry(key).or_default();
                    chunk.length = length;
                    chunk.used = chunk.used.max(held.used);
                    chunk.awaited |=
                        (held.awaited).is_some_and(|since| since.elapsed() <= PREFETCH_PATIENCE);
                    // (one on its way to the disk leaves with its write)
                    if !held.spilling {
                        chunk.images.push(*entry);
                    }
                }
            }
            chunks
        };
        let staying = |chunks: &BTreeMap<usize, Chunk>| -> u64 {
            (chunks.values())
                .filter(|chunk| !coming || !chunk.images.is_empty())
                .map(|chunk| chunk.length)
                .fold(0, u64::saturating_add)
        };
        let mut held = chunks(self);
        let target = if coming {
            // what is on its way already is part of what was asked for
            let all: u64 = held.values().map(|chunk| chunk.length).sum();
            all.saturating_sub(bytes)
        } else {
            staying(&held).saturating_sub(bytes)
        };
        while staying(&held) > target {
            let Some(chunk) = (held.values())
                .filter(|chunk| !chunk.awaited && !chunk.images.is_empty())
                .min_by_key(|chunk| chunk.used)
            else {
                return;
            };
            for victim in chunk.images.clone() {
                if matches!(self.leave_memory(victim), Left::HeldBack | Left::Unknown) {
                    return;
                }
            }
            held = chunks(self);
        }
    }

    /// **Gives up memory copies whose durable copy is on the disk**, oldest first, until memory is under `target`;
    /// answers whether memory is now under it.
    fn free_a_released_copy(&mut self, target: u64) -> bool {
        loop {
            if self.memory_staying() <= target {
                return true;
            }
            let Some(victim) = self.oldest(|held| {
                held.memory.is_some()
                    && !held.spilling
                    && held.disk.is_some()
                    && held
                        .awaited
                        .is_none_or(|since| since.elapsed() > PREFETCH_PATIENCE)
            }) else {
                return false;
            };
            if let Some(held) = self.entries.get_mut(&victim) {
                held.memory = None;
                self.counts.memory_released = self.counts.memory_released.saturating_add(1);
            }
        }
    }

    /// **The memory images on no disk yet**: what bringing memory under its budget would have to write or drop.
    fn memory_needing_the_disk(&self) -> u64 {
        self.entries
            .values()
            .filter(|held| held.memory.is_some() && !held.spilling && held.disk.is_none())
            .map(|held| {
                held.memory
                    .as_ref()
                    .map_or(held.bytes, |image| image.held_bytes() as u64)
            })
            .sum()
    }

    /// Whether the disk is taking every image it may at once.
    const fn disk_taking_all(&self) -> bool {
        self.worker.is_some() && self.in_flight >= SPILLS_IN_FLIGHT
    }

    /// **Copies heap images into chunks lent for them** (the restage threads' answers), without waiting.
    fn drain_restaged(&mut self) {
        while let Ok((entry, image)) = self.restaged.1.try_recv() {
            self.restaged_one(entry, image);
        }
        while let Ok(WindowRead) = self.window_copies.1.try_recv() {}
    }

    /// One restage thread's answer: the entry's image now in the chunks, or never copied again.
    fn restaged_one(&mut self, entry: u64, image: Option<TierBytes>) {
        let Some(held) = self.entries.get_mut(&entry) else {
            return;
        };
        held.loading = None;
        match image {
            Some(image) if image.len() as u64 == held.bytes && held.memory.is_some() => {
                held.memory = Some(Arc::new(image));
                self.counts.restaged = self.counts.restaged.saturating_add(1);
            }
            _ => {
                self.no_restage.insert(entry);
            }
        }
    }

    /// Whether `entry`'s heap image is being copied into chunks now.
    fn restaging(&self, entry: u64) -> bool {
        self.entries.get(&entry).is_some_and(|held| {
            held.loading.is_some()
                && held
                    .memory
                    .as_ref()
                    .is_some_and(|image| !image.in_regions_held())
        })
    }

    /// **Brings the disk back under its budget**: the least recently used files are erased, never one being read back
    /// (a whole read, or windows of it: the reader runs apart from the writer that erases, so an erase sent after a read
    /// may run before it).
    fn make_disk_room(&mut self) {
        for _ in 0..=self.entries.len() {
            if self.disk_used() <= self.disk_budget {
                return;
            }
            let read: std::collections::BTreeSet<u64> =
                self.windows.keys().map(|(entry, _)| *entry).collect();
            let Some(victim) = self
                .entries
                .iter()
                .filter(|(entry, held)| {
                    held.disk.is_some() && held.loading.is_none() && !read.contains(entry)
                })
                .min_by_key(|(_, held)| held.used)
                .map(|(entry, _)| *entry)
            else {
                return;
            };
            let Some(held) = self.entries.get_mut(&victim) else {
                return;
            };
            if held.memory.is_some() {
                held.disk = None;
                let (scope, name) = (held.scope, held.name.clone());
                self.erase_file(victim, scope, name);
            } else {
                self.remove(victim);
            }
        }
    }

    /// One finished job.
    fn finish(&mut self, done: Done) {
        match done {
            Done::Spilled { entry, sealed } => {
                self.in_flight = self.in_flight.saturating_sub(1);
                self.chunk_streams.remove(&entry);
                match (self.entries.get_mut(&entry), sealed) {
                    (Some(held), Some(sealed)) => {
                        held.spilling = false;
                        held.disk = Some(sealed);
                        held.memory = None;
                        self.counts.spilled = self.counts.spilled.saturating_add(1);
                        self.make_disk_room();
                    }
                    (Some(held), None) => {
                        held.spilling = false;
                        self.counts.spill_failed = self.counts.spill_failed.saturating_add(1);
                        self.counts.memory_dropped = self.counts.memory_dropped.saturating_add(1);
                        self.remove(entry);
                    }
                    // An entry forgotten while its file was being written: the file goes too.
                    (None, Some(_)) => {
                        if let Some((scope, name)) = self.doomed.remove(&entry) {
                            self.erase_file(entry, scope, name);
                        }
                    }
                    (None, None) => {
                        self.doomed.remove(&entry);
                        self.counts.spill_failed = self.counts.spill_failed.saturating_add(1);
                    }
                }
                self.make_memory_room();
            }
            Done::Loaded { entry, image } => match (self.entries.get_mut(&entry), image) {
                (Some(held), Some(image)) if image.len() as u64 == held.bytes => {
                    held.loading = None;
                    held.awaited = Some(Instant::now());
                    held.memory = Some(Arc::new(image));
                    self.counts.loaded = self.counts.loaded.saturating_add(1);
                    self.read(entry);
                    // a persistent row learns of the use from the writer, whose manifest it is
                    if self.persistent
                        && let (Some(worker), Some(held)) = (&self.worker, self.entries.get(&entry))
                    {
                        let _sent = worker.send(Job::Touch(vec![(held.name.clone(), held.used)]));
                    }
                    self.make_memory_room();
                }
                (Some(_), _) => {
                    self.counts.load_failed = self.counts.load_failed.saturating_add(1);
                    self.remove(entry);
                }
                (None, _) => {}
            },
            // its answer is where its taker looks
            Done::LoadedWindow => {}
            Done::Verified {
                entry,
                sealed,
                intact,
            } => {
                self.verifying = self.verifying.saturating_sub(1);
                if intact {
                    self.counts.verified = self.counts.verified.saturating_add(1);
                } else if self
                    .entries
                    .get(&entry)
                    .is_some_and(|held| held.disk == Some(sealed))
                {
                    // Only the copy that was checked: one the disk budget erased meanwhile (its
                    // image still in memory) is not this result's to judge.
                    self.counts.verify_failed = self.counts.verify_failed.saturating_add(1);
                    self.remove(entry);
                }
            }
        }
    }

    /// Every finished job, without waiting.
    fn drain(&mut self) {
        self.drain_restaged();
        loop {
            let next = match &self.worker {
                Some(worker) => worker.done.try_recv(),
                None => return,
            };
            match next {
                Ok(done) => self.finish(done),
                Err(mpsc::TryRecvError::Empty) => return,
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.lose_worker();
                    return;
                }
            }
        }
    }

    /// **The worker is gone** (its thread ended): the disk tier is off from here on. Nothing more
    /// will land, so every image on its way there stays in memory (and is held to the budget
    /// again), every entry being read back is forgotten, and every entry only on the disk too —
    /// its key died with the worker (critic L). A persistent tier's rows stay for the next start.
    fn lose_worker(&mut self) {
        self.worker = None;
        self.disk_budget = 0;
        self.in_flight = 0;
        self.verifying = 0;
        self.doomed.clear();
        let gone: Vec<u64> = self
            .entries
            .iter()
            .filter(|(_, held)| held.memory.is_none())
            .map(|(entry, _)| *entry)
            .collect();
        for held in self.entries.values_mut() {
            held.spilling = false;
            held.loading = None;
            held.disk = None;
        }
        for entry in gone {
            self.remove(entry);
        }
        self.make_memory_room();
    }

    /// One finished job, waiting at most `patience`; `false` when none came.
    fn wait_one(&mut self, patience: Duration) -> bool {
        let next = match &self.worker {
            Some(worker) => worker.done.recv_timeout(patience),
            None => return false,
        };
        match next {
            Ok(done) => {
                self.finish(done);
                true
            }
            Err(mpsc::RecvTimeoutError::Timeout) => false,
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                self.lose_worker();
                false
            }
        }
    }

    /// **Waits until every image on its way to the disk landed** (and every restored file was
    /// authenticated) **and every window read for an import in windows landed**, for a test and a
    /// measurement that must see a tier settled. A window of a heap image is copied by its own
    /// thread, which signals on its own channel; every other move answers on the worker's.
    pub fn quiesce_now(&mut self, patience: Duration) {
        let deadline = Instant::now() + patience;
        loop {
            self.drain_restaged();
            let copying = |tiers: &Self, heap: bool| {
                tiers.windows.iter().any(|((entry, _), awaited)| {
                    awaited.get().is_none()
                        && tiers
                            .entries
                            .get(entry)
                            .is_some_and(|held| held.memory.is_some())
                            == heap
                })
            };
            let worker_moving = self.in_flight > 0
                || self.verifying > 0
                || self.entries.values().any(|held| held.loading.is_some())
                || copying(self, false);
            let heap_copying = copying(self, true);
            if !worker_moving && !heap_copying {
                return;
            }
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return;
            }
            if worker_moving {
                if !self.wait_one(left) {
                    return;
                }
            } else {
                match self.window_copies.1.recv_timeout(left) {
                    Ok(WindowRead) => {}
                    Err(_) => return,
                }
            }
        }
    }

    /// Where `entry`'s image is, or `None` for an entry the tiers do not hold.
    #[must_use]
    pub fn place_of(&self, entry: u64) -> Option<TierPlace> {
        let held = self.entries.get(&entry)?;
        Some(if held.memory.is_some() {
            TierPlace::Memory
        } else if held.loading.is_some() {
            TierPlace::Moving
        } else {
            TierPlace::Disk
        })
    }
}

/// **The most a graceful stop waits for host memory to be written down** to the persistent disk.
pub const SHUTDOWN_FLUSH: Duration = Duration::from_secs(10);

impl HostTiers {
    /// **Writes every image that lives in host memory alone down to the disk** (a persistent
    /// tier at a graceful stop), most recently used first, and waits for them at most `patience`;
    /// whatever has not landed by then is abandoned, never half-published (a file appears whole
    /// or not at all). Returns how many images were written.
    pub fn flush_memory(&mut self, patience: Duration) -> usize {
        if !self.persistent || self.worker.is_none() {
            return 0;
        }
        self.drain();
        let mut pending: Vec<u64> = self
            .entries
            .iter()
            .filter(|(_, held)| {
                held.memory.is_some()
                    && held.disk.is_none()
                    && !held.spilling
                    && !held.seat
                    && self.disk_fits(held.bytes)
            })
            .map(|(number, _)| *number)
            .collect();
        pending.sort_by_key(|number| std::cmp::Reverse(self.entries.get(number).map(|e| e.used)));
        let before = self.counts.spilled;
        for number in pending {
            let Some(held) = self.entries.get_mut(&number) else {
                continue;
            };
            let (Some(worker), Some(image)) = (self.worker.as_ref(), held.memory.clone()) else {
                continue;
            };
            let job = Job::Spill {
                entry: number,
                scope: held.scope,
                positions: held.positions,
                key: held.key,
                name: held.name.clone(),
                image: ImageSource::Memory(image),
                row: Some(RowFacts {
                    root: held.root,
                    tokens: held.tokens.clone(),
                    snapshot: held.snapshot,
                    used: held.used,
                }),
            };
            if worker.send(job) {
                held.spilling = true;
                self.in_flight += 1;
            }
        }
        let deadline = Instant::now() + patience;
        while self.in_flight > 0 {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() || !self.wait_one(left) {
                break;
            }
        }
        if self.in_flight > 0
            && let Some(worker) = &self.worker
        {
            worker.abandon.store(true, Ordering::SeqCst);
        }
        usize::try_from(self.counts.spilled.saturating_sub(before)).unwrap_or(usize::MAX)
    }
}

impl Drop for HostTiers {
    /// **A persistent tier writes its host-memory images down to the disk** (bounded by
    /// [`SHUTDOWN_FLUSH`]) and **records when each of its files was last used** before its worker
    /// goes, so the next start finds what the memory held and evicts in the same order.
    fn drop(&mut self) {
        if !self.persistent {
            return;
        }
        let _written = self.flush_memory(SHUTDOWN_FLUSH);
        let files: Vec<(String, u64)> = self
            .entries
            .values()
            .filter(|held| held.disk.is_some() && !held.seat)
            .map(|held| (held.name.clone(), held.used))
            .collect();
        if let Some(worker) = &self.worker
            && !files.is_empty()
        {
            let _sent = worker.send(Job::Touch(files));
        }
    }
}

impl HostTiers {
    /// **Whether the disk tier takes an image of `bytes`**, the one admission every road into it shares (a prefix handle's
    /// export, a seat image's demotion, a memory entry's write-down and idle spill, a persisted row's restore; the review of
    /// 72a27db6c, its two Highs): its sealed file within the disk budget and the image within the largest the tier takes
    /// ([`TierBudgets::disk_image_most`]).
    fn disk_fits(&self, bytes: u64) -> bool {
        disk_fits_in(self.disk_budget, self.disk_image_most, bytes)
    }

    /// **Whether an image of `bytes` holding `positions` positions can be kept at all**: the tiers are told, and a
    /// size no budget holds is remembered so longer prefixes are not read out for nothing.
    fn admits(&mut self, positions: usize, bytes: u64) -> bool {
        let fits_memory = bytes <= self.memory_budget;
        let fits_disk = self.worker.is_some() && self.disk_fits(bytes);
        if bytes == 0
            || positions == 0
            || !positions.is_multiple_of(SHARED_BLOCK_TOKENS)
            || (!fits_memory && !fits_disk)
        {
            if bytes > 0 && !fits_memory && !fits_disk {
                self.too_large_from = self.too_large_from.min(positions);
            }
            self.counts.declined = self.counts.declined.saturating_add(1);
            return false;
        }
        true
    }

    /// **Makes the entry of an image** of `bytes` (in memory when `memory` is given, else on its way to the disk) and
    /// answers its number, or `None` when the index refuses it.
    fn insert_entry(
        &mut self,
        entry: TierEntry,
        bytes: u64,
        memory: Option<Arc<TierBytes>>,
    ) -> Option<u64> {
        let positions = entry.positions();
        let number = self.next;
        self.next = self.next.saturating_add(1).max(1);
        let Ok(same_end) =
            self.index
                .insert_ending(&(entry.scope, entry.root), &entry.tokens, &[], number)
        else {
            self.counts.declined = self.counts.declined.saturating_add(1);
            return None;
        };
        self.tick = self.tick.saturating_add(1);
        self.entries.insert(
            number,
            Entry {
                key: entry.key,
                scope: entry.scope,
                root: entry.root,
                // The manifest's row needs them only on a persistent tier.
                tokens: if self.persistent {
                    entry.tokens.clone()
                } else {
                    Vec::new()
                },
                snapshot: entry.snapshot,
                name: file_name(self.writer, number),
                positions,
                bytes,
                memory,
                disk: None,
                spilling: false,
                loading: None,
                awaited: None,
                touched_at: Instant::now(),
                used: self.tick,
                seat: false,
            },
        );
        self.by_key.insert(entry.key, number);
        // An entry ending at the same node of the same scope holds the same tokens: the older goes.
        for older in same_end {
            if older != number {
                self.remove(older);
            }
        }
        while self.entries.len() > MAX_TIER_ENTRIES {
            let Some(victim) = self.oldest(|held| held.loading.is_none() && held.awaited.is_none())
            else {
                break;
            };
            self.remove(victim);
        }
        self.counts.demoted = self.counts.demoted.saturating_add(1);
        self.entries.contains_key(&number).then_some(number)
    }

    /// **Makes the entry of a seat image** (ABI 49 group 43) of `bytes` holding `entry`'s every token, kept under
    /// its key alone and never in the index, and answers its number. An older entry of the same key goes.
    fn insert_seat_entry(
        &mut self,
        entry: &TierEntry,
        bytes: u64,
        memory: Option<Arc<TierBytes>>,
    ) -> Option<u64> {
        if let Some(older) = self.by_key.get(&entry.key).copied() {
            self.remove(older);
        }
        let number = self.next;
        self.next = self.next.saturating_add(1).max(1);
        self.tick = self.tick.saturating_add(1);
        self.entries.insert(
            number,
            Entry {
                key: entry.key,
                scope: entry.scope,
                root: entry.root,
                tokens: Vec::new(),
                snapshot: entry.snapshot,
                name: file_name(self.writer, number),
                positions: entry.positions(),
                bytes,
                memory,
                disk: None,
                spilling: false,
                loading: None,
                awaited: None,
                touched_at: Instant::now(),
                used: self.tick,
                seat: true,
            },
        );
        self.by_key.insert(entry.key, number);
        while self.entries.len() > MAX_TIER_ENTRIES {
            let Some(victim) = self.oldest(|held| held.loading.is_none() && held.awaited.is_none())
            else {
                break;
            };
            self.remove(victim);
        }
        self.counts.demoted = self.counts.demoted.saturating_add(1);
        self.counts.seat_images = self.counts.seat_images.saturating_add(1);
        self.entries.contains_key(&number).then_some(number)
    }

    /// **Hands the image of entry `number`, `image_bytes` long, to the worker in windows**: the job is sent before
    /// any window is read, the serve loop fills one buffer from the device while the worker seals and writes the
    /// others, and the image is never held whole by either. A worker that cannot take the job forgets the entry.
    fn stream_to_disk(&mut self, number: u64, image_bytes: u64) -> Demotion {
        let (full_tx, full_rx) = mpsc::channel::<Vec<u8>>();
        let (free_tx, free_rx) = mpsc::channel::<Vec<u8>>();
        // Buffers in turn (the stream's own is the first): one being filled from the device while the worker
        // seals and writes the others.
        for _ in 1..STREAM_WINDOW_BUFFERS {
            if free_tx.send(Vec::new()).is_err() {
                self.remove(number);
                return Demotion::Decline;
            }
        }
        let persistent = self.persistent;
        let Some(held) = self.entries.get_mut(&number) else {
            return Demotion::Decline;
        };
        let job = Job::Spill {
            entry: number,
            scope: held.scope,
            positions: held.positions,
            key: held.key,
            name: held.name.clone(),
            image: ImageSource::Windows {
                total: image_bytes,
                full: full_rx,
                recycle: free_tx,
            },
            row: (persistent && !held.seat).then(|| RowFacts {
                root: held.root,
                tokens: held.tokens.clone(),
                snapshot: held.snapshot,
                used: held.used,
            }),
        };
        if !self.worker.as_ref().is_some_and(|worker| worker.send(job)) {
            self.remove(number);
            return Demotion::Decline;
        }
        held.spilling = true;
        self.in_flight += 1;
        self.counts.streamed = self.counts.streamed.saturating_add(1);
        Demotion::Stream(Box::new(WindowStream {
            full: full_tx,
            free: free_rx,
            current: Vec::new(),
        }))
    }
}

/// **An image on its way to the disk as windows a move pool exported** ([`ChunkStream`]): each is handed to the worker
/// whole and nothing waits.
struct ChunkSink {
    windows: mpsc::Sender<Arc<TierBytes>>,
}

impl ChunkStream for ChunkSink {
    fn push(&mut self, window: Arc<TierBytes>) -> bool {
        self.windows.send(window).is_ok()
    }

    fn finish(self: Box<Self>) -> bool {
        true
    }
}

/// **How many sealing windows an image on its way to the disk holds at once**: the one the serve loop fills from the
/// device, one the worker seals and the rest queued between them.
const STREAM_WINDOW_BUFFERS: usize = 3;

/// **An image on its way to the disk in windows**: the serve loop fills one buffer from the device while the worker
/// seals the other. Dropping it before [`ImageStream::finish`] ends the worker's job, which keeps nothing.
struct WindowStream {
    full: mpsc::Sender<Vec<u8>>,
    free: mpsc::Receiver<Vec<u8>>,
    current: Vec<u8>,
}

impl WindowStream {
    /// Hands the filled buffer to the worker and takes the next one back, waiting for the worker to be done
    /// with it.
    fn hand_over(&mut self) -> bool {
        let filled = std::mem::take(&mut self.current);
        if self.full.send(filled).is_err() {
            return false;
        }
        match self.free.recv() {
            Ok(mut next) => {
                // a buffer the worker is done with still holds the window it sealed
                next.clear();
                self.current = next;
                true
            }
            Err(_) => false,
        }
    }
}

impl ImageStream for WindowStream {
    fn window(&mut self, mut bytes: &[u8]) -> bool {
        while !bytes.is_empty() {
            if self.current.capacity() == 0
                && self.current.try_reserve_exact(SEAL_WINDOW_BYTES).is_err()
            {
                return false;
            }
            let room = SEAL_WINDOW_BYTES - self.current.len();
            let (now, later) = bytes.split_at(room.min(bytes.len()));
            self.current.extend_from_slice(now);
            bytes = later;
            if self.current.len() == SEAL_WINDOW_BYTES && !self.hand_over() {
                return false;
            }
        }
        true
    }

    fn finish(mut self: Box<Self>) -> bool {
        if self.current.is_empty() {
            return true;
        }
        let last = std::mem::take(&mut self.current);
        self.full.send(last).is_ok()
    }
}

impl PrefixBlockTier for HostTiers {
    fn tier(&self) -> &'static str {
        match (self.memory_budget > 0, self.worker.is_some()) {
            (true, true) => "memory+disk",
            (true, false) => "memory",
            (false, true) => "disk",
            (false, false) => "none",
        }
    }

    fn accepts(&self) -> bool {
        // (a disk whose image bound takes nothing keeps nothing: a staging yielded to streamed weights leaves a bound of
        // one byte, and the watermark's "demotion" to it dropped every prefix a request had just published, the Mac's
        // two-turn chat of 2026-11-22)
        self.memory_budget > 0 || (self.worker.is_some() && self.disk_image_most > 1)
    }

    fn note_export(&mut self, took: Duration) {
        let micros = u64::try_from(took.as_micros()).unwrap_or(u64::MAX);
        self.counts.export_micros = self.counts.export_micros.saturating_add(micros);
    }

    fn offered(&self, positions: usize) -> bool {
        positions < self.too_large_from
    }

    fn note_prefetch_wait(&mut self) {
        self.counts.prefetch_waits = self.counts.prefetch_waits.saturating_add(1);
    }

    fn holds(&mut self, key: &BlockKey) -> bool {
        self.drain();
        let Some(entry) = self.by_key.get(key).copied() else {
            return false;
        };
        self.touch(entry);
        true
    }

    fn demote(&mut self, entry: TierEntry, image: Vec<u8>) -> bool {
        self.demote_shared(entry, Arc::new(TierBytes::heap(image)))
    }

    fn memory_budget(&self) -> u64 {
        self.memory_budget
    }

    fn next_idle_use(&self, since: Option<Instant>) -> Option<Instant> {
        self.worker.as_ref()?;
        self.entries
            .values()
            .filter(|held| held.memory.is_some() && !held.spilling && held.awaited.is_none())
            .map(|held| held.touched_at)
            .filter(|at| since.is_none_or(|since| *at > since))
            .min()
    }

    fn idle_spills_wait(&mut self, now: Instant, after: Duration) -> bool {
        self.drain();
        self.worker.is_some()
            && self.in_flight > 0
            && self.entries.values().any(|held| {
                held.memory.is_some()
                    && !held.spilling
                    && held.awaited.is_none()
                    && held.disk.is_none()
                    && now.saturating_duration_since(held.touched_at) >= after
                    && disk_fits_in(self.disk_budget, self.disk_image_most, held.bytes)
            })
    }

    fn spill_idle(&mut self, now: Instant, after: Duration) -> Vec<usize> {
        self.drain();
        let Some(worker) = self.worker.as_ref() else {
            return Vec::new();
        };
        let persistent = self.persistent;
        let idle: Vec<u64> = self
            .entries
            .iter()
            .filter(|(_, held)| {
                held.memory.is_some()
                    && !held.spilling
                    && held.awaited.is_none()
                    && now.saturating_duration_since(held.touched_at) >= after
            })
            .map(|(number, _)| *number)
            .collect();
        let mut moving = Vec::new();
        for number in idle {
            let Some(held) = self.entries.get_mut(&number) else {
                continue;
            };
            if held.disk.is_some() {
                // a durable copy is below already: the memory goes, the entry stays (nothing lost: released, not dropped;
                // AMD's NVMe cell of 2026-11-18 read six such as losses)
                held.memory = None;
                self.counts.memory_released = self.counts.memory_released.saturating_add(1);
                moving.push(held.positions);
                continue;
            }
            if !disk_fits_in(self.disk_budget, self.disk_image_most, held.bytes)
                || self.in_flight >= SPILLS_IN_FLIGHT
            {
                continue;
            }
            let Some(image) = held.memory.clone() else {
                continue;
            };
            let job = Job::Spill {
                entry: number,
                scope: held.scope,
                positions: held.positions,
                key: held.key,
                name: held.name.clone(),
                image: ImageSource::Memory(image),
                row: (persistent && !held.seat).then(|| RowFacts {
                    root: held.root,
                    tokens: held.tokens.clone(),
                    snapshot: held.snapshot,
                    used: held.used,
                }),
            };
            if worker.send(job) {
                held.spilling = true;
                self.in_flight += 1;
                moving.push(held.positions);
            }
        }
        moving
    }

    fn place_for_a_first_turn(&mut self, bytes: u64) -> bool {
        self.drain();
        let over = (self.memory_staying().saturating_add(bytes)).saturating_sub(self.memory_budget);
        if over == 0 {
            return true;
        }
        let mut goes: Vec<(u64, u64, u64)> = (self.first_turns.iter())
            .filter_map(|entry| {
                let held = self.entries.get(entry)?;
                let free = !held.spilling
                    && (held.awaited).is_none_or(|since| since.elapsed() > PREFETCH_PATIENCE);
                let image = held.memory.as_ref().filter(|_| free)?;
                Some((held.used, *entry, image.held_bytes() as u64))
            })
            .collect();
        if goes.iter().map(|(.., held)| held).sum::<u64>() < over {
            return false;
        }
        goes.sort_unstable();
        let mut given = 0_u64;
        for (_, victim, held) in goes {
            if given >= over {
                break;
            }
            if matches!(self.leave_memory(victim), Left::HeldBack | Left::Unknown) {
                return false;
            }
            given = given.saturating_add(held);
        }
        true
    }

    fn kept_a_first_turn(&mut self, key: &BlockKey) {
        if let Some(entry) = self.by_key.get(key) {
            self.first_turns.insert(*entry);
        }
    }

    fn keeps_whole(&mut self, entry: &TierEntry, image_bytes: u64) -> bool {
        self.drain();
        let positions = entry.positions();
        image_bytes > 0
            && positions > 0
            && positions.is_multiple_of(SHARED_BLOCK_TOKENS)
            && image_bytes <= self.memory_budget
            && !self.by_key.contains_key(&entry.key)
            // not while the disk takes every image it may and keeping this one would need it (it waits for a write)
            && !(self.disk_taking_all()
                && self.memory_needing_the_disk().saturating_add(image_bytes) > self.memory_budget)
    }

    fn move_room(&self) -> u64 {
        // two chunks past the memory tier's own beside a disk (AMD's pressure cell of 2026-11-18: under a full 2 GiB memory
        // tier no stream window found a chunk); one rule with the plan's figure (`TierBudgets::move_pool_bytes`)
        crate::tier_moves::move_share(self.memory_budget, self.worker.is_some())
    }

    fn cut_memory_budget(&mut self, bytes: u64) {
        self.drain();
        self.memory_budget = self.memory_budget.min(bytes);
        self.make_memory_room();
    }

    fn chunks_short(&mut self, entry: u64, bytes: u64, short: u64) {
        self.drain();
        // a heap image waiting for chunks is kept while it waits, and its own bytes need no room: they leave the heap once
        // copied into the chunks
        let own = match self.entries.get_mut(&entry) {
            Some(held)
                if held
                    .memory
                    .as_ref()
                    .is_some_and(|image| !image.in_regions_held()) =>
            {
                held.awaited = Some(Instant::now());
                held.bytes
            }
            _ => 0,
        };
        self.make_memory_room_under(self.memory_budget.saturating_sub(bytes).saturating_add(own));
        self.give_chunks_now(short, true);
    }

    fn would_keep(&mut self, entry: &TierEntry, image_bytes: u64) -> bool {
        self.drain();
        let positions = entry.positions();
        image_bytes > 0
            && positions > 0
            && positions.is_multiple_of(SHARED_BLOCK_TOKENS)
            && !self.by_key.contains_key(&entry.key)
            && (image_bytes <= self.memory_budget
                || (self.worker.is_some() && self.disk_fits(image_bytes)))
    }

    fn disk_busy(&mut self) -> bool {
        self.drain();
        self.disk_taking_all()
    }

    fn make_room_for(&mut self, bytes: u64) {
        self.drain();
        self.make_memory_room_under(self.memory_budget.saturating_sub(bytes));
    }

    fn give_chunks(&mut self, bytes: u64) {
        self.drain();
        self.give_chunks_now(bytes, false);
    }

    fn restage_wanted(&mut self, entry: u64) -> Option<u64> {
        self.drain();
        let held = self.entries.get(&entry)?;
        (held.loading.is_none()
            && !self.no_restage.contains(&entry)
            && held
                .memory
                .as_ref()
                .is_some_and(|image| !image.in_regions_held() && !image.is_empty()))
        .then_some(held.bytes)
    }

    fn streams_to_disk(&mut self, entry: &TierEntry, image_bytes: u64) -> bool {
        self.drain();
        let positions = entry.positions();
        image_bytes > self.memory_budget
            && positions > 0
            && positions.is_multiple_of(SHARED_BLOCK_TOKENS)
            && self.worker.is_some()
            && self.disk_fits(image_bytes)
            && !self.by_key.contains_key(&entry.key)
    }

    fn begin_chunk_demotion(
        &mut self,
        entry: &TierEntry,
        image_bytes: u64,
    ) -> Option<Box<dyn ChunkStream>> {
        // a worker with its spills in flight takes no stream now: the caller waits for them rather than streaming on the
        // loop
        if !self.streams_to_disk(entry, image_bytes)
            || self.in_flight >= SPILLS_IN_FLIGHT
            || !self.admits(entry.positions(), image_bytes)
        {
            return None;
        }
        let number = self.insert_entry(entry.clone(), image_bytes, None)?;
        let (windows_tx, windows_rx) = mpsc::channel::<Arc<TierBytes>>();
        let persistent = self.persistent;
        let held = self.entries.get_mut(&number)?;
        let job = Job::Spill {
            entry: number,
            scope: held.scope,
            positions: held.positions,
            key: held.key,
            name: held.name.clone(),
            image: ImageSource::Chunks {
                total: image_bytes,
                windows: windows_rx,
            },
            row: (persistent && !held.seat).then(|| RowFacts {
                root: held.root,
                tokens: held.tokens.clone(),
                snapshot: held.snapshot,
                used: held.used,
            }),
        };
        if !self.worker.as_ref().is_some_and(|worker| worker.send(job)) {
            self.remove(number);
            return None;
        }
        held.spilling = true;
        self.in_flight += 1;
        self.chunk_streams.insert(number);
        self.counts.streamed = self.counts.streamed.saturating_add(1);
        Some(Box::new(ChunkSink {
            windows: windows_tx,
        }))
    }

    fn keeps_seat_whole(&mut self, entry: &TierEntry, image_bytes: u64, memory: bool) -> bool {
        self.drain();
        memory
            && image_bytes > 0
            && entry.positions() > 0
            && image_bytes <= self.memory_budget
            && !self.by_key.contains_key(&entry.key)
    }

    fn begin_demotion(&mut self, entry: &TierEntry, image_bytes: u64) -> Demotion {
        self.drain();
        let positions = entry.positions();
        if !self.admits(positions, image_bytes) {
            return Demotion::Decline;
        }
        if let Some(held) = self.by_key.get(&entry.key).copied() {
            self.touch(held);
            self.counts.kept = self.counts.kept.saturating_add(1);
            return Demotion::Decline;
        }
        // An image the memory tier holds is read whole and kept in memory; a larger one goes to the disk, in
        // windows, never held whole by the serve loop or the worker.
        if image_bytes <= self.memory_budget {
            return Demotion::Whole;
        }
        if self.in_flight >= SPILLS_IN_FLIGHT {
            self.counts.declined = self.counts.declined.saturating_add(1);
            return Demotion::Decline;
        }
        let Some(number) = self.insert_entry(entry.clone(), image_bytes, None) else {
            return Demotion::Decline;
        };
        self.stream_to_disk(number, image_bytes)
    }

    fn demote_shared(&mut self, entry: TierEntry, image: Arc<TierBytes>) -> bool {
        self.drain();
        let bytes = image.len() as u64;
        if !self.admits(entry.positions(), bytes) {
            return false;
        }
        if let Some(held) = self.by_key.get(&entry.key).copied() {
            self.touch(held);
            self.counts.kept = self.counts.kept.saturating_add(1);
            return true;
        }
        let Some(number) = self.insert_entry(entry, bytes, Some(image)) else {
            return false;
        };
        // An image larger than memory goes to the disk straight away.
        self.make_memory_room();
        self.entries.contains_key(&number)
    }

    fn begin_seat_demotion(
        &mut self,
        entry: &TierEntry,
        image_bytes: u64,
        memory: bool,
    ) -> Demotion {
        self.drain();
        let fits_memory = memory && image_bytes <= self.memory_budget;
        let fits_disk = self.worker.is_some() && self.disk_fits(image_bytes);
        if image_bytes == 0 || entry.positions() == 0 || (!fits_memory && !fits_disk) {
            self.counts.declined = self.counts.declined.saturating_add(1);
            return Demotion::Decline;
        }
        if let Some(held) = self.by_key.get(&entry.key).copied() {
            // The tiers keep these very tokens of this scope already: nothing is read again.
            self.touch(held);
            self.counts.kept = self.counts.kept.saturating_add(1);
            return Demotion::Decline;
        }
        // Kept in memory where memory may hold it, read whole; otherwise to the disk in windows, never whole.
        if fits_memory {
            return Demotion::Whole;
        }
        if self.in_flight >= SPILLS_IN_FLIGHT {
            self.counts.declined = self.counts.declined.saturating_add(1);
            return Demotion::Decline;
        }
        let Some(number) = self.insert_seat_entry(entry, image_bytes, None) else {
            return Demotion::Decline;
        };
        self.stream_to_disk(number, image_bytes)
    }

    fn demote_seat(&mut self, entry: TierEntry, image: Vec<u8>) -> bool {
        self.demote_seat_shared(entry, Arc::new(TierBytes::heap(image)))
    }

    fn demote_seat_shared(&mut self, entry: TierEntry, image: Arc<TierBytes>) -> bool {
        self.drain();
        let bytes = image.len() as u64;
        if bytes == 0 || bytes > self.memory_budget {
            self.counts.declined = self.counts.declined.saturating_add(1);
            return false;
        }
        let Some(number) = self.insert_seat_entry(&entry, bytes, Some(image)) else {
            return false;
        };
        // The least recently used images go down to the disk, or out, to keep memory in its budget.
        self.make_memory_room();
        self.entries.contains_key(&number)
    }

    fn seat_entry(&mut self, key: &BlockKey) -> Option<u64> {
        self.drain();
        let number = self.by_key.get(key).copied()?;
        self.entries
            .get(&number)
            .is_some_and(|held| held.seat)
            .then_some(number)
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
        let hit = self.index.longest_ending(&(scope, root), tokens, most)?;
        let positions = hit.blocks * SHARED_BLOCK_TOKENS;
        if positions < chunk || !positions.is_multiple_of(chunk) {
            return None;
        }
        Some(TierHit {
            entry: hit.handle,
            positions,
            place: self.place_of(hit.handle)?,
        })
    }

    fn fetch(&mut self, entry: u64) -> TierFetch {
        self.drain();
        let Some(held) = self.entries.get_mut(&entry) else {
            return TierFetch::Gone;
        };
        if let Some(image) = &held.memory {
            // **a heap image is copied into the lent chunks off the loop** (AMD's rerun of 2026-11-17), so its import is a
            // move: the asker waits for the copy as for a read
            if !image.in_regions_held() && held.loading.is_some() {
                return TierFetch::Pending;
            }
            if !image.in_regions_held()
                && !self.no_restage.contains(&entry)
                && let Some(chunks) = self.lent.take()
            {
                let image = Arc::clone(image);
                let answer = self.restaged.0.clone();
                let spawned = std::thread::Builder::new()
                    .name("tenta-tier-restage".to_owned())
                    .spawn(move || {
                        let _sent = answer.send((entry, restage_into(&image, chunks)));
                    });
                if spawned.is_ok() {
                    held.loading = Some(Instant::now());
                    held.awaited = Some(Instant::now());
                    self.read(entry);
                    return TierFetch::Pending;
                }
                self.no_restage.insert(entry);
            }
            let image = Arc::clone(image);
            // **pinned for the asker** (AMD's lost-session cell of 2026-11-17): a request that asked may yet wait (for room,
            // an import's room) and ask again, so the copy stays until its import lands (`import_landed`) or nobody asked
            // for it for `PREFETCH_PATIENCE`; giving it up here had dropped an image larger than the memory tier while its
            // request waited
            held.awaited = Some(Instant::now());
            self.counts.memory_hits = self.counts.memory_hits.saturating_add(1);
            self.read(entry);
            return TierFetch::Ready(image);
        }
        // **a slow read is never given up with its entry** (AMD's lost-session cell of 2026-11-17: a read timed out behind
        // the worker's other jobs gave the entry up, its file with it): it is still on its way, and the request asking for
        // it waits within its own deadline
        if held.loading.is_some() {
            return TierFetch::Pending;
        }
        let Some(sealed) = held.disk else {
            // An image streamed to the disk and not yet durable will be read back once it is: ask again.
            if held.spilling {
                return TierFetch::Pending;
            }
            return TierFetch::Gone;
        };
        let job = Job::Load {
            entry,
            scope: held.scope,
            positions: held.positions,
            key: held.key,
            name: held.name.clone(),
            sealed,
            into: self.lent.take(),
            asked: Instant::now(),
        };
        if self.worker.as_ref().is_some_and(|worker| worker.send(job)) {
            held.loading = Some(Instant::now());
            self.counts.disk_hits = self.counts.disk_hits.saturating_add(1);
            TierFetch::Pending
        } else {
            self.remove(entry);
            TierFetch::Gone
        }
    }

    fn import_landed(&mut self, entry: u64) {
        self.drain();
        if let Some(held) = self.entries.get_mut(&entry)
            && held.awaited.take().is_some()
        {
            self.make_memory_room();
        }
    }

    fn windowed_source(&mut self, entry: u64) -> Option<u64> {
        self.drain();
        let held = self.entries.get(&entry)?;
        if held.loading.is_some() || held.bytes == 0 {
            return None;
        }
        match &held.memory {
            // a heap copy in memory is copied window by window; one in registered chunks is imported whole as it is
            Some(image) => (!image.in_regions_held()).then_some(held.bytes),
            None => held.disk.map(|_| held.bytes),
        }
    }

    fn read_windows_into(
        &mut self,
        entry: u64,
        (from, window): (u64, u64),
        chunks: Vec<Vec<tenta_device::plugin::ffi::RegionWriter>>,
    ) -> bool {
        self.drain();
        if chunks.is_empty() || chunks.iter().any(Vec::is_empty) || window == 0 {
            return false;
        }
        let tick = self.tick;
        let Some(held) = self.entries.get_mut(&entry) else {
            return false;
        };
        if held.loading.is_some() {
            return false;
        }
        // each set the next window, the last cut to the image's end; every one inside the image and none being read
        let mut windows = Vec::with_capacity(chunks.len());
        let mut answers = Vec::with_capacity(chunks.len());
        let mut at = from;
        for into in chunks {
            if at >= held.bytes || self.windows.contains_key(&(entry, at)) {
                return false;
            }
            let length = window.min(held.bytes - at);
            let answer = Arc::new(WindowAnswer::new());
            windows.push(LentWindow {
                offset: at,
                length,
                into,
                asked: Instant::now(),
                awaited: Arc::downgrade(&answer),
            });
            answers.push((at, answer));
            at += length;
        }
        // **pinned for its taker**: an entry whose image comes back window by window is not given up meanwhile
        held.awaited = Some(Instant::now());
        held.used = tick;
        let (memory, disk) = (held.memory.clone(), held.disk);
        let file = ChainFile {
            entry,
            scope: held.scope,
            positions: held.positions,
            key: held.key,
            name: held.name.clone(),
            sealed: disk.unwrap_or((0, 0)),
        };
        let started = match &memory {
            // a heap copy is copied by one thread, window after window, each answered as it is copied
            Some(image) if !image.in_regions_held() => {
                let image = Arc::clone(image);
                let signal = self.window_copies.0.clone();
                std::thread::Builder::new()
                    .name("tenta-tier-window".to_owned())
                    .spawn(move || {
                        for lent in windows {
                            let copied = window_into(&image, (lent.offset, lent.length), lent.into);
                            answer_window(&lent.awaited, copied);
                            if signal.send(WindowRead).is_err() {
                                return;
                            }
                        }
                    })
                    .is_ok()
            }
            Some(_) => false,
            None if disk.is_some() => {
                let sent = self
                    .worker
                    .as_ref()
                    .is_some_and(|worker| worker.send(Job::ReadWindows { file, windows }));
                if sent && from == 0 {
                    self.counts.disk_hits = self.counts.disk_hits.saturating_add(1);
                }
                sent
            }
            None => false,
        };
        if started {
            for (offset, answer) in answers {
                self.windows.insert((entry, offset), answer);
            }
            self.read(entry);
        }
        started
    }

    fn window_read(&mut self, entry: u64, offset: u64) -> TierFetch {
        self.drain();
        let Some(awaited) = self.windows.get(&(entry, offset)) else {
            return TierFetch::Gone;
        };
        let Some(read) = awaited.get().cloned() else {
            return TierFetch::Pending;
        };
        self.windows.remove(&(entry, offset));
        match read {
            Some(image) => {
                self.counts.loaded = self.counts.loaded.saturating_add(u64::from(offset == 0));
                TierFetch::Ready(image)
            }
            None => {
                self.counts.load_failed = self.counts.load_failed.saturating_add(1);
                TierFetch::Gone
            }
        }
    }

    fn windows_done(&mut self, entry: u64) {
        self.drain();
        // every window of the entry goes: one still being read gives its chunks back as its read ends, and the reader's
        // chain gives back those lent to it and not read yet
        let (mut lent, mut failed) = (false, 0_u64);
        self.windows.retain(|(held, _), awaited| {
            let given_up = *held == entry;
            lent |= given_up;
            failed += u64::from(given_up && matches!(awaited.get(), Some(None)));
            !given_up
        });
        self.counts.load_failed = self.counts.load_failed.saturating_add(failed);
        if lent && let Some(worker) = &self.worker {
            let _sent = worker.send(Job::WindowsDone { entry });
        }
        if let Some(held) = self.entries.get_mut(&entry)
            && held.awaited.take().is_some()
        {
            self.make_memory_room();
        }
    }

    fn load_wanted(&mut self, entry: u64) -> Option<u64> {
        self.drain();
        let held = self.entries.get(&entry)?;
        // chunks are lent while a stream holds the worker too (its next window waits a boundary for the pool, never the
        // import of a waiting request for the loop)
        (held.memory.is_none() && held.loading.is_none() && held.disk.is_some())
            .then_some(held.bytes)
    }

    fn fetch_into(
        &mut self,
        entry: u64,
        chunks: Vec<tenta_device::plugin::ffi::RegionWriter>,
    ) -> TierFetch {
        // the next load the fetch starts reads into the chunks; a fetch that starts none gives them back unused
        self.lent = Some(chunks);
        let answer = self.fetch(entry);
        self.lent = None;
        answer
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
            // a heap image being copied into chunks answers on its own channel, not the worker's
            if self.restaging(entry) {
                match self.restaged.1.recv_timeout(left) {
                    Ok((copied, image)) => self.restaged_one(copied, image),
                    Err(_) => return TierFetch::Pending,
                }
                continue;
            }
            if !self.wait_one(left) {
                return TierFetch::Pending;
            }
        }
    }

    fn forget(&mut self, entry: u64) {
        self.remove(entry);
    }

    fn imported(&mut self, landed: bool, took: Duration) {
        let micros = u64::try_from(took.as_micros()).unwrap_or(u64::MAX);
        self.counts.import_micros = self.counts.import_micros.saturating_add(micros);
        if landed {
            self.counts.imported = self.counts.imported.saturating_add(1);
        } else {
            self.counts.import_missed = self.counts.import_missed.saturating_add(1);
        }
    }

    fn settle(&mut self) {
        self.drain();
    }

    fn quiesce(&mut self, patience: Duration) {
        self.quiesce_now(patience);
    }

    fn counts(&self) -> TierCounts {
        TierCounts {
            memory_bytes: self.memory_used(),
            disk_bytes: self.disk_used(),
            entries: self.entries.len() as u64,
            restored: self.restored.restored,
            restore_dropped: self.restored.dropped,
            restore_orphans: self.restored.orphans,
            restore_kept_unusable: self.restored.kept_unusable,
            ..self.counts
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]
mod tests {
    use super::*;
    use crate::prefix_cache::block_keys;

    fn scope(tenant: u64) -> PrefixScope {
        PrefixScope::Context { tenant, context: 1 }
    }

    fn entry(scope: PrefixScope, tokens: &[u32], snapshot: bool) -> TierEntry {
        let root = [scope_tag(scope) as u8; 32];
        TierEntry {
            key: *block_keys(&root, tokens).last().unwrap(),
            scope,
            root,
            tokens: tokens.to_vec(),
            snapshot,
        }
    }

    fn key(entry: &TierEntry) -> (PrefixScope, BlockKey) {
        (entry.scope, entry.root)
    }

    /// A fresh directory for one test, under the system's temporary directory.
    fn directory(name: &str) -> PathBuf {
        let path = std::env::temp_dir().join(format!(
            "tenta-prefix-tiers-{name}-{}-{}",
            std::process::id(),
            crate::prefix_seal::next_writer()
        ));
        let _ = std::fs::remove_dir_all(&path);
        path
    }

    fn image(seed: u8, bytes: usize) -> Vec<u8> {
        (0..bytes).map(|at| seed.wrapping_add(at as u8)).collect()
    }

    /// **An entry hits only at its own end, on the grid, below the prompt, in its own scope.**
    ///
    /// **Mutation.** Take `longest` (any holder's depth) instead of `longest_ending`, drop the
    /// `prompt - 1` cap, or drop the scope from the index key: a row moves.
    #[test]
    fn an_entry_hits_only_at_its_own_end_in_its_own_scope() {
        let mut tiers = HostTiers::open(TierBudgets::memory(1 << 20)).unwrap();
        let tokens: Vec<u32> = (0..2048).collect();
        let held = entry(scope(1), &tokens[..512], false);
        assert!(tiers.demote(held.clone(), image(1, 4096)));
        // A prompt past the entry's end hits it.
        let hit = tiers.lookup(key(&held), &tokens[..1000], 256).unwrap();
        assert_eq!((hit.positions, hit.place), (512, TierPlace::Memory));
        // A prompt ending inside it does not, and the whole prompt as its end is capped.
        assert_eq!(tiers.lookup(key(&held), &tokens[..400], 256), None);
        assert_eq!(tiers.lookup(key(&held), &tokens[..512], 256), None);
        assert!(tiers.lookup(key(&held), &tokens[..513], 256).is_some());
        // Off the grid of the asking prompt: shorter than its chunk, and a whole chunk or more that
        // is not a multiple of it.
        assert_eq!(tiers.lookup(key(&held), &tokens[..1000], 1024), None);
        let at_768 = entry(scope(1), &tokens[..768], false);
        assert!(tiers.demote(at_768.clone(), image(2, 4096)));
        assert_eq!(tiers.lookup(key(&at_768), &tokens[..1000], 512), None);
        assert_eq!(
            tiers
                .lookup(key(&at_768), &tokens[..1000], 256)
                .map(|hit| hit.positions),
            Some(768)
        );
        // Another scope never reaches it, even with the same tokens and root.
        let other = (scope(2), held.root);
        assert_eq!(tiers.lookup(other, &tokens[..1000], 256), None);
        // The image comes back as it went.
        assert_eq!(
            tiers.fetch(hit.entry),
            TierFetch::Ready(Arc::new(TierBytes::heap(image(1, 4096))))
        );
        assert_eq!(tiers.counts().memory_hits, 1);
    }

    /// **Memory keeps its budget, least recently used out first; an entry already held is kept,
    /// not copied twice; an image too large for every tier is declined.**
    ///
    /// **Mutation.** Evict the newest instead of the oldest (`max_by_key`), or skip the `by_key`
    /// test in `demote`: a row moves.
    #[test]
    fn memory_keeps_its_budget_least_recently_used_out_first() {
        let mut tiers = HostTiers::open(TierBudgets::memory(10_000)).unwrap();
        let first = entry(scope(1), &[1; 256], false);
        let second = entry(scope(1), &[2; 256], false);
        let third = entry(scope(1), &[3; 256], false);
        assert!(tiers.demote(first.clone(), image(1, 4000)));
        assert!(tiers.demote(second.clone(), image(2, 4000)));
        // `first` is used again, so `second` is the oldest when `third` arrives.
        assert!(tiers.holds(&first.key));
        assert!(tiers.demote(third.clone(), image(3, 4000)));
        let tokens = |value: u32| vec![value; 300];
        assert!(tiers.lookup(key(&first), &tokens(1), 256).is_some());
        assert_eq!(tiers.lookup(key(&second), &tokens(2), 256), None);
        assert!(tiers.lookup(key(&third), &tokens(3), 256).is_some());
        assert_eq!(tiers.counts().memory_bytes, 8000);
        assert_eq!(tiers.counts().memory_dropped, 1);
        // The same chain again is kept, not stored twice.
        assert!(tiers.demote(first.clone(), image(9, 4000)));
        assert_eq!((tiers.counts().kept, tiers.counts().entries), (1, 2));
        // Larger than memory, and no disk: declined, and no prefix as long is offered again
        // (critic M4), while a shorter one is.
        assert!(tiers.offered(256));
        assert!(!tiers.demote(entry(scope(1), &[4; 256], false), image(4, 20_000)));
        assert_eq!(tiers.counts().declined, 1);
        assert!(!tiers.offered(256) && !tiers.offered(512) && tiers.offered(240));
    }

    /// **Chunks are given by the images that live in chunks, least recently used first, and by no other** (the room an
    /// export on the loop asks of the tier): an older image in the heap stays, since dropping it frees no chunk; the
    /// image in a region goes and its region is free at once; asked again with no image in chunks, nothing goes.
    ///
    /// **Mutation.** Take the least recently used image whatever it lives in: the heap image is dropped.
    #[test]
    fn chunks_are_given_by_the_images_that_live_in_chunks() {
        use tenta_device::plugin::ffi::{RegionPart, TransferRegion};
        let mut tiers = HostTiers::open(TierBudgets::memory(20_000)).unwrap();
        let heap = entry(scope(1), &[1; 256], false);
        let chunked = entry(scope(1), &[2; 256], false);
        assert!(tiers.demote(heap.clone(), image(1, 4000)));
        let region = TransferRegion::zeroed(4096).expect("a region");
        let region = Arc::new(RegionPart::whole(region));
        let in_chunks =
            TierBytes::in_regions(vec![Arc::clone(&region)], 4000).expect("an image in it");
        assert!(tiers.demote_shared(chunked.clone(), Arc::new(in_chunks)));
        assert_eq!(Arc::strong_count(&region), 2);
        tiers.give_chunks(4096);
        assert_eq!(
            Arc::strong_count(&region),
            1,
            "the region is not free at once"
        );
        let tokens = |value: u32| vec![value; 300];
        assert!(tiers.lookup(key(&heap), &tokens(1), 256).is_some());
        assert_eq!(tiers.lookup(key(&chunked), &tokens(2), 256), None);
        assert_eq!(tiers.counts().memory_dropped, 1);
        tiers.give_chunks(u64::MAX);
        assert_eq!(tiers.counts().memory_dropped, 1);
        assert!(tiers.lookup(key(&heap), &tokens(1), 256).is_some());
    }

    /// **A prefix whose image no tier keeps is declined before it is exported** (the GB10's 16 GiB
    /// staging of a 262,144-position window beside a 4 GiB memory tier, 2026-11-13): told the image's
    /// bytes a position, the tiers offer only what fits the largest budget, so the backend never stages
    /// an image to have it declined; a disk widens what is offered; nothing told keeps learning from
    /// the first decline.
    ///
    /// **Mutation.** Skip the rule at open, or take the smaller budget for the larger: a row moves.
    #[test]
    fn a_prefix_no_tier_keeps_is_never_offered() {
        // 10,000 bytes of memory at 64 bytes a position: 156 positions fit, 157 do not
        let tiers = HostTiers::open(TierBudgets::memory(10_000).imaging_at(64)).unwrap();
        assert!(tiers.offered(144) && tiers.offered(156));
        assert!(!tiers.offered(157) && !tiers.offered(262_144));
        let path = directory("offered");
        let disk = HostTiers::open(
            TierBudgets::memory(10_000)
                .with_disk(path.clone(), 1 << 20)
                .imaging_at(64),
        )
        .unwrap();
        assert!(disk.offered(16_384) && !disk.offered(16_385));
        drop(disk);
        let _ = std::fs::remove_dir_all(&path);
        let untold = HostTiers::open(TierBudgets::memory(10_000)).unwrap();
        assert!(untold.offered(262_144));
    }

    /// **Past the memory budget an image falls to the disk, sealed, and a hit there reads it back
    /// into memory, byte for byte** — and the file on the disk is not the image in the clear.
    ///
    /// **Mutation.** Free the memory when the write is handed to the worker instead of when the file
    /// is durable, or answer `Ready` for an entry that is only on the disk: a row moves.
    #[test]
    fn an_image_falls_to_the_disk_sealed_and_comes_back_whole() {
        let path = directory("round-trip");
        let mut tiers =
            HostTiers::open(TierBudgets::memory(5000).with_disk(path.clone(), 1 << 20)).unwrap();
        let first = entry(scope(1), &[1; 256], true);
        let second = entry(scope(1), &[2; 256], true);
        let bytes = image(7, 4096);
        assert!(tiers.demote(first.clone(), bytes.clone()));
        assert!(tiers.demote(second.clone(), image(8, 4096)));
        // On its way to the disk the first image is still in memory: nothing has been drained
        // since its write was handed to the worker, so this does not depend on the worker's pace.
        assert_eq!(tiers.place_of(1), Some(TierPlace::Memory));
        tiers.quiesce_now(Duration::from_secs(10));
        let hit = tiers.lookup(key(&first), &[1; 300], 256).unwrap();
        assert_eq!(hit.place, TierPlace::Disk);
        assert_eq!(tiers.counts().spilled, 1);
        assert_eq!(tiers.counts().memory_bytes, 4096);
        // On the disk: one file, sealed (it does not contain the image).
        let files: Vec<_> = std::fs::read_dir(&path)
            .unwrap()
            .flatten()
            .filter(|file| file.file_name().to_string_lossy().starts_with("prefix-"))
            .collect();
        assert_eq!(files.len(), 1);
        let body = std::fs::read(files[0].path()).unwrap();
        assert!(!body.windows(64).any(|window| window == &bytes[..64]));
        // A disk hit is a prefetch; it lands in memory whole.
        assert_eq!(tiers.fetch(hit.entry), TierFetch::Pending);
        assert_eq!(
            tiers.wait(hit.entry, Duration::from_secs(10)),
            TierFetch::Ready(Arc::new(TierBytes::heap(bytes)))
        );
        assert_eq!((tiers.counts().disk_hits, tiers.counts().loaded), (1, 1));
        drop(tiers);
        let _ = std::fs::remove_dir_all(&path);
    }

    /// **What a read back from the disk costs, part by part** (a measurement, not a gate: `cargo test --release -p
    /// tenta-serving --lib --features fixture -- --ignored disk_read_back_costs --nocapture`): a 2 GiB image sealed to the
    /// disk tier, then read back whole through the tier (the file read and every window unsealed), the file read alone,
    /// and the unsealing alone over the file's bytes in memory. Every figure is with the file in the page cache after the
    /// first read, so the disk's own rate is not in them.
    #[test]
    #[ignore = "a measurement"]
    fn disk_read_back_costs() {
        // **on the workspace's own disk, never the system's temporary directory** (AMD's note of 2026-11-17: `/tmp` is a
        // tmpfs on many Linux machines, so the bench measured memory), and the line says which medium it ran on
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/tenta-disk-read-back-costs")
            .join(format!("{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("the bench's directory");
        eprintln!(
            "disk_read_back_costs directory={} medium={}",
            path.display(),
            medium_of(&path)
        );
        let mut tiers =
            HostTiers::open(TierBudgets::memory(0).with_disk(path.clone(), 1 << 34)).unwrap();
        let bytes = image(7, 2 << 30);
        let held = entry(scope(1), &[1; 256], true);
        assert!(tiers.demote(held.clone(), bytes.clone()));
        tiers.quiesce_now(Duration::from_secs(300));
        let file = std::fs::read_dir(&path)
            .unwrap()
            .flatten()
            .find(|file| file.file_name().to_string_lossy().starts_with("prefix-"))
            .expect("the sealed file")
            .path();
        let gib =
            |bytes: usize, took: Duration| bytes as f64 / took.as_secs_f64() / f64::from(1 << 30);
        for round in 0..3 {
            let hit = tiers.lookup(key(&held), &[1; 300], 256).unwrap();
            let started = Instant::now();
            let _ = tiers.fetch(hit.entry);
            let TierFetch::Ready(back) = tiers.wait(hit.entry, Duration::from_secs(300)) else {
                panic!("the read back");
            };
            let whole = started.elapsed();
            assert_eq!(back.len(), bytes.len());
            drop(back);
            // drop the memory copy so the next round reads the disk again
            tiers.spill_idle(Instant::now() + Duration::from_secs(3600), Duration::ZERO);
            if let Some(entry) = tiers.entries.get_mut(&hit.entry) {
                entry.memory = None;
            }
            let started = Instant::now();
            let raw = std::fs::read(&file).unwrap();
            let read = started.elapsed();
            eprintln!(
                "round {round}: whole {:.2} GiB/s ({:.0} ms), file read alone {:.2} GiB/s ({:.0} ms), image {} bytes, file {} bytes",
                gib(bytes.len(), whole),
                whole.as_secs_f64() * 1e3,
                gib(raw.len(), read),
                read.as_secs_f64() * 1e3,
                bytes.len(),
                raw.len()
            );
        }
        drop(tiers);
        let _ = std::fs::remove_dir_all(&path);
    }

    /// **The file system `path` lives on** (its type and device, from the longest mount point above it), for a
    /// measurement's line: `unknown` off Linux.
    fn medium_of(path: &std::path::Path) -> String {
        let Ok(canonical) = std::fs::canonicalize(path) else {
            return "unknown".to_owned();
        };
        let Ok(mounts) = std::fs::read_to_string("/proc/self/mounts") else {
            return "unknown".to_owned();
        };
        mounts
            .lines()
            .filter_map(|line| {
                let mut fields = line.split_whitespace();
                let device = fields.next()?;
                let point = fields.next()?;
                let kind = fields.next()?;
                canonical
                    .starts_with(point)
                    .then(|| (point.len(), format!("{kind}:{device}")))
            })
            .max_by_key(|(length, _)| *length)
            .map_or_else(|| "unknown".to_owned(), |(_, medium)| medium)
    }

    /// **An image the disk could take is kept while the disk takes every image it may** (AMD's rerun of 2026-11-17: a 32K
    /// context was dropped from memory while two other images were being written): with two streams open, memory past its
    /// budget holds both images (nothing dropped), keeping one more whole is refused for now though the tier would keep
    /// it, and once the streams land the oldest image goes to the disk and every entry stands.
    ///
    /// **Mutation.** Drop the oldest image while the disk takes every image it may: `memory_dropped` is 1 and an entry
    /// is gone.
    #[test]
    fn an_image_the_disk_could_take_is_kept_while_the_disk_is_busy() {
        let path = directory("held-back");
        let mut tiers =
            HostTiers::open(TierBudgets::memory(5000).with_disk(path.clone(), 1 << 30)).unwrap();
        let streaming = [
            entry(scope(2), &[5; 256], true),
            entry(scope(2), &[6; 256], true),
        ];
        let mut sinks: Vec<_> = streaming
            .iter()
            .map(|held| {
                tiers
                    .begin_chunk_demotion(held, 8192)
                    .expect("an image past memory streams to the disk")
            })
            .collect();
        assert!(tiers.disk_busy());
        let first = entry(scope(1), &[1; 256], true);
        let second = entry(scope(1), &[2; 256], true);
        assert!(tiers.demote(first.clone(), image(1, 4096)));
        assert!(tiers.demote(second.clone(), image(2, 4096)));
        assert_eq!(tiers.counts().memory_dropped, 0);
        assert!(tiers.counts().held_back >= 1);
        for (held, tokens) in [(&first, [1; 300]), (&second, [2; 300])] {
            let hit = tiers.lookup(key(held), &tokens, 256).expect("kept");
            assert_eq!(hit.place, TierPlace::Memory);
        }
        let third = entry(scope(1), &[3; 256], true);
        assert!(!tiers.keeps_whole(&third, 4096));
        assert!(tiers.would_keep(&third, 4096));
        for sink in &mut sinks {
            assert!(sink.push(Arc::new(TierBytes::heap(image(9, 8192)))));
        }
        for sink in sinks {
            assert!(sink.finish());
        }
        tiers.quiesce_now(Duration::from_secs(30));
        assert!(!tiers.disk_busy());
        assert_eq!(tiers.counts().memory_dropped, 0);
        assert_eq!(tiers.counts().spilled, 3);
        let hit = tiers.lookup(key(&first), &[1; 300], 256).expect("kept");
        assert_eq!(hit.place, TierPlace::Disk);
        assert!(tiers.lookup(key(&second), &[2; 300], 256).is_some());
        drop(tiers);
        let _ = std::fs::remove_dir_all(&path);
    }

    /// **A tier with a disk has a move pool reserve a stream's chunks whatever its memory budget** (AMD's rerun of
    /// 2026-11-17: under a memory tier of nothing a disk stream could take no chunk, and the prefixes were dropped):
    /// with a disk the room is the memory budget and the disk's staging chunks past it (a full memory tier leaves a stream its
    /// windows and a read its own), and
    /// with no disk the budget.
    ///
    /// **Mutation.** Answer the memory budget alone: a disk-only tier's room is zero.
    #[test]
    fn a_disk_tier_always_has_room_for_a_stream() {
        let chunk = crate::tier_moves::MOVE_CHUNK_BYTES;
        let path = directory("move-room");
        let disk_only =
            HostTiers::open(TierBudgets::memory(0).with_disk(path.clone(), 1 << 30)).unwrap();
        assert_eq!(
            disk_only.move_room(),
            crate::tier_moves::DISK_STAGING_CHUNKS * chunk
        );
        drop(disk_only);
        let large =
            HostTiers::open(TierBudgets::memory(8 * chunk).with_disk(path.clone(), 1 << 30))
                .unwrap();
        assert_eq!(
            large.move_room(),
            (8 + crate::tier_moves::DISK_STAGING_CHUNKS) * chunk
        );
        drop(large);
        let _ = std::fs::remove_dir_all(&path);
        let memory_only = HostTiers::open(TierBudgets::memory(1 << 20)).unwrap();
        assert_eq!(memory_only.move_room(), 1 << 20);
    }

    /// **A heap image is copied into lent chunks off the loop and comes back in them** (AMD's rerun of 2026-11-17: a heap
    /// image's import ran on the loop and stalled the other client 1.9 s): the tier asks for chunks for a heap image, the
    /// fetch into them is a wait, and the image then answers from the chunks byte for byte, asked for no copy again.
    ///
    /// **Mutation.** Answer the heap image at once though chunks were lent: the fetch is not a wait and the image is not
    /// in the chunks.
    #[test]
    fn a_heap_image_is_copied_into_lent_chunks_off_the_loop() {
        use tenta_device::plugin::ffi::{RegionWriter, TransferRegion};
        let mut tiers = HostTiers::open(TierBudgets::memory(1 << 20)).unwrap();
        let held = entry(scope(1), &[1; 256], false);
        let bytes = image(3, 10_000);
        assert!(tiers.demote(held.clone(), bytes.clone()));
        let hit = tiers.lookup(key(&held), &[1; 300], 256).expect("kept");
        assert_eq!(tiers.restage_wanted(hit.entry), Some(10_000));
        let writers: Vec<RegionWriter> = (0..3)
            .map(|_| {
                let mut region = Arc::new(TransferRegion::zeroed(4096).expect("a chunk"));
                RegionWriter::lend(&mut region).expect("a fresh chunk is lent")
            })
            .collect();
        assert_eq!(tiers.fetch_into(hit.entry, writers), TierFetch::Pending);
        let TierFetch::Ready(back) = tiers.wait(hit.entry, Duration::from_secs(10)) else {
            panic!("the copy lands");
        };
        assert!(back.in_regions_held());
        assert!(back.to_vec() == bytes);
        assert_eq!(tiers.counts().restaged, 1);
        assert_eq!(tiers.restage_wanted(hit.entry), None);
    }

    /// **A file on the disk is read back window by window, each window authenticated alone** (ABI 60, an import in
    /// windows): an image of two segments and a part, sealed to the disk, is read as two windows into lent chunks (two
    /// segments from offset zero, then the rest from the second segment's end), and the two windows laid side by side are
    /// the image; a window off the segment grid is no read, and a window nobody waits for is given back
    /// (`windows_done`).
    ///
    /// **Mutation.** Leave the stream at segment zero (no `skip_to`), or check for bytes past the end on a window short of
    /// it: the second window, or the first, is a miss.
    #[test]
    fn a_file_on_the_disk_is_read_back_window_by_window() {
        use crate::prefix_seal::SEGMENT_BYTES;
        use tenta_device::plugin::ffi::{RegionWriter, TransferRegion};
        let path = directory("windows");
        let mut tiers =
            HostTiers::open(TierBudgets::memory(0).with_disk(path.clone(), 1 << 30)).unwrap();
        let held = entry(scope(1), &[1; 256], true);
        let bytes = image(5, 2 * SEGMENT_BYTES + 1_234);
        assert!(tiers.demote(held.clone(), bytes.clone()));
        tiers.quiesce_now(Duration::from_secs(30));
        let hit = tiers.lookup(key(&held), &[1; 300], 256).unwrap();
        assert_eq!(hit.place, TierPlace::Disk);
        assert_eq!(tiers.windowed_source(hit.entry), Some(bytes.len() as u64));
        let chunks = |count: usize| -> Vec<RegionWriter> {
            (0..count)
                .map(|_| {
                    let mut region =
                        Arc::new(TransferRegion::zeroed(SEGMENT_BYTES as u64).expect("a chunk"));
                    RegionWriter::lend(&mut region).expect("a fresh chunk is lent")
                })
                .collect()
        };
        let read = |tiers: &mut HostTiers, offset: u64| {
            let deadline = Instant::now() + Duration::from_secs(30);
            loop {
                match tiers.window_read(hit.entry, offset) {
                    TierFetch::Pending if Instant::now() < deadline => {
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    answered => return answered,
                }
            }
        };
        let first = 2 * SEGMENT_BYTES as u64;
        assert!(tiers.read_windows_into(hit.entry, (0, first), vec![chunks(2)]));
        let TierFetch::Ready(head) = read(&mut tiers, 0) else {
            panic!("the first window");
        };
        assert!(tiers.read_windows_into(hit.entry, (first, first), vec![chunks(1)]));
        let TierFetch::Ready(tail) = read(&mut tiers, first) else {
            panic!("the second window");
        };
        assert!(head.in_regions_held() && tail.in_regions_held());
        let mut back = head.to_vec();
        back.extend_from_slice(&tail.to_vec());
        assert!(back == bytes, "the windows are not the image");
        // off the segment grid: the worker reads nothing
        assert!(tiers.read_windows_into(hit.entry, (100, 4096), vec![chunks(1)]));
        assert_eq!(read(&mut tiers, 100), TierFetch::Gone);
        // a window nobody waits for any more
        assert!(tiers.read_windows_into(hit.entry, (0, first), vec![chunks(2)]));
        tiers.windows_done(hit.entry);
        assert_eq!(tiers.window_read(hit.entry, 0), TierFetch::Gone);
        drop(tiers);
        let _ = std::fs::remove_dir_all(&path);
    }

    /// **A chain's windows lent ahead are read back to back, with no ask of the host between them** (AMD's 226K disk restore
    /// of 2026-11-18: windows read only as the host asked, once a turn of the other client's decode, came 103 ms apart
    /// against 53 ms of disk): an image of three segments and a part, sealed to the disk, lent four one-segment windows in
    /// one call, has its last window land with the host asking nothing but that window, and every window is then there,
    /// the four the image in order; a chain given up gives back what it was lent and not read.
    ///
    /// **Mutation.** Read only the first window a lend names (the reader dropping the rest, so each next one waits for an
    /// ask of its own): the last window never lands and this times out.
    #[test]
    fn a_chains_windows_are_read_back_to_back_without_the_host() {
        use crate::prefix_seal::SEGMENT_BYTES;
        use tenta_device::plugin::ffi::{RegionWriter, TransferRegion};
        let path = directory("windows-back-to-back");
        let mut tiers =
            HostTiers::open(TierBudgets::memory(0).with_disk(path.clone(), 1 << 30)).unwrap();
        let held = entry(scope(1), &[1; 256], true);
        let bytes = image(7, 3 * SEGMENT_BYTES + 777);
        assert!(tiers.demote(held.clone(), bytes.clone()));
        tiers.quiesce_now(Duration::from_secs(30));
        let hit = tiers.lookup(key(&held), &[1; 300], 256).unwrap();
        let lend = || -> Vec<RegionWriter> {
            let mut region =
                Arc::new(TransferRegion::zeroed(SEGMENT_BYTES as u64).expect("a chunk"));
            vec![RegionWriter::lend(&mut region).expect("a fresh chunk is lent")]
        };
        let window = SEGMENT_BYTES as u64;
        assert!(tiers.read_windows_into(hit.entry, (0, window), (0..4).map(|_| lend()).collect()));
        let last = 3 * window;
        let deadline = Instant::now() + Duration::from_secs(30);
        let tail = loop {
            match tiers.window_read(hit.entry, last) {
                TierFetch::Pending if Instant::now() < deadline => {
                    std::thread::sleep(Duration::from_millis(1));
                }
                TierFetch::Ready(tail) => break tail,
                other => panic!("the last window: {other:?}"),
            }
        };
        let mut back = Vec::new();
        for at in 0..3 {
            let TierFetch::Ready(head) = tiers.window_read(hit.entry, at * window) else {
                panic!("window {at} was not read ahead");
            };
            back.extend_from_slice(&head.to_vec());
        }
        back.extend_from_slice(&tail.to_vec());
        assert!(back == bytes, "the windows are not the image");
        // lent again and given up at once: what was not read comes back unread
        assert!(tiers.read_windows_into(hit.entry, (0, window), (0..4).map(|_| lend()).collect()));
        tiers.windows_done(hit.entry);
        assert_eq!(tiers.window_read(hit.entry, 0), TierFetch::Gone);
        drop(tiers);
        let _ = std::fs::remove_dir_all(&path);
    }

    /// **The signals of the window readers, held away from the tier**: nothing the tier is asked afterwards collects them, and
    /// a test says when a held one arrives.
    struct HeldSignals {
        copies: mpsc::Receiver<WindowRead>,
        done: Option<mpsc::Receiver<Done>>,
        to_tier: Option<mpsc::Sender<Done>>,
    }

    enum Signal {
        Copy(WindowRead),
        Read(Done),
    }

    impl HeldSignals {
        fn take(tiers: &mut HostTiers) -> Self {
            let (_, copies) = std::mem::replace(&mut tiers.window_copies, mpsc::channel());
            let (to_tier, done) = tiers
                .worker
                .as_mut()
                .map(|worker| {
                    let (to_tier, done) = mpsc::channel();
                    (to_tier, std::mem::replace(&mut worker.done, done))
                })
                .unzip();
            Self {
                copies,
                done,
                to_tier,
            }
        }

        /// The next signal, a disk's from its reader and a memory tier's from its copying thread.
        fn next(&self) -> Signal {
            let patience = Duration::from_secs(30);
            match &self.done {
                Some(done) => Signal::Read(done.recv_timeout(patience).expect("a window read")),
                None => Signal::Copy(self.copies.recv_timeout(patience).expect("a window copied")),
            }
        }

        /// Gives the tier a signal held since an earlier read.
        fn deliver(&self, tiers: &HostTiers, late: Signal) {
            match late {
                Signal::Copy(copy) => tiers.window_copies.0.send(copy).expect("the tier's"),
                Signal::Read(done) => {
                    let to_tier = self.to_tier.as_ref().expect("a tier with a disk");
                    to_tier.send(done).expect("the tier's");
                }
            }
        }
    }

    const WINDOW: usize = crate::prefix_seal::SEGMENT_BYTES;
    /// Regions no window of [`WINDOW`] bytes fits in: the second is shorter than the first, and neither holds a segment.
    const UNFIT: &[usize] = &[8192, 4096];

    /// A tier whose one image, of two segments and a part, is in the heap or on the disk alone.
    struct OneImage {
        tiers: HostTiers,
        entry: u64,
        bytes: Vec<u8>,
        path: Option<PathBuf>,
    }

    impl OneImage {
        fn open(place: TierPlace) -> Self {
            let path = (place == TierPlace::Disk).then(|| directory("window-ownership"));
            let budgets = match &path {
                Some(path) => TierBudgets::memory(0).with_disk(path.clone(), 1 << 30),
                None => TierBudgets::memory(1 << 30),
            };
            let mut tiers = HostTiers::open(budgets).unwrap();
            let held = entry(scope(1), &[1; 256], true);
            let bytes = image(5, 2 * WINDOW + 1_234);
            assert!(tiers.demote(held.clone(), bytes.clone()));
            tiers.quiesce_now(Duration::from_secs(30));
            let hit = tiers.lookup(key(&held), &[1; 300], 256).unwrap();
            assert_eq!(hit.place, place);
            Self {
                tiers,
                entry: hit.entry,
                bytes,
                path,
            }
        }

        /// Asks for the window of `length` bytes at the image's start, into `regions`.
        fn ask(&mut self, length: usize, regions: &mut Regions) {
            let window = (0, length as u64);
            assert!(self.tiers.read_windows_into(
                self.entry,
                window,
                vec![regions.lend().expect("free")]
            ));
        }

        /// That window once it is no longer awaited.
        fn answer(&mut self) -> TierFetch {
            let deadline = Instant::now() + Duration::from_secs(30);
            loop {
                match self.tiers.window_read(self.entry, 0) {
                    TierFetch::Pending if Instant::now() < deadline => {
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    answered => return answered,
                }
            }
        }

        fn close(self) {
            drop(self.tiers);
            if let Some(path) = self.path {
                let _ = std::fs::remove_dir_all(path);
            }
        }
    }

    /// Chunks as a move pool keeps them: each lent only while nothing else holds it.
    struct Regions(Vec<Arc<tenta_device::plugin::ffi::TransferRegion>>);

    impl Regions {
        fn of(lengths: &[usize]) -> Self {
            let region = |length: &usize| {
                let region = tenta_device::plugin::ffi::TransferRegion::zeroed(*length as u64);
                Arc::new(region.expect("a chunk"))
            };
            Self(lengths.iter().map(region).collect())
        }

        fn lend(&mut self) -> Option<Vec<tenta_device::plugin::ffi::RegionWriter>> {
            let lend = tenta_device::plugin::ffi::RegionWriter::lend;
            self.0.iter_mut().map(lend).collect()
        }

        /// Whether every chunk can be lent again within `patience`, the tier asked nothing meanwhile.
        fn come_back(&mut self, patience: Duration) -> bool {
            let deadline = Instant::now() + patience;
            while self.lend().is_none() {
                if Instant::now() >= deadline {
                    return false;
                }
                std::thread::sleep(Duration::from_millis(1));
            }
            true
        }
    }

    /// A window given up after it landed and one given up as it is read, its signal never collected.
    fn a_window_given_up_gives_its_chunk_back(place: TierPlace) {
        for landed in [true, false] {
            let mut one = OneImage::open(place);
            let mut chunk = Regions::of(&[WINDOW]);
            one.ask(WINDOW, &mut chunk);
            let signals = HeldSignals::take(&mut one.tiers);
            let signal = landed.then(|| signals.next());
            one.tiers.windows_done(one.entry);
            // the tier is asked nothing from here on; what was signalled before it was given up holds nothing already
            let patience = if landed { 0 } else { 5 };
            assert!(
                chunk.come_back(Duration::from_secs(patience)),
                "{place:?}, landed first {landed}: the chunk never came back"
            );
            drop(signal);
            one.close();
        }
    }

    /// **A window given up gives its chunk back as its copy ends, with no further call on the tier** (an idle server kept the
    /// chunk of a client that left between two windows).
    ///
    /// **Mutation.** Send the image with the signal, or signal before the reader lets the answer go: the chunk stays.
    #[test]
    fn a_heap_window_given_up_gives_its_chunk_back_with_no_further_call() {
        a_window_given_up_gives_its_chunk_back(TierPlace::Memory);
    }

    /// As [`a_heap_window_given_up_gives_its_chunk_back_with_no_further_call`], read from the disk by its reader.
    #[test]
    fn a_disk_window_given_up_gives_its_chunk_back_with_no_further_call() {
        a_window_given_up_gives_its_chunk_back(TierPlace::Disk);
    }

    /// A read given up and asked again at the same place, longer, with the first one's signal arriving during the second.
    fn a_late_signal_says_nothing_of_the_next_read(place: TierPlace) {
        for fails in [false, true] {
            let mut one = OneImage::open(place);
            let mut before = Regions::of(if fails { UNFIT } else { &[WINDOW] });
            one.ask(WINDOW, &mut before);
            let first = HeldSignals::take(&mut one.tiers);
            let late = first.next();
            one.tiers.windows_done(one.entry);
            let mut after = Regions::of(&[3 * WINDOW]);
            one.ask(one.bytes.len(), &mut after);
            let second = HeldSignals::take(&mut one.tiers);
            second.deliver(&one.tiers, late);
            let TierFetch::Ready(image) = one.answer() else {
                panic!("{place:?}, the first failed {fails}: the second read was not answered");
            };
            assert_eq!(
                image.len(),
                one.bytes.len(),
                "{place:?}: the first read's bytes"
            );
            assert!(image.to_vec() == one.bytes, "{place:?}: other bytes");
            assert_eq!(one.tiers.counts().load_failed, u64::from(fails));
            drop(image);
            let patience = Duration::from_secs(5);
            assert!(before.come_back(patience) && after.come_back(patience));
            one.close();
        }
    }

    /// **A read asked again at the same place has its own answer**, never the bytes or the failure of the one given up.
    ///
    /// **Mutation.** Keep the answer by entry and offset and take it from the signal: the short first window, or its
    /// failure, answers the second read.
    #[test]
    fn a_late_heap_signal_says_nothing_of_the_next_read() {
        a_late_signal_says_nothing_of_the_next_read(TierPlace::Memory);
    }

    /// As [`a_late_heap_signal_says_nothing_of_the_next_read`], read from the disk by its reader.
    #[test]
    fn a_late_disk_signal_says_nothing_of_the_next_read() {
        a_late_signal_says_nothing_of_the_next_read(TierPlace::Disk);
    }

    /// **A window read to its end is answered once and counted once, and its chunks come back**: with its bytes while they
    /// are held, at once where the read failed.
    ///
    /// **Mutation.** Count no failure, count it again as the chain ends, or keep the answer after it was taken.
    #[test]
    fn a_window_is_answered_once_and_its_chunks_come_back() {
        for place in [TierPlace::Memory, TierPlace::Disk] {
            for fails in [false, true] {
                let mut one = OneImage::open(place);
                let mut chunks = Regions::of(if fails { UNFIT } else { &[WINDOW] });
                one.ask(WINDOW, &mut chunks);
                match one.answer() {
                    TierFetch::Ready(image) if !fails => {
                        assert!(image.in_regions_held());
                        assert!(image.to_vec() == one.bytes[..WINDOW]);
                        assert!(chunks.lend().is_none(), "{place:?}: lent while it is read");
                    }
                    TierFetch::Gone if fails => {}
                    other => panic!("{place:?}, fails {fails}: {other:?}"),
                }
                assert!(chunks.come_back(Duration::from_secs(5)));
                assert_eq!(one.tiers.window_read(one.entry, 0), TierFetch::Gone);
                one.tiers.windows_done(one.entry);
                let counts = one.tiers.counts();
                assert_eq!(
                    (counts.loaded, counts.load_failed),
                    (u64::from(!fails), u64::from(fails)),
                    "{place:?}"
                );
                one.close();
            }
        }
    }

    /// **Two chains read one window each in turn** (a chain lent its windows ahead never holds the reader while another
    /// waits): chains of three and two windows, and a third lent later, read A0, B0, A1, B1, A2, C0; windows lent to a
    /// chain still reading join its queue; a chain ended reads nothing more.
    ///
    /// **Mutation.** Read a chain until nothing is left lent to it (`push_front` the chain back): A0, A1, A2 come first.
    #[test]
    fn two_chains_read_one_window_each_in_turn() {
        use tenta_device::plugin::ffi::{RegionWriter, TransferRegion};
        let file = |entry: u64| ChainFile {
            entry,
            scope: scope(1),
            positions: 256,
            key: [0; 32],
            name: format!("chain-{entry}"),
            sealed: (1, 1),
        };
        let lent = |offsets: &[u64]| -> Vec<LentWindow> {
            offsets
                .iter()
                .map(|offset| {
                    let mut region = Arc::new(TransferRegion::zeroed(4096).expect("a chunk"));
                    LentWindow {
                        offset: *offset,
                        length: 4096,
                        into: vec![RegionWriter::lend(&mut region).expect("a fresh chunk")],
                        asked: Instant::now(),
                        awaited: Weak::new(),
                    }
                })
                .collect()
        };
        let mut chains = ReadChains::default();
        assert!(!chains.waiting());
        chains.lend(file(1), lent(&[0, 10]));
        chains.lend(file(2), lent(&[0, 10]));
        chains.lend(file(1), lent(&[20]));
        let mut order = Vec::new();
        for _ in 0..4 {
            let (file, window) = chains.next_window().expect("a window");
            order.push((file.entry, window.offset));
        }
        chains.lend(file(3), lent(&[0]));
        while let Some((file, window)) = chains.next_window() {
            order.push((file.entry, window.offset));
        }
        assert_eq!(
            order,
            vec![(1, 0), (2, 0), (1, 10), (2, 10), (1, 20), (3, 0)]
        );
        chains.lend(file(4), lent(&[0, 10]));
        chains.end(4);
        assert!(!chains.waiting() && chains.next_window().is_none());
    }

    /// **A first turn's image takes a free place or one of its like, never one somebody came back for** (ADR-0052 amendment of
    /// 2026-12-26): in a tier of 30,000 bytes beside an image come back for, two first turns of 10,000 fill it; a third pushes
    /// the older of them out; once a request read one, only the other goes, and a place larger than what may go takes nothing.
    ///
    /// **Mutation.** Take the least recently used image whatever it is: the one come back for is dropped.
    #[test]
    fn a_first_turns_image_pushes_out_nothing_somebody_came_back_for() {
        let mut tiers = HostTiers::open(TierBudgets::memory(30_000)).unwrap();
        let entries: Vec<_> = (1..=4)
            .map(|value: u32| entry(scope(1), &[value; 256], false))
            .collect();
        let held = |tiers: &mut HostTiers| -> Vec<u32> {
            (1..=4_u32)
                .filter(|value| {
                    let entry = &entries[*value as usize - 1];
                    tiers.lookup(key(entry), &[*value; 300], 256).is_some()
                })
                .collect()
        };
        assert!(tiers.demote(entries[0].clone(), image(1, 10_000)));
        for value in [2_u8, 3] {
            assert!(tiers.place_for_a_first_turn(10_000));
            let entry = entries[usize::from(value) - 1].clone();
            assert!(tiers.demote(entry.clone(), image(value, 10_000)));
            tiers.kept_a_first_turn(&entry.key);
        }
        // the cache asks whether the images lie below, as at every boundary: nobody came back by that
        for entry in &entries[1..3] {
            assert!(tiers.holds(&entry.key));
        }
        assert_eq!(held(&mut tiers), vec![1, 2, 3]);
        assert!(!tiers.place_for_a_first_turn(20_001));
        assert_eq!(
            held(&mut tiers),
            vec![1, 2, 3],
            "room no place came of was made"
        );
        assert!(tiers.place_for_a_first_turn(10_000));
        assert_eq!(
            held(&mut tiers),
            vec![1, 3],
            "not the first turn used longest ago"
        );
        assert!(tiers.demote(entries[3].clone(), image(4, 10_000)));
        tiers.kept_a_first_turn(&entries[3].key);
        // somebody comes back for the third: only the fourth may go
        let hit = tiers
            .lookup(key(&entries[2]), &[3; 300], 256)
            .expect("kept");
        assert!(matches!(tiers.fetch(hit.entry), TierFetch::Ready(_)));
        assert!(!tiers.place_for_a_first_turn(10_001));
        assert!(tiers.place_for_a_first_turn(10_000));
        assert_eq!(held(&mut tiers), vec![1, 3]);
    }

    /// **Images that share a chunk give it back together, the chunk used longest ago first** (the same amendment): four
    /// images in two chunks, the older chunk's second image used last of all: a lend short of one chunk takes the other
    /// chunk's two images and no more, and one short of both takes all four.
    ///
    /// **Mutation.** Give the images used longest ago whatever chunk they lie in: three go for one chunk.
    #[test]
    fn a_shared_chunk_is_given_whole_and_the_one_used_longest_ago_first() {
        use tenta_device::plugin::ffi::{RegionPart, RegionWriter, TransferRegion};
        let mut tiers = HostTiers::open(TierBudgets::memory(1 << 20)).unwrap();
        let entries: Vec<_> = (1..=4)
            .map(|value: u32| entry(scope(1), &[value; 256], false))
            .collect();
        let mut chunks: Vec<Arc<TransferRegion>> = (0..2)
            .map(|_| Arc::new(TransferRegion::zeroed(8192).expect("a chunk")))
            .collect();
        for (at, entry) in entries.iter().enumerate() {
            let region = &chunks[at / 2];
            let part = RegionPart::shared_for_test(region, (at as u64 % 2) * 4096, 4096);
            let image = TierBytes::in_regions(vec![Arc::new(part)], 4000).expect("an image");
            assert!(tiers.demote_shared(entry.clone(), Arc::new(image)));
        }
        let hit = tiers
            .lookup(key(&entries[1]), &[2; 300], 256)
            .expect("kept");
        assert!(matches!(tiers.fetch(hit.entry), TierFetch::Ready(_)));
        tiers.import_landed(hit.entry);
        tiers.chunks_short(u64::MAX, 0, 8192);
        assert_eq!(tiers.counts().memory_dropped, 2);
        assert!(
            RegionWriter::lend(&mut chunks[1]).is_some(),
            "the chunk is held"
        );
        assert!(RegionWriter::lend(&mut chunks[0]).is_none());
        tiers.give_chunks(8192);
        assert_eq!(tiers.counts().memory_dropped, 4);
        assert!(RegionWriter::lend(&mut chunks[0]).is_some());
    }

    /// **An image no move takes for want of free chunks makes room, keeping a heap image that waits** (owner decision of
    /// 2026-11-18: the move pool is reserved at start, so a short restage or read waits for chunks the tier frees): the
    /// oldest heap image asked for chunks is kept, its own bytes needing no room, and a read of 12,000 bytes later short of
    /// chunks gives back the other image instead.
    ///
    /// **Mutation.** Leave the waiting image unpinned: the oldest image, the one waiting, is given back.
    #[test]
    fn an_image_short_of_chunks_makes_room_keeping_a_heap_image_that_waits() {
        let mut tiers = HostTiers::open(TierBudgets::memory(25_000)).unwrap();
        let waiting = entry(scope(1), &[1; 256], false);
        assert!(tiers.demote(waiting.clone(), image(3, 10_000)));
        let other = entry(scope(1), &[2; 256], false);
        assert!(tiers.demote(other.clone(), image(4, 10_000)));
        let hit = tiers.lookup(key(&waiting), &[1; 300], 256).expect("kept");
        assert_eq!(tiers.restage_wanted(hit.entry), Some(10_000));
        tiers.chunks_short(hit.entry, 12_000, 0);
        assert_eq!(
            tiers.counts().memory_dropped,
            0,
            "room past the image was made"
        );
        tiers.chunks_short(u64::MAX, 12_000, 0);
        assert!(tiers.lookup(key(&waiting), &[1; 300], 256).is_some());
        assert!(tiers.lookup(key(&other), &[2; 300], 256).is_none());
        tiers.cut_memory_budget(5_000);
        assert_eq!(tiers.budgets().0, 5_000);
    }

    /// **A read is served while a spill is being written** (AMD's 226K disk restore of 2026-11-18: 29 window reads waited
    /// 2.9 s for a 5.34 GB spill; and AMD's order of 2026-11-17: a read a request waits for never waits behind a background
    /// stream to the disk): with a spill of exported windows open on the writer and only part of it handed over (the writer
    /// blocked in it), a disk hit's whole read and a window read both land before the spill ends; the spill then completes
    /// and its image reads back too.
    ///
    /// **Mutation.** Send reads to the writer's channel (`Worker::send` routing every job to `jobs`): the reads wait for the
    /// spill and this times out.
    #[test]
    fn a_read_is_served_while_a_spill_is_being_written() {
        use crate::prefix_seal::SEGMENT_BYTES;
        use tenta_device::plugin::ffi::{RegionWriter, TransferRegion};
        let path = directory("read-beside-stream");
        let mut tiers =
            HostTiers::open(TierBudgets::memory(0).with_disk(path.clone(), 1 << 30)).unwrap();
        let bytes = image(5, 4096);
        let first = entry(scope(1), &[1; 256], true);
        assert!(tiers.demote(first.clone(), bytes.clone()));
        tiers.quiesce_now(Duration::from_secs(30));
        let hit = tiers.lookup(key(&first), &[1; 300], 256).unwrap();
        let other = entry(scope(1), &[2; 256], true);
        let mut sink = tiers.begin_chunk_demotion(&other, 8192).expect("a stream");
        assert!(sink.push(Arc::new(TierBytes::heap(vec![9; 4096]))));
        // a window read from the file, the spill open
        let mut region = Arc::new(TransferRegion::zeroed(SEGMENT_BYTES as u64).expect("a chunk"));
        let chunk = RegionWriter::lend(&mut region).expect("a fresh chunk is lent");
        assert!(tiers.read_windows_into(hit.entry, (0, bytes.len() as u64), vec![vec![chunk]]));
        let deadline = Instant::now() + Duration::from_secs(5);
        let window = loop {
            match tiers.window_read(hit.entry, 0) {
                TierFetch::Pending if Instant::now() < deadline => {
                    std::thread::sleep(Duration::from_millis(1));
                }
                TierFetch::Ready(window) => break window,
                other => panic!("the window read waited for the spill: {other:?}"),
            }
        };
        assert!(window.to_vec() == bytes);
        drop(window);
        tiers.windows_done(hit.entry);
        // and the whole image, the spill still open
        assert_eq!(tiers.fetch(hit.entry), TierFetch::Pending);
        let TierFetch::Ready(back) = tiers.wait(hit.entry, Duration::from_secs(5)) else {
            panic!("the read waited for the spill");
        };
        assert!(back.to_vec() == bytes);
        assert!(sink.push(Arc::new(TierBytes::heap(vec![9; 4096]))));
        assert!(sink.finish());
        tiers.quiesce_now(Duration::from_secs(30));
        assert_eq!(
            (tiers.counts().spilled, tiers.counts().spill_failed),
            (2, 0)
        );
        drop(tiers);
        let _ = std::fs::remove_dir_all(&path);
    }

    /// **A slow read is never given up with its entry** (AMD's lost-session cell of 2026-11-17: a read timed out behind the
    /// worker's other jobs gave the entry up, its file with it): a read whose wait passed `PREFETCH_PATIENCE` is still
    /// asked as pending or answered, never gone, nothing counted failed, and it lands.
    ///
    /// **Mutation.** Give a read past its patience up: the entry and its file go.
    #[test]
    fn a_slow_read_is_never_given_up_with_its_entry() {
        let path = directory("slow-read");
        let mut tiers =
            HostTiers::open(TierBudgets::memory(0).with_disk(path.clone(), 1 << 30)).unwrap();
        let bytes = image(3, 4096);
        let first = entry(scope(1), &[1; 256], true);
        assert!(tiers.demote(first.clone(), bytes.clone()));
        tiers.quiesce_now(Duration::from_secs(30));
        let hit = tiers.lookup(key(&first), &[1; 300], 256).unwrap();
        assert_eq!(tiers.fetch(hit.entry), TierFetch::Pending);
        if let Some(held) = tiers.entries.get_mut(&hit.entry) {
            held.loading = Some(Instant::now() - PREFETCH_PATIENCE - Duration::from_secs(1));
        }
        assert_ne!(
            tiers.fetch(hit.entry),
            TierFetch::Gone,
            "a slow read was given up"
        );
        assert_eq!(tiers.counts().load_failed, 0);
        let TierFetch::Ready(back) = tiers.wait(hit.entry, Duration::from_secs(30)) else {
            panic!("the slow read never landed");
        };
        assert!(back.to_vec() == bytes);
        drop(tiers);
        let _ = std::fs::remove_dir_all(&path);
    }

    /// **An image given as windows a move pool exported is sealed on the disk and comes back whole** (ABI 55): windows
    /// of odd lengths, handed over as shared images, are cut into whole sealing windows (in place where they fall on the
    /// grid, gathered where they do not), and the file reads back byte for byte; each window is given back once sealed.
    ///
    /// **Mutation.** Seal each window as it comes without gathering a short one: the file is not the image's seal and
    /// the read fails.
    #[test]
    fn an_image_given_as_exported_windows_reaches_the_disk_and_comes_back_whole() {
        let path = directory("chunk-windows");
        let mut tiers =
            HostTiers::open(TierBudgets::memory(0).with_disk(path.clone(), 1 << 30)).unwrap();
        let bytes = image(7, 2 * SEAL_WINDOW_BYTES + 1_234_567);
        let held = entry(scope(1), &[1; 256], true);
        let mut sink = tiers
            .begin_chunk_demotion(&held, bytes.len() as u64)
            .expect("a disk-only tier takes the image as windows");
        let mut sent = Vec::new();
        for piece in bytes.chunks(SEAL_WINDOW_BYTES + 3) {
            let window = Arc::new(TierBytes::heap(piece.to_vec()));
            sent.push(Arc::downgrade(&window));
            assert!(sink.push(window));
        }
        assert!(sink.finish());
        tiers.quiesce_now(Duration::from_secs(30));
        assert_eq!(
            (tiers.counts().spilled, tiers.counts().spill_failed),
            (1, 0)
        );
        assert!(
            sent.iter().all(|window| window.upgrade().is_none()),
            "a window was kept past its seal"
        );
        let hit = tiers.lookup(key(&held), &[1; 300], 256).unwrap();
        assert_eq!(hit.place, TierPlace::Disk);
        assert_eq!(tiers.fetch(hit.entry), TierFetch::Pending);
        let TierFetch::Ready(back) = tiers.wait(hit.entry, Duration::from_secs(30)) else {
            panic!("a disk hit lands in memory");
        };
        assert!(back.to_vec() == bytes);
        drop(tiers);
        let _ = std::fs::remove_dir_all(&path);
    }

    /// **An image too large for memory is given to the disk in windows and is never held whole by the giver**: told the
    /// length first, taking the windows in odd pieces (they are cut into whole sealing windows), sealed into a file
    /// that is not the image in the clear, and read back byte for byte; an image given up half way leaves no entry
    /// and no file.
    ///
    /// **Mutation.** Seal a short window that is not the last, count the windows instead of the bytes, or leave an
    /// abandoned entry in the tier: a row moves.
    #[test]
    fn an_image_given_in_windows_reaches_the_disk_sealed_and_comes_back_whole() {
        let path = directory("windows");
        let mut tiers =
            HostTiers::open(TierBudgets::memory(0).with_disk(path.clone(), 1 << 30)).unwrap();
        // two whole sealing windows and a tail
        let bytes = image(5, 2 * SEAL_WINDOW_BYTES + 1_234_567);
        let held = entry(scope(1), &[1; 256], true);
        let Demotion::Stream(mut stream) = tiers.begin_demotion(&held, bytes.len() as u64) else {
            panic!("a disk-only tier takes the image in windows");
        };
        for piece in bytes.chunks(10_000_003) {
            assert!(stream.window(piece));
        }
        assert!(stream.finish());
        tiers.quiesce_now(Duration::from_secs(30));
        let hit = tiers.lookup(key(&held), &[1; 300], 256).unwrap();
        assert_eq!(hit.place, TierPlace::Disk);
        assert_eq!(
            (tiers.counts().spilled, tiers.counts().spill_failed),
            (1, 0)
        );
        let files: Vec<_> = std::fs::read_dir(&path)
            .unwrap()
            .flatten()
            .filter(|file| file.file_name().to_string_lossy().starts_with("prefix-"))
            .collect();
        assert_eq!(files.len(), 1);
        assert_eq!(
            files[0].metadata().unwrap().len(),
            sealed_bytes(bytes.len() as u64)
        );
        let body = std::fs::read(files[0].path()).unwrap();
        assert!(!body.windows(64).any(|window| window == &bytes[..64]));
        drop(body);
        assert_eq!(tiers.fetch(hit.entry), TierFetch::Pending);
        let TierFetch::Ready(back) = tiers.wait(hit.entry, Duration::from_secs(30)) else {
            panic!("a disk hit lands in memory");
        };
        assert!(back.to_vec() == bytes);
        drop(back);
        // Given up half way: nothing is kept.
        let other = entry(scope(1), &[2; 256], true);
        let Demotion::Stream(mut stream) = tiers.begin_demotion(&other, bytes.len() as u64) else {
            panic!("taken in windows");
        };
        assert!(stream.window(&bytes[..SEAL_WINDOW_BYTES + 5]));
        drop(stream);
        tiers.quiesce_now(Duration::from_secs(30));
        assert_eq!(tiers.lookup(key(&other), &[2; 300], 256), None);
        assert_eq!(tiers.counts().spill_failed, 1);
        let names: Vec<_> = std::fs::read_dir(&path)
            .unwrap()
            .flatten()
            .filter(|file| file.file_name().to_string_lossy().starts_with("prefix-"))
            .collect();
        assert_eq!(names.len(), 1);
        drop(tiers);
        let _ = std::fs::remove_dir_all(&path);
    }

    /// **A file that does not authenticate is a miss and the entry is forgotten**: another entry's
    /// intact body under this entry's name, or a flipped byte.
    ///
    /// **Mutation.** Skip `keys.open` and hand the body back as read: the first row answers the
    /// foreign bytes.
    #[test]
    fn a_foreign_or_tampered_file_is_a_miss_never_wrong_bytes() {
        let path = directory("tamper");
        let mut tiers =
            HostTiers::open(TierBudgets::memory(5000).with_disk(path.clone(), 1 << 20)).unwrap();
        let first = entry(scope(1), &[1; 256], false);
        let second = entry(scope(1), &[2; 256], false);
        let third = entry(scope(1), &[3; 256], false);
        let fourth = entry(scope(1), &[4; 256], false);
        for (held, seed) in [(&first, 1), (&second, 2), (&third, 3), (&fourth, 4)] {
            assert!(tiers.demote(held.clone(), image(seed, 4096)));
            tiers.quiesce_now(Duration::from_secs(10));
        }
        let mut names: Vec<_> = std::fs::read_dir(&path)
            .unwrap()
            .flatten()
            .map(|file| file.path())
            .filter(|file| {
                file.file_name()
                    .unwrap()
                    .to_string_lossy()
                    .starts_with("prefix-")
            })
            .collect();
        names.sort();
        assert_eq!(names.len(), 3, "the first three are on the disk");
        // The first entry's authentic body under the second's name.
        std::fs::copy(&names[0], &names[1]).unwrap();
        let hit = tiers.lookup(key(&second), &[2; 300], 256).unwrap();
        assert_eq!(
            tiers.wait(hit.entry, Duration::from_secs(10)),
            TierFetch::Gone
        );
        assert_eq!(tiers.lookup(key(&second), &[2; 300], 256), None);
        // One flipped byte of the third's body.
        let mut body = std::fs::read(&names[2]).unwrap();
        let middle = body.len() / 2;
        body[middle] ^= 1;
        std::fs::write(&names[2], &body).unwrap();
        let hit = tiers.lookup(key(&third), &[3; 300], 256).unwrap();
        assert_eq!(
            tiers.wait(hit.entry, Duration::from_secs(10)),
            TierFetch::Gone
        );
        // The untouched first still opens, whole.
        let hit = tiers.lookup(key(&first), &[1; 300], 256).unwrap();
        assert_eq!(
            tiers.wait(hit.entry, Duration::from_secs(10)),
            TierFetch::Ready(Arc::new(TierBytes::heap(image(1, 4096))))
        );
        assert_eq!(tiers.counts().load_failed, 2);
        drop(tiers);
        let _ = std::fs::remove_dir_all(&path);
    }

    /// **The disk keeps its budget: the least recently used file is erased (its key dropped) and
    /// its entry forgotten.**
    ///
    /// **Mutation.** Skip `make_disk_room` after a spill lands: the disk holds three files.
    #[test]
    fn the_disk_keeps_its_budget_and_erases_the_oldest() {
        let path = directory("disk-budget");
        let mut tiers =
            HostTiers::open(TierBudgets::memory(5000).with_disk(path.clone(), 9000)).unwrap();
        for value in 1..=4 {
            assert!(tiers.demote(
                entry(scope(1), &[value; 256], false),
                image(value as u8, 4096)
            ));
            tiers.quiesce_now(Duration::from_secs(10));
        }
        tiers.quiesce_now(Duration::from_secs(10));
        // Memory holds the fourth, the disk two files of at most 9,000 bytes: the first is gone.
        let counts = tiers.counts();
        assert_eq!(counts.memory_bytes, 4096);
        assert!(counts.disk_bytes <= 9000, "{counts:?}");
        assert_eq!(counts.entries, 3);
        assert_eq!(counts.disk_erased, 1);
        let first = entry(scope(1), &[1; 256], false);
        assert_eq!(tiers.lookup(key(&first), &[1; 300], 256), None);
        // Erasing runs on the worker: the file is gone once the worker drained its jobs.
        drop(tiers);
        assert!(
            std::fs::read_dir(&path)
                .unwrap()
                .flatten()
                .all(|file| !file.file_name().to_string_lossy().starts_with("prefix-")),
            "every file of this process is deleted when the tiers go"
        );
        let _ = std::fs::remove_dir_all(&path);
    }

    // ---- the persistent disk tier (ADR-0056) ---------------------------

    fn pins(model: u8) -> PinnedVersions {
        let hash = |seed: u8| {
            tenta_core_types::ContentHash::new(
                tenta_core_types::SchemaId::new("prefix-tiers-test", 1).unwrap(),
                [seed; 32],
            )
        };
        PinnedVersions::pin(hash(model), hash(2), hash(3), 8192)
    }

    /// A tier entry keyed as the runtime keys it: the root under `versions` and the scope.
    fn keyed_entry(versions: &PinnedVersions, scope: PrefixScope, tokens: &[u32]) -> TierEntry {
        let root = crate::prefix_cache::root_key(versions, scope);
        TierEntry {
            key: *block_keys(&root, tokens).last().unwrap(),
            scope,
            root,
            tokens: tokens.to_vec(),
            snapshot: true,
        }
    }

    /// A persistent tier's home: the cache directory and, outside it, the master key file.
    struct Home {
        root: PathBuf,
    }

    impl Home {
        fn new(name: &str) -> Self {
            Self {
                root: directory(&format!("persist-{name}")),
            }
        }
        fn cache(&self) -> PathBuf {
            self.root.join("cache")
        }
        fn key(&self) -> PathBuf {
            self.root.join("state/prefix-cache.key")
        }
        fn budgets(&self, memory: u64) -> TierBudgets {
            TierBudgets::memory(memory)
                .with_disk(self.cache(), 1 << 20)
                .persisting(Persistence {
                    key: crate::prefix_persist::MasterKeySource::Created(self.key()),
                    label: "default".to_owned(),
                    computation: [0x11; 32],
                })
        }
        fn model(&self) -> PathBuf {
            crate::prefix_persist::model_directory(&self.cache(), "default")
        }
        fn files(&self) -> Vec<PathBuf> {
            let mut files: Vec<PathBuf> = std::fs::read_dir(self.model())
                .unwrap()
                .flatten()
                .map(|file| file.path())
                .filter(|path| {
                    path.file_name()
                        .unwrap()
                        .to_string_lossy()
                        .starts_with("prefix-")
                })
                .collect();
            files.sort();
            files
        }
        fn sql(&self, statement: &str) {
            let connection =
                rusqlite::Connection::open(self.model().join(crate::prefix_persist::MANIFEST_NAME))
                    .unwrap();
            connection.execute_batch(statement).unwrap();
        }
    }

    impl Drop for Home {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.root);
        }
    }

    /// Writes `count` entries of `scope` through memory to the disk of a persistent tier opened
    /// under `versions` (memory holds none of them once settled), and answers their entries.
    fn persist(
        home: &Home,
        versions: &PinnedVersions,
        scope: PrefixScope,
        count: u32,
    ) -> Vec<TierEntry> {
        let mut tiers = HostTiers::open_for(home.budgets(1000), Some(versions)).unwrap();
        assert!(tiers.persistent());
        let held: Vec<TierEntry> = (1..=count)
            .map(|value| keyed_entry(versions, scope, &[value; 256]))
            .collect();
        for (seed, entry) in held.iter().enumerate() {
            assert!(tiers.demote(entry.clone(), image(seed as u8 + 1, 4096)));
            tiers.quiesce_now(Duration::from_secs(10));
        }
        assert_eq!(
            tiers.counts().spilled,
            u64::from(count),
            "{:?}",
            tiers.counts()
        );
        held
    }

    /// **What a persistent tier wrote comes back after a restart, from the disk, byte for byte**:
    /// every row restored, every file authenticated in full, a hit read back whole; the files are
    /// sealed and the manifest holds no entry key and no token in the clear.
    ///
    /// **Mutation.** Purge the directory at a persistent open (`SealedMedium::open`), or write no
    /// row after a spill: nothing is restored.
    #[test]
    fn a_persistent_tier_restores_what_it_wrote_and_reads_it_back_whole() {
        let home = Home::new("restore");
        let versions = pins(1);
        let scope = PrefixScope::Tenant { tenant: 4 };
        let held = persist(&home, &versions, scope, 2);
        assert_eq!(home.files().len(), 2, "both files outlive the process");
        let manifest =
            std::fs::read(home.model().join(crate::prefix_persist::MANIFEST_NAME)).unwrap();
        let tokens: Vec<u8> = [1u32; 64]
            .iter()
            .flat_map(|token| token.to_le_bytes())
            .collect();
        assert!(
            !manifest
                .windows(64)
                .any(|window| window == tokens.as_slice())
        );
        let mut tiers = HostTiers::open_for(home.budgets(1000), Some(&versions)).unwrap();
        assert_eq!(
            (tiers.restored().restored, tiers.restored().dropped),
            (2, 0)
        );
        tiers.quiesce_now(Duration::from_secs(10));
        assert_eq!(
            (tiers.counts().verified, tiers.counts().verify_failed),
            (2, 0)
        );
        for (seed, entry) in held.iter().enumerate() {
            let mut prompt = entry.tokens.clone();
            prompt.push(9);
            let hit = tiers.lookup(key(entry), &prompt, 256).unwrap();
            assert_eq!((hit.positions, hit.place), (256, TierPlace::Disk));
            assert_eq!(
                tiers.wait(hit.entry, Duration::from_secs(10)),
                TierFetch::Ready(Arc::new(TierBytes::heap(image(seed as u8 + 1, 4096))))
            );
        }
        // A new entry after the restart takes a number no restored one has.
        let third = keyed_entry(&versions, scope, &[3; 256]);
        assert!(tiers.demote(third, image(3, 4096)));
        tiers.quiesce_now(Duration::from_secs(10));
        drop(tiers);
        let tiers = HostTiers::open_for(home.budgets(1000), Some(&versions)).unwrap();
        assert_eq!(tiers.restored().restored, 3, "{:?}", tiers.restored());
    }

    /// **What host memory holds when a persistent tier stops gracefully is written down**: three
    /// images that never left memory (the budget is large) are on the disk after the drop, and a
    /// restart restores and reads all three back whole.
    ///
    /// **Mutation.** Skip `flush_memory` in `Drop`: nothing is restored.
    #[test]
    fn a_graceful_stop_writes_host_memory_down_to_the_persistent_disk() {
        let home = Home::new("flush");
        let versions = pins(1);
        let scope = PrefixScope::Tenant { tenant: 4 };
        let mut tiers = HostTiers::open_for(home.budgets(1 << 20), Some(&versions)).unwrap();
        let held: Vec<TierEntry> = (1..=3)
            .map(|value| keyed_entry(&versions, scope, &[value; 256]))
            .collect();
        for (seed, entry) in held.iter().enumerate() {
            assert!(tiers.demote(entry.clone(), image(seed as u8 + 1, 4096)));
        }
        tiers.quiesce_now(Duration::from_secs(10));
        assert_eq!(tiers.counts().spilled, 0, "all three are in memory only");
        drop(tiers);
        let mut tiers = HostTiers::open_for(home.budgets(1 << 20), Some(&versions)).unwrap();
        assert_eq!(
            (tiers.restored().restored, tiers.restored().dropped),
            (3, 0)
        );
        for (seed, entry) in held.iter().enumerate() {
            let mut prompt = entry.tokens.clone();
            prompt.push(9);
            let hit = tiers.lookup(key(entry), &prompt, 256).unwrap();
            assert_eq!(
                tiers.wait(hit.entry, Duration::from_secs(10)),
                TierFetch::Ready(Arc::new(TierBytes::heap(image(seed as u8 + 1, 4096))))
            );
        }
    }

    /// **A flush that is out of time gives up and leaves nothing half-written**: with no time at
    /// all it writes nothing, returns at once, and the files that exist are whole.
    #[test]
    fn a_flush_out_of_time_abandons_cleanly() {
        let home = Home::new("flush-late");
        let versions = pins(1);
        let scope = PrefixScope::Tenant { tenant: 4 };
        let mut tiers = HostTiers::open_for(home.budgets(1 << 20), Some(&versions)).unwrap();
        for value in 1..=4u32 {
            assert!(tiers.demote(
                keyed_entry(&versions, scope, &[value; 256]),
                image(value as u8, 4096)
            ));
        }
        let started = Instant::now();
        let _written = tiers.flush_memory(Duration::ZERO);
        assert!(started.elapsed() < Duration::from_secs(2));
        drop(tiers);
        let mut tiers = HostTiers::open_for(home.budgets(1 << 20), Some(&versions)).unwrap();
        tiers.quiesce_now(Duration::from_secs(10));
        assert_eq!(tiers.counts().verify_failed, 0, "{:?}", tiers.counts());
        assert_eq!(tiers.restored().dropped, 0);
    }

    /// **A job is never queued behind a restart's checks**: with a verification waiting first, the
    /// writer takes the job that arrives after it.
    #[test]
    fn a_job_runs_before_the_verifications_that_arrived_first() {
        let (jobs, inbox) = mpsc::channel::<Job>();
        let verify = |entry| Job::Verify {
            entry,
            scope: scope(1),
            positions: 256,
            key: [0; 32],
            name: String::new(),
            sealed: (1, 1),
        };
        jobs.send(verify(1)).unwrap();
        jobs.send(verify(2)).unwrap();
        jobs.send(Job::Erase {
            entry: 3,
            scope: scope(1),
            name: String::new(),
        })
        .unwrap();
        let mut waiting = std::collections::VecDeque::new();
        assert!(matches!(
            next_job(&inbox, &mut waiting),
            Some(Job::Erase { entry: 3, .. })
        ));
        assert!(matches!(
            next_job(&inbox, &mut waiting),
            Some(Job::Verify { entry: 1, .. })
        ));
    }

    /// **A restart under other pins drops every row and deletes its file** (another model, its
    /// configuration or window), and so does one under another master key; the ephemeral tier over
    /// the same cache directory never reads them.
    ///
    /// **Mutation.** Skip the pins test in `verify_row`: the other model restores the rows (their
    /// roots then miss, but the files stay).
    #[test]
    fn a_restart_under_other_pins_or_another_key_keeps_nothing() {
        let home = Home::new("pins");
        let scope = PrefixScope::Context {
            tenant: 1,
            context: 2,
        };
        persist(&home, &pins(1), scope, 2);
        let tiers = HostTiers::open_for(home.budgets(1000), Some(&pins(9))).unwrap();
        let restored = tiers.restored();
        assert_eq!(
            (restored.restored, restored.dropped, restored.dropped_pins),
            (0, 2, 2)
        );
        assert!(home.files().is_empty(), "a dropped row's file is deleted");
        drop(tiers);
        // The same pins, computed another way (another build, precision, prompt pass, override):
        // dropped too.
        persist(&home, &pins(1), scope, 1);
        let mut other = home.budgets(1000);
        if let Some(persist) = other.persist.as_mut() {
            persist.computation = [0x12; 32];
        }
        let tiers = HostTiers::open_for(other, Some(&pins(1))).unwrap();
        assert_eq!(
            (tiers.restored().restored, tiers.restored().dropped_pins),
            (0, 1)
        );
        drop(tiers);
        persist(&home, &pins(1), scope, 1);
        std::fs::write(home.key(), [0x77u8; 32]).unwrap();
        let tiers = HostTiers::open_for(home.budgets(1000), Some(&pins(1))).unwrap();
        assert!(tiers.restored().other_master && tiers.restored().restored == 0);
        assert!(home.files().is_empty());
    }

    /// **What one architecture wrote another does not get from the disk**, under one executable and one BF16 plan, while a
    /// restart on the first finds all of it.
    ///
    /// **Mutation.** Leave the architecture out of the pins: the other card restores the rows.
    #[test]
    fn a_restart_on_another_architecture_keeps_no_bf16_prompt() {
        let home = Home::new("architecture");
        let scope = PrefixScope::Tenant { tenant: 4 };
        let on = crate::composition::pins_of_one_bfloat_term;
        let (first, other) = (on(&pins(1), "sm86"), on(&pins(1), "sm89"));
        persist(&home, &first, scope, 2);
        let restored = |versions| {
            let tiers = HostTiers::open_for(home.budgets(1000), Some(versions)).unwrap();
            let restored = tiers.restored();
            (restored.restored, restored.dropped_pins)
        };
        assert_eq!(restored(&first), (2, 0));
        assert_eq!(restored(&other), (0, 2));
    }

    /// **A row or a file changed on the disk is dropped, never served**: a flipped byte of a file
    /// (found by the full authentication behind the start), a row whose positions or scope were
    /// rewritten (its wrapped key no longer opens), a row whose file went, and a file no row names
    /// (a write a kill interrupted before its row, or a staging name).
    ///
    /// **Mutation.** Skip the `Verify` jobs, or answer `intact` without opening the body: the
    /// flipped file is restored and stays.
    #[test]
    fn a_changed_row_or_file_is_dropped_and_a_stray_file_is_swept() {
        let home = Home::new("tamper");
        let versions = pins(1);
        let scope = PrefixScope::Tenant { tenant: 4 };
        let held = persist(&home, &versions, scope, 4);
        let files = home.files();
        assert_eq!(files.len(), 4);
        // File 0: one byte flipped. Row 1: positions rewritten. Row 2: scope rewritten. File 3 gone.
        let mut body = std::fs::read(&files[0]).unwrap();
        let middle = body.len() / 2;
        body[middle] ^= 1;
        std::fs::write(&files[0], &body).unwrap();
        let name = |index: usize| {
            files[index]
                .file_name()
                .unwrap()
                .to_string_lossy()
                .into_owned()
        };
        home.sql(&format!(
            "UPDATE entries SET positions = 512 WHERE file = '{}'",
            name(1)
        ));
        home.sql(&format!(
            "UPDATE entries SET scope_tenant = 5 WHERE file = '{}'",
            name(2)
        ));
        std::fs::remove_file(&files[3]).unwrap();
        // Strays: a file no row names, and a staging leftover.
        std::fs::write(
            home.model()
                .join("prefix-00000000000000aa-00000000000000bb"),
            b"x",
        )
        .unwrap();
        std::fs::write(
            home.model()
                .join("prefix-00000000000000aa-00000000000000cc.publishing"),
            b"y",
        )
        .unwrap();
        let mut tiers = HostTiers::open_for(home.budgets(1000), Some(&versions)).unwrap();
        let restored = tiers.restored();
        assert_eq!(
            (restored.restored, restored.dropped, restored.orphans),
            (1, 3, 2),
            "{restored:?}"
        );
        tiers.quiesce_now(Duration::from_secs(10));
        assert_eq!(tiers.counts().verify_failed, 1);
        for entry in &held {
            let mut prompt = entry.tokens.clone();
            prompt.push(9);
            assert_eq!(tiers.lookup(key(entry), &prompt, 256), None);
        }
        drop(tiers);
        assert!(
            home.files().is_empty(),
            "every changed entry's file is gone"
        );
    }

    /// **A persisted entry is reached only from its own scope**, after a restart as before it.
    #[test]
    fn a_restored_entry_is_reached_only_from_its_own_scope() {
        let home = Home::new("scope");
        let versions = pins(1);
        let mine = PrefixScope::Context {
            tenant: 1,
            context: 1,
        };
        let held = persist(&home, &versions, mine, 1);
        let mut tiers = HostTiers::open_for(home.budgets(1000), Some(&versions)).unwrap();
        let mut prompt = held[0].tokens.clone();
        prompt.push(9);
        assert!(tiers.lookup(key(&held[0]), &prompt, 256).is_some());
        for other in [
            PrefixScope::Context {
                tenant: 1,
                context: 2,
            },
            PrefixScope::Context {
                tenant: 2,
                context: 1,
            },
            PrefixScope::Tenant { tenant: 1 },
            PrefixScope::All,
        ] {
            let asked = (other, crate::prefix_cache::root_key(&versions, other));
            assert_eq!(tiers.lookup(asked, &prompt, 256), None, "{other:?}");
            // Its root under the stored scope is not reachable either: the index is scope-first.
            assert_eq!(tiers.lookup((other, held[0].root), &prompt, 256), None);
        }
    }

    /// **A killed process's manifest recovers**: rows committed before the kill come back, with
    /// the process gone without closing anything (the tiers are leaked, not dropped).
    ///
    /// **Mutation.** Commit the row before the file is durable and kill between: covered by the
    /// sweep row of the test above; here, `synchronous = OFF` loses nothing in-process, so this
    /// reads the WAL's recovery and the row-after-file order.
    #[test]
    fn a_manifest_left_open_by_a_kill_recovers_its_committed_rows() {
        let home = Home::new("kill");
        let versions = pins(1);
        let scope = PrefixScope::All;
        let mut tiers = HostTiers::open_for(home.budgets(1000), Some(&versions)).unwrap();
        for value in 1..=3u32 {
            assert!(tiers.demote(
                keyed_entry(&versions, scope, &[value; 256]),
                image(value as u8, 4096)
            ));
            tiers.quiesce_now(Duration::from_secs(10));
        }
        // As a kill -9 would: nothing is dropped, no touch is sent, the WAL is not checkpointed.
        std::mem::forget(tiers);
        let tiers = HostTiers::open_for(home.budgets(1000), Some(&versions));
        // The directory is still locked by the leaked tiers of this process: a second open in the
        // same process is refused by name, as another process's would be.
        assert!(tiers.is_err());
        // A copy of the directory as the kill left it (the lock is the leaked process's).
        let copy = home.root.join("copy");
        std::fs::create_dir_all(copy.join("cache")).unwrap();
        let from = home.model();
        let to = crate::prefix_persist::model_directory(&copy.join("cache"), "default");
        std::fs::create_dir_all(&to).unwrap();
        for file in std::fs::read_dir(&from).unwrap().flatten() {
            if file.file_name() != *crate::prefix_seal::PREFIX_LOCK_NAME {
                std::fs::copy(file.path(), to.join(file.file_name())).unwrap();
            }
        }
        let budgets = TierBudgets::memory(1000)
            .with_disk(copy.join("cache"), 1 << 20)
            .persisting(Persistence {
                key: crate::prefix_persist::MasterKeySource::Supplied(home.key()),
                label: "default".to_owned(),
                computation: [0x11; 32],
            });
        let mut tiers = HostTiers::open_for(budgets, Some(&versions)).unwrap();
        assert_eq!(tiers.restored().restored, 3, "{:?}", tiers.restored());
        tiers.quiesce_now(Duration::from_secs(10));
        assert_eq!(tiers.counts().verified, 3);
    }

    /// **A restored tier keeps its disk budget**: a smaller bound at the next start erases the
    /// oldest files first.
    #[test]
    fn a_restart_with_a_smaller_disk_erases_the_oldest() {
        let home = Home::new("budget");
        let versions = pins(1);
        let scope = PrefixScope::All;
        let held = persist(&home, &versions, scope, 3);
        let budgets = TierBudgets {
            disk: Some((home.cache(), 9000)),
            ..home.budgets(1000)
        };
        let mut tiers = HostTiers::open_for(budgets, Some(&versions)).unwrap();
        assert!(tiers.counts().disk_bytes <= 9000);
        let mut prompt = held[0].tokens.clone();
        prompt.push(9);
        assert_eq!(
            tiers.lookup(key(&held[0]), &prompt, 256),
            None,
            "the oldest went"
        );
        let mut prompt = held[2].tokens.clone();
        prompt.push(9);
        assert!(tiers.lookup(key(&held[2]), &prompt, 256).is_some());
        drop(tiers);
        assert_eq!(home.files().len(), 2);
    }

    /// **Every road into the disk tier holds the largest image it takes** (the review of 72a27db6c, its two Highs: a seat
    /// image's demotion and a persisted row's restore skipped `disk_image_most`, so a whole-image backend read back an image
    /// past the staging the plan charged): a restart whose disk tier takes smaller images drops every persisted row past the
    /// bound (counted with the rows no longer this run's), and a seat image past it is declined while one within it is not.
    ///
    /// **Mutation (run).** Drop the restore's check, or the bound in `disk_fits`: a row moves.
    #[test]
    fn every_road_into_the_disk_holds_the_largest_image_it_takes() {
        let home = Home::new("image-bound");
        let versions = pins(1);
        let scope = PrefixScope::All;
        let held = persist(&home, &versions, scope, 3);
        let budgets = home.budgets(1000).disk_images_at_most(1);
        let tiers = HostTiers::open_for(budgets, Some(&versions)).unwrap();
        assert_eq!(
            (
                tiers.restored().restored,
                tiers.restored().dropped,
                tiers.restored().dropped_pins
            ),
            (0, 3, 3),
            "{:?}",
            tiers.restored()
        );
        drop(tiers);
        let mut tiers = HostTiers::open_for(
            TierBudgets::memory(0)
                .with_disk(directory("image-bound-seat"), 1 << 20)
                .disk_images_at_most(4096),
            None,
        )
        .unwrap();
        assert!(
            matches!(
                tiers.begin_seat_demotion(&held[0], 8192, false),
                Demotion::Decline
            ),
            "a seat image past the bound is declined"
        );
        assert!(
            !matches!(
                tiers.begin_seat_demotion(&held[1], 4096, false),
                Demotion::Decline
            ),
            "one within it goes to the disk"
        );
    }

    /// **A bound this run's yield set keeps the persisted rows for a later run** (the review of ae8fccec6, its second High:
    /// a streamed start's staging yielded to nothing, its disk bound one byte, and the restore dropped every row as past it,
    /// deleting the whole persisted cache): the rows stay in the manifest and their files on the disk, unoffered and counted
    /// (`kept_unusable`); the next run whose bound takes them restores them all.
    ///
    /// **Mutation (run).** Drop a row past a yielded bound as past the operator's: the files go and the second open restores none.
    #[test]
    fn a_bound_from_a_yield_keeps_the_persisted_rows() {
        let home = Home::new("yielded-bound");
        let versions = pins(1);
        let scope = PrefixScope::All;
        let _held = persist(&home, &versions, scope, 3);
        let yielded = home
            .budgets(1000)
            .disk_images_at_most(1)
            .disk_bound_from_a_yield();
        let tiers = HostTiers::open_for(yielded, Some(&versions)).unwrap();
        assert_eq!(
            (
                tiers.restored().restored,
                tiers.restored().dropped,
                tiers.restored().kept_unusable
            ),
            (0, 0, 3),
            "{:?}",
            tiers.restored()
        );
        drop(tiers);
        assert_eq!(home.files().len(), 3, "the files stay");
        let tiers = HostTiers::open_for(home.budgets(1000), Some(&versions)).unwrap();
        assert_eq!(tiers.restored().restored, 3, "{:?}", tiers.restored());
    }

    /// **A disk whose image bound takes nothing keeps nothing** (the Mac's two-turn chat of 2026-11-22: a staging yielded to
    /// streamed weights leaves the disk a bound of one byte, the tiers still said they accepted, and the watermark's
    /// demotion to them dropped each request's just-published prefix): with no memory tier and that bound the tiers accept
    /// nothing and offer no prefix; a bound that takes an image keeps them accepting.
    ///
    /// **Mutation (run).** Accept wherever a disk worker stands: the first row moves.
    #[test]
    fn a_disk_that_takes_no_image_accepts_nothing() {
        let inert = HostTiers::open_for(
            TierBudgets::memory(0)
                .with_disk(directory("bound-inert"), 1 << 20)
                .disk_images_at_most(1)
                .imaging_at(64),
            None,
        )
        .unwrap();
        assert!(!inert.accepts(), "a bound of one byte keeps nothing");
        assert!(!inert.offered(16), "and is offered no prefix");
        let open = HostTiers::open_for(
            TierBudgets::memory(0)
                .with_disk(directory("bound-open"), 1 << 20)
                .disk_images_at_most(4096)
                .imaging_at(64),
            None,
        )
        .unwrap();
        assert!(
            open.accepts() && open.offered(16),
            "a bound that takes an image keeps accepting"
        );
    }

    /// **One key per entry**: the identity a file is sealed under names the entry, so two entries
    /// never share a key slot and erasing one drops one key.
    #[test]
    fn every_entry_is_sealed_under_its_own_key_slot() {
        let first = sealed_as(1, scope(1)).unwrap();
        let second = sealed_as(2, scope(1)).unwrap();
        assert_ne!(
            (first.tenant.get(), first.context.get()),
            (second.tenant.get(), second.context.get())
        );
        assert_ne!(
            sealed_as(1, PrefixScope::All).unwrap().context.get(),
            first.context.get()
        );
        assert!(sealed_as(0, scope(1)).is_none());
    }
}
