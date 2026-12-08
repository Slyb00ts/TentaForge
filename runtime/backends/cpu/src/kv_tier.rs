// =============================================================================
// File: kv_tier.rs
// Description: The CPU's key/value disk tier over the shared runtime (ADR-0069 B3, step 2): the load's pool given a store of disk slots (plan role 21 `kv-disk-store`, in the directory group 46 named), one HostCopyCard, one HostCopyQueue over the arenas' HostPlaces with the KvDisk, one CardJobs table, and the shared pool's spill roads driven over them as the CPU's SpillHost.
// Example: let mut tier = CpuKvTier::create(&kv, directory, bytes)?; tier.spill(&backend, region, before, count)?; tier.fill_back(&backend, region)?;
// =============================================================================

//! **Nothing here is the CPU's own runtime.** The store is the block table's (`add_store`), the
//! file is `tenta_pool_runtime::KvDisk`, the copies are `HostCopyQueue`'s thread over the arenas'
//! [`HostPlaces`](tenta_pool_runtime::host_copy::HostPlaces) (`kv_arena`), the jobs are
//! `CardJobs`' table, and a spill is the shared road from its plan to its commit at rest
//! (`SeatPool::start_spill_job`, `SeatPool::land_spill_jobs`). The CPU supplies its device side:
//! where a place is, the lock of each extent, and the row a commit sends (a record reads it again
//! at its next pass, `KvRecord::refresh`).
//!
//! **Where the line is.** A growth `P` cannot back asks the shared room road ([`CpuKvTier::room_for`], from
//! `seat_lifecycle::map_keeping_promises`): the idle seats' written blocks, then the asker's own below the block its
//! step writes, then the other live seats', move to disk slots by the same jobs, and a pass attends a seat with blocks
//! on the tier through its stream window (`kv_stream`), in place for the blocks on the card. A seat cut to nothing
//! gives its tier blocks back (`seat_lifecycle::forget_tier_blocks`), so no pass writes one. A promise over the tier
//! is the block table's (`seat_lifecycle::hold_tier_promise`, decision 9 of the amendment of 2026-11-23): the store is
//! promised to the one request whose window passes what the budget backs, every other waits for the card. Role 21 is
//! listed and `tenta serve --backend cpu --nvme` serves over it (`evidence/TF-P02-104/cpu-disk-tier-served-20261124.md`):
//! a begin under one budget holds `P` to the seat at [`floor_positions`] ([`floor_record`]), and a plan that names no
//! store is owed the whole window by the plan word (`hybrid_resident::whole_window_refusal_of`). Both decoders take
//! the role: the qwen35-hybrid, whose seats never rewind, and the dense decoder, whose seats do (ADR-0069's amendment
//! of 2026-11-25): before a step the blocks from its base are made the card's ([`CpuKvTier::write_ready`], asked by
//! `seat_lifecycle::make_writes_ready`), the block the base lies inside filled back. Nothing else fills back: a block
//! that moved to the tier is read through the stream window until its seat is cut.
//!
//! **The fill-back is the whole seat**, not the shared watermark's `fill_ahead`: that road keeps the
//! high free mark on the card because a host store's rows are read in place, which a disk slot is
//! not. The plan, the copies and the commit are the shared table's and jobs' (`plan_fill`,
//! `SeatPool::enqueue_moves`, the same landing). A fill lands on the lowest free card blocks; on the
//! CPU those must lie in an extent already backed (a record's), or the job is refused before a copy
//! and cancelled (the expansion's unresolved run): the CPU backs an extent only for a record.

// the whole-seat spill and fill-back are driven by the tier's tests alone (a serving word asks the room road)
#![cfg_attr(not(test), allow(dead_code))]

use crate::encoder_load::{CpuResidentError, ResidentClass};
use crate::executor::CpuBackend;
use crate::kv_arena::CpuKvArenas;
use crate::pool_device::{
    CpuEngineViews, CpuPoolDevice, cpu_constants, cpu_ordinary_busy, cpu_pool_refusal,
};
use std::path::Path;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};
use tenta_device::plugin::refusal::RefusalClass;
use tenta_pool_runtime::host_copy::{HostCopyCard, HostCopyDevice, HostCopyLimits, HostCopyQueue};
use tenta_pool_runtime::{
    ArenaId, CardJobs, DeviceAddr, DeviceErrors, JobError, KvDisk, KvDiskGeometry, LentJobs, Loc,
    MoveHolds, PoolConstants, PoolHost, PoolRefusal, RecordCharges, RecordDemand, Resolve,
    SeatPool, SpillCause, SpillDevice, SpillHost, StepWrite,
};

/// **Batches in flight on the CPU's copy thread at once** (its [`HostCopyCard`]): two, so a spill's
/// next batch is queued while one runs; the thread is one, so more would only wait.
const CPU_COPY_BATCHES: usize = 2;

/// **How long a spill or a fill of the tier waits its job to land** in the word that asked for it:
/// AMD's `IMPORT_SPILL_WAIT`, the longest a word waits on a move it depends on.
const TIER_WAIT: Duration = Duration::from_secs(10);

/// **The bytes of the CPU's stream window** (ADR-0069 B3 step 3, both planes of one attention layer): what a pass stages a
/// streamed seat's blocks on the disk tier into, a layer and a round at a time. A seat whose streamed span is past it is
/// attended in parts (`kv_stream`).
const CPU_STREAM_WINDOW_BYTES: u64 = 32 << 20;

/// **The most bytes one copy of the tier carries** (the queue's `copy_bytes_most`): a copy of the CPU's planes to or from
/// the disk passes through one buffer of its size on the copy thread (`CpuKvArenas`'s `read_with`/`write_with`: planes of
/// `u16` cells are lent as bytes through a copy, the crate holds no unsafe view), so it is small and priced
/// ([`CpuKvTier::resident_bytes`]); a run of blocks longer is cut into copies of it by the shared plan.
const CPU_TIER_COPY_BYTES: u64 = 1 << 20;

/// **How long the tier's copy queue may move nothing with copies in flight before it is lost** (the queue's
/// `stall_is_loss`): one copy is at most [`CPU_TIER_COPY_BYTES`], a second of disk at 1 MiB/s, far under any drive's
/// worst write; twice that for the batch queued behind it ([`CPU_COPY_BATCHES`]).
const CPU_TIER_STALL: Duration = Duration::from_secs(2);

/// **The asks of the write's word one step makes at most** ([`CpuKvTier::write_ready`]): one that spills a block for
/// the fill's room, one that plans the fill, one that reads it landed.
const WRITE_TURNS: usize = 3;

/// **The rows of a seat past the stream window a pass attends at once** (the plan's `part_rows`): each keeps its scores
/// over its context and its sums from part to part.
pub(crate) const CPU_PART_ROWS: u32 = 32;

/// **The widest pass a seat's keep tail covers on the CPU**: the hybrid's and the dense decoder's
/// prompt chunk (one chunk of a prompt writes at most this many positions of a seat).
const CPU_PROMPT_PASS: usize = 256;

/// **The positions the tiered request steps with on the card** (the one-region rule's floor, [`CpuKvTier::floor_blocks`],
/// in positions): what a load whose plan names the tier must hold of one seat's window, known before the tier is made
/// (a begin is held to it, `hybrid_resident::begin_workspace`).
pub(crate) fn floor_positions() -> usize {
    tier_constants().keep_tail_blocks() * crate::placement::CPU_CACHE_BLOCK_POSITIONS
}

/// **One seat's record at the tier's floor, for either engine**: `whole` is the window's record, `planes(positions)`
/// the page-charged key and value planes of a seat of `positions` (rows of `row` elements). The seat is the window's
/// in everything but its planes, and its planes are the whole extents the floor's blocks lie in
/// (`kv_arena::extent_positions_for`: a pool backs an extent whole). Never past the whole window's record; `None`
/// where a figure is past a word.
pub(crate) fn floor_record(
    window: usize,
    row: usize,
    whole: u64,
    planes: impl Fn(usize) -> Option<u64>,
) -> Option<u64> {
    let floor = window
        .min(floor_positions())
        .div_ceil(crate::placement::CPU_CACHE_BLOCK_POSITIONS);
    let backed = crate::kv_arena::extent_positions_for(row, floor);
    if backed >= window {
        return Some(whole);
    }
    planes(window)
        .zip(planes(backed))
        .and_then(|(all, held)| whole.checked_sub(all)?.checked_add(held))
}

/// **Where a place of the pool is, for the copy thread's queue** (the CPU's [`HostCopyDevice`]): the
/// arenas' flat addresses (`CpuKvArenas::resolve`); a record or a region resolves nowhere.
pub(crate) struct CpuCopyDevice {
    kv: Arc<CpuKvArenas>,
}

impl DeviceErrors for CpuCopyDevice {
    type Error = CpuResidentError;

    fn pool_refusal(refusal: PoolRefusal) -> Self::Error {
        cpu_pool_refusal(refusal)
    }

    fn is_ordinary_busy(error: &Self::Error) -> bool {
        cpu_ordinary_busy(error)
    }

    fn torn(error: Self::Error) -> Self::Error {
        CpuResidentError {
            class: ResidentClass::Refusal(RefusalClass::DeviceLost),
            ..error
        }
    }
}

impl Resolve for CpuCopyDevice {
    fn pieces(&self, arena: ArenaId, first: u32, count: u32) -> Vec<(DeviceAddr, u64)> {
        self.kv.pieces(arena.0 as usize, first, count)
    }

    fn resolve(&self, place: Loc) -> Option<DeviceAddr> {
        match place {
            Loc::Block {
                arena,
                block,
                offset,
            } => self.kv.resolve(arena.0 as usize, block, offset),
            Loc::Record { .. } | Loc::Region { .. } => None,
        }
    }
}

impl HostCopyDevice for CpuCopyDevice {
    /// Nothing: a CPU word's threads are joined before it returns, so no compute work is open.
    fn finish_compute(&mut self) -> Result<(), Self::Error> {
        Ok(())
    }

    fn job_refused(error: JobError<Self::Error>) -> Self::Error {
        CpuResidentError::invalid(format!(
            "the key/value tier's copy job was refused: {error}"
        ))
    }

    fn lost(detail: String) -> Self::Error {
        CpuResidentError {
            class: ResidentClass::Refusal(RefusalClass::DeviceLost),
            ..CpuResidentError::invalid(detail)
        }
    }
}

/// **Whether `directory` takes the tier's unnamed file**: the tier's own file made there for one byte and dropped (it
/// has no name, so nothing stays); refused `INVALID` by name where it cannot be made.
pub(crate) fn probe_directory(directory: &Path) -> Result<(), CpuResidentError> {
    KvDisk::create(
        directory,
        KvDiskGeometry {
            first: 0,
            slots: 1,
            block_bytes: vec![1],
        },
    )
    .map(drop)
    .map_err(|error| {
        CpuResidentError::invalid(format!(
            "no unnamed file can be made in the disk directory {}: {error}",
            directory.display()
        ))
    })
}

/// **One load's key/value disk tier**: the pool's store of disk slots, its file, the device's count
/// of batches, its one copy queue and its one job table.
pub(crate) struct CpuKvTier {
    kv: Arc<CpuKvArenas>,
    disk: Arc<KvDisk>,
    /// Kept beside the queue: the device's one count over every queue it would hold.
    card: HostCopyCard,
    /// The one copy queue: the spill roads' jobs and a pass's stage-in alike (`StreamSource`).
    queue: Arc<Mutex<HostCopyQueue<CpuCopyDevice>>>,
    jobs: CardJobs,
    constants: PoolConstants,
}

/// **What a pass stages a streamed seat through** (ADR-0069 B3 step 3, `kv_stream`): the tier's copy queue, the first
/// block id on the tier, and the stream window's ids, slots and the rows a seat past it steps at once.
pub(crate) struct StreamSource {
    queue: Arc<Mutex<HostCopyQueue<CpuCopyDevice>>>,
    pub(crate) store_first: u32,
    pub(crate) window_first: u32,
    pub(crate) window_slots: u32,
    pub(crate) part_rows: u32,
}

impl StreamSource {
    /// The copy queue, held for one stage-in (never across a round's kernels).
    pub(crate) fn queue(&self) -> MutexGuard<'_, HostCopyQueue<CpuCopyDevice>> {
        self.queue.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl Drop for CpuKvTier {
    /// **The stream source goes with the tier**: the queue's device holds the pool, so the pool lets it go here.
    fn drop(&mut self) {
        self.kv.set_stream_source(None);
    }
}

impl std::fmt::Debug for CpuKvTier {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("CpuKvTier")
            .field("disk", &self.disk)
            .field("batches_held", &self.card.held())
            .finish_non_exhaustive()
    }
}

/// **The disk slots `bytes` hold**: one slot is one block of every arena of the pool.
#[must_use]
/// **A tier's figures**: one block's bytes in one arena, the arenas (a key and a value arena an attention layer), the
/// store's slots and the stream window's slots. The seal reads them off the tier it made ([`CpuKvTier::resident_bytes`]),
/// the working-set word off the shape and plan role 21's bytes ([`TierFigures::planned`]); one formula prices both.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TierFigures {
    pub block_bytes: u64,
    pub arenas: usize,
    pub slots: u32,
    pub window: u32,
}

impl TierFigures {
    /// **The tier [`CpuKvTier::create`] makes** for `layers` attention layers of `row` elements a position under role
    /// 21's `bytes`: the slots that many bytes hold of a block of every arena, the window of
    /// [`CPU_STREAM_WINDOW_BYTES`]. `None` past a word.
    pub(crate) fn planned(layers: usize, row: usize, bytes: u64) -> Option<Self> {
        let block_bytes = u64::try_from(crate::placement::CPU_CACHE_BLOCK_POSITIONS)
            .ok()?
            .checked_mul(u64::try_from(row).ok()?)?
            .checked_mul(2)?;
        let arenas = layers.checked_mul(2)?;
        let slot = block_bytes.checked_mul(u64::try_from(arenas).ok()?)?;
        Some(Self {
            block_bytes,
            arenas,
            slots: u32::try_from(bytes.checked_div(slot).unwrap_or(0)).unwrap_or(u32::MAX),
            window: window_slots(block_bytes),
        })
    }

    /// **What the tier holds in host memory**: the disk store's seals and its copy thread's scratch block
    /// (`KvDiskGeometry::resident_bytes`, one thread), the stream window's two planes, and the copy thread's buffer of
    /// one copy ([`CPU_TIER_COPY_BYTES`]) with the copy's list of parts (32 bytes a block it covers).
    ///
    /// # Errors
    ///
    /// `INVALID` by name where a figure is past a word.
    pub(crate) fn resident_bytes(&self) -> Result<u64, CpuResidentError> {
        let past = |part: &str| {
            CpuResidentError::invalid(format!(
                "the key/value disk tier's resident bytes are past a word ({part})"
            ))
        };
        let store = KvDiskGeometry {
            first: 0,
            slots: self.slots,
            block_bytes: vec![self.block_bytes; self.arenas],
        }
        .resident_bytes(1)
        .ok_or_else(|| past("the store's seals and scratch"))?;
        let window = u64::from(self.window)
            .checked_mul(self.block_bytes)
            .and_then(|plane| plane.checked_mul(2))
            .ok_or_else(|| past("the stream window"))?;
        let copy = CPU_TIER_COPY_BYTES
            .div_ceil(self.block_bytes.max(1))
            .checked_mul(32)
            .and_then(|parts| parts.checked_add(CPU_TIER_COPY_BYTES))
            .ok_or_else(|| past("the copy buffer"))?;
        store
            .checked_add(window)
            .and_then(|bytes| bytes.checked_add(copy))
            .ok_or_else(|| past("the sum"))
    }
}

/// **The stream window's slots for blocks of `block_bytes`**: both planes within [`CPU_STREAM_WINDOW_BYTES`], one slot
/// at least.
fn window_slots(block_bytes: u64) -> u32 {
    u32::try_from((CPU_STREAM_WINDOW_BYTES / (2 * block_bytes).max(1)).max(1)).unwrap_or(u32::MAX)
}

pub(crate) fn tier_slots(kv: &CpuKvArenas, bytes: u64) -> u64 {
    let slot = kv.block_bytes() * 2 * kv.layers() as u64;
    bytes.checked_div(slot).unwrap_or(0)
}

impl CpuKvTier {
    /// **The tier of `kv` in `directory`, at most `bytes` on disk** (plan role 21's figure): the
    /// table given `bytes / (one block of every arena)` store slots past its card blocks, and the
    /// tier's file made for them (sparse, unnamed, unsealed: [`Self::create_sealed`] seals it). Refused `INVALID` by name for bytes
    /// that hold no slot, a pool with no table, a store the table refuses, or a directory that takes
    /// no unnamed file.
    pub(crate) fn create(
        kv: &Arc<CpuKvArenas>,
        directory: &Path,
        bytes: u64,
    ) -> Result<Self, CpuResidentError> {
        Self::create_with_window(
            kv,
            directory,
            bytes,
            (window_slots(kv.block_bytes()), CPU_PART_ROWS),
            false,
        )
    }

    /// **[`Self::create`] with the file sealed** (role 21's second parameter, `--nvme-seal on`: AES-256-GCM under a key
    /// drawn now, `KvDisk::sealed`): every block written is sealed on the copy thread and opened under its seal when
    /// read; a tier that cannot be sealed is refused `INVALID` by name and nothing is written unsealed.
    pub(crate) fn create_sealed(
        kv: &Arc<CpuKvArenas>,
        directory: &Path,
        bytes: u64,
    ) -> Result<Self, CpuResidentError> {
        Self::create_with_window(
            kv,
            directory,
            bytes,
            (window_slots(kv.block_bytes()), CPU_PART_ROWS),
            true,
        )
    }

    /// [`Self::create`] with a stream window of `window` slots and a seat past it stepping `part_rows` rows at once (a
    /// test's small window, so a seat is attended in parts), `sealed` as [`Self::create_sealed`].
    pub(crate) fn create_with_window(
        kv: &Arc<CpuKvArenas>,
        directory: &Path,
        bytes: u64,
        (window, part_rows): (u32, u32),
        sealed: bool,
    ) -> Result<Self, CpuResidentError> {
        let slots = u32::try_from(tier_slots(kv, bytes)).unwrap_or(u32::MAX);
        if slots == 0 {
            return Err(CpuResidentError::invalid(format!(
                "a key/value disk store of {bytes} bytes holds no block of every arena ({} bytes)",
                kv.block_bytes() * 2 * kv.layers() as u64
            )));
        }
        let first = kv
            .with_pool(|pool| match &mut pool.table {
                tenta_cache::kv_table::KvTable::Whole(table) => table
                    .add_store(slots as usize)
                    .map(|()| table.store_base())
                    .map_err(|refusal| CpuResidentError::invalid(refusal.to_string())),
                tenta_cache::kv_table::KvTable::Sliced { .. } => Err(CpuResidentError::invalid(
                    "a sliced table takes no key/value disk store",
                )),
            })
            .ok_or_else(|| {
                CpuResidentError::invalid("a key/value pool with no attention layer has no store")
            })??;
        let geometry = KvDiskGeometry {
            first,
            slots,
            block_bytes: vec![kv.block_bytes(); 2 * kv.layers()],
        };
        let named = |error: std::io::Error| {
            CpuResidentError::invalid(format!(
                "the key/value disk store's file in {}: {error}",
                directory.display()
            ))
        };
        let disk = KvDisk::create(directory, geometry).map_err(named)?;
        // (sealed before its first write, or not made: no block of a sealed tier is ever written as it is)
        let disk = Arc::new(if sealed {
            disk.sealed().map_err(named)?
        } else {
            disk
        });
        let card = HostCopyCard::new(CPU_COPY_BATCHES);
        let places: Arc<dyn tenta_pool_runtime::host_copy::HostPlaces> = Arc::clone(kv) as _;
        let queue = HostCopyQueue::start(
            CpuCopyDevice { kv: Arc::clone(kv) },
            places,
            HostCopyLimits {
                copy_bytes_most: CPU_TIER_COPY_BYTES,
                stall_is_loss: CPU_TIER_STALL,
                ..HostCopyLimits::default()
            },
            &card,
        )
        .map_err(|error| {
            CpuResidentError::invalid(format!("the key/value tier's copy thread: {error}"))
        })?
        .with_disk(Arc::clone(&disk));
        let queue = Arc::new(Mutex::new(queue));
        // the window's ids follow the tier's, so the copy queue reads a window slot as the device's memory
        let window_first = first
            .checked_add(slots)
            .filter(|end| end.checked_add(window).is_some())
            .ok_or_else(|| CpuResidentError::invalid("a stream window past the table's ids"))?;
        kv.make_window(window_first, window)
            .map_err(|error| CpuResidentError::invalid(format!("the stream window: {error}")))?;
        kv.set_stream_source(Some(Arc::new(StreamSource {
            queue: Arc::clone(&queue),
            store_first: first,
            window_first,
            window_slots: window,
            part_rows,
        })));
        Ok(Self {
            kv: Arc::clone(kv),
            disk,
            card,
            queue,
            jobs: CardJobs::default(),
            constants: tier_constants(),
        })
    }

    /// **What the tier holds in host memory**, the load's ledger part for it (charged at the seal,
    /// [`TierFigures::resident_bytes`] over the tier as made).
    ///
    /// # Errors
    ///
    /// `INVALID` by name where a figure is past a word.
    pub(crate) fn resident_bytes(&self) -> Result<u64, CpuResidentError> {
        let geometry = self.disk.geometry();
        TierFigures {
            block_bytes: self.kv.block_bytes(),
            arenas: geometry.block_bytes.len(),
            slots: geometry.slots,
            window: self.kv.window_slots(),
        }
        .resident_bytes()
    }

    /// **The card blocks the tiered request steps with** (the one-region rule's floor,
    /// `BlockTable::hold_the_store_for_one_region`): the keep tail a spill leaves a seat.
    pub(crate) const fn floor_blocks(&self) -> usize {
        self.constants.keep_tail_blocks()
    }

    /// **The placement report's figures of the tier**: the store's slots, its free slots, and the
    /// card blocks the spills in flight will free (`leaving`, ABI 62: zero once every job landed,
    /// which every word of the tier waits for).
    pub(crate) fn figures(&self) -> (u64, u64, u64) {
        self.kv
            .with_pool(|pool| {
                let (slots, held) = (pool.table.store_slots(), pool.table.store_held());
                (
                    slots as u64,
                    slots.saturating_sub(held) as u64,
                    pool.leaving_blocks() as u64,
                )
            })
            .unwrap_or((0, 0, 0))
    }

    /// **Spills up to `count` of region `region`'s blocks below its block `before` to the tier**
    /// (the shared road: plan, one job on the copy queue, the landing, the commit at rest), and
    /// answers the blocks committed. Its record reads its row again at its next pass.
    pub(crate) fn spill(
        &mut self,
        backend: &CpuBackend,
        region: usize,
        before: usize,
        count: usize,
    ) -> Result<usize, CpuResidentError> {
        self.lend(backend, |host| {
            let planned = {
                let (pool, mut device) = host.spill_parts();
                pool.start_spill_job(&mut device, &[(region, before)], count, SpillCause::Step)?
            };
            host.land(planned)
        })
    }

    /// **Brings every block of region `region` on the tier back to the card** (one fill job of the
    /// shared table's plan and the same landing), answering the blocks committed; a fill the card's
    /// free blocks cannot take whole is cancelled and refused by name.
    pub(crate) fn fill_back(
        &mut self,
        backend: &CpuBackend,
        region: usize,
    ) -> Result<usize, CpuResidentError> {
        self.lend(backend, |host| {
            let planned = {
                let (pool, mut device) = host.spill_parts();
                let table_error = |refusal: tenta_cache::CapacityRefusal| {
                    CpuResidentError::invalid(refusal.to_string())
                };
                let held = pool.table.held(region).map_err(table_error)?;
                let store = pool.table.store_base();
                let on_tier = pool
                    .table
                    .region_blocks(region, held)
                    .map_err(table_error)?
                    .iter()
                    .filter(|block| **block as usize >= store)
                    .count();
                if on_tier == 0 {
                    return Ok(0);
                }
                let fill = pool.table.plan_fill(region, on_tier).map_err(table_error)?;
                if fill.moves().len() != on_tier {
                    let planned = fill.moves().len();
                    pool.table.cancel_fill(fill);
                    return Err(CpuResidentError::busy(format!(
                        "records-short: a seat's {on_tier} blocks on the key/value disk tier come back \
                         whole, and the card has room for {planned}"
                    )));
                }
                // every pass that wrote the card blocks has finished (a CPU word joins its threads)
                pool.enqueue_moves(&mut device, Vec::new(), vec![fill], SpillCause::Fill)?
            };
            host.land(planned)
        })
    }

    /// **Makes room on the card for region `seat`'s growth through `reach`, writing from `position`** (block-by-block
    /// growth over a pool with a store, ADR-0069 step 4): the shared room road (`SeatPool::card_room_for`) over the
    /// CPU's [`CpuRoomHost`]. `written` names every region of the load and the position it writes from (a step's member)
    /// or has written up to (any other seat, zero for a spare), so no block a seat mapped and has not written spills
    /// (the road's own rule for a step's members, the CPU declaring no deep slots, so it names no sink); `granted` its
    /// promises by region, stated in the pool's `granted`, which the spill order reads (a seat with none is idle). A
    /// room still short is the shared road's `pool_room_short` shortage (`BUSY`, MEMORY, retryable), nothing mapped.
    /// Asked by a growth `P` cannot back (`seat_lifecycle::make_card_room`).
    pub(crate) fn room_for(
        &mut self,
        backend: &CpuBackend,
        seat: usize,
        position: usize,
        reach: usize,
        written: &[(usize, usize)],
        granted: &[(usize, usize)],
    ) -> Result<(), CpuResidentError> {
        self.lend(backend, |host| {
            state_promises(host.pool, granted);
            let account = host.kv.account();
            let mut room = CpuRoomHost {
                spill: host,
                account: account.as_deref(),
            };
            SeatPool::card_room_for(&mut room, seat, position, reach, written)
        })
    }

    /// **Brings the promised seats' blocks on the tier back to the card ahead of need** (the shared
    /// `SeatPool::fill_ahead` over the tier's lending, the fill-back every device with a store runs at a word's
    /// start): a seat that kept blocks on the tier through its last turn, or whose blocks left for another request
    /// that has ended, read them through the stream window at every step though the card had room again. `granted`
    /// states the load's promises by region as [`Self::room_for`]'s does; only a promised seat's blocks come back,
    /// newest first, onto the card's free blocks past the high free-room mark and past what the promises still map
    /// (the shared rule; a request past the card that decodes on has the blocks its last spill left room for filled back
    /// and spilled again with its next spill, as on every device whose promise is a decode's quantum). **The fill lands in the word**
    /// ([`TIER_WAIT`]), as the tier's every job, and answers the blocks committed; the rows read the tier until the
    /// commit renames them, so no bit moves.
    ///
    /// # Errors
    /// As the shared road; `BUSY` `a step is in flight: a-transfer-in-flight` where the job did not land in time.
    pub(crate) fn fill_ahead(
        &mut self,
        backend: &CpuBackend,
        granted: &[(usize, usize)],
    ) -> Result<usize, CpuResidentError> {
        self.lend(backend, |host| {
            if host.pool.table.store_held() == 0 {
                return Ok(0);
            }
            state_promises(host.pool, granted);
            SeatPool::advance_spill_jobs(host)?;
            {
                // (over the load's account: an extent the fill backs is a grant of `P`, as a growth's)
                let account = host.kv.account();
                let mut room = CpuRoomHost {
                    spill: host,
                    account: account.as_deref(),
                };
                SeatPool::fill_ahead(&mut room)?;
            }
            let planned = usize::from(!host.pool.spill_jobs.is_empty());
            host.land(planned)
        })
    }

    /// **Makes the blocks region `region`'s step at `base` writes the card's** (ADR-0069's amendment of 2026-11-25,
    /// decision 2; the shared `SeatPool::write_ready_before_step` over the tier's lending): a seat that rewinds may
    /// step below what it holds, and the block its base lies inside may have left for the tier while it sat idle.
    /// **The fill lands in the word** (as the tier's every road: [`TIER_WAIT`]), the spill that makes its room before
    /// it, so the answer is [`StepWrite::Ready`] or the cut the caller owes; [`StepWrite::InFlight`] only where a job
    /// did not land in time (the step's ordinary `BUSY`).
    ///
    /// **A fill lands on a free block of a backed extent**: where the table has none (the cut freed no card block:
    /// every block past the base was the tier's), one block is backed first, as a growth backs its blocks; a backing
    /// the budget refuses leaves the word's own road (one of the seat's blocks below the base leaves for the tier).
    ///
    /// # Errors
    /// As the shared word; a landing the queue refused.
    pub(crate) fn write_ready(
        &mut self,
        backend: &CpuBackend,
        region: usize,
        base: usize,
    ) -> Result<StepWrite, CpuResidentError> {
        self.lend(backend, |host| {
            let fills = |pool: &SeatPool| {
                pool.table
                    .writes_below_the_card(region, base)
                    .is_ok_and(|below| {
                        below.past == 0 && below.leaving == 0 && below.inside.is_some()
                    })
            };
            let mut answer = StepWrite::InFlight;
            // (a spill for the fill's room, the fill, the answer: a turn more is a job that did not land)
            for _ in 0..WRITE_TURNS {
                if fills(host.pool) && host.pool.table.free_blocks() == 0 {
                    let _ = host.kv.back_free(host.pool, 1);
                }
                answer = SeatPool::write_ready_before_step(host, region, base)?;
                if answer != StepWrite::InFlight
                    || !SeatPool::land_spill_jobs(host, Instant::now() + TIER_WAIT)?
                {
                    break;
                }
            }
            Ok(answer)
        })
    }

    /// The pool, the device views and the queue lent as the spill roads' host, under the book's lock.
    fn lend<R>(
        &mut self,
        backend: &CpuBackend,
        call: impl FnOnce(&mut CpuSpillHost<'_>) -> Result<R, CpuResidentError>,
    ) -> Result<R, CpuResidentError> {
        let Self {
            kv,
            queue,
            jobs,
            constants,
            ..
        } = self;
        let kv: &CpuKvArenas = kv;
        let mut guard = queue.lock().unwrap_or_else(PoisonError::into_inner);
        let answer = kv
            .with_pool(|pool| {
                let mut host = CpuSpillHost {
                    pool,
                    kv,
                    backend,
                    queue: &mut guard,
                    jobs,
                    constants,
                };
                call(&mut host)
            })
            .ok_or_else(|| CpuResidentError::invalid("a key/value pool with no table has no tier"));
        drop(guard);
        let answer = answer?;
        // **a spill's commit collects the give-back its transfer held back** in the same word, the book's lock and the
        // queue's guard both released, its load's promises kept whole by the one rule
        // (`seat_lifecycle::unmap_keeping_promises`)
        let row = backend.residents().loads.values().find(|row| {
            row.kv_pool
                .as_ref()
                .is_some_and(|pool| std::ptr::eq(&**pool, kv))
        });
        match row {
            Some(row) => {
                crate::seat_lifecycle::unmap_keeping_promises(row, || kv.settle_give_back());
            }
            None => {
                let _ = kv.settle_give_back();
            }
        }
        answer
    }
}

/// **The device's promises, stated where the pool's roads read them** (`SeatPool::granted`: a seat holding none is
/// idle to the spill order and is filled nothing back), every region the load does not name holding none.
///
/// **The tiered region's is said to the table too** (`BlockTable::bound_the_tiered_writes`): the CPU promises the
/// table a seat's whole window ([`crate::seat_lifecycle`]'s promise over a tier), and a fill keeps from the tiered
/// region every block it still writes, so counted by the window a request the card could hold whole was filled
/// nothing back. Its request writes as far as the host promised it.
fn state_promises(pool: &mut SeatPool, granted: &[(usize, usize)]) {
    pool.granted.fill(0);
    for &(region, promise) in granted {
        if let Some(slot) = pool.granted.get_mut(region) {
            *slot = promise;
        }
    }
    if let Some(promise) = pool
        .table
        .tiered_region()
        .and_then(|tiered| pool.granted.get(tiered).copied())
        .filter(|promise| *promise > 0)
    {
        pool.table.bound_the_tiered_writes(promise);
    }
}

/// **The CPU's row of the pool constants**, its spill figures included (`cpu_constants`).
fn tier_constants() -> PoolConstants {
    cpu_constants(CPU_PROMPT_PASS)
}

/// **The spill roads' host on the CPU**: the pool (under the book's lock), the arenas, the backend
/// (the ledger's room), and the tier's queue and jobs, lent for one word.
pub(crate) struct CpuSpillHost<'a> {
    pool: &'a mut SeatPool,
    kv: &'a CpuKvArenas,
    backend: &'a CpuBackend,
    queue: &'a mut HostCopyQueue<CpuCopyDevice>,
    jobs: &'a mut CardJobs,
    constants: &'a PoolConstants,
}

impl CpuSpillHost<'_> {
    /// **Waits the job of `planned` blocks to land and commits it**, answering the blocks committed;
    /// a job that does not land in [`TIER_WAIT`] is refused `BUSY` by name and left to the next word.
    fn land(&mut self, planned: usize) -> Result<usize, CpuResidentError> {
        if planned == 0 {
            return Ok(0);
        }
        let moved = |pool: &SeatPool| pool.spill_jobs.committed + pool.spill_jobs.filled;
        let before = moved(self.pool);
        if !SeatPool::land_spill_jobs(self, Instant::now() + TIER_WAIT)? {
            return Err(CpuResidentError::transfer_in_flight());
        }
        Ok(usize::try_from(moved(self.pool).saturating_sub(before)).unwrap_or(usize::MAX))
    }
}

/// **The device views of one spill road**: the arenas and the compute order (the CPU's pool device
/// twice: both read the backend and the arenas only), the jobs lent over the queue, the constants.
pub(crate) struct CpuSpillDevice<'a> {
    arena: CpuPoolDevice<'a>,
    compute: CpuPoolDevice<'a>,
    queue: LentJobs<'a, HostCopyQueue<CpuCopyDevice>>,
    constants: &'a PoolConstants,
}

impl DeviceErrors for CpuSpillDevice<'_> {
    type Error = CpuResidentError;

    fn pool_refusal(refusal: PoolRefusal) -> Self::Error {
        cpu_pool_refusal(refusal)
    }

    fn is_ordinary_busy(error: &Self::Error) -> bool {
        cpu_ordinary_busy(error)
    }

    fn torn(error: Self::Error) -> Self::Error {
        CpuPoolDevice::torn(error)
    }
}

impl<'a> SpillDevice for CpuSpillDevice<'a> {
    type Arena = CpuPoolDevice<'a>;
    type Compute = CpuPoolDevice<'a>;
    type Queue = LentJobs<'a, HostCopyQueue<CpuCopyDevice>>;

    fn arena(&self) -> &Self::Arena {
        &self.arena
    }

    fn compute(&self) -> &Self::Compute {
        &self.compute
    }

    fn compute_mut(&mut self) -> &mut Self::Compute {
        &mut self.compute
    }

    fn queue(&self) -> &Self::Queue {
        &self.queue
    }

    fn queue_mut(&mut self) -> &mut Self::Queue {
        &mut self.queue
    }

    fn constants(&self) -> &PoolConstants {
        self.constants
    }

    fn split_mut(&mut self) -> (&mut Self::Arena, &mut Self::Compute, &mut Self::Queue) {
        (&mut self.arena, &mut self.compute, &mut self.queue)
    }
}

impl DeviceErrors for CpuSpillHost<'_> {
    type Error = CpuResidentError;

    fn pool_refusal(refusal: PoolRefusal) -> Self::Error {
        cpu_pool_refusal(refusal)
    }

    fn is_ordinary_busy(error: &Self::Error) -> bool {
        cpu_ordinary_busy(error)
    }

    fn torn(error: Self::Error) -> Self::Error {
        CpuPoolDevice::torn(error)
    }
}

/// **The CPU's records beside the pool**: a seat's recurrent state and windows are its own buffers,
/// charged with the seat, so nothing of them is backed, wanted or given back through the pool.
impl RecordDemand for CpuSpillHost<'_> {
    fn record_granule(&self) -> Option<u64> {
        None
    }

    fn spare_record_bytes(&self, _granule: u64) -> u64 {
        0
    }

    fn records_still_wanted(&self, _region: Option<usize>, _optional: bool) -> u64 {
        0
    }

    fn seat_record_charges(&self) -> RecordCharges {
        RecordCharges::default()
    }

    fn give_back_spare_records(&mut self) -> Result<(), Self::Error> {
        Ok(())
    }
}

impl PoolHost for CpuSpillHost<'_> {
    type Arena<'b>
        = CpuPoolDevice<'b>
    where
        Self: 'b;

    fn pool_mut(&mut self) -> &mut SeatPool {
        self.pool
    }

    fn pool_and_arena(&mut self) -> (&mut SeatPool, Self::Arena<'_>) {
        (
            self.pool,
            CpuPoolDevice::new(self.backend, None).with_kv(self.kv),
        )
    }

    /// Never asked: the CPU's arenas never move.
    fn recut_wait(&mut self) -> Result<(), Self::Error> {
        Ok(())
    }
}

/// No move holds a CPU seat: the CPU declares no group 30, 43 or 44.
impl MoveHolds for CpuSpillHost<'_> {
    fn holds_seat(&self, seat: usize) -> bool {
        CpuEngineViews.holds_seat(seat)
    }

    fn chain_blocks(&self) -> std::collections::BTreeSet<u32> {
        CpuEngineViews.chain_blocks()
    }
}

impl SpillHost for CpuSpillHost<'_> {
    type Device<'b>
        = CpuSpillDevice<'b>
    where
        Self: 'b;

    fn spill_parts(&mut self) -> (&mut SeatPool, Self::Device<'_>) {
        let device = |backend, kv| CpuPoolDevice::new(backend, None).with_kv(kv);
        (
            self.pool,
            CpuSpillDevice {
                arena: device(self.backend, self.kv),
                compute: device(self.backend, self.kv),
                queue: self.jobs.lent(self.queue),
                constants: self.constants,
            },
        )
    }

    fn records_beside_the_free_room(&self, _optional: bool) -> u64 {
        0
    }

    fn first_blocks_stored(&mut self, seat: usize) {
        eprintln!(
            "{} kv_store at=spill seat={seat} tier=disk",
            self.constants.log_prefix
        );
    }
}

/// **The CPU's side of the shared room road** (`tenta_pool_runtime::RoomHost`, ADR-0069 step 4): the spill roads' host
/// whose arenas map against the load's account (a growth's extents are its records of `P`), the rest of the spill
/// roads as theirs. The CPU drafts nothing, holds every model whole on its one device, states its promises' hold through
/// the load's one rule (`seat_lifecycle::restate_promises`), registers no host memory for its store (the store is a
/// disk file), and answers a store that cannot take a spill as the shared road's shortage (`pool_room_short`, MEMORY,
/// `BUSY`), never a terminal refusal.
pub(crate) struct CpuRoomHost<'h, 'a> {
    spill: &'h mut CpuSpillHost<'a>,
    account: Option<&'h tenta_cache::device_ledger::Account>,
}

impl DeviceErrors for CpuRoomHost<'_, '_> {
    type Error = CpuResidentError;

    fn pool_refusal(refusal: PoolRefusal) -> Self::Error {
        cpu_pool_refusal(refusal)
    }

    fn is_ordinary_busy(error: &Self::Error) -> bool {
        cpu_ordinary_busy(error)
    }

    fn torn(error: Self::Error) -> Self::Error {
        CpuPoolDevice::torn(error)
    }
}

impl RecordDemand for CpuRoomHost<'_, '_> {
    fn record_granule(&self) -> Option<u64> {
        self.spill.record_granule()
    }

    fn spare_record_bytes(&self, granule: u64) -> u64 {
        self.spill.spare_record_bytes(granule)
    }

    fn records_still_wanted(&self, region: Option<usize>, optional: bool) -> u64 {
        self.spill.records_still_wanted(region, optional)
    }

    fn seat_record_charges(&self) -> RecordCharges {
        self.spill.seat_record_charges()
    }

    fn give_back_spare_records(&mut self) -> Result<(), Self::Error> {
        self.spill.give_back_spare_records()
    }
}

impl PoolHost for CpuRoomHost<'_, '_> {
    type Arena<'b>
        = CpuPoolDevice<'b>
    where
        Self: 'b;

    fn pool_mut(&mut self) -> &mut SeatPool {
        self.spill.pool
    }

    /// The arenas over the load's account: an extent the road backs is a grant of `P`.
    fn pool_and_arena(&mut self) -> (&mut SeatPool, Self::Arena<'_>) {
        (
            self.spill.pool,
            CpuPoolDevice::new(self.spill.backend, self.account).with_kv(self.spill.kv),
        )
    }

    fn recut_wait(&mut self) -> Result<(), Self::Error> {
        self.spill.recut_wait()
    }
}

impl MoveHolds for CpuRoomHost<'_, '_> {
    fn holds_seat(&self, seat: usize) -> bool {
        self.spill.holds_seat(seat)
    }

    fn chain_blocks(&self) -> std::collections::BTreeSet<u32> {
        self.spill.chain_blocks()
    }
}

impl SpillHost for CpuRoomHost<'_, '_> {
    type Device<'b>
        = CpuSpillDevice<'b>
    where
        Self: 'b;

    fn spill_parts(&mut self) -> (&mut SeatPool, Self::Device<'_>) {
        self.spill.spill_parts()
    }

    fn records_beside_the_free_room(&self, optional: bool) -> u64 {
        self.spill.records_beside_the_free_room(optional)
    }

    fn first_blocks_stored(&mut self, seat: usize) {
        self.spill.first_blocks_stored(seat);
    }
}

impl tenta_pool_runtime::RoomHost for CpuRoomHost<'_, '_> {
    /// The CPU drafts nothing: no draft run holds a block.
    fn settle_ahead(&mut self) {}

    /// The CPU is one device: every model is whole on it.
    fn whole_on_one_card(&self) -> bool {
        true
    }

    fn hold_promised_records(&self) -> Result<(), tenta_cache::one_budget::Shortfall> {
        crate::seat_lifecycle::restate_promises(self.spill.backend, self.spill.kv)
    }

    /// The CPU's store is a disk file: it registers no host memory.
    fn store_registered_bytes(&self) -> u64 {
        0
    }

    /// Not stated for the CPU's spill word: an idle seat's tail stays on the card, as before the rule.
    fn seats_rewind(&self) -> bool {
        false
    }

    /// **A store or a card that cannot take the move is the shared road's shortage** (condition (1) of the growth
    /// ruling of 2026-11-23): `pool_room_short`, MEMORY, `BUSY`, retryable, never terminal.
    fn store_refused(detail: String) -> Self::Error {
        // (the store's refusal names no figure: the typed shortage is zero, as the sentence has none)
        cpu_pool_refusal(PoolRefusal::RoomShort {
            detail: format!("pool_room_short: {detail}"),
            short: None,
            bytes_short: 0,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kv_arena::Side;

    /// **The working-set word prices the tier the seal makes, to the byte**: for pools of several layer counts, rows
    /// and disk bytes, [`TierFigures::planned`] over the shape's figures answers the [`CpuKvTier::resident_bytes`] of the
    /// tier [`CpuKvTier::create`] made, and the figure grows with the store's slots (the seals) and with nothing else.
    ///
    /// **Mutation caught:** a plan whose window, slots or arenas are not the made tier's; a part the seal charges and
    /// the plan leaves out.
    #[test]
    fn the_plan_prices_the_tier_the_seal_makes_to_the_byte() {
        for (layers, row, slots) in [(1, 8, 8_u64), (6, 256, 40), (2, 1024, 3)] {
            let kv = CpuKvArenas::new(layers, row, 96, 2).expect("a pool");
            let bytes = slots * kv.block_bytes() * 2 * layers as u64 + 7;
            let tier = CpuKvTier::create(&kv, &std::env::temp_dir(), bytes).expect("the tier");
            let planned = TierFigures::planned(layers, row, bytes).expect("figures");
            assert_eq!(planned.slots as u64, slots);
            assert_eq!(
                planned.resident_bytes().expect("planned"),
                tier.resident_bytes().expect("made"),
                "{layers} layers of {row}"
            );
            let more = TierFigures {
                slots: planned.slots + 1,
                ..planned
            };
            assert!(
                more.resident_bytes().expect("more") > planned.resident_bytes().expect("planned")
            );
        }
    }

    /// **A fill lands only on blocks of backed extents, and answers the seat's bits** (ADR-0069 step 4): the
    /// first record's drop moves the second's blocks below and gives the top extent back, so the card's free
    /// blocks are the backed extent's; the second spills four blocks and fills them back onto it, its cells
    /// what they were and every block below the backed extents' limit, the store's slots given back.
    ///
    /// **Mutation caught:** a fill that writes into memory no extent backs (a block past the backed limit), that
    /// loses the seat's slots or its cells.
    #[test]
    fn a_fill_lands_only_on_backed_extents_and_answers_its_bits() {
        // one layer of 2048 elements, a window of 512 positions: 32 blocks of 64 KiB, an extent a record
        let (row, window) = (2048, 512);
        let kv = CpuKvArenas::new(1, row, window, 2).expect("a pool");
        let bytes = 8 * kv.block_bytes() * 2;
        let mut tier = CpuKvTier::create(&kv, &std::env::temp_dir(), bytes).expect("the tier");
        let backend = CpuBackend::new();
        let first = kv.record().expect("a record");
        let mut second = kv.record().expect("a record");
        assert_eq!(second.blocks(), (32..64).collect::<Vec<u32>>());
        let cells: Vec<u16> = (0..window * row).map(|cell| cell as u16 ^ 0x5a5a).collect();
        second.copy_in(0, Side::Keys, &cells).expect("written");
        // the first record goes: the second's blocks move below, the top extent goes back
        drop(first);
        second.refresh().expect("the row read again");
        assert_eq!(
            (second.blocks().to_vec(), kv.backed_extents()),
            ((0..32).collect::<Vec<u32>>(), 1)
        );
        assert_eq!(
            tier.spill(&backend, second.region(), 4, 4)
                .expect("spilled"),
            4
        );
        second.refresh().expect("the row read again");
        assert!(second.on_tier());
        tier.fill_back(&backend, second.region())
            .expect("filled onto the backed extent");
        assert_eq!(tier.figures().2, 0, "the seat's slots given back");
        second.refresh().expect("the row read again");
        assert!(!second.on_tier());
        let limit = kv.backed_extents() * kv.extent_blocks();
        assert!(
            second
                .blocks()
                .iter()
                .all(|block| (*block as usize) < limit)
        );
        assert!(second.copy_out(0, Side::Keys, window).expect("read") == cells);
    }

    /// **A run of blocks longer than one copy spills and fills back** (a dense model's blocks are small: Bielik 7B's
    /// are 32 KiB, so a step's spill of 64 is one run of 2 MiB the shared plan cuts at the queue's 1 MiB, each copy
    /// named from the run's first block and an offset past it): 24 blocks of 64 KiB leave as one run and come back
    /// with the seat's cells.
    ///
    /// **Mutation caught:** a place resolved only inside its own block (the queue refuses the second copy, the spill
    /// job fails and nothing leaves; served, every request past the card's pool was refused `400`).
    #[test]
    fn a_run_of_blocks_longer_than_one_copy_spills_and_fills_back() {
        let (row, window) = (2048, 512);
        let kv = CpuKvArenas::new(1, row, window, 2).expect("a pool");
        let run = 24;
        assert!(run as u64 * kv.block_bytes() > CPU_TIER_COPY_BYTES);
        let bytes = 32 * kv.block_bytes() * 2;
        let mut tier = CpuKvTier::create(&kv, &std::env::temp_dir(), bytes).expect("the tier");
        let backend = CpuBackend::new();
        let mut seat = kv.record().expect("a record");
        let keys: Vec<u16> = (0..window * row).map(|cell| cell as u16 ^ 0x1e1e).collect();
        let values: Vec<u16> = (0..window * row).map(|cell| cell as u16 ^ 0xa7a7).collect();
        seat.copy_in(0, Side::Keys, &keys).expect("written");
        seat.copy_in(0, Side::Values, &values).expect("written");
        assert_eq!(
            tier.spill(&backend, seat.region(), run, run)
                .expect("spilled"),
            run
        );
        seat.refresh().expect("the row read again");
        assert!(seat.on_tier());
        assert_eq!(
            tier.fill_back(&backend, seat.region()).expect("filled"),
            run
        );
        seat.refresh().expect("the row read again");
        assert!(!seat.on_tier());
        assert!(seat.copy_out(0, Side::Keys, window).expect("read") == keys);
        assert!(seat.copy_out(0, Side::Values, window).expect("read") == values);
    }

    /// **A promised seat's blocks on the tier come back ahead of need, an idle seat's stay** ([`CpuKvTier::fill_ahead`],
    /// the shared `SeatPool::fill_ahead` over the load's account): a record of 128 blocks (four extents) spills 80 of
    /// them as one run across two extent edges, beside another record that holds its whole window. Promised nothing
    /// it is filled nothing; promised, the card's free blocks past the high free-room mark (34: twice the keep tail
    /// of a 256-position pass and one) come back, 46, and a second ask moves nothing (no block goes back and forth);
    /// the other record gone, its extents given back, the last 34 come back onto extents the fill backs from the
    /// account, and the seat's cells are what they were.
    ///
    /// **Mutation caught:** a place resolved only inside the extent of the block a copy names (the run across an
    /// extent's edge fails: nothing spills); a fill asked for an idle seat; a fill over a host with no account (the
    /// last ask backs nothing and fills nothing).
    #[test]
    fn a_promised_seats_tier_blocks_come_back_ahead_of_need() {
        let ledger = tenta_cache::device_ledger::DeviceLedger::new();
        let granule = crate::placement::page_bytes().max(1);
        let account = std::sync::Arc::new(ledger.account(1 << 30, granule).expect("an account"));
        // one layer of 2048 elements, a window of 2048 positions: 128 blocks a record, four extents of 32
        let (row, window) = (2048, 2048);
        let kv = CpuKvArenas::new(1, row, window, 2).expect("a pool");
        kv.adopt_account(Some(std::sync::Arc::clone(&account)))
            .expect("no extent yet");
        let slots = 96;
        let bytes = slots * kv.block_bytes() * 2;
        let mut tier = CpuKvTier::create(&kv, &std::env::temp_dir(), bytes).expect("the tier");
        let backend = CpuBackend::new();
        let mut seat = kv.record().expect("a record");
        let other = kv.record().expect("a record");
        let cells: Vec<u16> = (0..window * row).map(|cell| cell as u16 ^ 0x6b6b).collect();
        seat.copy_in(0, Side::Keys, &cells).expect("written");
        let (region, beside) = (seat.region(), other.region());
        assert_eq!(tier.spill(&backend, region, 100, 80).expect("spilled"), 80);
        assert_eq!(tier.figures(), (slots, slots - 80, 0));
        let high = 2 * (CPU_PROMPT_PASS / 16 + 1);
        let mut fill = |granted: &[(usize, usize)]| {
            let filled = tier.fill_ahead(&backend, granted).expect("asked");
            (filled, tier.figures().1)
        };
        assert_eq!(
            fill(&[(region, 0), (beside, window)]),
            (0, slots - 80),
            "an idle seat is filled nothing"
        );
        let both = [(region, window), (beside, window)];
        assert_eq!(fill(&both), (80 - high, slots - high as u64));
        assert_eq!(
            fill(&both),
            (0, slots - high as u64),
            "nothing goes back and forth"
        );
        drop(other);
        assert_eq!(
            fill(&[(region, window)]),
            (high, slots),
            "the last blocks come back onto extents the fill backs"
        );
        seat.refresh().expect("the row read again");
        assert!(!seat.on_tier());
        assert!(seat.copy_out(0, Side::Keys, window).expect("read") == cells);
    }

    /// **The seat the tier is promised to is filled back as far as its request writes, not its window**
    /// ([`state_promises`] says the host's promise to the table, `BlockTable::bound_the_tiered_writes`): the CPU
    /// promises the table a seat's whole window, here 128 blocks to a record that holds 64, 40 of them on the tier.
    /// The host promised the request 1040 positions, one block past what it holds, so every one of the 40 comes back
    /// (the fill backs the extents); promised its whole window by the host too, the 64 blocks it still writes are
    /// kept from its own fill and only the free blocks past them come back.
    ///
    /// **Mutation caught:** the host's promise not said to the table (the first seat is filled as the second).
    #[test]
    fn the_tiered_seat_is_filled_as_far_as_its_request_writes() {
        let filled_under = |promise: usize| {
            let ledger = tenta_cache::device_ledger::DeviceLedger::new();
            let granule = crate::placement::page_bytes().max(1);
            let account =
                std::sync::Arc::new(ledger.account(1 << 30, granule).expect("an account"));
            let (row, window) = (2048, 2048);
            let kv = CpuKvArenas::new(1, row, window, 2).expect("a pool");
            kv.adopt_account(Some(std::sync::Arc::clone(&account)))
                .expect("no extent yet");
            let slots = 96;
            let bytes = slots * kv.block_bytes() * 2;
            let mut tier = CpuKvTier::create(&kv, &std::env::temp_dir(), bytes).expect("the tier");
            let backend = CpuBackend::new();
            let mut seat = kv.record_through(1024).expect("a record");
            let cells: Vec<u16> = (0..1024 * row).map(|cell| cell as u16 ^ 0x2d2d).collect();
            seat.copy_in(0, Side::Keys, &cells).expect("written");
            let region = seat.region();
            kv.hold_the_store_for_one_region(100, CPU_PROMPT_PASS / 16 + 1)
                .expect("the tier's rule");
            assert_eq!(
                kv.promise(region, window, CPU_PROMPT_PASS / 16 + 1)
                    .expect("asked"),
                None,
                "the whole window, past the rule's card: tiered"
            );
            assert_eq!(tier.spill(&backend, region, 50, 40).expect("spilled"), 40);
            let filled = tier
                .fill_ahead(&backend, &[(region, promise)])
                .expect("asked");
            seat.refresh().expect("the row read again");
            if !seat.on_tier() {
                assert!(seat.copy_out(0, Side::Keys, 1024).expect("read") == cells);
            }
            (filled, seat.on_tier())
        };
        assert_eq!(filled_under(1040), (40, false));
        let (filled, on_tier) = filled_under(2048);
        assert!(
            filled < 40 && on_tier,
            "a request that writes its whole window keeps its room: {filled}"
        );
    }

    /// **A fill for a write is backed a block where the card has no free one** ([`CpuKvTier::write_ready`]): a record
    /// of three blocks leaves for the tier whole, other records take every free block of the backed extents, and the
    /// record's step at a base inside its third block asks the write's word. The record holds no card block to give
    /// and the table no free one, yet the pool has an extent not backed: one is backed, the fill lands in it, and the
    /// word answers ready with the block on the card and the two below it still on the tier.
    ///
    /// **Mutation caught:** no block backed before the word (it answers the room's refusal, `pool_room_short`, with
    /// room left in the pool).
    #[test]
    fn a_fill_for_a_write_is_backed_a_block_where_the_card_has_no_free_one() {
        // one layer of 2048 elements, a window of 512 positions: an extent a record
        let (row, window) = (2048, 512);
        let kv = CpuKvArenas::new(1, row, window, 4).expect("a pool");
        let bytes = 8 * kv.block_bytes() * 2;
        let mut tier = CpuKvTier::create(&kv, &std::env::temp_dir(), bytes).expect("the tier");
        let backend = CpuBackend::new();
        let _first = kv.record().expect("a record");
        let mut seat = kv.record_through(48).expect("a record");
        let cells: Vec<u16> = (0..48 * row).map(|cell| cell as u16 ^ 0x3c3c).collect();
        seat.copy_in(0, Side::Keys, &cells).expect("written");
        assert_eq!(
            tier.spill(&backend, seat.region(), 3, 3).expect("spilled"),
            3
        );
        let mut takers = Vec::new();
        while kv.free_blocks() > 0 {
            let blocks = kv.free_blocks().min(window / 16);
            takers.push(kv.record_through(blocks * 16).expect("a record"));
        }
        let backed = kv.backed_extents();
        assert!(
            backed * kv.extent_blocks() < kv.card_blocks(),
            "an extent is left to back"
        );
        let filled = || kv.with_pool(|pool| pool.spill_jobs.filled).unwrap_or(0);
        let before = filled();
        let region = seat.region();
        crate::seat_lifecycle::make_write_ready(&mut seat, || {
            tier.write_ready(&backend, region, 40)
        })
        .expect("the write's word");
        assert_eq!(filled() - before, 1);
        assert_eq!(kv.backed_extents(), backed + 1);
        let card = kv.card_blocks();
        assert_eq!(
            seat.blocks()
                .iter()
                .map(|block| (*block as usize) < card)
                .collect::<Vec<_>>(),
            [false, false, true]
        );
        assert_eq!(tier.figures().2, 0);
    }

    /// **The idle give-back counts an extent only once its unmap happened, and a give-back a transfer refused is
    /// asked again at the next settle** (the review of 1d5006fae, Medium 2): two records of an extent each on an
    /// account; with a spill of the second record's blocks in flight, releasing a record is predicted to free no
    /// extent (`freed_by_releasing` is zero), and the first's release unmaps nothing (both extents backed and charged:
    /// the compaction is refused while the transfer runs); the transfer cancelled, the settle asks again and gives the
    /// top extent back with its grants, the second record's cells moved below with it, and a settle with nothing owed
    /// gives nothing.
    ///
    /// **Mutation caught:** a prediction that counts the extent while the transfer is in flight, a give-back owed to
    /// no one (the top extent stays mapped after the settle).
    #[test]
    fn an_idle_give_back_counts_an_extent_only_once_unmapped_and_asks_again_at_the_settle() {
        let ledger = tenta_cache::device_ledger::DeviceLedger::new();
        let granule = crate::placement::page_bytes().max(1);
        let account = std::sync::Arc::new(ledger.account(1 << 30, granule).expect("an account"));
        // one layer of 2048 elements, a window of 512 positions: an extent a record, two arenas
        let (row, window) = (2048, 512);
        let kv = CpuKvArenas::new(1, row, window, 2).expect("a pool");
        kv.adopt_account(Some(std::sync::Arc::clone(&account)))
            .expect("no extent yet");
        let extent = 2 * kv.extent_plane_bytes().div_ceil(granule) * granule;
        let _tier = CpuKvTier::create(&kv, &std::env::temp_dir(), 8 * kv.block_bytes() * 2)
            .expect("the tier");
        let first = kv.record().expect("a record");
        let mut second = kv.record().expect("a record");
        let cells: Vec<u16> = (0..window * row).map(|cell| cell as u16 ^ 0x3c3c).collect();
        second.copy_in(0, Side::Keys, &cells).expect("written");
        assert_eq!(
            kv.freed_by_releasing(kv.record_blocks())
                .expect("a prediction"),
            extent,
            "at rest, a release unmaps an extent"
        );
        // a spill of four of the second's blocks in flight
        let plan = kv
            .with_pool(|pool| pool.table.plan_spill_in_order(&[(second.region(), 4)], 4))
            .expect("a table")
            .expect("a planned spill")
            .pop()
            .expect("a plan of the region");
        assert_eq!(
            kv.freed_by_releasing(kv.record_blocks())
                .expect("a prediction"),
            0,
            "nothing unmaps while it runs"
        );
        drop(first);
        assert_eq!(
            (kv.backed_extents(), account.own_mapped()),
            (2, 2 * extent),
            "nothing given back, nothing counted"
        );
        kv.with_pool(|pool| pool.table.cancel_spill(plan))
            .expect("a table");
        assert_eq!(kv.settle_give_back(), extent, "the settle asks again");
        second.refresh().expect("the row read again");
        assert_eq!(
            (
                kv.backed_extents(),
                account.own_mapped(),
                second.blocks().to_vec()
            ),
            (1, extent, (0..32).collect::<Vec<u32>>())
        );
        assert!(second.copy_out(0, Side::Keys, window).expect("read") == cells);
        assert_eq!(kv.settle_give_back(), 0, "nothing owed");
    }

    /// **The idle give-back's prediction is refused by name where a block of the pool has a second holder** (the
    /// review of 1d5006fae): it holds only while a publish is a copy; a record's first block shared by a handle makes
    /// `freed_by_releasing` answer `a-block-has-a-second-holder`, and the handle given back makes it count again.
    ///
    /// **Mutation caught:** a prediction that counts a shared block's extent as freed (no refusal).
    #[test]
    fn the_give_back_prediction_is_refused_by_name_where_a_block_has_a_second_holder() {
        let ledger = tenta_cache::device_ledger::DeviceLedger::new();
        let granule = crate::placement::page_bytes().max(1);
        let account = std::sync::Arc::new(ledger.account(1 << 30, granule).expect("an account"));
        let (row, window) = (2048, 512);
        let kv = CpuKvArenas::new(1, row, window, 2).expect("a pool");
        kv.adopt_account(Some(std::sync::Arc::clone(&account)))
            .expect("no extent yet");
        let record = kv.record().expect("a record");
        let cells: Vec<u16> = (0..window * row).map(|cell| cell as u16).collect();
        record.copy_in(0, Side::Keys, &cells).expect("written");
        let shared = kv
            .with_pool(|pool| pool.table.share(record.region(), 1))
            .expect("a table")
            .expect("a handle of one block");
        let refused = kv
            .freed_by_releasing(kv.record_blocks())
            .expect_err("a second holder");
        assert!(
            refused
                .to_string()
                .starts_with("a-block-has-a-second-holder: "),
            "{refused}"
        );
        kv.with_pool(|pool| pool.table.unshare(&shared))
            .expect("a table")
            .expect("given back");
        assert!(
            kv.freed_by_releasing(kv.record_blocks()).is_ok(),
            "counted again"
        );
    }

    /// **A spilled seat's copy-out, zero and copy-in never reach the blocks its spill gave up**: seat A spills its
    /// blocks 0-3, seat B, made after the spill, is handed exactly those blocks and writes every cell of them, and A, its cached row never
    /// read again, is then copied out (a park), zeroed (a spare) and written (a restore). Every road re-reads A's row
    /// through the one place they share (`KvRecord::row_now`), finds its blocks on the disk tier and is refused by
    /// name; B's bits are untouched and none of its cells is ever returned to A. The kernels' reading and writing
    /// refuse A the same way.
    ///
    /// **Mutation caught:** any of the three roads (or a pass's reading or writing) through A's cached stretches: the
    /// copy-out returns B's cells, the zero wipes B's blocks, the copy-in overwrites them.
    #[test]
    fn a_spilled_seat_never_reads_or_writes_the_blocks_another_seat_took() {
        let kv = CpuKvArenas::new(1, 8, 96, 2).expect("a pool");
        let bytes = 8 * kv.block_bytes() * 2;
        let mut tier = CpuKvTier::create(&kv, &std::env::temp_dir(), bytes).expect("the tier");
        let backend = CpuBackend::new();
        let row = kv.row();
        let a = kv.record().expect("seat A");
        let a_cells = vec![0x1111_u16; 96 * row];
        for side in [Side::Keys, Side::Values] {
            a.copy_in(0, side, &a_cells).expect("A written");
        }
        assert_eq!(a.blocks(), &[0, 1, 2, 3, 4, 5]);
        assert_eq!(tier.spill(&backend, a.region(), 4, 4).expect("spilled"), 4);
        // B is made after the spill and handed A's freed blocks (the lowest free, its run lengthened over them),
        // and writes every cell of its row, each its own number
        let mut b = kv.record_through(16).expect("seat B");
        kv.grow(&mut b, 80).expect("B grown");
        assert_eq!(
            b.blocks(),
            &[0, 1, 2, 3, 6],
            "B holds the blocks A's spill gave up"
        );
        let written = |side: Side| -> Vec<u16> {
            let base = if side == Side::Keys { 0x2000 } else { 0x6000 };
            (0..80 * row).map(|at| base + at as u16).collect()
        };
        for side in [Side::Keys, Side::Values] {
            b.copy_in(0, side, &written(side)).expect("B written");
        }
        let b_intact = |road: &str| {
            for side in [Side::Keys, Side::Values] {
                assert_eq!(
                    b.copy_out(0, side, 80).expect("B's copy"),
                    written(side),
                    "{road} left B's bits untouched"
                );
            }
        };
        b_intact("B's own write");
        // A's cached row still names blocks 0-3: every road reads it again and is refused
        let tiered = "a seat with blocks on the key/value disk tier";
        for side in [Side::Keys, Side::Values] {
            let refused = a.copy_out(0, side, 64).expect_err("A's park is refused");
            assert!(refused.to_string().contains(tiered), "{refused}");
        }
        b_intact("A's copy-out");
        let refused = a.zero().expect_err("A's zero is refused");
        assert!(refused.to_string().contains(tiered), "{refused}");
        b_intact("A's zero");
        let over = vec![0xFFFF_u16; 64 * row];
        for side in [Side::Keys, Side::Values] {
            let refused = a
                .copy_in(0, side, &over)
                .expect_err("A's restore is refused");
            assert!(refused.to_string().contains(tiered), "{refused}");
        }
        b_intact("A's copy-in");
        // a pass reads A's tier blocks only through the stream window, and writes none of them
        let reading = crate::kv_arena::Reading::of([&a]).expect("A's card extents locked");
        let refused = reading
            .runs(&a, 0, Side::Keys)
            .expect_err("A's runs in place are refused");
        assert!(refused.to_string().contains(tiered), "{refused}");
        drop(reading);
        let writes = [(&a, 0..1)];
        let mut writing = crate::kv_arena::Writing::of(&writes).expect("A's writing");
        let refused = writing
            .blocks_mut(&writes, 0)
            .err()
            .expect("a write into A's tier block is refused");
        assert!(refused.to_string().contains(tiered), "{refused}");
        drop(writing);
        b_intact("A's pass");
    }
}
