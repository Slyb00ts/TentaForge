// =============================================================================
// File: deep_store.rs
// Description: AMD's side of the shared queue over a host store and the key/value disk tier (tenta_pool_runtime::deep_queue): where a store block's bytes lie (the card's resolve of the pool's arenas, the store's own pages), the queue's limits, and the stage window a staged request's blocks are read into.
// Example: let deep = deep_store::open_below(&mut table, (&keys, &values), [key_block, value_block], &ask)?;
// =============================================================================

//! **The disk tier below a host store, AMD's device side** (ADR-0069's amendment of 2026-11-23,
//! `decisions/ADR-0069-amendment-2026-11-23-disk-below-the-host-store.md`, decisions 2 and 8).
//!
//! The queue itself is the shared [`DeepQueue`] (`tenta_pool_runtime::deep_queue`: a sink's and
//! a rise's copies on a host copy thread between the store's pages and the tier's file, their
//! fences marked, a failed queue taking no later job). What is AMD's here: a store block's
//! address ([`AmdResolve`], a store slot being registered at the address its pages have in the
//! pool's arenas), the store's pages as the queue's threads read and write them
//! ([`StorePages`]), the queue's limits ([`limits`]), and the stage window (decision 8,
//! [`StageWindow`], [`StageHold`]; the reads of the tier into it are the shared
//! `tenta_pool_runtime::stage_reads`).
//!
//! **One job table over two queues.** The card keeps its one table
//! (`tenta_pool_runtime::CardJobs`, in [`super::transfer::CardTransfer`]): a submission whose
//! copies name the tier is the deep queue's, and its fence carries the queue's mark, which no
//! SDMA submission index reaches, so the table's poll and wait come back to it. A queue lost
//! past [`TRANSFER_WAIT`] (a disk that stopped answering) marks the card as an SDMA queue lost
//! without a certain retirement does.

use crate::kernels::schedule::{AmdResolve, io_ordinary_busy, pool_refusal_error};
use crate::kernels::transfer::{COPIES_A_SUBMISSION, TRANSFER_WAIT, job_error};
use crate::memory::CacheArena;
use crate::memory::store_pages::StorePages;
use crate::queue::sdma::COPY_BYTES_MOST;
use std::io;
use std::sync::Arc;
use tenta_pool_runtime::deep_queue::{DeepQueue, DeepSide, DiskStoreAsk};
use tenta_pool_runtime::host_copy::{HostCopyDevice, HostCopyLimits, HostPlaces};
use tenta_pool_runtime::stage_reads::StageReads;
use tenta_pool_runtime::{DeviceAddr, DeviceErrors, JobError, PoolRefusal};

/// **A pool's stage window** (ADR-0069 amendment of 2026-11-23, decision 8): `extents` extents of
/// every key and value arena behind the store's, from the arenas' slot `first_slot`, that name
/// two sets of host pages, a row's arenas set `row_sets[row]` (`row % 2` but where a pass reads a
/// row again apart, `KvRows::stage_sets`). The sets' pages lie in the pool's
/// own reserved range past its arenas (placed and touched once at the load, released with the
/// range, which outlives every piece of every arena), so the tier's copy thread writes a
/// layer's slice of a staged seat's deep blocks into a set and that layer's kernels read it at
/// the arena's own address.
pub(crate) struct StageWindow {
    /// The sets as unmapped arenas over their pages: the keys' two, then the values' two.
    pub(crate) sets: [crate::memory::SlotArena; 4],
    /// The arenas' slot the window starts at.
    pub(crate) first_slot: usize,
    /// The window's extents in every arena.
    pub(crate) extents: usize,
    /// Blocks an extent.
    pub(crate) per_extent: usize,
    /// The set each row's arenas name (`kv_stage::StagedReads::run` reads a row's loads into it).
    pub(crate) row_sets: Vec<usize>,
}

impl std::fmt::Debug for StageWindow {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("StageWindow")
            .field("first_slot", &self.first_slot)
            .field("extents", &self.extents)
            .field("per_extent", &self.per_extent)
            .finish_non_exhaustive()
    }
}

impl StageWindow {
    /// The window's slots: the deep blocks one staged seat can name.
    #[must_use]
    pub(crate) const fn slots(&self) -> usize {
        self.extents * self.per_extent
    }

    /// The table entry of the window's first slot: the first block of the arenas' slot it
    /// starts at.
    #[must_use]
    pub(crate) const fn first_block(&self) -> usize {
        self.first_slot * self.per_extent
    }

    /// **Where the host writes window slot `slot` of an attention layer's keys (`values` false)
    /// or values**: the address in the layer's set and one block's bytes there.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn host_address(&self, layer: usize, values: bool, slot: usize) -> (u64, u64) {
        let set = &self.sets
            [usize::from(values) * 2 + self.row_sets.get(layer).copied().unwrap_or(layer % 2)];
        let block = set.slot_bytes() / self.per_extent.max(1) as u64;
        (set.va() + slot as u64 * block, block)
    }

    /// The sets' pages as the memory the tier's reads write: a run a set, the pool's range held.
    fn places(&self) -> StorePages {
        let runs: Vec<(u64, u64)> = self
            .sets
            .iter()
            .map(|set| (set.va(), self.extents as u64 * set.slot_bytes()))
            .collect();
        StorePages::of_runs(
            &runs,
            self.sets
                .iter()
                .map(crate::memory::SlotArena::shared_range)
                .collect(),
        )
    }
}

/// **AMD's queue over a card's host store and the disk tier below it.**
pub(crate) type AmdDeepQueue = DeepQueue<AmdResolve>;

/// **A store block's place and AMD's errors, for the deep queue**: the card's own resolve of
/// the pool's arenas answers where a store block's bytes lie in host memory (blocks only).
impl DeviceErrors for AmdResolve {
    type Error = io::Error;

    fn pool_refusal(refusal: PoolRefusal) -> io::Error {
        pool_refusal_error(refusal)
    }

    fn is_ordinary_busy(error: &io::Error) -> bool {
        io_ordinary_busy(error)
    }

    /// AMD's error as it is, as the card queue's.
    fn torn(error: io::Error) -> io::Error {
        error
    }
}

impl HostCopyDevice for AmdResolve {
    /// Nothing: the pool drains the compute queue before it starts a sink or a rise
    /// (`SeatPool::start_sink_job`, `start_rise_job`), and no pass maps a deep slot.
    fn finish_compute(&mut self) -> io::Result<()> {
        Ok(())
    }

    fn job_refused(error: JobError<io::Error>) -> io::Error {
        job_error(error)
    }

    /// The plain error of a queue lost uncertainly, as the card queue's: the plugin fences the
    /// model by it.
    fn lost(detail: String) -> io::Error {
        io::Error::other(detail)
    }
}

/// **The deep queue's limits on AMD**: the SDMA queue's own (a job's copies are cut once, for
/// either queue), no batch cap, and the transfer wait as the stall that loses it.
#[must_use]
pub(crate) const fn limits() -> HostCopyLimits {
    HostCopyLimits {
        copy_bytes_most: COPY_BYTES_MOST as u64,
        copies_a_submission: COPIES_A_SUBMISSION,
        max_batch_bytes: None,
        stall_is_loss: TRANSFER_WAIT,
    }
}

/// **Where `seat`'s blocks lie below a pool's host store** (a card test's reading of the disk
/// tier, of either engine): `(the tier's slots, its free slots, the seat's blocks there, the
/// blocks sinks and rises committed since the cut)`.
#[cfg(test)]
pub(crate) fn disk_tier_seat_of(
    pool: &tenta_pool_runtime::SeatPool,
    seat: usize,
) -> io::Result<(usize, usize, usize, u64)> {
    Ok((
        pool.table.deep_slots(),
        pool.table.deep_free(),
        pool.table.deep_held(seat).map_err(io::Error::other)?,
        pool.spill_jobs.shifted,
    ))
}

/// **How many of `seat`'s leading blocks lie in a pool's disk tier** (a card test's reading of
/// which blocks sank, not only how many).
#[cfg(test)]
pub(crate) fn deep_leading_seat_of(
    pool: &tenta_pool_runtime::SeatPool,
    seat: usize,
) -> io::Result<usize> {
    if pool.table.deep_slots() == 0 {
        return Ok(0);
    }
    let held = pool.table.held(seat).map_err(io::Error::other)?;
    let blocks = pool
        .table
        .region_blocks(seat, held)
        .map_err(io::Error::other)?;
    let from = pool
        .table
        .store_base()
        .saturating_add(pool.table.store_slots());
    Ok(blocks
        .iter()
        .take_while(|block| (**block as usize) >= from)
        .count())
}

/// **Gives a pool's table its deep slots and opens the tier under them**
/// ([`DeepQueue::open_below`]): the arenas `keys` then `values`, one block `block[0]` and
/// `block[1]` bytes, the queue over the store's pages as the arenas hold them now (the store is
/// reserved whole at load, so they are every page it will have). `None`, named on stderr, where
/// the table has no store or the bytes hold no slot; the table is then as it was.
///
/// # Errors
/// The table's refusal of the slots, a directory that takes no unnamed file, a generator that
/// gives no key for a sealed tier, or the copy thread's spawn refused.
pub(crate) fn open_below(
    table: &mut tenta_cache::BlockTable,
    (keys, values): (&[CacheArena], &[CacheArena]),
    block: [u64; 2],
    ask: &DiskStoreAsk,
) -> io::Result<Option<AmdDeepQueue>> {
    let block_bytes: Vec<u64> = std::iter::repeat_n(block[0], keys.len())
        .chain(std::iter::repeat_n(block[1], values.len()))
        .collect();
    DeepQueue::open_below(
        table,
        block_bytes,
        ask,
        limits(),
        "tenta-backend-amd",
        |geometry| {
            let vas: Vec<u64> = keys.iter().chain(values).map(CacheArena::va).collect();
            let places = StorePages::of(keys.iter().chain(values));
            DeepSide {
                resolve: AmdResolve::new(&vas, &geometry.block_bytes),
                store_bytes: places.bytes(),
                places: Arc::new(places),
            }
        },
    )
}

/// **A pool's stage window as its card holds it** (decision 8): the window and its sets as the
/// memory a staged pass's reads write.
pub(crate) struct StageHold {
    window: StageWindow,
    places: Arc<dyn HostPlaces>,
}

impl std::fmt::Debug for StageHold {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("StageHold")
            .field("window", &self.window)
            .finish_non_exhaustive()
    }
}

impl StageHold {
    /// The hold of `window`: the sets a staged seat's deep blocks are read into, a layer at a
    /// time.
    pub(crate) fn of(window: StageWindow) -> Self {
        Self {
            places: Arc::new(window.places()) as Arc<dyn HostPlaces>,
            window,
        }
    }

    /// The window.
    pub(crate) const fn window(&self) -> &StageWindow {
        &self.window
    }

    /// **What a staged pass reads the tier with** (the shared [`StageReads`]), for a model of
    /// `layers` attention layers, off `deep`'s hands: a layer's keys (arena `layer`) and values
    /// (arena `layers + layer`) into set `layer % 2`, the window's sets being the keys' two,
    /// then the values' two.
    ///
    /// # Errors
    /// A tier whose arenas are not `layers` layers', or whose queue was given up (the pool
    /// manager's fault by name: the request that needs it ends).
    pub(crate) fn reads(&self, deep: &AmdDeepQueue, layers: usize) -> io::Result<StageReads> {
        if deep.geometry().block_bytes.len() != layers * 2 {
            return Err(io::Error::other(
                "a staged pass whose layers are not the tier's arenas",
            ));
        }
        let va = |set: usize| DeviceAddr(self.window.sets[set].va());
        StageReads::over(
            deep,
            Arc::clone(&self.places),
            [[va(0), va(2)], [va(1), va(3)]],
        )?
        .ok_or_else(|| io::Error::other("a staged pass on a tier that holds no window"))
    }
}
