// =============================================================================
// File: kv_arena.rs
// Description: The CPU's key/value caches as blocked arenas of the shared seat pool (ADR-0069 B3, the CPU's device side): one key and one value arena an attention layer, cut into blocks of sixteen positions, handed out by the shared pool's block table; a seat holds a record (a region of the table and its row), never a plane; the kernels read a seat's positions through its row.
// Example: let pool = CpuKvArenas::new(layers, kv, window, ids)?; let record = pool.record()?;
// =============================================================================

//! **What a seat holds.** A [`KvRecord`]: its region of the load's [`CpuKvArenas`] and that region's row
//! of the shared block table (`tenta_pool_runtime::SeatPool`'s, the same table AMD and NVIDIA use).
//! Position `p` of the seat lives in block `row[p / 16]` at its row `p % 16`, in every attention
//! layer's key arena and value arena alike. A record maps its whole window when it is made, and gives
//! every block back when it is dropped, whatever road drops it (a retire, a spare freed, a failed make).
//!
//! **How an arena is backed** (ADR-0069 step 4, AMD's pool model: `extents: true` to the manager). An
//! arena is a run of extents of [`CPU_EXTENT_PLANE_BYTES`] (whole grains of the table's run grain
//! [`CPU_RUN_GRAIN`], `extent_blocks_of`), each one fallible allocation an arena; the shared pool backs them
//! as a prefix
//! (`tenta_pool_runtime::back_kv`, the table's limit the backed extents' blocks) and gives the top ones
//! back (`SeatPool::trim_shared_tail`, the compaction its relocation moves through the card half of
//! `copy_now`). On a load of one budget every extent of every arena is a grant of the load's account of
//! the device's ledger ([`CpuKvArenas::adopt_account`]), mapped when the extent is allocated and unmapped
//! when it is freed, so the blocks, not the windows, are the records of `P` the key/value cache takes; a
//! seat's own charge is the rest of it. An extent is zeroed when it is mapped, and a block a record is
//! handed in an extent mapped before is zeroed when it is handed. The table places a row's blocks in runs
//! of the grain (`BlockTable::with_run_grain`), so a record is one run an extent it touches.
//!
//! **How the kernels read a seat.** A view is the seat's runs of consecutive blocks of one extent,
//! each one slice of the extent's plane, resolved once a pass; a kernel reads position `p` of a run
//! at `(p − first) × row + offset`. A record of a whole window on consecutive blocks (every
//! production seat) is one run from position zero: the plane the seat held before the arenas,
//! addressed as it was. A record whose blocks interleave with another's reads one run a block.
//!
//! **Who may touch the bytes.** Each extent has its own reader-writer lock. A pass takes the
//! extents it appends to for writing (only the blocks its positions fall in, handed out as disjoint
//! slices: a decode step touches one block a seat, two seats never map one block, the CPU shares
//! none) and its seats' extents for reading while its attention runs, every extent once and in one
//! order (pool, then extent). Two seats share at most the extent where one's window ends and the
//! next one's begins, and never a block. The book (the table and the regions) has its own lock, always
//! taken before an extent's.

use crate::placement::CPU_CACHE_BLOCK_POSITIONS as BLOCK;
use std::collections::BTreeSet;
use std::io;
use std::ops::Range;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard};
use tenta_cache::device_ledger::Account;
use tenta_cache::kv_extents::KvExtents;
use tenta_cache::kv_table::KvTable;
use tenta_cache::one_budget::Grant;
use tenta_cache::{BlockTable, CacheGeometry};
use tenta_pool_runtime::{
    ArenaGeometry, ArenaId, ArenaKind, DeviceAddr, MapOutcome, SeatPool, Short,
};

/// **How many entries past a row's last mapped block the CPU's attention reads in a block table** (the bound
/// `BlockTable::SLACK_ENTRIES` holds every backend to): none. The CPU reads no table entry at all: a row's blocks are
/// copied from its mapped prefix alone (`grow` and `table_row`, `region_blocks(region, mapped)`), and its kernels read
/// slices built from those blocks (`Reading::runs`).
pub(crate) const TABLE_ENTRIES_READ_PAST: usize = 0;

// **Held to the shared table's bound in every build** (ADR-0069's one table): a kernel that reads further past a row
// than the table's slack fails to compile here, not on a card.
const _: () = assert!(
    BlockTable::SLACK_ENTRIES
        .checked_sub(TABLE_ENTRIES_READ_PAST)
        .is_some(),
    "the CPU's attention reads past a row further than the block table's slack"
);

/// **The bytes of one extent of one arena** (ADR-0069 step 4): a few megabytes, so a pool is backed and given
/// back finely and a seat's window lies in a handful of extents (a 7B's 64 blocks, a 0.8B's 128).
pub(crate) const CPU_EXTENT_PLANE_BYTES: u64 = 2 << 20;

/// **The run grain of the CPU's table** (`BlockTable::with_run_grain`): a row's blocks are placed in runs of
/// 32, since the CPU's kernels pay for every run they read (the diagnostic of 2026-11-23: block by block +15 to
/// +19 % on an eight-seat decode pass, 32 blocks +0.2 to +0.7 %). An extent is a whole number of grains.
pub(crate) const CPU_RUN_GRAIN: usize = 32;

fn invalid(reason: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, reason.into())
}

fn out_of_memory(reason: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::OutOfMemory, reason.into())
}

/// **Which arena of an attention layer.**
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Side {
    Keys,
    Values,
}

/// **A run of a seat's consecutive positions held in consecutive cells of one extent**: from
/// position `first`, `cells` its rows one after the other, as a seat's plane held them before the
/// arenas (`(position − first) × row + offset`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct KvRun<'a> {
    pub(crate) first: usize,
    pub(crate) cells: &'a [u16],
}

/// **A seat's positions of one arena, as the kernels read them**: its runs of consecutive blocks in
/// position order (a seat on consecutive blocks of one extent, every production seat, is one run
/// from position zero: the old plane) and the half-precision elements of a position.
#[derive(Clone, Copy, Debug)]
pub(crate) struct KvView<'a> {
    pub(crate) runs: &'a [KvRun<'a>],
    pub(crate) row: usize,
}

impl<'a> KvView<'a> {
    /// **The runs over `positions`**, in ascending position: each the positions of the run inside
    /// `positions`, the run's first position and its cells. A kernel reads position `p` of a span at
    /// `cells[(p − first) × row ..]`, the lookup resolved once a run.
    #[inline(always)]
    pub(crate) fn spans(
        self,
        positions: Range<usize>,
    ) -> impl Iterator<Item = (Range<usize>, usize, &'a [u16])> {
        let row = self.row.max(1);
        self.runs.iter().filter_map(move |run| {
            let from = positions.start.max(run.first);
            let to = positions.end.min(run.first + run.cells.len() / row);
            (from < to).then_some((from..to, run.first, run.cells))
        })
    }
}

/// **The table and the regions** of a pool, under the book's lock.
struct Book {
    /// The shared seat pool (its block table, a region a record); `None` for a model with no
    /// attention layer, whose records hold no block.
    pool: Option<SeatPool>,
    /// Whether each region is a record's.
    taken: Vec<bool>,
}

/// An extent's planes: one an arena (keys of every layer, then values), none while not backed.
type Planes = Vec<Vec<u16>>;

/// An extent's lock key: its pool's number and its index, the order a pass locks extents in.
type ExtentKey = (u64, usize);

/// **The stream window's place among the extents** (`CpuKvArenas::read`, `write`, the copy thread's
/// cells): past every extent index a block names, so no block of the card or the tier is ever the
/// window's.
const WINDOW: usize = usize::MAX;

/// The next pool's number: the order a pass locks extents of several pools in.
static NEXT_POOL: AtomicU64 = AtomicU64::new(0);

/// **One load's key/value pool**: its arenas' storage and the shared seat pool that hands out their
/// blocks.
pub(crate) struct CpuKvArenas {
    /// The pool's number (the lock order across pools).
    id: u64,
    /// The attention layers (two arenas each: keys, then values, as AMD numbers them).
    layers: usize,
    /// Half-precision elements one position of one layer holds.
    row: usize,
    /// Positions one record holds (the seat's window).
    capacity: usize,
    /// Blocks of one record's window.
    per_record: usize,
    /// The card's blocks: every record's window.
    pool_blocks: usize,
    /// Blocks of one extent ([`extent_blocks_of`]: whole grains within [`CPU_EXTENT_PLANE_BYTES`] of an arena).
    extent_blocks: usize,
    book: Mutex<Book>,
    /// **Every extent, each behind its own lock**: the extent's plane of every arena (keys of every
    /// layer, then values), none for an extent not backed (an extent the backing is mapping holds a
    /// plane for each arena mapped so far, an empty one for the others).
    extents: Vec<RwLock<Vec<Vec<u16>>>>,
    /// **The account the extents are grants of** (a load of one budget, set at its seal); `None` for a
    /// pool whose seats charge their windows (a test's, a load of another pool kind).
    account: Mutex<Option<Arc<Account>>>,
    /// **The grant of the window a seat's make prepaid** ([`Self::prepay`]) and the planes mapped from it, pending
    /// until the make settles ([`Self::settle_prepaid`]).
    pot: Mutex<Pot>,
    /// **A give-back owed** (the review of 1d5006fae, Medium 2): set where the last give-back left extents no block
    /// needs mapped (a transfer in flight refused the compaction, or the road refused), so the next settle of the
    /// load asks again ([`Self::settle_give_back`]).
    give_back_owed: std::sync::atomic::AtomicBool,
    /// **Each region's row generation**: bumped where the shared pool's spill roads send a region's
    /// changed row ([`Self::note_row`], the CPU's `send_row`), so a record reads its row again at
    /// its next pass ([`KvRecord::refresh`]) with one load an atomic, never a block.
    rows: Vec<AtomicU64>,
    /// **The bytes of one region's row in the table** (its entries, the table's slack included, four bytes each): where
    /// a sent row starts names its region.
    row_bytes: usize,
    /// **The stream window** (ADR-0069 B3 step 3): a plane of keys and a plane of values of one attention layer,
    /// `window_slots` whole blocks each, where a pass stages a streamed seat's blocks on the disk tier
    /// (`kv_stream`); empty until the load's tier makes it.
    window: RwLock<Planes>,
    /// The first block id that names a window slot (past the tier's ids: the copy queue reads it as the device's
    /// memory), zero before the window is made.
    window_first: AtomicU32,
    /// The window's slots, zero before it is made.
    window_slots: AtomicU32,
    /// **What a pass stages through** (the tier's copy queue and the window's figures), set by the load's tier and taken
    /// back when the tier goes (`kv_tier::CpuKvTier`'s drop: the queue's device holds this pool).
    stream: Mutex<Option<Arc<crate::kv_tier::StreamSource>>>,
}

impl std::fmt::Debug for CpuKvArenas {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("CpuKvArenas")
            .field("layers", &self.layers)
            .field("row", &self.row)
            .field("capacity", &self.capacity)
            .field("per_record", &self.per_record)
            .field("extents", &self.extents.len())
            .finish_non_exhaustive()
    }
}

impl CpuKvArenas {
    /// **A pool of `ids` records of `capacity` positions** over `layers` attention layers of `row`
    /// elements a position, nothing backed. The table addresses at most
    /// `BlockTable::MOST_ADDRESSABLE_BLOCKS` blocks, so a pool whose records would pass it holds as
    /// many whole records as fit (a record the table cannot hand out is answered as memory).
    pub(crate) fn new(
        layers: usize,
        row: usize,
        capacity: usize,
        ids: usize,
    ) -> io::Result<Arc<Self>> {
        if capacity == 0 || ids == 0 {
            return Err(invalid("a key/value pool of no positions or no records"));
        }
        let per_record = capacity.div_ceil(BLOCK);
        let extent_blocks = extent_blocks_of(row);
        let records = if layers == 0 || row == 0 {
            0
        } else {
            ids.min(BlockTable::MOST_ADDRESSABLE_BLOCKS / per_record)
        };
        // the card's blocks: every record's window (the table's own bound), the last extent past them
        // never handed out (`KvExtents::limit` stops at the pool's blocks)
        let pool_blocks = records * per_record;
        let extent_count = pool_blocks.div_ceil(extent_blocks);
        if layers > 0 && row > 0 && records == 0 {
            return Err(invalid(format!(
                "a window of {capacity} positions is past the {} blocks a pool's table addresses",
                BlockTable::MOST_ADDRESSABLE_BLOCKS
            )));
        }
        let pool = if records == 0 {
            None
        } else {
            let refused = |refusal: tenta_cache::CapacityRefusal| invalid(refusal.to_string());
            let geometry =
                CacheGeometry::new(per_record * BLOCK, ids, row, BLOCK).map_err(refused)?;
            let table = BlockTable::pooled(geometry, pool_blocks)
                .map_err(refused)?
                .with_run_grain(CPU_RUN_GRAIN);
            let extents = KvExtents {
                extent_blocks,
                slack_blocks: 0,
                extents: extent_count,
                pool_blocks,
                backed: 0,
                host_extents: 0,
            };
            let arenas = arena_geometry(layers, row, extent_blocks, extent_count);
            let mut pool = SeatPool::cut(KvTable::Whole(table), Some(extents), ids, None, &arenas);
            // nothing is backed: the table hands out no block until the backing maps its extent
            pool.table.limit_blocks(0).map_err(refused)?;
            Some(pool)
        };
        let extent_count = if records == 0 { 0 } else { extent_count };
        let row_bytes = match pool.as_ref().map(|pool| &pool.table) {
            Some(KvTable::Whole(table)) => table.row_entries() * 4,
            _ => 0,
        };
        let mut extents = Vec::new();
        extents
            .try_reserve_exact(extent_count)
            .map_err(|error| out_of_memory(error.to_string()))?;
        extents.resize_with(extent_count, || RwLock::new(Vec::new()));
        Ok(Arc::new(Self {
            id: NEXT_POOL.fetch_add(1, Ordering::Relaxed),
            layers,
            row,
            capacity,
            per_record,
            pool_blocks: if records == 0 { 0 } else { pool_blocks },
            extent_blocks,
            book: Mutex::new(Book {
                pool,
                taken: vec![false; ids],
            }),
            extents,
            account: Mutex::new(None),
            pot: Mutex::new(Pot::default()),
            give_back_owed: std::sync::atomic::AtomicBool::new(false),
            rows: (0..ids).map(|_| AtomicU64::new(0)).collect(),
            row_bytes,
            window: RwLock::new(Vec::new()),
            window_first: AtomicU32::new(0),
            window_slots: AtomicU32::new(0),
            stream: Mutex::new(None),
        }))
    }

    /// **Makes the stream window**: `slots` whole blocks of keys and of values of one layer, zeroed, named by block ids
    /// from `first` (past the tier's). Made once; `OutOfMemory` where the allocator refuses.
    pub(crate) fn make_window(&self, first: u32, slots: u32) -> io::Result<()> {
        let elements = (slots as usize)
            .checked_mul(BLOCK * self.row)
            .ok_or_else(|| invalid("a stream window past the address space"))?;
        let mut planes = self.window.write().unwrap_or_else(PoisonError::into_inner);
        if !planes.is_empty() {
            return Err(invalid("the stream window is made once"));
        }
        let mut made = Vec::with_capacity(2);
        for _ in 0..2 {
            let mut plane = Vec::new();
            plane
                .try_reserve_exact(elements)
                .map_err(|error| out_of_memory(error.to_string()))?;
            plane.resize(elements, 0_u16);
            made.push(plane);
        }
        *planes = made;
        self.window_first.store(first, Ordering::Release);
        self.window_slots.store(slots, Ordering::Release);
        Ok(())
    }

    /// **The stream window's slots** (zero before [`Self::make_window`]).
    pub(crate) fn window_slots(&self) -> u32 {
        self.window_slots.load(Ordering::Acquire)
    }

    /// **The stream window, read**: the planes a round's streamed blocks were staged into (a pass's
    /// kernels read them; the copy thread writes them only between rounds).
    pub(crate) fn window_read(&self) -> RwLockReadGuard<'_, Planes> {
        self.window.read().unwrap_or_else(PoisonError::into_inner)
    }

    /// The window plane of `side`.
    pub(crate) const fn window_plane(side: Side) -> usize {
        match side {
            Side::Keys => 0,
            Side::Values => 1,
        }
    }

    /// **The source a pass stages a streamed seat through**, where the load's tier set one.
    pub(crate) fn stream_source(&self) -> Option<Arc<crate::kv_tier::StreamSource>> {
        self.stream
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// **Sets (or, `None`, takes back) the stream source** (the load's tier, at its making and its drop).
    pub(crate) fn set_stream_source(&self, source: Option<Arc<crate::kv_tier::StreamSource>>) {
        *self.stream.lock().unwrap_or_else(PoisonError::into_inner) = source;
    }

    /// **Where the window's address range starts** in the flat space: past every arena.
    const fn window_base(&self) -> u64 {
        2 * self.layers as u64 * self.arena_span()
    }

    /// **The bytes of one window plane's address range.**
    fn window_span(&self) -> u64 {
        u64::from(self.window_slots.load(Ordering::Acquire)) * self.block_bytes()
    }

    /// **The window slot block id `block` names**, `None` for any other id.
    fn window_slot(&self, block: u32) -> Option<u32> {
        let (first, slots) = (
            self.window_first.load(Ordering::Acquire),
            self.window_slots.load(Ordering::Acquire),
        );
        block
            .checked_sub(first)
            .filter(|slot| slots > 0 && *slot < slots)
    }

    /// The positions one record holds.
    pub(crate) const fn capacity(&self) -> usize {
        self.capacity
    }

    /// The attention layers of the pool.
    pub(crate) const fn layers(&self) -> usize {
        self.layers
    }

    /// Half-precision elements one position of one layer holds.
    pub(crate) const fn row(&self) -> usize {
        self.row
    }

    /// The bytes of a whole block of one arena.
    pub(crate) const fn block_bytes(&self) -> u64 {
        (BLOCK * self.row * 2) as u64
    }

    /// **The card's blocks** (every record's window; the table's pool, the last extent's tail past them never handed
    /// out): the first store id of a pool given a store.
    pub(crate) const fn card_blocks(&self) -> usize {
        self.pool_blocks
    }

    /// **The bytes of one arena's address range** (every card block at a whole block's bytes): arena
    /// `a` starts at `a ×` this, so an address names its arena, block and byte alone (the copy
    /// thread's [`HostPlaces`] reads nothing else).
    const fn arena_span(&self) -> u64 {
        ((self.extents.len() * self.extent_blocks) as u64) * self.block_bytes()
    }

    /// **Region `region`'s row changed in the table** (a spill or a fill committed): its record
    /// reads the row again before its next pass.
    pub(crate) fn note_row(&self, region: usize) {
        if let Some(generation) = self.rows.get(region) {
            generation.fetch_add(1, Ordering::Release);
        }
    }

    /// **The region whose row starts `at` bytes into the table changed** (a row the spill roads
    /// send: a row is the table's entries of a region, four bytes each).
    pub(crate) fn note_row_at(&self, at: usize) {
        if self.row_bytes > 0 && at.is_multiple_of(self.row_bytes) {
            self.note_row(at / self.row_bytes);
        }
    }

    /// **The shared seat pool, lent to `call` under the book's lock** (the spill roads: a job
    /// started, landed and committed in one lending); `None` for a pool with no table.
    pub(crate) fn with_pool<R>(&self, call: impl FnOnce(&mut SeatPool) -> R) -> Option<R> {
        self.book().pool.as_mut().map(call)
    }

    /// The elements of one extent of one arena.
    const fn extent_elements(&self) -> usize {
        self.extent_blocks * BLOCK * self.row
    }

    /// Where block `block` lies: its extent, its index there and its first element there.
    const fn place(&self, block: u32) -> (usize, usize, usize) {
        let block = block as usize;
        let within = block % self.extent_blocks;
        (
            block / self.extent_blocks,
            within,
            within * BLOCK * self.row,
        )
    }

    /// The elements every block holds (an extent is whole blocks).
    const fn block_elements(&self, _block: u32) -> usize {
        BLOCK * self.row
    }

    /// **Moves the mapped extents to `account`** (a load that joins the device's one budget with its pool
    /// backed already, a test's rejoin): each mapped plane unmapped from the account it was a grant of and
    /// granted and mapped on `account`, which the pool's extents are grants of from then on.
    ///
    /// # Errors
    /// The new account's refusal of a plane; the planes before it are its grants already.
    pub(crate) fn adopt_account(
        &self,
        account: Option<Arc<Account>>,
    ) -> Result<(), tenta_cache::one_budget::Shortfall> {
        let bytes = self.extent_plane_bytes();
        let planes = (0..self.extents.len())
            .map(|extent| {
                self.read(extent).map_or(0, |planes| {
                    planes.iter().filter(|plane| !plane.is_empty()).count()
                })
            })
            .sum::<usize>();
        let previous = std::mem::replace(
            &mut *self.account.lock().unwrap_or_else(PoisonError::into_inner),
            account.clone(),
        );
        for _ in 0..planes {
            if let Some(previous) = previous.as_ref() {
                previous.unmapped(charged(bytes, previous.granule()));
            }
            if let Some(account) = account.as_ref() {
                account.mapped(account.request(bytes)?);
            }
        }
        Ok(())
    }

    /// The account the extents are grants of, where the load set one.
    pub(crate) fn account(&self) -> Option<Arc<Account>> {
        self.account
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// **What one record's blocks take of the account** (a promise is a record's blocks, as AMD's): its window's
    /// blocks in every arena, in whole granules of `granule`. The extents past them (at most one partial extent an
    /// arena, once a pool) are the pool's own, charged as they are backed.
    pub(crate) fn record_charge(&self, granule: u64) -> u64 {
        charged(
            (self.per_record * BLOCK * self.row * 2 * 2 * self.layers) as u64,
            granule,
        )
    }

    /// **What the account is charged for the extents `blocks` blocks need backed now** (a growth's, a seat's whole
    /// window's, and what the promises still to map hold, `seat_lifecycle::promise_hold`): the shared pool's rule
    /// (`SeatPool::store_promise_shortfall`'s): the table's free blocks below its limit first, then only the extents past
    /// it that the rest reaches (`KvExtents::extents_for` from the table's `block_limit`), each the pool's
    /// `extent_charge` of the account. Zero where the free blocks hold them.
    pub(crate) fn backing_for_blocks(&self, blocks: u64) -> u64 {
        self.backing_after_releasing(blocks, 0)
    }

    /// The blocks a record's whole window holds.
    pub(crate) const fn record_blocks(&self) -> usize {
        self.per_record
    }

    /// **What [`Self::backing_for_blocks`] would answer for `promised` blocks once records holding `released` blocks
    /// are released and the give-back unmaps what no block needs** (the review of ace4026af, its High: a give-back that
    /// unmaps an extent whose free blocks the promises counted raises their hold): the released blocks go free, the
    /// extents [`Self::freed_by_releasing`] counts are unmapped with their free blocks (none while a transfer is in
    /// flight), and the shared rule is read over the table's limit and free blocks after them. `released` zero is the
    /// pool as it stands. Counted in blocks, so a record a growth mapped partway counts what it holds.
    pub(crate) fn backing_after_releasing(&self, promised: u64, released: usize) -> u64 {
        let account = self.account();
        let book = self.book();
        let (Some(pool), Ok(promised)) = (book.pool.as_ref(), usize::try_from(promised)) else {
            return 0;
        };
        let in_use = pool.table.blocks_in_use();
        let freed = released.min(in_use);
        let (limit, backed, free) = match pool.extents {
            Some(extents)
                if freed > 0 && pool.landing_blocks() == 0 && pool.leaving_blocks() == 0 =>
            {
                let past =
                    |blocks: usize| extents.backed.saturating_sub(extents.extents_for(blocks));
                let unmapped = past(in_use - freed).saturating_sub(past(in_use));
                let backed = extents.backed - unmapped;
                let limit = extents.limit(backed).min(pool.table.block_limit());
                let lost = pool.table.block_limit() - limit;
                (
                    limit,
                    backed,
                    (pool.table.free_blocks() + freed).saturating_sub(lost),
                )
            }
            Some(extents) => (
                pool.table.block_limit(),
                extents.backed,
                pool.table.free_blocks() + freed,
            ),
            None => return 0,
        };
        let short = promised.saturating_sub(free);
        let Some(extents) = pool.extents.filter(|_| short > 0) else {
            return 0;
        };
        let more = extents
            .extents_for(limit.saturating_add(short))
            .saturating_sub(backed) as u64;
        more.saturating_mul(pool.extent_charge(account.as_deref()))
    }

    /// **States the pool's extents on stderr at the load's seal** (the start line's parts): blocks an extent, bytes a
    /// plane, the arenas and extents, and the most the extents charge the account past the records' blocks (one
    /// partial extent an arena, once a pool, ruling (a) of 2026-11-23).
    pub(crate) fn note_extents(&self, granule: u64) {
        if tenta_device::startup_output::compact() {
            return;
        }
        eprintln!(
            "tenta-backend-cpu kv_extents extent_blocks={} plane_bytes={} arenas={} extents={} past_records_at_most={}",
            self.extent_blocks,
            self.extent_plane_bytes(),
            2 * self.layers,
            self.extents.len(),
            self.partial_extent_charge(granule)
        );
    }

    /// **The most the pool's extents charge past its records' blocks**: one extent of every arena (the
    /// partial extent a pool's top may be), whatever its seats.
    pub(crate) fn partial_extent_charge(&self, granule: u64) -> u64 {
        charged(self.extent_plane_bytes(), granule).saturating_mul(2 * self.layers as u64)
    }

    /// **What the pool's extents charge past the blocks of `records` whole-window records** packed from block zero
    /// (tests: the figure a one-budget load's account holds beside its seats' records): the extents their blocks
    /// span, every arena, less the records' own blocks.
    #[cfg(test)]
    pub(crate) fn extents_past_records(&self, records: usize, granule: u64) -> u64 {
        let extents = (records * self.per_record).div_ceil(self.extent_blocks.max(1)) as u64;
        (extents * 2 * self.layers as u64 * charged(self.extent_plane_bytes(), granule))
            .saturating_sub(records as u64 * self.record_charge(granule))
    }

    /// The bytes one extent of one arena holds.
    pub(crate) const fn extent_plane_bytes(&self) -> u64 {
        (self.extent_elements() * 2) as u64
    }

    /// **Whether extent `extent` is mapped in every arena**.
    fn mapped(&self, extent: usize) -> bool {
        self.read(extent).is_some_and(|planes| {
            !planes.is_empty() && planes.iter().all(|plane| !plane.is_empty())
        })
    }

    /// **Maps extent `index` in every arena, in arena order** (the device side of `PoolArena::map_extent`):
    /// each arena's plane allocated zeroed against a grant of `account` where the pool has one. The first
    /// arena the account or the allocator refuses ends the call with `NeedsRoom`, the arenas before it
    /// keeping their planes; an arena already mapped takes nothing, so asking again resumes there.
    ///
    /// **The rule of an extent mapped partway: a plane is charged exactly while it is held.** The planes mapped before
    /// the refusal keep their grants while the shared road retries (a give-back of spare records, then this call
    /// again, which resumes at the refused arena); the road that ends short unmaps the extent whole
    /// (`seat_pool`'s short step, `[mapped_to, reached)`), and [`Self::unmap_extent`] gives every held plane's grant
    /// back (a prepaid plane's part cancelled to its seat's grant). The refused arena's own grant is never kept.
    /// Nothing reads a partway extent meanwhile: no row names its blocks, and a copy naming one of its empty planes is
    /// refused by name ([`backed_cells`]).
    ///
    /// # Errors
    /// An extent past the pool's.
    pub(crate) fn map_extent(
        &self,
        index: u32,
        account: Option<&Account>,
    ) -> io::Result<MapOutcome> {
        let extent = index as usize;
        let mut planes = self
            .write(extent)
            .filter(|_| extent < self.extents.len())
            .ok_or_else(|| invalid("an extent past the key/value pool's"))?;
        if planes.is_empty() {
            planes.resize_with(2 * self.layers, Vec::new);
        }
        let bytes = self.extent_plane_bytes();
        let mut mapped = false;
        for (arena, plane) in planes.iter_mut().enumerate() {
            if !plane.is_empty() {
                continue;
            }
            let arena = ArenaId(u32::try_from(arena).unwrap_or(u32::MAX));
            #[cfg(test)]
            if PLANE_REFUSED_FOR_TEST.with(|at| match at.get() {
                0 => false,
                1 => true,
                left => {
                    at.set(left - 1);
                    false
                }
            }) {
                return Ok(MapOutcome::NeedsRoom {
                    arena,
                    short: Short::Device,
                });
            }
            // a plane of a seat's prepaid window is a part of its grant, pending with the seat's
            let prepaid = account.and_then(|account| {
                self.pot()
                    .prepaid
                    .as_mut()
                    .and_then(|window| window.split(charged(bytes, account.granule())))
            });
            if let Some(part) = prepaid {
                let mut made = Vec::new();
                if made.try_reserve_exact(self.extent_elements()).is_err() {
                    if let Some(account) = account {
                        account.cancelled(part);
                    }
                    return Ok(MapOutcome::NeedsRoom {
                        arena,
                        short: Short::Device,
                    });
                }
                made.resize(self.extent_elements(), 0_u16);
                *plane = made;
                #[cfg(test)]
                PLANES_MAPPED_FOR_TEST.with(|count| count.set(count.get() + 1));
                self.pot().pending.push((extent, part));
                mapped = true;
                continue;
            }
            let grant = match account.map(|account| account.request(bytes)).transpose() {
                Ok(grant) => grant,
                Err(short) => {
                    return Ok(MapOutcome::NeedsRoom {
                        arena,
                        short: Short::Ledger(short),
                    });
                }
            };
            let mut made = Vec::new();
            if made.try_reserve_exact(self.extent_elements()).is_err() {
                if let (Some(account), Some(grant)) = (account, grant) {
                    let _ = account.refused(
                        grant,
                        tenta_cache::device_ledger::RoomSource::free_now(
                            &crate::memory_budget::CpuRoom::default(),
                        ),
                    );
                }
                return Ok(MapOutcome::NeedsRoom {
                    arena,
                    short: Short::Device,
                });
            }
            made.resize(self.extent_elements(), 0_u16);
            *plane = made;
            if let (Some(account), Some(grant)) = (account, grant) {
                account.mapped(grant);
            }
            mapped = true;
        }
        Ok(if mapped {
            MapOutcome::Mapped
        } else {
            MapOutcome::WasMapped
        })
    }

    /// **Gives extent `index` back in every arena that holds it** (the device side of
    /// `PoolArena::unmap_extent`): each plane freed and its bytes unmapped from `account`; `false` where no
    /// arena held it.
    pub(crate) fn unmap_extent(&self, index: u32, account: Option<&Account>) -> bool {
        let Some(mut planes) = self
            .write(index as usize)
            .filter(|_| (index as usize) < self.extents.len())
        else {
            return false;
        };
        let held = planes.iter().filter(|plane| !plane.is_empty()).count();
        *planes = Vec::new();
        if let Some(account) = account {
            // a plane of a make not settled yet cancels its part of the seat's grant; any other is unmapped
            let parts: Vec<Grant> = {
                let mut pot = self.pot();
                let (parts, kept) = std::mem::take(&mut pot.pending)
                    .into_iter()
                    .partition(|(at, _)| *at == index as usize);
                pot.pending = kept;
                parts.into_iter().map(|(_, grant)| grant).collect()
            };
            let unmapped = held.saturating_sub(parts.len());
            for part in parts {
                account.cancelled(part);
            }
            for _ in 0..unmapped {
                account.unmapped(charged(self.extent_plane_bytes(), account.granule()));
            }
        }
        held > 0
    }

    /// **The card half of a copy** (`ComputeOrder::copy_now`): `bytes` from `src` to `dst`, both cells of the
    /// card's extents (a relocation's move), the extents' own locks taken in the pool's order; a copy naming
    /// the stream window or anything past the card is refused by name.
    ///
    /// # Errors
    /// A range that is not whole cells of a backed card extent.
    pub(crate) fn copy_card(&self, dst: DeviceAddr, src: DeviceAddr, bytes: u64) -> io::Result<()> {
        let (to, from) = (
            self.cells_or_refused(dst, bytes)?,
            self.cells_or_refused(src, bytes)?,
        );
        if to.extent == WINDOW || from.extent == WINDOW {
            return Err(invalid("a card copy names the stream window"));
        }
        tenta_pool_runtime::host_copy::HostPlaces::copy(self, dst, src, bytes)
    }

    /// **The arena of attention layer `layer`'s `side`** (the manager's numbering: keys of every layer, then values).
    pub(crate) const fn arena_of(&self, layer: usize, side: Side) -> usize {
        self.arena(layer, side)
    }

    /// The plane index of `side`'s arena of attention layer `layer` in an extent.
    const fn arena(&self, layer: usize, side: Side) -> usize {
        match side {
            Side::Keys => layer,
            Side::Values => self.layers + layer,
        }
    }

    fn book(&self) -> std::sync::MutexGuard<'_, Book> {
        self.book.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn write(&self, extent: usize) -> Option<RwLockWriteGuard<'_, Vec<Vec<u16>>>> {
        if extent == WINDOW {
            return Some(self.window.write().unwrap_or_else(PoisonError::into_inner));
        }
        self.extents
            .get(extent)
            .map(|lock| lock.write().unwrap_or_else(PoisonError::into_inner))
    }

    fn read(&self, extent: usize) -> Option<RwLockReadGuard<'_, Vec<Vec<u16>>>> {
        if extent == WINDOW {
            return Some(self.window_read());
        }
        self.extents
            .get(extent)
            .map(|lock| lock.read().unwrap_or_else(PoisonError::into_inner))
    }

    /// **A record holding the whole window**: a free region, every block of the window mapped,
    /// each block's extent backed (a block of an extent already backed zeroed: the caps' zeroed
    /// map). A pool with no region free, a table that cannot hand out the window, or memory the
    /// allocator refuses is answered `OutOfMemory`, nothing held.
    pub(crate) fn record(self: &Arc<Self>) -> io::Result<KvRecord> {
        self.record_through(self.capacity)
    }

    /// **A record holding the first `positions` of a window** (whole blocks), as [`Self::record`].
    pub(crate) fn record_through(self: &Arc<Self>, positions: usize) -> io::Result<KvRecord> {
        #[cfg(test)]
        if RECORD_REFUSED_FOR_TEST.with(|once| once.replace(false)) {
            return Err(out_of_memory("every record of the key/value pool is held"));
        }
        let region = {
            let mut book = self.book();
            let region = book
                .taken
                .iter()
                .position(|taken| !taken)
                .ok_or_else(|| out_of_memory("every record of the key/value pool is held"))?;
            book.taken[region] = true;
            region
        };
        let mut record = KvRecord {
            pool: Arc::clone(self),
            region,
            blocks: Vec::new(),
            stretches: Vec::new(),
            seen: 0,
            on_tier: false,
        };
        // a refusal drops the record, which gives back whatever it took
        self.grow(&mut record, positions)?;
        Ok(record)
    }

    /// **Maps `record` through `positions`** (whole blocks, at most its window): the pool backed first where
    /// its table's free blocks do not hold the growth (the shared backing, `tenta_pool_runtime::back_kv`:
    /// extents mapped against the load's account), then the blocks the table hands out appended to its row,
    /// each one handed in an extent mapped before zeroed. A pool the budget or the host cannot back the
    /// growth in is answered `OutOfMemory` by name; a refusal changes no row.
    pub(crate) fn grow(&self, record: &mut KvRecord, positions: usize) -> io::Result<()> {
        if positions > self.capacity {
            return Err(invalid("a record mapped past its window"));
        }
        let mut book = self.book();
        let Some(pool) = book.pool.as_mut() else {
            return Ok(());
        };
        let before = record.blocks.len();
        let wanted = positions.div_ceil(BLOCK).saturating_sub(before);
        let backed_before = pool.extents.map_or(0, |extents| extents.backed);
        // **the free blocks the other regions' promises keep are not this growth's** (a table that promises, over a
        // disk tier: `seat_lifecycle::hold_tier_promise`): the pool is backed past them, as a give-back may have
        // unmapped the extents a promise's blocks lay in (its bytes are held in the device's budget, not its extents).
        // A table that promises nothing has the room its free blocks are
        let free = pool.table.free_blocks();
        let room = pool.table.mapping_room(record.region).unwrap_or(free);
        self.back_free(
            pool,
            free.saturating_add(wanted.saturating_sub(room)).max(wanted),
        )?;
        pool.table
            .map_and_row(record.region, positions)
            .map_err(|refusal| out_of_memory(refusal.to_string()))?;
        let mapped = positions.div_ceil(BLOCK).max(before);
        let blocks = pool
            .table
            .region_blocks(record.region, mapped)
            .map_err(|refusal| invalid(refusal.to_string()))?;
        // a block of an extent mapped before this growth may hold a released row's cells; a fresh
        // extent is zero already
        let reused: Vec<u32> = blocks[before..]
            .iter()
            .copied()
            .filter(|block| self.place(*block).0 < backed_before)
            .collect();
        self.zero_blocks(&reused);
        record.seen = self.generation(record.region);
        self.set_row(record, blocks);
        Ok(())
    }

    /// **Cuts `record` back to its first `positions`** (whole blocks; a growth refused after it mapped, undone whole):
    /// the blocks past them go back to the table, the extents no block needs are given back
    /// ([`Self::give_back_in`]), and the record reads its row again. A cut past what the record maps is no cut.
    ///
    /// # Errors
    /// The table's refusal of the row.
    pub(crate) fn shrink(&self, record: &mut KvRecord, positions: usize) -> io::Result<()> {
        self.cut(record, positions, true)
    }

    /// **Cuts `record` back to its first `positions` for a step that begins there** (the write's word's cut,
    /// `seat_lifecycle::make_writes_ready`): the blocks past them go back to the table, on the card and on the tier
    /// (each slot given back, the moves of the block the cut ends inside voided), and **no extent is given back
    /// yet**: the block the step begins inside may fill back from the tier next, and it lands on a free block of an
    /// extent already backed, the ones this cut freed first. The give-back is owed to the next settle
    /// ([`Self::settle_give_back`], which the tier's lending asks once its word has answered).
    ///
    /// # Errors
    /// The table's refusal of the row.
    pub(crate) fn cut_for_write(&self, record: &mut KvRecord, positions: usize) -> io::Result<()> {
        self.cut(record, positions, false)
    }

    /// The cut of [`Self::shrink`] (`give_back`) and of [`Self::cut_for_write`] (the give-back owed).
    fn cut(&self, record: &mut KvRecord, positions: usize, give_back: bool) -> io::Result<()> {
        if positions >= record.mapped() {
            return Ok(());
        }
        let mut book = self.book();
        let Some(pool) = book.pool.as_mut() else {
            return Ok(());
        };
        pool.table
            .truncate_and_row(record.region, positions)
            .map_err(|refusal| invalid(refusal.to_string()))?;
        if give_back {
            self.give_back_in(pool);
        } else {
            self.give_back_owed
                .store(true, std::sync::atomic::Ordering::Release);
        }
        // read after the give-back, whose compaction may have moved the record's blocks
        let blocks = pool
            .table
            .region_blocks(record.region, positions.div_ceil(BLOCK))
            .map_err(|refusal| invalid(refusal.to_string()))?;
        drop(book);
        record.seen = self.generation(record.region);
        self.set_row(record, blocks);
        Ok(())
    }

    /// Region `region`'s row generation now.
    fn generation(&self, region: usize) -> u64 {
        self.rows
            .get(region)
            .map_or(0, |generation| generation.load(Ordering::Acquire))
    }

    /// **`record`'s row is `blocks`** (the table's): its stretches and whether it reaches the tier.
    fn set_row(&self, record: &mut KvRecord, blocks: Vec<u32>) {
        let card = self.card_blocks();
        record.on_tier = blocks.iter().any(|block| *block as usize >= card);
        record.stretches = self.stretches(&blocks);
        record.blocks = blocks;
    }

    /// **The stretches of a row `blocks`**: each run of consecutive blocks of one extent, in the
    /// row's order.
    fn stretches(&self, blocks: &[u32]) -> Vec<Stretch> {
        let mut stretches: Vec<Stretch> = Vec::new();
        // the open stretch's next block within its extent
        let mut next = None;
        for (index, block) in blocks.iter().enumerate() {
            let (extent, within, start) = self.place(*block);
            // a record's last block of its window holds the window's last positions only (a whole block of the
            // card): the record's cells are its window's, as the plane it held before the arenas
            let elements = if index + 1 == self.per_record {
                (self.capacity - index * BLOCK) * self.row
            } else {
                self.block_elements(*block)
            };
            let end = start + elements;
            match stretches.last_mut() {
                Some(open) if open.extent == extent && next == Some(within) => open.end = end,
                _ => stretches.push(Stretch {
                    first: index * BLOCK,
                    extent,
                    start,
                    end,
                }),
            }
            next = Some(within + 1);
        }
        stretches
    }

    /// **Backs the pool until its table holds `wanted` free blocks** (the shared backing,
    /// `tenta_pool_runtime::back_kv`: extents mapped against the load's account). A pool the host cannot
    /// back them in is answered `OutOfMemory` by name, one the account refuses by the budget's sentence.
    pub(crate) fn back_free(&self, pool: &mut SeatPool, wanted: usize) -> io::Result<()> {
        let free = pool.table.free_blocks();
        if wanted <= free {
            return Ok(());
        }
        let account = self.account();
        let limit = pool.table.block_limit() + (wanted - free);
        let mut host = crate::pool_device::KvBacking::new(pool, self, account.as_deref());
        let backing = tenta_pool_runtime::back_kv(&mut host, limit)
            .map_err(|error| out_of_memory(error.reason))?;
        if pool.table.free_blocks() >= wanted {
            return Ok(());
        }
        let sentence = format!(
            "the key/value pool backs {} free blocks and {wanted} are asked: {backing:?}",
            pool.table.free_blocks()
        );
        // only the host's refusal is memory: a grant the account refused is the budget's, never the device's
        Err(match backing {
            tenta_pool_runtime::Backing::Short(Short::Ledger(_)) => io::Error::other(sentence),
            _ => out_of_memory(sentence),
        })
    }

    /// **Hands the pool the grant of a seat's window** (a seat's make, ADR-0069 step 4): the extents its record
    /// maps draw their planes' grants from it, pending with the seat's own until [`Self::settle_prepaid`].
    pub(crate) fn prepay(&self, window: Grant) {
        let mut pot = self.pot();
        if let (Some(left), Some(account)) = (pot.prepaid.replace(window), self.account()) {
            account.cancelled(left);
        }
    }

    /// **Settles a seat's make** (`made`: the seat stands): the planes mapped from its window's grant are mapped
    /// on the account where it stands, and where it does not the extents no block needs go back first (their
    /// planes' grants cancelled with the seat's); what the window's grant holds past them is cancelled.
    pub(crate) fn settle_prepaid(&self, made: bool) {
        if !made {
            let mut book = self.book();
            if let Some(pool) = book.pool.as_mut() {
                self.give_back_in(pool);
            }
        }
        let (prepaid, pending) = {
            let mut pot = self.pot();
            (pot.prepaid.take(), std::mem::take(&mut pot.pending))
        };
        let Some(account) = self.account() else {
            return;
        };
        // a plane still held (an extent another record shares) is mapped either way
        for (_, grant) in pending {
            account.mapped(grant);
        }
        if let Some(left) = prepaid {
            account.cancelled(left);
        }
    }

    fn pot(&self) -> std::sync::MutexGuard<'_, Pot> {
        self.pot.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// **Gives back the extents no block needs** under the book's lock (a release, a make refused): the shared
    /// pool's give-back from the top, its compaction moving blocks through the card half of `copy_now`. Answers the
    /// bytes its unmaps really gave the account, zero included (a transfer in flight refuses the compaction); where
    /// extents no block needs are still mapped after it, the give-back is owed to the next settle.
    fn give_back_in(&self, pool: &mut SeatPool) -> u64 {
        let account = self.account();
        let mut device = crate::pool_device::KvArenaDevice::new(self, account.as_deref());
        let mut order = crate::pool_device::KvMoveOrder::new(
            pool.landing_blocks() == 0 && pool.leaving_blocks() == 0,
        );
        let given = pool.give_back_unneeded_extents(
            &mut device,
            &mut order,
            None,
            &BTreeSet::new(),
            (0, true),
        );
        let given = match given {
            Ok((_, given)) => given,
            Err(error) => {
                eprintln!("tenta-backend-cpu kv_give_back refused={}", error.reason);
                0
            }
        };
        let owed = pool.extents.is_some_and(|extents| {
            extents.backed > extents.extents_for(pool.table.blocks_in_use())
        });
        self.give_back_owed
            .store(owed, std::sync::atomic::Ordering::Release);
        self.extents_charge(given)
    }

    /// **Whether the pool's store is the device's lowest tier, promised to one region at a time** (decision 9 of
    /// ADR-0069's amendment of 2026-11-23, [`Self::hold_the_store_for_one_region`]).
    pub(crate) fn tiers_one_region(&self) -> bool {
        self.book()
            .pool
            .as_ref()
            .is_some_and(|pool| match &pool.table {
                KvTable::Whole(table) => table.store_is_the_tier(),
                KvTable::Sliced { .. } => false,
            })
    }

    /// **Says the pool's store is the tier, promised to one region at a time** (`BlockTable::hold_the_store_for_one_region`):
    /// `card` the most blocks the load's budget backs, `floor` the blocks the tiered region steps with. Set once, on a
    /// pool with a store.
    ///
    /// # Errors
    /// The table's refusal, nothing changed.
    pub(crate) fn hold_the_store_for_one_region(
        &self,
        card: usize,
        floor: usize,
    ) -> io::Result<()> {
        let mut book = self.book();
        match book.pool.as_mut().map(|pool| &mut pool.table) {
            Some(KvTable::Whole(table)) => table
                .hold_the_store_for_one_region(card, floor)
                .map_err(|refusal| invalid(refusal.to_string())),
            _ => Err(invalid("a pool with no whole table tiers no region")),
        }
    }

    /// **The most card blocks the load's budget backs now**: the extents backed and those the account may still map
    /// (`Account::reach` past what it holds mapped, its cap inside it), in whole extents, at most the card. The whole
    /// card for a pool with no account or no extents.
    pub(crate) fn budget_card_blocks(&self) -> usize {
        let account = self.account();
        let book = self.book();
        let Some(pool) = book.pool.as_ref() else {
            return 0;
        };
        let (Some(account), Some(extents)) = (account.as_deref(), pool.extents) else {
            return self.pool_blocks;
        };
        let charge = pool.extent_charge(Some(account)).max(1);
        let more = account.reach().saturating_sub(account.own_mapped()) / charge;
        let extents_most = extents
            .backed
            .saturating_add(usize::try_from(more).unwrap_or(usize::MAX));
        extents_most
            .saturating_mul(self.extent_blocks)
            .min(self.pool_blocks)
    }

    /// **Promises `region` the blocks of `positions`** (the table's `reserve`: zero gives the promise back), the pool
    /// backed first where the table's free blocks do not hold it: once for the blocks the tiered request steps with
    /// (`floor`: a request past the card is promised the store for the rest), and once more for the whole promise (a
    /// request the card holds). A backing the budget refuses backs what it can; the table then answers.
    ///
    /// `Ok(Some((wanted, free)))` is the table's shortfall in blocks, nothing promised: what was backed for it and no
    /// block needs is owed to the next settle ([`Self::settle_give_back`]).
    ///
    /// # Errors
    /// The table's refusal of the region.
    pub(crate) fn promise(
        &self,
        region: usize,
        positions: usize,
        floor: usize,
    ) -> io::Result<Option<(usize, usize)>> {
        let mut book = self.book();
        let Some(pool) = book.pool.as_mut() else {
            return Ok(None);
        };
        let backed_before = pool.extents.map_or(0, |extents| extents.backed);
        let mut answer = Ok(None);
        for stage in 0..3 {
            match pool.table.reserve(region, positions) {
                Ok(()) => return Ok(None),
                Err(tenta_cache::CapacityRefusal::PoolExhausted { wanted, free }) => {
                    answer = Ok(Some((wanted, free)));
                    let ask = match stage {
                        0 => floor.min(wanted),
                        1 => wanted,
                        _ => break,
                    };
                    // (the blocks the other regions' promises still map are theirs: the pool is backed past them)
                    let held = pool.table.promised_card_unmapped();
                    let _ = self.back_free(pool, held.saturating_add(ask));
                }
                Err(refusal) => {
                    answer = Err(invalid(refusal.to_string()));
                    break;
                }
            }
        }
        // (only what this call backed is owed back: a refusal that backed nothing unmaps no extent, so a request that
        // waits in its queue takes nothing from the extents the standing promises' blocks lie in)
        if pool.extents.map_or(0, |extents| extents.backed) > backed_before {
            self.give_back_owed
                .store(true, std::sync::atomic::Ordering::Release);
        }
        answer
    }

    /// **The card blocks the regions' promises still map** (`BlockTable::promised_card_unmapped`: beside a tiered
    /// request only the card's part of its promise): what the load's hold keeps in the device's budget for them
    /// (`seat_lifecycle::promise_hold`). Zero on a pool that promises no region.
    pub(crate) fn promised_card_unmapped(&self) -> usize {
        self.book()
            .pool
            .as_ref()
            .map_or(0, |pool| pool.table.promised_card_unmapped())
    }

    /// The region the table promises the tier now (`BlockTable::tiered_region`; tests).
    #[cfg(test)]
    pub(crate) fn tiered_region(&self) -> Option<usize> {
        self.book()
            .pool
            .as_ref()
            .and_then(|pool| pool.table.tiered_region())
    }

    /// **Asks again for a give-back the last one owed** (a load's settle): the bytes it really gave, zero where none
    /// was owed or the compaction is refused again (still owed).
    pub(crate) fn settle_give_back(&self) -> u64 {
        if !self
            .give_back_owed
            .swap(false, std::sync::atomic::Ordering::AcqRel)
        {
            return 0;
        }
        let mut book = self.book();
        book.pool.as_mut().map_or(0, |pool| self.give_back_in(pool))
    }

    /// **What releasing records holding `blocks` more blocks now would give back, as the account is charged** (the idle
    /// give-back's prediction): the extents past those the blocks still in use after them need, beyond what the pool's
    /// give-back already owes, every arena; zero while a transfer is in flight (the compaction would be refused, so nothing would
    /// be unmapped). An extent counts only where its unmap would happen.
    ///
    /// **It holds only while a publish is a copy** (the CPU's today: no block has two holders, so a released record's
    /// blocks all go free): the day handles share blocks, a block of the pool with a second holder refuses the
    /// prediction by name instead of over-predicting (the review of 1d5006fae).
    pub(crate) fn freed_by_releasing(&self, blocks: usize) -> io::Result<u64> {
        let book = self.book();
        let Some(pool) = book.pool.as_ref() else {
            return Ok(0);
        };
        let Some(extents) = pool.extents else {
            return Ok(0);
        };
        if pool.landing_blocks() > 0 || pool.leaving_blocks() > 0 {
            return Ok(0);
        }
        let limit = u32::try_from(pool.table.block_limit()).unwrap_or(u32::MAX);
        if let Some(shared) = (0..limit).find(|block| pool.table.holders(*block) > 1) {
            return Err(io::Error::other(format!(
                "a-block-has-a-second-holder: block {shared} of the key/value pool is held twice, so a release \
                 frees no extent it can be counted for"
            )));
        }
        let in_use = pool.table.blocks_in_use();
        let after = in_use.saturating_sub(blocks);
        let past = |blocks: usize| extents.backed.saturating_sub(extents.extents_for(blocks));
        Ok(self.extents_charge(past(after).saturating_sub(past(in_use))))
    }

    /// `extents` extents of every arena as the account is charged for them.
    fn extents_charge(&self, extents: usize) -> u64 {
        let granule = self.account().map_or(1, |account| account.granule().max(1));
        (extents * 2 * self.layers) as u64 * charged(self.extent_plane_bytes(), granule)
    }

    /// **Zeroes `blocks`** in every arena (blocks of mapped extents).
    fn zero_blocks(&self, blocks: &[u32]) {
        for block in blocks {
            let (extent, _, start) = self.place(*block);
            if let Some(mut planes) = self.write(extent) {
                let elements = self.block_elements(*block);
                for plane in planes.iter_mut().filter(|plane| !plane.is_empty()) {
                    plane[start..start + elements].fill(0);
                }
            }
        }
    }

    /// **Gives `record`'s blocks and region back** (its drop).
    fn give_back(&self, record: &KvRecord) {
        let mut book = self.book();
        if let Some(pool) = book.pool.as_mut() {
            let _ = pool.table.truncate_and_row(record.region, 0);
            // the extents no block needs any more go back (a record's window goes back with it, as before the
            // extents)
            self.give_back_in(pool);
        }
        if let Some(taken) = book.taken.get_mut(record.region) {
            *taken = false;
        }
    }

    /// **Every arena of the pool, keys of every attention layer then values** (the manager's
    /// declaration order), each an arena of extents of [`CPU_EXTENT_PLANE_BYTES`].
    pub(crate) fn geometry(&self) -> Vec<ArenaGeometry> {
        arena_geometry(
            self.layers,
            self.row,
            self.extent_blocks,
            self.extents.len(),
        )
    }

    /// **Where `offset` bytes into block `block` of arena `arena` is**: the arena's base and the
    /// block's byte offset in it (`arena × span + block × block bytes + offset`), for a backed block
    /// and an offset inside it, **or inside a later backed block of the card** (the shared plan
    /// names every copy of a run from the run's first block, `expand_moves`: it cuts a run at the
    /// queue's copy and where a piece ends, so a copy past the first may begin in a later block of
    /// the block's extent or, a run crossing an extent's edge, in a block of the next extent; a
    /// card block's place is its own extent's wherever the run began).
    pub(crate) fn resolve(&self, arena: usize, block: u32, offset: u64) -> Option<DeviceAddr> {
        if arena >= 2 * self.layers {
            return None;
        }
        if let Some(slot) = self.window_slot(block) {
            // a window slot of the arena's side: the plane's range, a run of slots one piece
            let side = if arena < self.layers { 0 } else { 1 };
            let from = u64::from(slot) * self.block_bytes();
            return (from.checked_add(offset)? < self.window_span()).then(|| {
                DeviceAddr(self.window_base() + side * self.window_span() + from + offset)
            });
        }
        // the block the offset lies in: `block` itself, or one further along the card
        let further = u32::try_from(offset / self.block_bytes().max(1)).ok()?;
        let within = offset % self.block_bytes().max(1);
        let last = block.checked_add(further)?;
        let backed = (last as usize) < self.card_blocks()
            && self
                .read(self.place(last).0)
                .is_some_and(|planes| planes.get(arena).is_some_and(|plane| !plane.is_empty()));
        let inside = within < (self.block_elements(last) * 2) as u64;
        (backed && inside).then(|| {
            DeviceAddr(
                arena as u64 * self.arena_span() + u64::from(block) * self.block_bytes() + offset,
            )
        })
    }

    /// **The pieces `count` blocks of `arena` from `first` occupy**, one a run of backed blocks of
    /// one extent, in arena bytes; empty for a run past the arena or through a block not backed.
    pub(crate) fn pieces(&self, arena: usize, first: u32, count: u32) -> Vec<(DeviceAddr, u64)> {
        let mut pieces: Vec<(DeviceAddr, u64)> = Vec::new();
        let mut extent_of_last = None;
        for block in (u64::from(first)..u64::from(first) + u64::from(count))
            .map(|block| u32::try_from(block).unwrap_or(u32::MAX))
        {
            let Some(at) = self.resolve(arena, block, 0) else {
                return Vec::new();
            };
            let bytes = (self.block_elements(block) * 2) as u64;
            let extent = self.place(block).0;
            match pieces.last_mut() {
                Some((start, length))
                    if extent_of_last == Some(extent) && start.0 + *length == at.0 =>
                {
                    *length += bytes;
                }
                _ => pieces.push((at, bytes)),
            }
            extent_of_last = Some(extent);
        }
        pieces
    }

    /// The blocks of the pool no record holds (tests).
    #[cfg(test)]
    pub(crate) fn free_blocks(&self) -> usize {
        self.book()
            .pool
            .as_ref()
            .map_or(0, |pool| pool.table.free_blocks())
    }

    /// **Zeroes every card block no record holds**, in every backed extent (tests: a fill-back is
    /// then seen to copy, not to find the bytes a spill left on the card).
    #[cfg(test)]
    pub(crate) fn zero_free_blocks(&self) {
        let book = self.book();
        let Some(pool) = book.pool.as_ref() else {
            return;
        };
        for block in 0..self.card_blocks() {
            let block = u32::try_from(block).unwrap_or(u32::MAX);
            if pool.table.holders(block) > 0 {
                continue;
            }
            let (extent, _, start) = self.place(block);
            let elements = self.block_elements(block);
            if let Some(mut planes) = self.write(extent) {
                for plane in planes.iter_mut().filter(|plane| !plane.is_empty()) {
                    plane[start..start + elements].fill(0);
                }
            }
        }
    }

    /// The extents backed now.
    pub(crate) fn backed_extents(&self) -> usize {
        (0..self.extents.len())
            .filter(|extent| self.mapped(*extent))
            .count()
    }

    /// The blocks of one extent (tests).
    #[cfg(test)]
    pub(crate) const fn extent_blocks(&self) -> usize {
        self.extent_blocks
    }
}

/// **A seat's prepaid window** ([`CpuKvArenas::prepay`]): what is left of its grant, and the planes mapped from
/// it (extent, part), pending until the make settles.
#[derive(Default)]
struct Pot {
    prepaid: Option<Grant>,
    pending: Vec<(usize, Grant)>,
}

/// **The positions of the whole extents `blocks` blocks of rows of `row` elements lie in**: what a pool backs, an
/// arena, before a record holds that many blocks (an extent is backed whole). A pure function of the shape.
pub(crate) fn extent_positions_for(row: usize, blocks: usize) -> usize {
    let extent = extent_blocks_of(row);
    blocks
        .div_ceil(extent)
        .saturating_mul(extent)
        .saturating_mul(BLOCK)
}

/// **The blocks of one extent for rows of `row` elements** (the coordinator's ruling (a) of 2026-11-23): as many
/// whole grains of [`CPU_RUN_GRAIN`] blocks as [`CPU_EXTENT_PLANE_BYTES`] of an arena holds, one grain at least; a pure
/// function of the model's shape. A pool backs at most one partial extent an arena past its records' blocks.
fn extent_blocks_of(row: usize) -> usize {
    let block_bytes = (BLOCK * row * 2).max(1) as u64;
    let fits = usize::try_from(extent_plane_target() / block_bytes).unwrap_or(usize::MAX);
    (fits / CPU_RUN_GRAIN).max(1) * CPU_RUN_GRAIN
}

/// The bytes an extent of an arena is cut to: [`CPU_EXTENT_PLANE_BYTES`], or a test's smaller plane
/// ([`ExtentPlaneForTest`]) so a served test model of a few small seats spans several extents.
fn extent_plane_target() -> u64 {
    #[cfg(test)]
    {
        EXTENT_PLANE_FOR_TEST.with(std::cell::Cell::get)
    }
    #[cfg(not(test))]
    {
        CPU_EXTENT_PLANE_BYTES
    }
}

#[cfg(test)]
thread_local! {
    static RECORD_REFUSED_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Tests: **the next record taken on this thread is refused as memory** (a make's failure road after its prepay, the
/// review of 3237188c8), once.
#[cfg(test)]
pub(crate) fn refuse_next_record_for_test() {
    RECORD_REFUSED_FOR_TEST.with(|once| once.set(true));
}

#[cfg(test)]
thread_local! {
    static PLANE_REFUSED_FOR_TEST: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Tests: **the `k`-th plane mapped on this thread from now, and every one after it, is refused as the device's memory**
/// (a make refused after its first maps, the review of 3237188c8's Medium (a)), until it is set again; `k` zero refuses
/// none.
#[cfg(test)]
pub(crate) fn refuse_plane_map_for_test(k: usize) {
    PLANE_REFUSED_FOR_TEST.with(|at| at.set(k));
    PLANES_MAPPED_FOR_TEST.with(|count| count.set(0));
}

#[cfg(test)]
thread_local! {
    static PLANES_MAPPED_FOR_TEST: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Tests: the prepaid planes mapped on this thread since [`refuse_plane_map_for_test`] was last set.
#[cfg(test)]
pub(crate) fn planes_mapped_for_test() -> usize {
    PLANES_MAPPED_FOR_TEST.with(std::cell::Cell::get)
}

#[cfg(test)]
thread_local! {
    static EXTENT_PLANE_FOR_TEST: std::cell::Cell<u64> = const { std::cell::Cell::new(CPU_EXTENT_PLANE_BYTES) };
}

/// **Tests: pools built on this thread while the guard lives cut their extents to `bytes` a plane** (whole grains of
/// [`CPU_RUN_GRAIN`] blocks still, one grain at least), and back to [`CPU_EXTENT_PLANE_BYTES`] at its drop.
#[cfg(test)]
pub(crate) struct ExtentPlaneForTest;

#[cfg(test)]
impl ExtentPlaneForTest {
    pub(crate) fn of(bytes: u64) -> Self {
        EXTENT_PLANE_FOR_TEST.with(|plane| plane.set(bytes));
        Self
    }
}

#[cfg(test)]
impl Drop for ExtentPlaneForTest {
    fn drop(&mut self) {
        EXTENT_PLANE_FOR_TEST.with(|plane| plane.set(CPU_EXTENT_PLANE_BYTES));
    }
}

/// **The arenas of a pool of `layers` attention layers** (keys of every layer, then values), each `extents`
/// extents of `extent_blocks` blocks of `row` elements a position.
fn arena_geometry(
    layers: usize,
    row: usize,
    extent_blocks: usize,
    extents: usize,
) -> Vec<ArenaGeometry> {
    let block_bytes = (BLOCK * row * 2) as u64;
    let span = (extents * extent_blocks) as u64 * block_bytes;
    let count = u32::try_from(extents).unwrap_or(u32::MAX);
    (0..2 * layers)
        .map(|arena| {
            let layer = u32::try_from(arena % layers.max(1)).unwrap_or(u32::MAX);
            ArenaGeometry {
                kind: if arena < layers {
                    ArenaKind::Key { layer }
                } else {
                    ArenaKind::Value { layer }
                },
                base: DeviceAddr(arena as u64 * span),
                block_bytes,
                extent_bytes: extent_blocks as u64 * block_bytes,
                extents: count,
                host_extents: 0,
                scratch_block: None,
            }
        })
        .collect()
}

/// `bytes` in whole granules of `granule` (the account's charge of one grant).
fn charged(bytes: u64, granule: u64) -> u64 {
    bytes.div_ceil(granule.max(1)) * granule.max(1)
}

/// **Where an address of the pool's flat space lies** (`CpuKvArenas::resolve`'s): its extent, its
/// plane there (the arena), its first element and its elements.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Cells {
    extent: usize,
    plane: usize,
    start: usize,
    elements: usize,
}

impl CpuKvArenas {
    /// **The cells `bytes` from `at` name**, whole half-precision elements inside one extent's plane
    /// of one arena; `None` for any other range (odd, past an arena, across an extent's end).
    fn cells(&self, at: DeviceAddr, bytes: u64) -> Option<Cells> {
        let (span, block_bytes) = (self.arena_span(), self.block_bytes());
        if span == 0 || block_bytes == 0 || !at.0.is_multiple_of(2) || !bytes.is_multiple_of(2) {
            return None;
        }
        if at.0 >= self.window_base() {
            // the stream window: a plane of keys, then one of values, of whole blocks
            let window = self.window_span();
            let within = at.0 - self.window_base();
            let plane = usize::try_from(within.checked_div(window)?).ok()?;
            let start = usize::try_from((within % window) / 2).ok()?;
            let elements = usize::try_from(bytes / 2).ok()?;
            let end = start.checked_add(elements)?;
            return (plane < 2 && end as u64 * 2 <= window).then_some(Cells {
                extent: WINDOW,
                plane,
                start,
                elements,
            });
        }
        let arena = usize::try_from(at.0 / span).ok()?;
        if arena >= 2 * self.layers {
            return None;
        }
        let within = at.0 % span;
        let block = usize::try_from(within / block_bytes).ok()?;
        let byte = usize::try_from(within % block_bytes).ok()?;
        let (extent, inner) = (block / self.extent_blocks, block % self.extent_blocks);
        let start = inner * BLOCK * self.row + byte / 2;
        let elements = usize::try_from(bytes / 2).ok()?;
        (start.checked_add(elements)? <= self.extent_elements()).then_some(Cells {
            extent,
            plane: arena,
            start,
            elements,
        })
    }

    fn cells_or_refused(&self, at: DeviceAddr, bytes: u64) -> io::Result<Cells> {
        self.cells(at, bytes).ok_or_else(|| {
            invalid(format!(
                "{bytes} B at {:#x} are not whole cells of one extent of the key/value pool",
                at.0
            ))
        })
    }
}

/// **The CPU's memory as the shared host copy thread reads and writes it**
/// (`tenta_pool_runtime::HostCopyQueue`, ADR-0069 B3): an address is a place of the pool's flat
/// space, every copy goes through the extents' own locks (a pass's guards and the thread's never
/// overlap a cell: a move holds only blocks no pass reads or writes, the roads' plan), and nothing
/// here is `unsafe`: the bytes are the cells' little-endian halves, carried through a buffer.
impl tenta_pool_runtime::host_copy::HostPlaces for CpuKvArenas {
    fn holds(&self, at: DeviceAddr, bytes: u64) -> bool {
        self.cells(at, bytes).is_some_and(|cells| {
            self.read(cells.extent)
                .is_some_and(|planes| backed_cells(&planes, &cells).is_ok())
        })
    }

    fn copy(&self, dst: DeviceAddr, src: DeviceAddr, bytes: u64) -> io::Result<()> {
        let (to, from) = (
            self.cells_or_refused(dst, bytes)?,
            self.cells_or_refused(src, bytes)?,
        );
        if to.extent == from.extent {
            let mut planes = self.write(to.extent).ok_or_else(unbacked)?;
            // both ranges checked against what the planes back before any slice is taken
            backed_cells(&planes, &to)?;
            backed_cells(&planes, &from)?;
            if to.plane == from.plane {
                let plane = planes.get_mut(to.plane).ok_or_else(unbacked)?;
                plane.copy_within(from.start..from.start + from.elements, to.start);
                return Ok(());
            }
            let (low, high) = (to.plane.min(from.plane), to.plane.max(from.plane));
            let (first, rest) = planes.split_at_mut(high);
            let (low_plane, high_plane) = (
                first.get_mut(low).ok_or_else(unbacked)?,
                rest.first_mut().ok_or_else(unbacked)?,
            );
            let (target, source) = if to.plane == low {
                (low_plane, &*high_plane)
            } else {
                (high_plane, &*low_plane)
            };
            target[to.start..to.start + to.elements]
                .copy_from_slice(&source[from.start..from.start + from.elements]);
            return Ok(());
        }
        // two extents: locked in the pool's order (the lower first), as a pass locks them
        let (mut target, source) = if to.extent < from.extent {
            let target = self.write(to.extent).ok_or_else(unbacked)?;
            (target, self.read(from.extent).ok_or_else(unbacked)?)
        } else {
            let source = self.read(from.extent).ok_or_else(unbacked)?;
            (self.write(to.extent).ok_or_else(unbacked)?, source)
        };
        let source = backed_cells(&source, &from)?;
        backed_cells_mut(&mut target, &to)?.copy_from_slice(source);
        Ok(())
    }

    fn read_with(
        &self,
        src: DeviceAddr,
        bytes: u64,
        read: &mut dyn FnMut(&[u8]) -> io::Result<()>,
    ) -> io::Result<()> {
        let from = self.cells_or_refused(src, bytes)?;
        let mut buffer = copy_buffer(from.elements)?;
        {
            let planes = self.read(from.extent).ok_or_else(unbacked)?;
            for cell in backed_cells(&planes, &from)? {
                buffer.extend_from_slice(&cell.to_le_bytes());
            }
        }
        read(&buffer)
    }

    fn write_with(
        &self,
        dst: DeviceAddr,
        bytes: u64,
        write: &mut dyn FnMut(&mut [u8]) -> io::Result<()>,
    ) -> io::Result<()> {
        let to = self.cells_or_refused(dst, bytes)?;
        // the place's bytes as they are, so a write of part of them leaves the rest
        let mut buffer = copy_buffer(to.elements)?;
        {
            let planes = self.read(to.extent).ok_or_else(unbacked)?;
            for cell in backed_cells(&planes, &to)? {
                buffer.extend_from_slice(&cell.to_le_bytes());
            }
        }
        write(&mut buffer)?;
        let mut planes = self.write(to.extent).ok_or_else(unbacked)?;
        for (cell, pair) in backed_cells_mut(&mut planes, &to)?
            .iter_mut()
            .zip(buffer.as_chunks::<2>().0)
        {
            *cell = u16::from_le_bytes(*pair);
        }
        Ok(())
    }
}

/// The refusal of a copy naming cells no backed plane holds (an extent never mapped, given back, or mapped partway).
fn unbacked() -> io::Error {
    invalid("a copy names an extent of the key/value pool not backed")
}

/// **`cells` in their extent's `planes`**, only where the plane is backed and holds them all (an unmapped or partway
/// extent's plane is empty): a stale address is refused by name, never sliced.
fn backed_cells<'p>(planes: &'p [Vec<u16>], cells: &Cells) -> io::Result<&'p [u16]> {
    planes
        .get(cells.plane)
        .filter(|plane| !plane.is_empty())
        .and_then(|plane| plane.get(cells.start..cells.start.checked_add(cells.elements)?))
        .ok_or_else(unbacked)
}

/// [`backed_cells`], to write.
fn backed_cells_mut<'p>(planes: &'p mut [Vec<u16>], cells: &Cells) -> io::Result<&'p mut [u16]> {
    planes
        .get_mut(cells.plane)
        .filter(|plane| !plane.is_empty())
        .and_then(|plane| plane.get_mut(cells.start..cells.start.checked_add(cells.elements)?))
        .ok_or_else(unbacked)
}

/// **The copy thread's buffer of one copy of `elements` cells**, empty with room for their bytes: a copy is at most the
/// tier's `copy_bytes_most`, the buffer priced beside the tier's seals (`CpuKvTier::resident_bytes`); refused, not
/// aborted, where the host has no room.
fn copy_buffer(elements: usize) -> io::Result<Vec<u8>> {
    let mut buffer = Vec::new();
    buffer
        .try_reserve_exact(elements.saturating_mul(2))
        .map_err(|error| out_of_memory(error.to_string()))?;
    Ok(buffer)
}

/// **A seat's key/value record**: its region of the pool and the region's row of the table, the
/// blocks it holds in position order. Dropped, it gives them back.
pub(crate) struct KvRecord {
    pool: Arc<CpuKvArenas>,
    region: usize,
    blocks: Vec<u32>,
    /// **The record's stretches**, worked out from `blocks` whenever they change (never in a pass):
    /// each a run of consecutive blocks of one extent, so a pass resolves a seat's views in one
    /// step a stretch, not a block (one stretch for a record on consecutive blocks).
    stretches: Vec<Stretch>,
    /// The row generation (`CpuKvArenas::rows`) `blocks` was read at.
    seen: u64,
    /// **Whether a block of the row is a store slot** (on the disk tier): a pass reads such a seat
    /// through the stream window (ADR-0069 B3 step 3, `kv_stream`).
    on_tier: bool,
}

/// **A run of a record's consecutive blocks in one extent**: from position `first`, the elements
/// `start .. end` of each of the extent's planes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Stretch {
    first: usize,
    extent: usize,
    start: usize,
    end: usize,
}

impl std::fmt::Debug for KvRecord {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("KvRecord")
            .field("region", &self.region)
            .field("blocks", &self.blocks.len())
            .finish_non_exhaustive()
    }
}

impl Drop for KvRecord {
    fn drop(&mut self) {
        let pool = Arc::clone(&self.pool);
        pool.give_back(self);
    }
}

impl KvRecord {
    /// The pool the record is a region of.
    pub(crate) const fn pool(&self) -> &Arc<CpuKvArenas> {
        &self.pool
    }

    /// The blocks the record holds, in position order (its row of the table).
    pub(crate) fn blocks(&self) -> &[u32] {
        &self.blocks
    }

    /// **Reads the record's row again where a spill or a fill changed it** (one atomic load where
    /// nothing did: every pass asks it, never a block).
    ///
    /// # Errors
    /// The table's refusal of the row.
    pub(crate) fn refresh(&mut self) -> io::Result<()> {
        let generation = self.pool.generation(self.region);
        if generation == self.seen {
            return Ok(());
        }
        let Some(blocks) = self.table_row()? else {
            return Ok(());
        };
        // (a clone only where the row changed: the pass's road is the one load above)
        let pool = Arc::clone(&self.pool);
        self.seen = generation;
        pool.set_row(self, blocks);
        Ok(())
    }

    /// **The record's row read from the pool's table**, `None` for a pool with no table (whose
    /// rows no spill or fill moves).
    fn table_row(&self) -> io::Result<Option<Vec<u32>>> {
        let book = self.pool.book();
        let Some(table) = book.pool.as_ref().map(|pool| &pool.table) else {
            return Ok(None);
        };
        table
            .region_blocks(self.region, self.blocks.len())
            .map(Some)
            .map_err(|refusal| invalid(refusal.to_string()))
    }

    /// **Whether a block of the record is on the disk tier** (a store slot): a pass streams it
    /// through the stream window (`kv_stream`).
    pub(crate) const fn on_tier(&self) -> bool {
        self.on_tier
    }

    /// **Whether a pass can read the record**: every block on the card (one flag, the card-only
    /// road), or its pool's tier holds the stream source a pass stages its tier blocks through.
    pub(crate) fn steps(&self) -> bool {
        !self.on_tier || self.pool.stream_source().is_some()
    }

    /// The record's region of the pool's table (its seat's row).
    pub(crate) const fn region(&self) -> usize {
        self.region
    }

    /// **The positions the record maps** (its blocks, the window's last one short; a pool of no cells maps its whole
    /// window): a step reaches at most these, the seat grown before it (`seat_lifecycle::grow_claimed`).
    pub(crate) fn mapped(&self) -> usize {
        if self.pool.layers == 0 || self.pool.row == 0 {
            return self.pool.capacity;
        }
        (self.blocks.len() * BLOCK).min(self.pool.capacity)
    }

    /// **The bytes the record's blocks hold in one arena** (its window's, the last block short).
    pub(crate) fn arena_bytes(&self) -> u64 {
        self.stretches
            .iter()
            .map(|stretch| ((stretch.end - stretch.start) * 2) as u64)
            .sum()
    }

    /// **The bytes the record's blocks hold in every arena.**
    pub(crate) fn bytes(&self) -> u64 {
        self.arena_bytes() * (2 * self.pool.layers) as u64
    }

    /// **The record's row as the table holds it now** (the one place every road that reads or
    /// writes the record's cells goes through: [`Reading::of`], [`Writing::of`], [`Self::zero`]):
    /// its cached row where no spill or fill committed since it was read (one atomic load), the
    /// table's row read again otherwise, so no road ever reaches blocks the record gave up. A block
    /// of the row on the key/value disk tier is read only through a pass's stream window
    /// ([`Reading::streamed_runs`]) and never written ([`Writing::blocks_mut`]); a road that reads or
    /// writes the whole record in place ([`Self::zero`], [`Self::copy_out`], [`Self::copy_in`])
    /// refuses such a row by name ([`TIERED`]).
    ///
    /// # Errors
    /// The table's refusal of the row.
    fn row_now(&self) -> io::Result<RowNow<'_>> {
        let cached = || RowNow::Cached {
            blocks: &self.blocks,
            stretches: &self.stretches,
            on_tier: self.on_tier,
        };
        let row = if self.pool.generation(self.region) == self.seen {
            cached()
        } else if let Some(blocks) = self.table_row()? {
            let card = self.pool.card_blocks();
            RowNow::Fresh {
                on_tier: blocks.iter().any(|block| *block as usize >= card),
                stretches: self.pool.stretches(&blocks),
                blocks,
            }
        } else {
            cached()
        };
        Ok(row)
    }

    /// **Whether the record's row names a block on the disk tier now**: the row read again where a spill moved it since
    /// the record last read it ([`Self::row_now`]: a spill another seat's step asked moves this record's row and leaves
    /// its own flag as it was until its next pass). A row the table refuses names none.
    pub(crate) fn on_tier_now(&self) -> bool {
        self.row_now().is_ok_and(|row| row.on_tier())
    }

    /// The record's key in a reading's or a writing's rows read again: its pool and its region.
    fn key(&self) -> (u64, usize) {
        (self.pool.id, self.region)
    }

    /// The lock keys of the extents `blocks` (the record's) lie in.
    fn keys<'a>(&'a self, blocks: &'a [u32]) -> impl Iterator<Item = (u64, usize)> + 'a {
        let pool = &self.pool;
        blocks
            .iter()
            .map(move |block| (pool.id, pool.place(*block).0))
    }

    /// **Every byte of the record's blocks zeroed**, in every arena: the blocks its row holds now
    /// ([`Self::row_now`]), never ones a spill gave up; a row with a block on the disk tier is
    /// refused by name.
    ///
    /// # Errors
    /// As [`Self::row_now`].
    pub(crate) fn zero(&self) -> io::Result<()> {
        let pool = &self.pool;
        let row = self.row_now()?;
        if row.on_tier() {
            return Err(invalid(TIERED));
        }
        for stretch in row.stretches() {
            if let Some(mut planes) = pool.write(stretch.extent) {
                for plane in planes.iter_mut() {
                    plane[stretch.start..stretch.end].fill(0);
                }
            }
        }
        Ok(())
    }

    /// **The first `positions` of layer `layer`'s `side`, copied out** (a park's copy).
    pub(crate) fn copy_out(
        &self,
        layer: usize,
        side: Side,
        positions: usize,
    ) -> io::Result<Vec<u16>> {
        let reading = Reading::of([self])?;
        let runs = reading.runs(self, layer, side)?;
        let row = self.pool.row;
        let view = KvView { runs: &runs, row };
        // the record's own cells over the positions, run by run: the copy's size is theirs
        let mut covered = 0;
        let pieces: Vec<&[u16]> = view
            .spans(0..positions)
            .map(|(span, first, cells)| {
                covered += span.len();
                &cells[(span.start - first) * row..(span.end - first) * row]
            })
            .collect();
        if covered != positions {
            return Err(invalid("a copy past the record's window"));
        }
        let mut out = Vec::new();
        out.try_reserve_exact(pieces.iter().map(|piece| piece.len()).sum())
            .map_err(|error| out_of_memory(error.to_string()))?;
        for piece in pieces {
            out.extend_from_slice(piece);
        }
        Ok(out)
    }

    /// **Writes `rows` (whole positions from zero) into layer `layer`'s `side`** (a park's restore).
    pub(crate) fn copy_in(&self, layer: usize, side: Side, rows: &[u16]) -> io::Result<()> {
        let row = self.pool.row.max(1);
        let positions = rows.len() / row;
        let writes = [(self, 0..positions)];
        let mut writing = Writing::of(&writes)?;
        let mut blocks = writing.blocks_mut(&writes, layer)?;
        let blocks = blocks
            .first_mut()
            .ok_or_else(|| invalid("a record's blocks"))?;
        for (position, from) in rows.chunks_exact(row).enumerate() {
            blocks
                .position(side, position, row)
                .ok_or_else(|| invalid("a copy past the record's window"))?
                .copy_from_slice(from);
        }
        Ok(())
    }
}

/// **What a road that reads or writes a whole record in place answers for a seat with a block on
/// the key/value disk tier** (its park, its zeroing, its restore, a write into a tier block): the
/// pass's stream window reads such a block, nothing else does.
pub(crate) const TIERED: &str = "a seat with blocks on the key/value disk tier is read through a pass's stream window, or in place once they are \
     filled back";

/// **A record's row as the table holds it now** ([`KvRecord::row_now`]): the record's cached row,
/// or the table's read again where a spill or a fill changed it since.
enum RowNow<'r> {
    Cached {
        blocks: &'r [u32],
        stretches: &'r [Stretch],
        on_tier: bool,
    },
    Fresh {
        blocks: Vec<u32>,
        stretches: Vec<Stretch>,
        on_tier: bool,
    },
}

impl RowNow<'_> {
    fn stretches(&self) -> &[Stretch] {
        match self {
            Self::Cached { stretches, .. } => stretches,
            Self::Fresh { stretches, .. } => stretches,
        }
    }

    fn blocks(&self) -> &[u32] {
        match self {
            Self::Cached { blocks, .. } => blocks,
            Self::Fresh { blocks, .. } => blocks,
        }
    }

    const fn on_tier(&self) -> bool {
        match self {
            Self::Cached { on_tier, .. } | Self::Fresh { on_tier, .. } => *on_tier,
        }
    }
}

/// **The rows a reading or a writing read again** (records whose row changed since they read
/// it), by record key; empty on every pass, whose records read their rows at admission.
type FreshRows<T> = Vec<((u64, usize), T)>;

/// **The extents of a pass's records, locked for reading**: each extent once, in lock order (pool,
/// then extent), so two passes never wait on each other in a cycle.
pub(crate) struct Reading<'p> {
    guards: Vec<(ExtentKey, RwLockReadGuard<'p, Planes>)>,
    /// The rows (blocks, stretches) of the records whose rows were read again.
    fresh: FreshRows<(Vec<u32>, Vec<Stretch>)>,
}

impl<'p> Reading<'p> {
    /// The card extents every record of `records` holds now ([`KvRecord::row_now`]), each locked
    /// once (a block on the disk tier is the stream window's, locked by the round that reads it).
    ///
    /// # Errors
    /// The table's refusal of a row.
    pub(crate) fn of(records: impl IntoIterator<Item = &'p KvRecord>) -> io::Result<Self> {
        // one key a stretch (one a seat on every production road), never one a block
        let mut wanted: Vec<(ExtentKey, &'p CpuKvArenas)> = Vec::new();
        let mut fresh = Vec::new();
        for record in records {
            let pool: &'p CpuKvArenas = &record.pool;
            let row = record.row_now()?;
            let card = pool.extents.len();
            for stretch in row.stretches() {
                if stretch.extent < card {
                    wanted.push(((pool.id, stretch.extent), pool));
                }
            }
            if let RowNow::Fresh {
                blocks, stretches, ..
            } = row
            {
                fresh.push((record.key(), (blocks, stretches)));
            }
        }
        wanted.sort_unstable_by_key(|(key, _)| *key);
        wanted.dedup_by_key(|(key, _)| *key);
        let guards = wanted
            .into_iter()
            .filter_map(|(key, pool)| pool.read(key.1).map(|guard| (key, guard)))
            .collect();
        Ok(Self { guards, fresh })
    }

    /// **`record`'s runs of layer `layer`'s `side`**: its blocks in its row's order, each run of
    /// consecutive blocks of one extent one slice of the extent's plane (one run for a record on
    /// consecutive blocks).
    pub(crate) fn runs(
        &self,
        record: &KvRecord,
        layer: usize,
        side: Side,
    ) -> io::Result<Vec<KvRun<'_>>> {
        let pool: &CpuKvArenas = &record.pool;
        let arena = pool.arena(layer, side);
        let (_, stretches, on_tier) = self.row_of(record);
        if on_tier {
            return Err(invalid(TIERED));
        }
        stretches
            .iter()
            .map(|stretch| {
                let guard = self
                    .guards
                    .binary_search_by_key(&(pool.id, stretch.extent), |(key, _)| *key)
                    .map(|at| &self.guards[at].1)
                    .map_err(|_| invalid("a record whose extent the pass did not lock"))?;
                let cells = guard
                    .get(arena)
                    .and_then(|plane| plane.get(stretch.start..stretch.end))
                    .ok_or_else(|| invalid("a block of a record is not backed"))?;
                Ok(KvRun {
                    first: stretch.first,
                    cells,
                })
            })
            .collect()
    }

    /// **`record`'s row as this reading read it**: the row read again at [`Self::of`] where one
    /// was, the record's own otherwise (a pass's records read theirs at admission, and no spill or
    /// fill commits while a pass runs); its blocks, its stretches and whether it reaches the tier.
    fn row_of<'r>(&'r self, record: &'r KvRecord) -> (&'r [u32], &'r [Stretch], bool) {
        if !self.fresh.is_empty()
            && let Some((_, (blocks, stretches))) =
                self.fresh.iter().find(|(key, _)| *key == record.key())
        {
            let card = record.pool.card_blocks();
            return (
                blocks,
                stretches,
                blocks.iter().any(|block| *block as usize >= card),
            );
        }
        (&record.blocks, &record.stretches, record.on_tier)
    }

    /// **`record`'s runs of layer `layer`'s `side` over its row's blocks `blocks`, streamed**
    /// (ADR-0069 B3 step 3): a card block read in place, a block on the disk tier read from the
    /// stream window `window` at the slot `slots` names for it (the plan's table row of the
    /// record's rows in the round that staged it, an entry a block of the row); consecutive blocks
    /// of one extent, and blocks in consecutive slots, are one run. A row's positions are its own
    /// whichever place a run reads, so the kernels' bits are the in-place road's.
    ///
    /// # Errors
    /// A block past the row, a tier block with no slot in the window, or a block not backed.
    pub(crate) fn streamed_runs<'s>(
        &'s self,
        record: &KvRecord,
        layer: usize,
        side: Side,
        window: &'s [Vec<u16>],
        slots: &[u32],
        blocks: Range<usize>,
    ) -> io::Result<Vec<KvRun<'s>>> {
        let pool: &CpuKvArenas = &record.pool;
        let (row, _, _) = self.row_of(record);
        let (arena, card, whole) = (
            pool.arena(layer, side),
            pool.card_blocks(),
            BLOCK * pool.row,
        );
        let window_plane = window
            .get(CpuKvArenas::window_plane(side))
            .ok_or_else(|| invalid("the stream window is not made"))?;
        // the open run: in an extent (its guard, its plane's next element) or in the window (its next slot)
        enum Open {
            Card { guard: usize, next: usize },
            Window { next: usize },
        }
        let mut pending: Vec<(Open, usize, usize, usize)> = Vec::new();
        for index in blocks {
            let block = *row
                .get(index)
                .ok_or_else(|| invalid("a streamed run past the record's blocks"))?;
            let first = index * BLOCK;
            if (block as usize) < card {
                let (extent, _, start) = pool.place(block);
                let guard = self
                    .guards
                    .binary_search_by_key(&(pool.id, extent), |(key, _)| *key)
                    .map_err(|_| invalid("a record whose extent the pass did not lock"))?;
                let elements = pool.block_elements(block);
                match pending.last_mut() {
                    Some((Open::Card { guard: at, next }, _, _, length))
                        if *at == guard && *next == start =>
                    {
                        *next += elements;
                        *length += elements;
                    }
                    _ => pending.push((
                        Open::Card {
                            guard,
                            next: start + elements,
                        },
                        first,
                        start,
                        elements,
                    )),
                }
            } else {
                let slot = *slots
                    .get(index)
                    .ok_or_else(|| invalid("a streamed block with no slot in its round's table"))?
                    as usize;
                let start = slot * whole;
                if start + whole > window_plane.len() {
                    return Err(invalid("a streamed block's slot past the stream window"));
                }
                match pending.last_mut() {
                    Some((Open::Window { next }, _, _, length)) if *next == start => {
                        *next += whole;
                        *length += whole;
                    }
                    _ => pending.push((
                        Open::Window {
                            next: start + whole,
                        },
                        first,
                        start,
                        whole,
                    )),
                }
            }
        }
        pending
            .into_iter()
            .map(|(open, first, start, length)| {
                let plane = match open {
                    Open::Card { guard, .. } => self.guards[guard]
                        .1
                        .get(arena)
                        .ok_or_else(|| invalid("a block of a record is not backed"))?,
                    Open::Window { .. } => window_plane,
                };
                let cells = plane
                    .get(start..start + length)
                    .ok_or_else(|| invalid("a block of a record is not backed"))?;
                Ok(KvRun { first, cells })
            })
            .collect()
    }
}

/// **The extents a pass writes, locked for writing**: each extent once, in lock order (pool, then
/// extent). A seat holds one extent, so the appends of two seats take two locks.
pub(crate) struct Writing<'p> {
    guards: Vec<(ExtentKey, RwLockWriteGuard<'p, Planes>)>,
    /// The blocks of the records whose rows were read again.
    fresh: FreshRows<Vec<u32>>,
}

/// **The blocks a pass writes of one record and one layer**, as disjoint mutable slices: the
/// record's blocks `first ..` (its positions' blocks, in its row's order), keys and values.
pub(crate) struct BlocksMut<'s> {
    /// The record's first block written (`position / 16` of the first position).
    pub(crate) first: usize,
    pub(crate) keys: Vec<&'s mut [u16]>,
    pub(crate) values: Vec<&'s mut [u16]>,
}

impl BlocksMut<'_> {
    /// **Position `position`'s row of `side`**, `row` elements, where the pass writes it.
    pub(crate) fn position(
        &mut self,
        side: Side,
        position: usize,
        row: usize,
    ) -> Option<&mut [u16]> {
        let blocks = match side {
            Side::Keys => &mut self.keys,
            Side::Values => &mut self.values,
        };
        let at = (position % BLOCK) * row;
        blocks
            .get_mut((position / BLOCK).checked_sub(self.first)?)?
            .get_mut(at..at + row)
    }
}

/// The record's blocks `positions` fall in (its row's indices).
fn span_of(positions: &Range<usize>) -> Range<usize> {
    if positions.is_empty() {
        0..0
    } else {
        positions.start / BLOCK..positions.end.div_ceil(BLOCK)
    }
}

/// One block a pass asks for: its guard, its plane in the extent, its index there, the write it
/// serves, its place among that write's blocks and its arena's side.
type Want = (usize, usize, usize, usize, usize, Side);

impl<'p> Writing<'p> {
    /// The extents every write of `writes` writes (a record and its positions), each locked once.
    ///
    /// # Errors
    /// A record with a block on the disk tier, or the table's refusal of a row ([`KvRecord::row_now`]).
    pub(crate) fn of(writes: &[(&'p KvRecord, Range<usize>)]) -> io::Result<Self> {
        let mut wanted: Vec<(ExtentKey, &'p CpuKvArenas)> = Vec::new();
        let mut fresh = Vec::new();
        for (record, positions) in writes {
            let pool: &'p CpuKvArenas = &record.pool;
            let span = span_of(positions);
            let row = record.row_now()?;
            let blocks = row.blocks().get(span).unwrap_or_default();
            for key in record.keys(blocks) {
                wanted.push((key, pool));
            }
            if let RowNow::Fresh { blocks, .. } = row {
                fresh.push((record.key(), blocks));
            }
        }
        wanted.sort_unstable_by_key(|(key, _)| *key);
        wanted.dedup_by_key(|(key, _)| *key);
        let guards = wanted
            .into_iter()
            .filter_map(|(key, pool)| pool.write(key.1).map(|guard| (key, guard)))
            .collect();
        Ok(Self { guards, fresh })
    }

    /// **The blocks each write covers of layer `layer`** (a write a record and the positions the
    /// pass writes of it), keys and values as disjoint slices, in the order `writes` names them:
    /// only the blocks the positions fall in are handed out, so a decode step touches one block a
    /// seat. A block two writes name, a block not backed, or positions past a record's blocks are
    /// refused.
    pub(crate) fn blocks_mut<'s>(
        &'s mut self,
        writes: &[(&KvRecord, Range<usize>)],
        layer: usize,
    ) -> io::Result<Vec<BlocksMut<'s>>> {
        let mut wants: Vec<Want> = Vec::new();
        let mut out = Vec::with_capacity(writes.len());
        for (index, (record, positions)) in writes.iter().enumerate() {
            let pool: &CpuKvArenas = &record.pool;
            let span = span_of(positions);
            // the row read again at `of` where one was, the record's own otherwise (a pass's records
            // read theirs at admission, and no spill or fill commits while a pass runs)
            let (row, may_be_tiered) = match (!self.fresh.is_empty())
                .then(|| self.fresh.iter().find(|(key, _)| *key == record.key()))
                .flatten()
            {
                Some((_, blocks)) => (blocks.as_slice(), true),
                None => (record.blocks.as_slice(), record.on_tier()),
            };
            if span.end > row.len() {
                return Err(invalid("a write past the record's blocks"));
            }
            // a record whose cached row is all on the card (the card-only road) scans nothing
            let card = pool.card_blocks();
            if may_be_tiered
                && row[span.clone()]
                    .iter()
                    .any(|block| *block as usize >= card)
            {
                return Err(invalid(TIERED));
            }
            for (place, block) in row[span.clone()].iter().enumerate() {
                let (extent, within, _) = pool.place(*block);
                let guard = self
                    .guards
                    .binary_search_by_key(&(pool.id, extent), |(key, _)| *key)
                    .map_err(|_| invalid("a block whose extent the pass did not lock"))?;
                for side in [Side::Keys, Side::Values] {
                    wants.push((guard, pool.arena(layer, side), within, index, place, side));
                }
            }
            let none = || {
                std::iter::repeat_with(|| None)
                    .take(span.len())
                    .collect::<Vec<_>>()
            };
            out.push((span.start, pool.row, pool.extent_elements(), none(), none()));
        }
        wants.sort_unstable_by_key(|want| (want.0, want.1, want.2));
        let mut next = 0;
        for (guard, (_, planes)) in self.guards.iter_mut().enumerate() {
            let mut planes: &'s mut [Vec<u16>] = planes.as_mut_slice();
            let mut planes_passed = 0;
            while let Some(&(wanted, plane_at, _, index, ..)) = wants.get(next) {
                if wanted != guard {
                    break;
                }
                let (row, elements) = (out[index].1, out[index].2);
                let (plane, rest) = std::mem::take(&mut planes)
                    .get_mut(plane_at - planes_passed..)
                    .and_then(<[Vec<u16>]>::split_first_mut)
                    .ok_or_else(|| invalid("a block of a record is not backed"))?;
                planes = rest;
                planes_passed = plane_at + 1;
                let mut cells: &'s mut [u16] = plane.as_mut_slice();
                let mut cells_passed = 0;
                while let Some(&(wanted, at, within, index, place, side)) = wants.get(next) {
                    if wanted != guard || at != plane_at {
                        break;
                    }
                    let start = within * BLOCK * row;
                    let length = (BLOCK * row).min(elements.saturating_sub(start));
                    let skip = start
                        .checked_sub(cells_passed)
                        .ok_or_else(|| invalid("a block two writes name"))?;
                    if skip + length > cells.len() {
                        return Err(invalid("a block of a record is not backed"));
                    }
                    let (block, rest) = std::mem::take(&mut cells)[skip..].split_at_mut(length);
                    cells = rest;
                    cells_passed = start + length;
                    let (_, _, _, keys, values) = &mut out[index];
                    let slot = match side {
                        Side::Keys => &mut keys[place],
                        Side::Values => &mut values[place],
                    };
                    *slot = Some(block);
                    next += 1;
                }
            }
        }
        out.into_iter()
            .map(|(first, _, _, keys, values)| {
                let whole = |blocks: Vec<Option<&'s mut [u16]>>| {
                    blocks
                        .into_iter()
                        .collect::<Option<Vec<_>>>()
                        .ok_or_else(|| invalid("a block of a write was not handed out"))
                };
                Ok(BlocksMut {
                    first,
                    keys: whole(keys)?,
                    values: whole(values)?,
                })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A record maps its whole window from the lowest free blocks, backs one extent, and gives
    /// both back when dropped**; a second record takes the next extent, and the first's drop moves the
    /// second's blocks below (the shared pool's compaction) and gives the top extent back, so the next
    /// record takes the next extent again.
    ///
    /// **Mutation caught:** a drop that keeps its blocks or its extent, an extent not backed at the
    /// map, a record of more or fewer blocks than its window.
    #[test]
    fn a_record_holds_its_window_in_blocks_and_gives_them_back() {
        // two layers of 2048 elements, a window of 512 positions: 32 blocks of 64 KiB, an extent
        let pool = CpuKvArenas::new(2, 2048, 512, 3).expect("a pool");
        let window = |extent: u32| (extent * 32..extent * 32 + 32).collect::<Vec<u32>>();
        // nothing backed: the table hands out no block until an extent is
        assert_eq!((pool.free_blocks(), pool.backed_extents()), (0, 0));
        let first = pool.record().expect("a record");
        assert_eq!(first.blocks(), window(0));
        assert_eq!(first.mapped(), pool.capacity());
        // 512 positions of 2048 elements, in each of four arenas: the plane a seat held before
        assert_eq!(first.arena_bytes(), 512 * 2048 * 2);
        assert_eq!(first.bytes(), 4 * 512 * 2048 * 2);
        let mut second = pool.record().expect("a record");
        assert_eq!(second.blocks(), window(1));
        assert_eq!((pool.free_blocks(), pool.backed_extents()), (0, 2));
        drop(first);
        second.refresh().expect("the row read again");
        assert_eq!(second.blocks(), window(0), "moved below the top extent");
        assert_eq!((pool.free_blocks(), pool.backed_extents()), (0, 1));
        let third = pool.record().expect("a record");
        assert_eq!(third.blocks(), window(1));
        let fourth = pool.record().expect("a record");
        assert!(pool.record().is_err(), "every region is held");
        drop((second, third, fourth));
        assert_eq!((pool.free_blocks(), pool.backed_extents()), (0, 0));
    }

    /// **An extent mapped partway is charged for the planes it holds, and the road that ends short gives it back
    /// whole** (the review's Medium 3 of 1d5006fae): an account with room for two and a half planes maps two of
    /// extent 0's four and answers `NeedsRoom` by the ledger at the third, its two planes charged; an address in the
    /// refused arena is no place of the copy thread (`holds` is false) and a copy, read or write naming it is
    /// refused by name, never sliced; the extent given back releases both grants. A record on that account (the shared
    /// road) is refused by name with nothing charged and no plane left, and once the account holds an extent the
    /// same record is made.
    ///
    /// **Mutation caught:** `holds` answering an empty plane (true), a copy slicing an empty plane (a panic), the
    /// partway planes left charged after the unmap, the refused arena's grant kept.
    #[test]
    fn an_extent_mapped_partway_is_charged_for_its_planes_and_refused_by_name_where_empty() {
        use tenta_pool_runtime::host_copy::HostPlaces;
        let ledger = tenta_cache::device_ledger::DeviceLedger::new();
        let granule = crate::placement::page_bytes().max(1);
        // two layers of 2048 elements, a window of 512 positions: four planes of 2 MiB an extent
        let pool = CpuKvArenas::new(2, 2048, 512, 2).expect("a pool");
        let plane = charged(pool.extent_plane_bytes(), granule);
        let account = Arc::new(
            ledger
                .account(2 * plane + plane / 2, granule)
                .expect("an account"),
        );
        pool.adopt_account(Some(Arc::clone(&account)))
            .expect("no extent yet");
        let outcome = pool
            .map_extent(0, Some(&account))
            .expect("an extent of the pool");
        assert!(
            matches!(
                outcome,
                MapOutcome::NeedsRoom {
                    arena: ArenaId(2),
                    short: Short::Ledger(_)
                }
            ),
            "{outcome:?}"
        );
        assert_eq!(
            account.own_mapped(),
            2 * plane,
            "the two planes held, charged"
        );
        assert!(!pool.mapped(0), "partway is not backed");
        let span = pool.arena_span();
        let at = |arena: u64| DeviceAddr(arena * span + 64);
        assert!(pool.holds(at(1), 64), "a held plane is a place");
        assert!(!pool.holds(at(2), 64), "an empty plane is no place");
        for (to, from) in [
            (at(2), at(1)),
            (at(1), at(2)),
            (at(2), at(3)),
            (at(3), DeviceAddr(64)),
        ] {
            let refused = pool.copy(to, from, 64).expect_err("an empty plane");
            assert!(refused.to_string().contains("not backed"), "{refused}");
        }
        assert!(pool.read_with(at(2), 64, &mut |_| Ok(())).is_err());
        assert!(pool.write_with(at(3), 64, &mut |_| Ok(())).is_err());
        assert!(pool.copy(at(1), at(0), 64).is_ok(), "two held planes copy");
        assert!(pool.unmap_extent(0, Some(&account)));
        assert_eq!(account.own_mapped(), 0, "both grants back");
        // the shared road on the same account: short by the ledger, refused by name, nothing kept
        let Err(refused) = pool.record() else {
            panic!("a record past the account");
        };
        assert!(
            refused.kind() != io::ErrorKind::OutOfMemory,
            "the ledger names its shortfall: {refused}"
        );
        assert_eq!(
            (account.own_mapped(), pool.backed_extents()),
            (0, 0),
            "nothing charged"
        );
        assert!(
            pool.read(0)
                .is_some_and(|planes| planes.iter().all(Vec::is_empty)),
            "no plane left"
        );
        assert!(!pool.holds(at(0), 64), "a given-back plane is no place");
        drop(pool);
        // a device whose one `P` holds an extent (a ledger holds one `P`)
        let ledger = tenta_cache::device_ledger::DeviceLedger::new();
        let pool = CpuKvArenas::new(2, 2048, 512, 2).expect("a pool");
        let account = Arc::new(ledger.account(4 * plane, granule).expect("an account"));
        pool.adopt_account(Some(Arc::clone(&account)))
            .expect("no extent yet");
        let record = pool.record().expect("an extent's room");
        assert_eq!(
            (account.own_mapped(), pool.backed_extents()),
            (4 * plane, 1)
        );
        drop(record);
    }

    /// **The extents the account is charged are the extents backed, through a make, a release and its
    /// compaction** (ADR-0069 step 4): on a pool of an account every plane of every backed extent is one grant
    /// mapped, nothing else; a seat's prepaid window maps its planes from the seat's grant, pending until the
    /// make settles, and a make refused gives them back with the hold they drew.
    ///
    /// **Mutation caught:** an extent mapped or freed without its grant (charged and backed apart), a prepaid
    /// plane mapped twice or not cancelled with a refused make, a give-back that leaves the top extent mapped.
    #[test]
    fn the_extents_charged_are_the_extents_backed_through_a_make_a_release_and_a_compaction() {
        let ledger = tenta_cache::device_ledger::DeviceLedger::new();
        let granule = crate::placement::page_bytes().max(1);
        let account = Arc::new(ledger.account(1 << 30, granule).expect("an account"));
        // two layers of 2048 elements, a window of 512 positions (32 blocks of 64 KiB: an extent), three records
        let pool = CpuKvArenas::new(2, 2048, 512, 3).expect("a pool");
        pool.adopt_account(Some(Arc::clone(&account)))
            .expect("no extent yet");
        let plane = charged(pool.extent_plane_bytes(), granule);
        let backed = |pool: &CpuKvArenas| (pool.backed_extents() * 4) as u64 * plane;
        let first = pool.record().expect("a record");
        let mut second = pool.record().expect("a record");
        assert_eq!(
            (pool.backed_extents(), account.own_mapped()),
            (2, backed(&pool))
        );
        assert_eq!(
            pool.record_charge(granule),
            4 * plane,
            "a record's blocks are an extent of each arena"
        );
        // the release moves the second record below and gives the top extent back with its grants
        drop(first);
        second.refresh().expect("the row read again");
        assert_eq!(second.blocks(), (0..32).collect::<Vec<u32>>());
        assert_eq!(
            (pool.backed_extents(), account.own_mapped()),
            (1, backed(&pool))
        );
        // a make on a prepaid window: its planes are parts of the seat's grant, pending until it settles
        account.hold_ahead(4 * plane).expect("a promise's hold");
        pool.prepay(account.request(4 * plane).expect("the window"));
        let made = pool.record().expect("a record");
        assert_eq!(
            account.own_mapped(),
            plane * 4,
            "the prepaid planes pending"
        );
        pool.settle_prepaid(true);
        assert_eq!(
            (pool.backed_extents(), account.own_mapped()),
            (2, backed(&pool))
        );
        drop(made);
        assert_eq!(
            (pool.backed_extents(), account.own_mapped()),
            (1, backed(&pool))
        );
        // a make refused: its record's extent goes back, its planes' parts cancelled to the hold they drew
        account.hold_ahead(4 * plane).expect("a promise's hold");
        let held = account.held_ahead();
        pool.prepay(account.request(4 * plane).expect("the window"));
        let refused = pool.record().expect("a record");
        drop(refused);
        pool.settle_prepaid(false);
        assert_eq!(
            (pool.backed_extents(), account.own_mapped()),
            (1, backed(&pool))
        );
        assert_eq!(
            account.held_ahead(),
            held,
            "the hold the window drew is back"
        );
        drop(second);
        assert_eq!((pool.backed_extents(), account.own_mapped()), (0, 0));
    }

    /// **A compaction moves a record's cells with its blocks, in order** (the card half of `copy_now`): the
    /// second record's cells, written before the first's release, read the same from its new blocks, which are
    /// one run as before, and the extent it left is given back.
    ///
    /// **Mutation caught:** a move that renames the blocks without copying the cells (the card half a no-op), a
    /// relocation that reverses the row (one run a block), a give-back that keeps the emptied extent.
    #[test]
    fn a_compaction_moves_a_records_cells_with_its_blocks_in_order() {
        // two layers of 2048 elements, a window of 512 positions: an extent a record
        let (row, window) = (2048, 512);
        let pool = CpuKvArenas::new(2, row, window, 2).expect("a pool");
        let first = pool.record().expect("a record");
        let mut second = pool.record().expect("a record");
        assert_eq!(second.blocks(), (32..64).collect::<Vec<u32>>());
        let cells = |layer: usize, side: Side| -> Vec<u16> {
            let base = (layer as u16) << 12 | if side == Side::Keys { 0 } else { 0x800 };
            (0..window * row).map(|cell| base ^ cell as u16).collect()
        };
        for layer in 0..2 {
            for side in [Side::Keys, Side::Values] {
                first
                    .copy_in(layer, side, &vec![0x7777; window * row])
                    .expect("written");
                second
                    .copy_in(layer, side, &cells(layer, side))
                    .expect("written");
            }
        }
        drop(first);
        second.refresh().expect("the row read again");
        assert_eq!(
            (second.blocks().to_vec(), pool.backed_extents()),
            ((0..32).collect::<Vec<u32>>(), 1)
        );
        let reading = Reading::of([&second]).expect("a reading");
        assert_eq!(
            reading.runs(&second, 1, Side::Values).expect("runs").len(),
            1
        );
        drop(reading);
        for layer in 0..2 {
            for side in [Side::Keys, Side::Values] {
                assert!(
                    second.copy_out(layer, side, window).expect("read") == cells(layer, side),
                    "layer {layer} {side:?}"
                );
            }
        }
    }

    /// **A view reads position `p` at block `row[p / 16]`, row `p % 16`**, whatever blocks the
    /// row names, and a block of a reused extent is zeroed at its map.
    ///
    /// **Mutation caught:** a view indexing the arena by position, a reused block keeping the bytes
    /// of its last holder.
    #[test]
    fn a_view_reads_a_position_through_its_row() {
        let pool = CpuKvArenas::new(1, 2, 64, 2).expect("a pool");
        let mut a = pool.record_through(16).expect("a record");
        let mut b = pool.record_through(16).expect("a record");
        pool.grow(&mut a, 32).expect("grown");
        pool.grow(&mut b, 32).expect("grown");
        assert_eq!((a.blocks(), b.blocks()), (&[0, 2][..], &[1, 3][..]));
        let rows: Vec<u16> = (0..64).collect();
        a.copy_in(0, Side::Keys, &rows).expect("written");
        assert_eq!(a.copy_out(0, Side::Keys, 32).expect("read"), rows);
        assert_eq!(b.copy_out(0, Side::Keys, 32).expect("read"), vec![0; 64]);
        drop(a);
        // b still holds the extent: a's blocks go back to the table and are zeroed at their next map
        let c = pool.record_through(32).expect("a record");
        assert_eq!(c.blocks(), &[0, 2]);
        assert_eq!(c.copy_out(0, Side::Keys, 32).expect("read"), vec![0; 64]);
    }

    /// **A record on consecutive blocks reads as one run from position zero, its whole plane; a
    /// record on interleaved blocks as one run a block**, and a write locks only the extents it
    /// writes.
    ///
    /// **Mutation caught:** a run not coalesced over consecutive blocks (the per-position lookup
    /// back in the kernels), runs coalesced over blocks that are not consecutive.
    #[test]
    fn a_record_on_consecutive_blocks_is_one_run_its_plane() {
        // one layer of 2048 elements: a block is 64 KiB, an extent 32 blocks; a window of 48 positions
        let (row, cells) = (2048, BLOCK * 2048);
        let pool = CpuKvArenas::new(1, row, 48, 13).expect("a pool");
        let whole = pool.record().expect("a record");
        let reading = Reading::of([&whole]).expect("a reading");
        let runs = reading.runs(&whole, 0, Side::Values).expect("runs");
        assert_eq!(runs.len(), 1);
        assert_eq!((runs[0].first, runs[0].cells.len()), (0, 48 * row));
        drop(reading);
        // nine more windows fill blocks 3 to 29; the next one's blocks 30, 31 and 32 cross an extent's edge
        let filled: Vec<KvRecord> = (0..9).map(|_| pool.record().expect("a record")).collect();
        let edge = pool.record().expect("a record");
        assert_eq!(edge.blocks(), &[30, 31, 32]);
        let mut a = pool.record_through(16).expect("a record");
        let mut b = pool.record_through(16).expect("a record");
        pool.grow(&mut a, 48).expect("grown");
        pool.grow(&mut b, 48).expect("grown");
        assert_eq!(
            (a.blocks(), b.blocks()),
            (&[33, 35, 36][..], &[34, 37, 38][..])
        );
        let reading = Reading::of([&edge, &a, &b]).expect("a reading");
        let spans = |record| {
            reading
                .runs(record, 0, Side::Keys)
                .expect("runs")
                .iter()
                .map(|run| (run.first, run.cells.len()))
                .collect::<Vec<_>>()
        };
        // the edge's consecutive blocks are one run an extent; a's 33 and 35 are two runs, 35 and 36 one
        assert_eq!(spans(&edge), [(0, 2 * cells), (32, 16 * row)]);
        assert_eq!(spans(&a), [(0, cells), (16, 2 * cells)]);
        assert_eq!(spans(&b), [(0, cells), (16, 2 * cells)]);
        drop(reading);
        let writes = [(&a, 17..18), (&b, 0..0)];
        let writing = Writing::of(&writes).expect("a writing");
        assert_eq!(writing.guards.len(), 1, "one extent written, one locked");
        drop(writing);
        drop(filled);
    }

    /// **The views of a decode pass, timed** (diagnostic, run by hand): eight seats of a 32K window
    /// over 32 attention layers, the locks and both sides' runs of every seat built once a layer,
    /// as a dense pass builds them.
    #[test]
    #[ignore = "diagnostic timing, run by hand"]
    fn view_build_timing() {
        let (layers, window, seats) = (32, 32_768, 8);
        let pool = CpuKvArenas::new(layers, 8, window, seats).expect("a pool");
        let records: Vec<KvRecord> = (0..seats)
            .map(|_| pool.record().expect("a record"))
            .collect();
        let passes = 20;
        let started = std::time::Instant::now();
        let mut runs_seen = 0;
        for _ in 0..passes {
            for layer in 0..layers {
                let reading = Reading::of(records.iter()).expect("a reading");
                for record in &records {
                    runs_seen += reading.runs(record, layer, Side::Keys).expect("runs").len();
                    runs_seen += reading
                        .runs(record, layer, Side::Values)
                        .expect("runs")
                        .len();
                }
            }
        }
        let each = started.elapsed() / passes;
        eprintln!(
            "diagnostic: views of one 8-seat pass over {layers} layers, {window}-position windows: {each:?} ({runs_seen} runs)"
        );
    }
}
