// =============================================================================
// File: seats.rs
// Description: The seats of one NVIDIA workspace over the engine's one shared paged key/value pool
//              (ABI groups 15 and 16): the neutral block table that maps each seat's blocks, what
//              each seat holds, its promises and shortfalls, and the figures the capacity, report
//              and ledger words answer.
// Example: let mut pool = NvidiaSeatPool::for_engine(&shape, &limits)?;
//          for lane in pool.map_and_rows(seat, positions)? { engine.set_table_row(lane.region, &lane.row)?; }
// =============================================================================

//! **The map is `tenta_cache::BlockTable`'s, held by the shared seat pool, the buffer is the engine's** — the rule the
//! AMD and Apple engines follow (ADR-0069: the table, each seat's recency and its pin are `tenta_pool_runtime::SeatPool`'s,
//! the one pool type of every backend). The table maps a seat's Nth block to a physical block of the pool, hands
//! blocks out on demand, keeps every seat's promise, and answers the row; this module hands that
//! row (one entry per block of the window, without the table's slack entry) to
//! `Engine::set_table_row` before the step that reads it. Nothing here touches the card.
//!
//! **A seat cannot rewind.** The engine folds every position a seat takes into its recurrent state
//! and convolution window, so a seat is cut to zero or to where it stands and to nothing between
//! (`tenta_core_types::truncation_is_exact`), and a step starts at zero or where the seat stands.
//!
//! **A seat of several lanes** (Gemma 4's ring lanes, ADR-0069 amendment of 2026-12-05) is `L` regions of the table, lane
//! `l` of seat `s` region `s * L + l`, every promise, mapping, cut and release of it going through the shared
//! [`tenta_pool_runtime::SeatLanes`]; a windowed lane is a ring whose head drops at a pass's commit to the pass's mark
//! ([`tenta_pool_runtime::RingMarks`], held here beside the pool). A pool of one lane is a seat a region, every call the
//! table's own, so it is what it was.

// Wired into the C tables by the executor in a later slice; the tests exercise every item.
#![cfg_attr(not(test), allow(dead_code))]

use crate::engine::{CUDA_POOL_BLOCK_POSITIONS, EngineLimits, EngineShape};
use crate::plugin::error::{NvidiaRefusal, NvidiaResult};
use tenta_cache::capacity::{BlockTable, CacheGeometry, CapacityRefusal, SpilledBlock};
use tenta_cache::kv_extents::KvExtents;
use tenta_cache::kv_table::KvTable;
use tenta_device::plugin::repr::{
    PlacementLedgerRepr, PlacementReportRepr, SeatCapacityRepr, WorkspacePolicyRepr,
};
use tenta_pool_runtime::ArenaGeometry;
use tenta_pool_runtime::SeatPool;
use tenta_pool_runtime::transfer::LaneLayout;
use tenta_pool_runtime::{KvLanes, LaneMark, RingMarks, RunKind, SeatLanes};

/// **One seat's run of a pass**: the seat, its first position, the position behind its last and whether it writes a prompt.
pub(crate) type RoomRun = (usize, usize, usize, RunKind);

/// Positions in one pool block, as the table counts them.
const BLOCK: usize = CUDA_POOL_BLOCK_POSITIONS as usize;

/// A table refusal as this plugin's: a pool that cannot hold the blocks now is `BUSY` (what stands
/// in the way is held by other seats); everything else is a request outside the geometry.
fn refused(refusal: CapacityRefusal) -> NvidiaRefusal {
    match refusal {
        CapacityRefusal::PoolExhausted { .. } => NvidiaRefusal::OutOfDeviceMemory,
        _ => NvidiaRefusal::TooLarge,
    }
}

/// **Every seat of one workspace and the pool they share.**
pub(crate) struct NvidiaSeatPool {
    /// **The shared seat pool**: the block table (one card's whole table, `KvTable::Whole`), and each seat's recency and
    /// pin (`kv_use`: when it was last mapped for a step, the order a spill visits seats in, least recent first; ABI 53's
    /// pins, whose blocks spill only when nothing unpinned can).
    pool: SeatPool,
    /// Positions each seat holds: where its next step stands.
    held: Vec<usize>,
    /// Positions one seat may reach: the window, a whole number of blocks.
    window: usize,
    /// The time each seat's last step took, in nanoseconds; `u64::MAX` before its first and after
    /// a release (group 16's `last_step_occupancy`).
    occupancy: Vec<u64>,
    /// Bytes one pool block costs over every cached layer, keys and values together.
    block_bytes: u64,
    /// Whether a seat can be cut to any position: its engine keeps no state that folds positions (the dense engine).
    rewinds: bool,
    /// The blocks each seat was promised ([`Self::reserve`]), zero for none.
    promised: Vec<usize>,
    /// The host store a streamed pool spills into ([`Self::add_store`]), `None` for a pool that never spills.
    store: Option<SpillRule>,
    /// **The keep tail once more than one seat is promised** ([`Self::spill_keep`]): one prompt chunk's blocks and one
    /// more, where the store rule's `keep` is a lone prompt's wide chunk run's; `None` where the two are one.
    narrow_keep: Option<usize>,
    /// **Whether the pool's spills are the shared room road's** (`SeatPool::card_room_for` over one card's device, ADR-0069
    /// N1; [`Self::spill_on_the_card`]): its admissions try no spill and its steps never spill through
    /// [`Self::map_spilling`]. `false` for a tensor group's ranks, which spill on their own road until the group map.
    card_spills: bool,
    /// **The seats whose rows a compaction renamed and could not write to the engine** ([`Self::poison`]): every word
    /// naming one is refused by name until it is released, since its row and the table name different blocks.
    poisoned: Vec<bool>,
    /// **The marks of the ring passes on the card and the ring fault** (ADR-0069 amendment of 2026-12-05, decision 3): every
    /// call is empty on a pool of one lane.
    rings: RingMarks,
}

/// **One lane's table row of a seat, to write to the engine**: the region (`seat * L + lane`), its row (one pool block id
/// a block of the window, as [`NvidiaSeatPool::map_and_row`] answers it, on a pool of one lane; on a pool of ring lanes
/// the blocks the region holds from its origin, none for a region that holds nothing) and the entry the row begins at
/// (the blocks its ring dropped; zero on a pool of one lane).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct LaneRow {
    pub region: usize,
    pub row: Vec<u32>,
    pub origin: u32,
}

/// **The refusal of a one-row road on a seat of ring lanes** (a mapping, a block list or a row of one region): a seat of
/// several lanes is read lane by lane, its images by [`NvidiaSeatPool::image_blocks`] and
/// [`NvidiaSeatPool::claim_image`], its handles by [`NvidiaSeatPool::share`] and [`NvidiaSeatPool::adopt`].
const RING_SEAT_ONE_ROW: &str = "a seat of ring lanes is read lane by lane, not as one row";

/// **The refusal of every step after a ring's head failed to drop after a pass that ran** (decision 3): the card's table
/// rows may no longer be the host's.
const RING_FAULT: &str = "a ring's head did not drop after a pass that ran, so the card's table rows may not be the host's";

/// **`W` of a pool of `lanes` for a word of `word_rows` rows** ([`tenta_pool_runtime::ring_word_rows`]), its refusal by
/// name (`NOT_COMPUTED`: a load the rings cannot be cut for).
fn ring_word(lanes: &KvLanes, word_rows: usize, widest: usize) -> NvidiaResult<usize> {
    tenta_pool_runtime::ring_word_rows(lanes.lanes().len(), word_rows, widest)
        .map_err(|error| NvidiaRefusal::NotComputed(error.to_string()))
}

/// **How a seat pool with a host store spills** (the ring design note's section 17): the most blocks one step can write
/// (`keep`, every seat's minimum on the card) and the blocks a spill moves at least (`quantum`, one split of a seat's longest
/// row, so a seat's store run grows a split at a time).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SpillRule {
    pub keep: usize,
    pub quantum: usize,
}

impl NvidiaSeatPool {
    /// **The block table**: one card's whole table (the pool is cut as `KvTable::Whole`, never sliced).
    fn map(&self) -> &BlockTable {
        match &self.pool.table {
            KvTable::Whole(table) => table,
            KvTable::Sliced { .. } => unreachable!("an NVIDIA seat pool is one card's whole table"),
        }
    }

    /// **The card blocks the promises still take on a table that promises from the card**
    /// (`BlockTable::card_taken_beside` of no region: a ring lane's unmapped promise, and what the store cannot hold of a
    /// promise past the card), which a limit of the table keeps below it (`BlockTable::limit_blocks`); zero on any other.
    pub(crate) fn card_taken(&self) -> usize {
        let map = self.map();
        if map.promises_from_the_card() {
            map.card_taken_beside(&[])
        } else {
            0
        }
    }

    /// The pool's one card's whole table (the disk tier's deep slots are added behind its store's).
    pub(crate) fn table_mut(&mut self) -> &mut BlockTable {
        self.map_mut()
    }

    /// **The positions a block of the pool's table holds**: the engine's sixteen, or a group cut in sequence slices'
    /// `16 · s` (ADR-0049 amendment of 2026-12-12, each rank its own sixteen rows of a table block).
    pub(crate) fn block(&self) -> usize {
        self.map().geometry().block_positions()
    }

    fn map_mut(&mut self) -> &mut BlockTable {
        match &mut self.pool.table {
            KvTable::Whole(table) => table,
            KvTable::Sliced { .. } => unreachable!("an NVIDIA seat pool is one card's whole table"),
        }
    }

    /// `seats` seats of `window` positions each (rounded up to whole blocks) over a pool of
    /// `pool_blocks` blocks of `block_bytes` each. Refused for no seat, no block, or a pool larger
    /// than every seat's whole window together, which no seat could ever address.
    pub(crate) fn new(
        seats: usize,
        window: usize,
        pool_blocks: usize,
        block_bytes: u64,
    ) -> NvidiaResult<Self> {
        Self::cut(seats, window, pool_blocks, block_bytes, (None, BLOCK))
    }

    /// **`seats` seats of `lanes`' lanes each** (Gemma 4's ring lanes, ADR-0069 amendment of 2026-12-05, decisions 2 to
    /// 4) over a pool of `pool_blocks` blocks of one lane's `block_bytes`: the table cut for `seats * L` regions of
    /// `window` positions, every windowed lane a ring held on the card and bound for a word of `widest` rows of one seat
    /// (the engine's widest pass) until the seal binds the host's word ([`Self::bind_word`]). [`Self::new`] for no lanes or
    /// one lane.
    ///
    /// # Errors
    /// As [`Self::new`], and [`NvidiaRefusal::NotComputed`] for a widest pass the rings cannot be cut for.
    pub(crate) fn in_lanes(
        seats: usize,
        window: usize,
        pool_blocks: usize,
        block_bytes: u64,
        (lanes, widest): (Option<&KvLanes>, usize),
        block: usize,
    ) -> NvidiaResult<Self> {
        let Some(lanes) = lanes.filter(|lanes| lanes.lanes().len() > 1) else {
            return Self::cut(seats, window, pool_blocks, block_bytes, (None, block));
        };
        let word = ring_word(lanes, widest, widest)?;
        let seat_lanes = SeatLanes::of(lanes, block, seats, word).ok_or(NvidiaRefusal::TooLarge)?;
        Self::cut(
            seats,
            window,
            pool_blocks,
            block_bytes,
            (Some(seat_lanes), block),
        )
    }

    /// The pool of [`Self::new`] and [`Self::in_lanes`]: a region a seat, or a region a lane of a seat of `lanes`.
    fn cut(
        seats: usize,
        window: usize,
        pool_blocks: usize,
        block_bytes: u64,
        (lanes, block): (Option<SeatLanes>, usize),
    ) -> NvidiaResult<Self> {
        if seats == 0 || pool_blocks == 0 || block == 0 {
            return Err(NvidiaRefusal::Empty);
        }
        let window = window
            .div_ceil(block)
            .max(1)
            .checked_mul(block)
            .ok_or(NvidiaRefusal::TooLarge)?;
        let regions = lanes.as_ref().map_or(seats, SeatLanes::regions);
        // One element a position: the table is asked for blocks and rows, never for element
        // offsets, which are the engine's (its pool is addressed by block id).
        let geometry = CacheGeometry::new(window, regions, 1, block).map_err(refused)?;
        let mut map = BlockTable::pooled(geometry, pool_blocks).map_err(refused)?;
        if let Some(lanes) = &lanes {
            lanes.hold_rings(&mut map).map_err(refused)?;
            // a seat the card could hold whole is promised from it alone, a seat past it the store for its full lanes
            // (ADR-0069 amendment of 2026-12-08)
            if lanes.lanes() > 1 {
                map.promise_the_store_past_the_card();
            }
        }
        let mut pool = SeatPool::cut(KvTable::Whole(map), None, regions, None, &[]);
        if let Some(lanes) = lanes {
            pool.lay_lanes(lanes).map_err(|_| NvidiaRefusal::TooLarge)?;
        }
        Ok(Self {
            pool,
            held: vec![0; seats],
            window,
            occupancy: vec![u64::MAX; seats],
            block_bytes,
            rewinds: false,
            promised: vec![0; seats],
            store: None,
            narrow_keep: None,
            card_spills: false,
            poisoned: vec![false; seats],
            rings: RingMarks::new(seats),
        })
    }

    /// **Binds a pool of ring lanes to the host's prompt word of `word_rows` rows of one seat** (decision 4: `W`, at most
    /// `widest`, the engine's widest pass; [`tenta_pool_runtime::ring_word_rows`]): every ring's promise is cut for it.
    /// Nothing on a pool of one lane. Asked of a fresh pool only (no promise, block, store or extents), as the seal asks it,
    /// over the regions and the held rings [`Self::in_lanes`] cut.
    ///
    /// # Errors
    /// [`NvidiaRefusal::InvalidCall`] for a pool already in use; [`NvidiaRefusal::NotComputed`] for a word the rings cannot
    /// be cut for, by name.
    pub(crate) fn bind_word(
        &mut self,
        lanes: &KvLanes,
        word_rows: usize,
        widest: usize,
    ) -> NvidiaResult<()> {
        if self.lanes() <= 1 {
            return Ok(());
        }
        if self.store.is_some()
            || self.in_extents()
            || self.map().promised_regions() > 0
            || self.held_anywhere() > 0
        {
            return Err(NvidiaRefusal::InvalidCall(
                "a pool's rings are bound to the host's word before anything is promised, mapped, stored or backed",
            ));
        }
        let word = ring_word(lanes, word_rows, widest)?;
        let seat_lanes = SeatLanes::of(lanes, self.block(), self.seats(), word)
            .ok_or(NvidiaRefusal::TooLarge)?;
        self.pool
            .lay_lanes(seat_lanes)
            .map_err(|_| NvidiaRefusal::TooLarge)
    }

    /// **Offers every seat of a pool of ring lanes a prompt word from `floor` to the bound word** (the coordinator's ruling
    /// of 2026-12-08, `SeatLanes::offering`): a seat stands at the floor until its request is seated wider
    /// ([`Self::seat_word`]). Nothing on a pool of one lane or where the floor is the bound word. Asked of a fresh pool
    /// only, as [`Self::bind_word`].
    ///
    /// # Errors
    /// As [`Self::bind_word`]; [`NvidiaRefusal::NotComputed`] for a floor the rings cannot be cut for or past the bound word.
    pub(crate) fn offer_floor(&mut self, lanes: &KvLanes, floor: usize) -> NvidiaResult<()> {
        let word = self.pool.lanes.word_rows();
        if self.lanes() <= 1 || floor == word {
            return Ok(());
        }
        if self.store.is_some()
            || self.in_extents()
            || self.map().promised_regions() > 0
            || self.held_anywhere() > 0
        {
            return Err(NvidiaRefusal::InvalidCall(
                "a pool's rings are offered their words before anything is promised, mapped, stored or backed",
            ));
        }
        let floor = ring_word(lanes, floor, word)?;
        let offered = self
            .pool
            .lanes
            .clone()
            .offering(floor)
            .ok_or(NvidiaRefusal::TooLarge)?;
        self.pool
            .lay_lanes(offered)
            .map_err(|_| NvidiaRefusal::TooLarge)
    }

    /// **Whether the pool offers its seats more than one prompt word** ([`Self::offer_floor`]): the reservation then
    /// answers each seat's word (ABI 77).
    pub(crate) fn offers_words(&self) -> bool {
        self.pool.lanes.offered_words().len() > 1
    }

    /// **The prompt words `seat` may be seated at now, widest first** (`SeatLanes::seating_words`): every offered word for
    /// a seat with no promise and no block, the floor for a warm seat, none for a seat whose request holds a promise.
    ///
    /// # Errors
    /// A seat outside the workspace.
    pub(crate) fn seating_words(&self, seat: usize) -> NvidiaResult<Vec<usize>> {
        self.admit(seat)?;
        if self.lanes() <= 1 {
            return Ok(Vec::new());
        }
        self.pool
            .lanes
            .seating_words(self.map(), seat)
            .map_err(refused)
    }

    /// **Seats `seat`'s request at prompt word `word`** (`SeatLanes::seat_word`): its next promise is made for it.
    ///
    /// # Errors
    /// A seat outside the workspace.
    pub(crate) fn seat_word(&mut self, seat: usize, word: usize) -> NvidiaResult<()> {
        self.admit(seat)?;
        let (table, lanes) = self.table_and_lanes();
        lanes
            .seat_word(table, seat, word)
            .map(|_| ())
            .map_err(refused)
    }

    /// **`seat`'s prompt word** (`SeatLanes::prompt_word`), the rows its request's prompt chunks are cut to.
    pub(crate) fn prompt_word(&self, seat: usize) -> usize {
        self.pool.lanes.prompt_word(seat)
    }

    /// **The prompt words the pool offers a seat, widest first** (`SeatLanes::offered_words`).
    pub(crate) fn offered_words(&self) -> Vec<usize> {
        self.pool.lanes.offered_words()
    }

    /// **The word the pass scratch is held for** (`SeatLanes::wide_scratch_word`): the widest prompt word of a seat seated
    /// past the floor that still writes its prompt, `None` where no seat does.
    pub(crate) fn wide_scratch_word(&self) -> Option<usize> {
        self.pool.lanes.wide_scratch_word()
    }

    /// **No seat leans on the pass scratch any more** (`SeatLanes::end_leans`: a room road took it between passes).
    pub(crate) fn end_leans(&mut self) {
        self.pool.lanes.end_leans();
    }

    /// **The lanes a seat holds a region of each** (one for every pool but a ring pool's).
    pub(crate) fn lanes(&self) -> usize {
        self.pool.lanes.lanes()
    }

    /// The table and the seats' lanes over it, to borrow together.
    fn table_and_lanes(&mut self) -> (&mut BlockTable, &mut SeatLanes) {
        let SeatPool { table, lanes, .. } = &mut self.pool;
        match table {
            KvTable::Whole(table) => (table, lanes),
            KvTable::Sliced { .. } => unreachable!("an NVIDIA seat pool is one card's whole table"),
        }
    }

    /// **Region `region`'s row to write to the engine**, with the entry it begins at: the blocks the region holds from
    /// that entry, none for a region that holds nothing (a lane cut to zero, or a seat released whole behind a dropped
    /// window), whose row past them names no block. The engine keeps its entries past a row it is sent and reads no entry
    /// past a row's last mapped block (`emitter::kernels::TABLE_ENTRIES_READ_PAST`); a step maps and sends every lane's
    /// row through its reach first. Only the held entries are read: a step sends every lane's row of every seat it steps,
    /// and the window's whole row (8,193 entries at 131,072 positions) built only to be cut cost more than the rows sent.
    fn lane_row(&self, region: usize) -> NvidiaResult<LaneRow> {
        let lanes = &self.pool.lanes;
        let origin = lanes.origin(lanes.seat_of(region), region % lanes.lanes().max(1));
        let map = self.map();
        let row = (0..map.held(region).map_err(refused)?)
            .map(|block| map.card_entry(region, block))
            .collect::<Result<Vec<u32>, _>>()
            .map_err(refused)?;
        Ok(LaneRow {
            region,
            row,
            origin: u32::try_from(origin).map_err(|_| NvidiaRefusal::TooLarge)?,
        })
    }

    /// **Every lane's row of `seat` as the table holds it now**, in lane order: what a cut of a seat of several lanes sends
    /// the engine; none for a pool of one lane, whose seat's row its next step writes.
    pub(crate) fn lane_rows(&self, seat: usize) -> NvidiaResult<Vec<LaneRow>> {
        self.admit(seat)?;
        if self.lanes() == 1 {
            return Ok(Vec::new());
        }
        (0..self.lanes())
            .map(|lane| self.lane_row(self.pool.lanes.region(seat, lane)))
            .collect()
    }

    /// **A step of `rows` rows of `seat` from `first` that a ring pool takes** (decisions 3, 4 and 6), refused by name before
    /// any effect (`INVALID`, never a lost device): every step after a ring's drop failed, a step at a position whose
    /// window a ring dropped (a step at zero starts the seat again, [`Self::restart_rings`]), and a run of one seat wider
    /// than the word the rings are bound for. Nothing is refused on a pool of one lane.
    ///
    /// # Errors
    /// [`NvidiaRefusal::InvalidCall`] naming the case.
    pub(crate) fn admit_ring_step(
        &self,
        seat: usize,
        first: usize,
        rows: usize,
    ) -> NvidiaResult<()> {
        if self.lanes() == 1 {
            return Ok(());
        }
        if self.rings.fault().is_some() {
            return Err(NvidiaRefusal::InvalidCall(RING_FAULT));
        }
        if first != 0 && !self.pool.lanes.stands_at(seat, first) {
            return Err(NvidiaRefusal::InvalidCall(
                "a step of a seat at a position whose window its rings dropped",
            ));
        }
        // (a run wider than its seat's own word raises that word at its pass's promise, `Self::word_runs`)
        if rows > self.pool.lanes.word_rows() {
            return Err(NvidiaRefusal::InvalidCall(
                "a run of one seat wider than the word its rings are bound for",
            ));
        }
        Ok(())
    }

    /// **Starts a seat of ring lanes again at position zero** (decision 6): its lanes cut to zero where it stands there,
    /// released whole (its promise kept) where a ring dropped the window zero reads, and every mark its request took made
    /// stale either way, and its chain count forgotten ([`RingMarks::forget`]); the step's mapping writes every lane's row.
    /// Nothing on a pool of one lane, whose step from zero writes over the blocks it holds.
    ///
    /// # Errors
    /// The table's refusal of the cut.
    pub(crate) fn restart_rings(&mut self, seat: usize) -> NvidiaResult<()> {
        self.admit(seat)?;
        if self.lanes() == 1 {
            return Ok(());
        }
        let _returned = self.rewind_lanes(seat, 0, 0)?;
        self.rings.forget(seat);
        Ok(())
    }

    /// **The marks of a pass's runs `(seat, next)`** ([`RingMarks::take`], `next` the first row of the pass after it:
    /// [`tenta_pool_runtime::next_pass_first`]), taken as the pass is put to the card; none on a pool of one lane.
    pub(crate) fn take_marks(
        &mut self,
        runs: impl Iterator<Item = (usize, usize)>,
    ) -> Vec<LaneMark> {
        RingMarks::take(&mut self.pool.lanes, runs)
    }

    /// **Drops the rings of passes that ran to their `marks`** ([`RingMarks::commit`]) and answers every row a drop moved,
    /// with its new origin, to send to the engine before any pass reads the lane. Called after the passes' effects, with
    /// no pass on the card that reads a row a drop moves.
    ///
    /// # Errors
    /// The table's refusal of a drop, or a row past a word: the caller keeps it as the ring fault ([`Self::ring_fault_with`]).
    pub(crate) fn commit_marks(&mut self, marks: Vec<LaneMark>) -> std::io::Result<Vec<LaneRow>> {
        let moved = {
            let SeatPool { table, lanes, .. } = &mut self.pool;
            let KvTable::Whole(table) = table else {
                return Err(std::io::Error::other(
                    "an NVIDIA seat pool is one card's whole table",
                ));
            };
            self.rings.commit(lanes, table, marks)?
        };
        moved
            .iter()
            .map(|row| {
                self.lane_row(row.region())
                    .map_err(|refusal| std::io::Error::other(refusal.to_string()))
            })
            .collect()
    }

    /// **Keeps the first ring fault** ([`RingMarks::fault_with`]): every later step is refused by name.
    pub(crate) fn ring_fault_with(&mut self, error: &std::io::Error) {
        self.rings.fault_with(error);
    }

    /// **Whether a chained pass over `seats` must wait for its chain to drain** (decision 4's `C`,
    /// [`RingMarks::chain_refused`]); never on a pool of one lane.
    pub(crate) fn chain_refused(&self, seats: impl Iterator<Item = usize>) -> bool {
        self.rings.chain_refused(&self.pool.lanes, seats)
    }

    /// **A chained pass over `seats` is on the card with its `marks`** ([`RingMarks::submitted`]), one entry a chained
    /// round in the order they were started (none taken for a round whose submission failed).
    pub(crate) fn chain_submitted(
        &mut self,
        marks: Vec<LaneMark>,
        seats: impl Iterator<Item = usize>,
    ) {
        self.rings.submitted(marks, seats);
    }

    /// **The oldest chained round collected** ([`RingMarks::completed`]): the marks to commit once the chain has drained,
    /// none for a round that did not complete.
    pub(crate) fn chain_completed(&mut self, completed: bool, drained: bool) -> Vec<LaneMark> {
        self.rings.completed(completed, drained)
    }

    /// **Gives the pool a host store of `slots` slots** (plan role `kv-host-store`): a seat that needs a block while the
    /// card's free blocks are spent spills blocks into it in the one spill order (the shared room road on one card, the
    /// ranks' [`Self::map_spilling`] on a tensor group), and a promise counts its slots. Set once, before the pool is backed
    /// in extents (a seal adds the store first, then puts the pool under its budget). On a pool of ring lanes the store
    /// holds full lanes' blocks alone: a ring never leaves the card while its request lives, and only a seat whose whole
    /// need passes the card counts the store as its room (`BlockTable::promise_the_store_past_the_card`).
    ///
    /// # Errors
    /// [`NvidiaRefusal::TooLarge`] for a second store, no slot, a rule of no block, ids past the table's or a pool already
    /// backed in extents ([`Self::back_in_extents`]).
    pub(crate) fn add_store(&mut self, slots: usize, rule: SpillRule) -> NvidiaResult<()> {
        if self.store.is_some()
            || self.in_extents()
            || slots == 0
            || rule.keep == 0
            || rule.quantum == 0
        {
            return Err(NvidiaRefusal::TooLarge);
        }
        self.map_mut().add_store(slots).map_err(refused)?;
        self.store = Some(rule);
        Ok(())
    }

    /// **Puts the pool's spills on the shared room road** (one card's engine, whose device copies the blocks: ADR-0069 N1),
    /// so its admissions try no spill and its steps make their room through `SeatPool::card_room_for`.
    pub(crate) const fn spill_on_the_card(&mut self) {
        self.card_spills = true;
    }

    /// **Whether the pool spills into a host store through the shared room road** ([`Self::spill_on_the_card`]).
    pub(crate) const fn card_spills(&self) -> bool {
        self.card_spills && self.store.is_some()
    }

    /// **The seat the tier's slots are promised to now** (decision 9, `BlockTable::tiered_region`): the one live request
    /// whose own need passes the card, set by its promise and cleared when that promise ends; `None` on a pool whose store
    /// is not the tier.
    pub(crate) fn tiered_seat(&self) -> Option<usize> {
        self.map()
            .tiered_region()
            .filter(|_| self.map().store_is_the_tier())
            .map(|region| self.pool.lanes.seat_of(region))
    }

    /// The host store's spill rule, `None` without a store.
    pub(crate) fn spill_rule(&self) -> Option<SpillRule> {
        self.store.map(|rule| SpillRule {
            keep: self.spill_keep(),
            ..rule
        })
    }

    /// **The blocks a seat that spills keeps on the card** (the blocks its widest step writes and one more), zero without a
    /// store. **A lone prompt's wide chunk run only for a lone seat** (ABI 72: the host runs a chunk run only for a lone
    /// prompt): once more than one seat is promised every seat's step writes one prompt chunk at most, so the keep tail is
    /// the narrow one ([`Self::narrow_keep_tail`]), and the room a second promise is weighed against holds two such tails
    /// where it held two wide ones (the 3090's drafter-on own-2K: two 129-block tails against one 256-block extent served
    /// the eight requests one at a time). A chunk run already admitted keeps the blocks it mapped.
    pub(crate) fn spill_keep(&self) -> usize {
        let Some(rule) = self.store else {
            return 0;
        };
        match self.narrow_keep {
            Some(narrow) if self.admitted() > 1 => narrow.min(rule.keep),
            _ => rule.keep,
        }
    }

    /// **The keep tail once more than one seat is promised** ([`Self::spill_keep`]): `blocks`, no more than the store
    /// rule's.
    pub(crate) fn narrow_keep_tail(&mut self, blocks: usize) {
        self.narrow_keep = Some(blocks.max(1));
    }

    /// Stamps `seat` as mapped for a step now (the spill order's recency, least recently mapped first), every lane region
    /// of it: the recency is kept a region, so a seat of ring lanes stamped as one region would stamp another seat's lane.
    pub(crate) fn stamp(&mut self, seat: usize) {
        for (region, _) in self.pool.lanes.lane_regions(seat) {
            self.pool.kv_use.stamp(region);
        }
    }

    /// **Whether a block `seat` holds lies in the host store** (an entry of one of its lanes' rows at or past
    /// [`Self::store_base`]): a pass of its prompt reads that history from the store, staged or in place.
    pub(crate) fn history_in_the_store(&self, seat: usize) -> bool {
        let Some(base) = self.store_base() else {
            return false;
        };
        let map = self.map();
        self.pool
            .lanes
            .lane_regions(seat)
            .into_iter()
            .any(|(region, _)| {
                (0..map.held(region).unwrap_or(0)).any(|block| {
                    map.card_entry(region, block)
                        .is_ok_and(|entry| entry >= base)
                })
            })
    }

    /// The first store id (the pool's block count), `None` without a store: an entry at or past it names a store slot.
    pub(crate) fn store_base(&self) -> Option<u32> {
        self.store.map(|_| self.map().store_base())
    }

    /// **Keeps the blocks at and past `limit` out of every seat's reach** (a pool with no pool device under one budget), or
    /// refuses with nothing changed when a block below it is not free or the promises would not fit.
    ///
    /// # Errors
    /// [`NvidiaRefusal::OutOfDeviceMemory`] for a limit the held blocks or the promises forbid.
    pub(crate) fn limit_blocks(&mut self, limit: usize) -> NvidiaResult<()> {
        self.map_mut().limit_blocks(limit).map_err(refused)
    }

    /// **The shared seat pool** (the block table, its backing in extents, the seats' recency and pins), for the shared pool
    /// manager's roads that back, give back and relocate its blocks.
    pub(crate) const fn shared_mut(&mut self) -> &mut SeatPool {
        &mut self.pool
    }

    /// **The shared seat pool**, read.
    pub(crate) const fn shared(&self) -> &SeatPool {
        &self.pool
    }

    /// **Whether the pool is backed in extents of the device's one byte budget** ([`Self::back_in_extents`]): its table's
    /// limit is then the backed extents', which only the shared pool manager's roads move.
    pub(crate) const fn in_extents(&self) -> bool {
        self.pool.extents.is_some()
    }

    /// **Backs the pool in `extents` of the device's one byte budget** (ADR-0069: the shared pool's backing): the shared
    /// pool is cut again over the same table with the device's `arenas` and the account's cap, the seats' recency, pins and
    /// granted promises kept, and the table's limit becomes the blocks the backed extents hold. Refused with nothing changed
    /// where a held block or a promise lies past that limit.
    ///
    /// # Errors
    /// [`NvidiaRefusal::OutOfDeviceMemory`] for a limit the held blocks or the promises forbid.
    pub(crate) fn back_in_extents(
        &mut self,
        extents: KvExtents,
        arenas: &[ArenaGeometry],
        account_cap: Option<u64>,
    ) -> NvidiaResult<()> {
        // the pool is cut for the table's regions (a seat's lanes each), and its lanes laid out again as they stood
        let mut pool = SeatPool::cut(
            self.pool.table.clone(),
            Some(extents),
            self.pool.lanes.regions(),
            account_cap,
            arenas,
        );
        pool.table
            .limit_blocks(extents.limit(extents.backed))
            .map_err(refused)?;
        pool.lay_lanes(self.pool.lanes.clone())
            .map_err(|_| NvidiaRefusal::TooLarge)?;
        pool.kv_use = std::mem::take(&mut self.pool.kv_use);
        pool.granted = std::mem::take(&mut self.pool.granted);
        // the card bytes a stored block keeps (ADR-0069 amendment of 2026-12-13) stay the device's word
        pool.hold_for_stored_blocks(self.pool.stored_hold());
        self.pool = pool;
        Ok(())
    }

    /// Declares that the engine's seats rewind: a cut to any position is exact (`tenta_core_types::truncation_is_exact`).
    pub(crate) fn set_rewinds(&mut self, rewinds: bool) {
        self.rewinds = rewinds;
    }

    /// **Whether the engine's seats rewind** ([`Self::set_rewinds`]): a step may begin below what its seat holds.
    pub(crate) const fn rewinds(&self) -> bool {
        self.rewinds
    }

    /// The pool the engine of `shape` was opened with `limits` holds: its seats, `max_blocks`
    /// blocks a seat, `pool_blocks` blocks of every attention layer's f16 keys and values.
    pub(crate) fn for_engine(shape: &EngineShape, limits: &EngineLimits) -> NvidiaResult<Self> {
        Self::for_engine_in(shape, limits, false, (None, limits.max_rows))
    }

    /// [`Self::for_engine`] for a pool of E4M3 rows (`kv_e4m3`) or half precision, laid out by the engine's lanes where
    /// it has several ([`Self::in_lanes`]: Gemma 4's ring lanes, a block one lane's rows of `shape`, a region a lane of
    /// each seat).
    ///
    /// # Errors
    /// As [`Self::in_lanes`].
    pub(crate) fn for_engine_in(
        shape: &EngineShape,
        limits: &EngineLimits,
        kv_e4m3: bool,
        lanes: (Option<&KvLanes>, usize),
    ) -> NvidiaResult<Self> {
        let window = limits
            .max_blocks
            .checked_mul(BLOCK)
            .ok_or(NvidiaRefusal::TooLarge)?;
        Self::in_lanes(
            limits.seats,
            window,
            limits.pool_blocks,
            pool_block_bytes_in(shape, kv_e4m3)?,
            lanes,
            BLOCK,
        )
    }

    pub(crate) fn seats(&self) -> usize {
        self.held.len()
    }

    /// Positions one seat may reach.
    pub(crate) const fn window(&self) -> usize {
        self.window
    }

    /// Refuses a seat this workspace does not have.
    pub(crate) fn admit(&self, seat: usize) -> NvidiaResult<()> {
        if seat >= self.seats() {
            return Err(NvidiaRefusal::InvalidCall(
                "a slot outside this workspace's seats",
            ));
        }
        if self.poisoned.get(seat).copied().unwrap_or(false) {
            return Err(NvidiaRefusal::SeatPoisoned);
        }
        Ok(())
    }

    /// The seats the host holds a promise for: the requests it has admitted and not finished.
    pub(crate) fn admitted(&self) -> usize {
        if self.lanes() == 1 {
            self.map().promised_regions()
        } else {
            // a seat once, whatever its lanes
            self.pool.lanes.promised_seats(self.map())
        }
    }

    /// The blocks `seat` was promised ([`Self::reserve`]), zero for none.
    pub(crate) fn promised_blocks(&self, seat: usize) -> usize {
        self.promised.get(seat).copied().unwrap_or(0)
    }

    /// **The positions each seat is promised** (its first lane's granted promise, zero for none), in seat order: what a
    /// drafter's contexts are promised with.
    pub(crate) fn promised_positions(&self) -> Vec<usize> {
        (0..self.seats())
            .map(|seat| {
                self.pool
                    .granted
                    .get(self.pool.lanes.region(seat, 0))
                    .copied()
                    .unwrap_or(0)
            })
            .collect()
    }

    /// **One past the highest block any seat or prefix handle holds now**: the pool's live top.
    pub(crate) fn held_extent(&self) -> usize {
        self.map().held_extent()
    }

    /// **The distinct blocks something holds** (a seat or a prefix handle; a shared block once). Not the pool less its free
    /// list, which also counts the blocks past the budget's limit.
    pub(crate) fn held_anywhere(&self) -> usize {
        self.map().blocks_in_use()
    }

    /// **The card blocks only prefix handles hold** (no seat's row maps them): what giving every cached prefix back frees.
    pub(crate) fn cached_only(&self) -> usize {
        self.map().cached_only_blocks()
    }

    /// **The positions of the longest row a seat is promised or holds**: what a streaming ring must carry (a ring holds one
    /// split of the longest row that streams through it).
    pub(crate) fn longest_reach(&self) -> usize {
        self.promised
            .iter()
            .enumerate()
            .map(|(seat, promise)| (*promise).max(self.held_blocks(seat)))
            .max()
            .unwrap_or(0)
            * self.block()
    }

    /// **The blocks promised and not yet held**, over every seat: what the pool may still map for the promises it made.
    pub(crate) fn promised_unheld(&self) -> usize {
        if self.lanes() > 1 {
            // every lane's promise less what it holds (a ring is promised its ring's blocks, not the seat's reach)
            return (0..self.pool.lanes.regions())
                .map(|region| {
                    let promised = self.map().promised(region).unwrap_or(0);
                    promised.saturating_sub(self.map().held(region).unwrap_or(0))
                })
                .sum();
        }
        self.promised
            .iter()
            .enumerate()
            .map(|(seat, promise)| promise.saturating_sub(self.held_blocks(seat)))
            .sum()
    }

    /// Positions `seat` holds.
    pub(crate) fn held(&self, seat: usize) -> usize {
        self.held.get(seat).copied().unwrap_or(0)
    }

    /// Records the positions `seat` holds after a step, or zero after one whose end is unknown.
    pub(crate) fn set_held(&mut self, seat: usize, positions: usize) {
        if let Some(held) = self.held.get_mut(seat) {
            *held = positions;
        }
    }

    /// **Promises `seat` room for `positions`, or answers the shortfall** `(wanted, available)` in
    /// blocks — an answer, never an error; zero drops the promise.
    pub(crate) fn reserve(
        &mut self,
        seat: usize,
        positions: usize,
    ) -> NvidiaResult<Option<(usize, usize)>> {
        self.admit(seat)?;
        let blocks = positions
            .div_ceil(self.block())
            .min(self.window / self.block());
        // a pool backed in extents holds the live seats' keep tails by the shared rule (`SeatPool::store_promise_shortfall`,
        // asked by its model beside the budget it can still back)
        if let Some(rule) = self.store.filter(|_| !self.in_extents()) {
            // every seat keeps at most one step's writes on the card; the card holds them beside what never spills
            let on_card: usize = self
                .promised
                .iter()
                .enumerate()
                .map(|(other, promise)| if other == seat { blocks } else { *promise })
                .map(|promise| promise.min(rule.keep))
                .sum();
            let card = self.map().block_limit().saturating_sub(self.unspillable());
            if on_card > card {
                return Ok(Some((on_card, card)));
            }
        }
        let promised = if self.lanes() == 1 {
            self.map_mut().reserve(seat, positions)
        } else {
            // every lane at once (a full lane its reach, a ring its ring's blocks), or none
            let (table, lanes) = self.table_and_lanes();
            lanes.reserve(table, seat, positions)
        };
        match promised {
            Ok(()) => {
                self.promised[seat] = blocks;
                // the shared pool reads a live seat by its granted promise (the spill order's classes), each lane's region
                self.pool.grant(seat, positions);
                Ok(None)
            }
            Err(CapacityRefusal::PoolExhausted { wanted, free }) => Ok(Some((wanted, free))),
            Err(refusal) => Err(refused(refusal)),
        }
    }

    /// **Whether `seat` is promised past the card** (any of its lanes, `BlockTable::promised_past_the_card`): its full
    /// lanes' promise counts the store.
    pub(crate) fn promised_past_the_card(&self, seat: usize) -> bool {
        self.pool
            .lanes
            .lane_regions(seat)
            .into_iter()
            .any(|(region, _)| self.map().promised_past_the_card(region))
    }

    /// **The blocks `seat`'s promise still maps past the card's free blocks** (AMD's back-first, ADR-0069 amendment of
    /// 2026-12-08, decision 6): every lane's promise less what it holds, less the free blocks; zero for a seat that is not
    /// promised past the card.
    pub(crate) fn past_card_unbacked(&self, seat: usize) -> usize {
        if !self.promised_past_the_card(seat) {
            return 0;
        }
        let unmapped: usize = self
            .pool
            .lanes
            .lane_regions(seat)
            .into_iter()
            .map(|(region, _)| {
                self.map()
                    .promised(region)
                    .unwrap_or(0)
                    .saturating_sub(self.map().held(region).unwrap_or(0))
            })
            .sum();
        unmapped.saturating_sub(self.map().free_blocks())
    }

    /// **The card blocks no spill can move**: every seat's frozen blocks (counted for each seat that holds them) and the
    /// blocks only prefix handles hold.
    fn unspillable(&self) -> usize {
        let frozen: usize = (0..self.pool.lanes.regions())
            .map(|region| self.map().frozen_positions(region).unwrap_or(0) / self.block())
            .sum();
        frozen + self.map().cached_only_blocks()
    }

    /// **Maps `seat` through `positions` for a step that writes from block `before` on, spilling blocks into the host
    /// store in the one spill order when the card's free blocks are spent** ([`spill_for`]), and answers the row and every
    /// spilled block, whose bytes the caller copies into its store slot before any step writes a freed card block. **A
    /// tensor group's ranks' own road until the group map** (one card spills through the shared room road,
    /// `SeatPool::card_room_for`, and maps with [`Self::map_and_row`]); a pool without a store only maps. A seat with nothing
    /// to spill refuses as [`Self::map_and_row`] does, with nothing moved.
    pub(crate) fn map_spilling(
        &mut self,
        seat: usize,
        positions: usize,
        before: usize,
    ) -> NvidiaResult<MapSpilled> {
        self.admit(seat)?;
        let order = self.spill_classes(seat, before)?;
        let store = self.store;
        let answers = spill_for(self.map_mut(), store, &order, seat, positions)?;
        let mut moves = Vec::new();
        let mut rows = Vec::new();
        for (row, moved) in answers {
            moves.extend(moved);
            if row.region() != seat {
                rows.push((row.region(), self.row_of(row.region())?));
            }
        }
        self.stamp(seat);
        Ok(MapSpilled {
            row: self.map_and_row(seat, positions)?,
            moves,
            rows,
        })
    }

    /// **The classes a spill for `asking` visits** (ADR-0069 §3's one spill order, `tenta_pool_runtime::spill_order`): the
    /// idle unpinned seats least recently mapped first, then `asking`'s own blocks below `before` (the block its step writes
    /// from), then the other live unpinned seats, then the pinned ones (ABI 53), each other seat below its keep tail (the
    /// store rule's `keep`), each class `(seat, before)` in its order. No transfer holds a seat on NVIDIA.
    ///
    /// # Errors
    /// The table's refusal of a seat's blocks.
    fn spill_classes(&self, asking: usize, before: usize) -> NvidiaResult<SpillClasses> {
        let holds = self
            .pool
            .seat_holds(self.spill_keep(), |_| false)
            .map_err(refused)?;
        Ok(tenta_pool_runtime::spill_order(&[(asking, before)], &holds)
            .classes()
            .map(<[(usize, usize)]>::to_vec))
    }

    /// **Pins `seat` (or lifts its pin)** (ABI 53 `pin_seat`): a pinned seat's blocks are spilled only when no unpinned
    /// seat's can be; it moves no bit, and lasts until it is lifted or the seat is released.
    pub(crate) fn pin(&mut self, seat: usize, pinned: bool) -> NvidiaResult<()> {
        self.admit(seat)?;
        self.pool.pin_seat(seat, pinned);
        Ok(())
    }

    /// **Admits every seat's block demand together**, `(seat, positions it will reach)`, without
    /// changing the map: a step inside blocks already held needs no trial; growth is tried on a copy
    /// with the table's exact promise accounting. A tensor group's ranks try their spills on the copy too
    /// ([`spill_for`], their own road); a pool whose spills are the shared room road's ([`Self::card_spills`]) tries none,
    /// since the room road makes room before its mapping, never inside a trial.
    ///
    /// **One growing seat that no spill is tried for is counted on the table itself** ([`one_growth`]): the trial's
    /// answer, with no copy at all.
    pub(crate) fn admit_batch(&self, reaches: &[(usize, usize)]) -> NvidiaResult<()> {
        if self.lanes() > 1 {
            return self.admit_lane_batch(&self.decode_runs(reaches));
        }
        let mut growing = Vec::new();
        for &(seat, positions) in reaches {
            self.admit(seat)?;
            if positions > self.window {
                return Err(NvidiaRefusal::TooLarge);
            }
            if positions.div_ceil(self.block()) > self.map().held(seat).map_err(refused)? {
                growing.push((seat, positions));
            }
        }
        if let [(seat, positions)] = growing[..]
            && let Some(answer) =
                one_growth(self.map(), self.store, self.card_spills, seat, positions)
        {
            return answer.map_err(|lacking| self.blocks_short(lacking));
        }
        if growing.is_empty() {
            return Ok(());
        }
        self.trial_batch(reaches)
    }

    /// **Promises each seat of `runs` (`(seat, first, reach, kind)`) its rings for its run's word** (the shared
    /// `SeatLanes::words_of_runs`, AMD's mechanism of 3c2d4c1a5): a decode run lowers a seat's ring promise to the decode
    /// bound once its rings' heads dropped there, a prompt run wider than the decode word asks the prompt word's promise
    /// back. Asked before a batch's blocks are counted, so a decoding seat leaves its dead ring room to the other seats. A
    /// raise the table refuses is the batch's ordinary `BUSY` ([`NvidiaRefusal::PoolBlocksShort`]) with the word as it was;
    /// a lowering is never refused. Nothing on a pool of one lane.
    ///
    /// # Errors
    /// A seat outside the workspace; a raised promise the pool cannot give now.
    pub(crate) fn word_runs(&mut self, runs: &[RoomRun]) -> NvidiaResult<()> {
        if self.lanes() <= 1 {
            return Ok(());
        }
        for &(seat, ..) in runs {
            self.admit(seat)?;
        }
        let words: Vec<(usize, usize, RunKind)> = runs
            .iter()
            .map(|&(seat, first, reach, kind)| (seat, reach.saturating_sub(first), kind))
            .collect();
        let worded = {
            let (table, lanes) = self.table_and_lanes();
            lanes.words_of_runs(table, &words)
        };
        match worded {
            Ok(()) => Ok(()),
            Err(CapacityRefusal::PoolExhausted { wanted, .. }) => Err(self.blocks_short(wanted)),
            Err(refusal) => Err(refused(refusal)),
        }
    }

    /// **[`Self::admit_batch`] for runs whose first positions are named** (`(seat, first, reach)`): one lane's is the batch
    /// of their reaches; a pool of ring lanes counts a run from zero on a seat that holds blocks as the restart its step
    /// makes ([`Self::admit_lane_batch`]).
    pub(crate) fn admit_runs(&self, runs: &[(usize, usize, usize)]) -> NvidiaResult<()> {
        if self.lanes() > 1 {
            return self.admit_lane_batch(runs);
        }
        let reaches: Vec<(usize, usize)> =
            runs.iter().map(|&(seat, _, reach)| (seat, reach)).collect();
        self.admit_batch(&reaches)
    }

    /// **The runs of a batch of decode steps and verify runs reaching `reaches`**: a step of one row at position zero starts
    /// its seat again there, any other writes from where its seat stands.
    pub(crate) fn decode_runs(&self, reaches: &[(usize, usize)]) -> Vec<(usize, usize, usize)> {
        reaches
            .iter()
            .map(|&(seat, reach)| {
                let first = if reach <= 1 {
                    0
                } else {
                    self.held(seat).min(reach - 1)
                };
                (seat, first, reach)
            })
            .collect()
    }

    /// **[`Self::admit_runs`] on a pool of ring lanes**: no store and no spill, so a batch none of whose seats grows past
    /// what its lanes hold and none of whose runs starts a seat holding blocks again needs no trial; any other maps every
    /// seat's lanes in turn on a copy of the table, a seat that would not map counted by the blocks its lanes lack there
    /// ([`seat_blocks_short`]). **A batch that restarts no seat is counted on the table itself** ([`lane_batch_counted`]):
    /// the trial's answer, with no copy of a table that holds every seat's lanes (12.6 MB at E2B's 128 seats of three lanes
    /// of 131,072 positions, copied at every prompt chunk and at every decode step a seat crosses a block). **A run from
    /// zero on a seat that holds blocks is counted after its restart** (ADR-0069 amendment of 2026-12-05, decision 6; the
    /// step's `restart_rings`, made on the copy): the seat's blocks given back (a block a prefix handle holds stays the
    /// handle's), its heads at zero, each lane's promise kept and the reach from zero asked on top where the copy gives it,
    /// so a restart its pool cannot map is refused here, before the step releases anything, never at its mapping after.
    fn admit_lane_batch(&self, runs: &[(usize, usize, usize)]) -> NvidiaResult<()> {
        let mut grows = false;
        for &(seat, first, positions) in runs {
            self.admit(seat)?;
            if positions > self.window {
                return Err(NvidiaRefusal::TooLarge);
            }
            grows |= self.restarts(seat, first)
                || seat_growth(self.map(), &self.pool.lanes, seat, positions)? > 0;
        }
        if !grows {
            return Ok(());
        }
        // a batch the card's free blocks hold is admitted by its count; a shortfall is the trial's to answer where a store
        // could take the spill that makes the room (the trial copies the table, a cost per step of a wide window's rows)
        if !runs
            .iter()
            .any(|&(seat, first, _)| self.restarts(seat, first))
            && let Some(answer) = lane_batch_counted(self.map(), &self.pool.lanes, runs)
            && (answer.is_ok() || self.store_slots() == 0)
        {
            return answer.map_err(|lacking| self.blocks_short(lacking));
        }
        self.trial_lane_batch(runs)
    }

    /// **[`Self::admit_lane_batch`]'s trial**: every seat's restart and mapping in turn, on a copy of the table and of the
    /// seats' lanes.
    fn trial_lane_batch(&self, runs: &[(usize, usize, usize)]) -> NvidiaResult<()> {
        let trial = self
            .map()
            .trial_copy(runs.iter().map(|&(_, _, reach)| reach));
        self.lane_batch_tried_on(trial, runs)
    }

    /// [`Self::trial_lane_batch`] on `trial`, a copy of the table.
    fn lane_batch_tried_on(
        &self,
        mut trial: BlockTable,
        runs: &[(usize, usize, usize)],
    ) -> NvidiaResult<()> {
        let mut lanes = self.pool.lanes.clone();
        let mut lacking = 0usize;
        for &(seat, first, positions) in runs {
            if self.restarts(seat, first) {
                let _restarted = lanes.rewind(&mut trial, seat, 0).map_err(refused)?;
            }
            let short = seat_blocks_short(&trial, &lanes, seat, positions)?;
            if short > 0 {
                lacking += short;
                continue;
            }
            match lanes.map_and_rows(&mut trial, seat, positions) {
                Ok(_) => {}
                Err(CapacityRefusal::PoolExhausted { wanted, .. }) => lacking += wanted.max(1),
                Err(refusal) => return Err(refused(refusal)),
            }
        }
        if lacking > 0 {
            return Err(self.blocks_short(lacking));
        }
        Ok(())
    }

    /// **Whether a run from `first` starts `seat` again over blocks it holds**: a run from zero on a seat whose lanes hold
    /// a block, which its step cuts to zero before it maps ([`Self::restart_rings`]).
    fn restarts(&self, seat: usize, first: usize) -> bool {
        first == 0 && self.held_blocks(seat) > 0
    }

    /// **The blocks a step of `seat` through `positions` lacks of what the table lets it map now** (every lane's growth
    /// less the seat's room: its lanes' unmapped promises and the free blocks no other seat was promised, the card's
    /// free blocks at most): what a pool backed in extents backs before the step maps. Zero where it maps.
    pub(crate) fn step_blocks_short(&self, seat: usize, positions: usize) -> NvidiaResult<usize> {
        self.admit(seat)?;
        if self.lanes() == 1 {
            return Ok(positions
                .div_ceil(self.block())
                .saturating_sub(self.held_blocks(seat))
                .saturating_sub(self.room_for(seat)?));
        }
        seat_blocks_short(self.map(), &self.pool.lanes, seat, positions)
    }

    /// **[`Self::admit_batch`]'s trial of a batch that grows**: every seat's spill trial and mapping in turn, on a copy of
    /// the table.
    fn trial_batch(&self, reaches: &[(usize, usize)]) -> NvidiaResult<()> {
        let trial = self
            .map()
            .trial_copy(reaches.iter().map(|&(_, reach)| reach));
        self.batch_tried_on(trial, reaches)
    }

    /// [`Self::trial_batch`] on `trial`, a copy of the table.
    fn batch_tried_on(
        &self,
        mut trial: BlockTable,
        reaches: &[(usize, usize)],
    ) -> NvidiaResult<()> {
        // the blocks the batch lacks: what the refused seats want together, less the room the trial leaves the
        // least-placed of them once every seat is asked (the seats after a refused one map into room it wanted)
        let mut refused_seats = Vec::new();
        let mut wanted_sum = 0usize;
        for &(seat, positions) in reaches {
            self.trial_spill(&mut trial, seat, positions)?;
            match trial.map_through(seat, positions) {
                Ok(_) => {}
                Err(CapacityRefusal::PoolExhausted { wanted, .. }) => {
                    wanted_sum += wanted;
                    refused_seats.push(seat);
                }
                Err(refusal) => return Err(refused(refusal)),
            }
        }
        if !refused_seats.is_empty() {
            let mut room = usize::MAX;
            for &seat in &refused_seats {
                // the bound the mapping refuses against: the seat's room, the card's free blocks at most
                room = room.min(
                    trial
                        .room_for(seat)
                        .map_err(refused)?
                        .min(trial.free_blocks()),
                );
            }
            return Err(self.blocks_short(wanted_sum.saturating_sub(room)));
        }
        Ok(())
    }

    /// The refusal of a batch that lacks `lacking` blocks (one at least).
    fn blocks_short(&self, lacking: usize) -> NvidiaRefusal {
        NvidiaRefusal::PoolBlocksShort {
            bytes_short: (lacking.max(1) as u64).saturating_mul(self.block_bytes().max(1)),
        }
    }

    /// **The blocks a batch reaching `reaches` grows its seats by** past what they hold.
    pub(crate) fn batch_growth(&self, reaches: &[(usize, usize)]) -> NvidiaResult<usize> {
        let mut growth = 0usize;
        for &(seat, positions) in reaches {
            growth += if self.lanes() == 1 {
                positions
                    .div_ceil(self.block())
                    .saturating_sub(self.map().held(seat).map_err(refused)?)
            } else {
                seat_growth(self.map(), &self.pool.lanes, seat, positions)?
            };
        }
        Ok(growth)
    }

    /// **Tries on `trial` (a copy of the table) the spills a tensor group's ranks make for `seat` through `positions`**
    /// ([`spill_for`] in the one spill order); none on the shared room road ([`Self::card_spills`]), whose room is made
    /// before its mapping and never tried.
    fn trial_spill(
        &self,
        trial: &mut BlockTable,
        seat: usize,
        positions: usize,
    ) -> NvidiaResult<()> {
        if self.card_spills {
            return Ok(());
        }
        let order = self.spill_classes(seat, self.held(seat) / self.block())?;
        spill_for(trial, self.store, &order, seat, positions).map(drop)
    }

    /// **Whether a batch reaching `reaches` grows its seats past the card's free blocks** (the count
    /// [`Self::batch_streams`] makes first, no trial): the batch that would spill or be refused.
    pub(crate) fn batch_outgrows_free(&self, reaches: &[(usize, usize)]) -> NvidiaResult<bool> {
        Ok(self.batch_growth(reaches)? > self.map().free_blocks())
    }

    /// **Whether a batch reaching `reaches` would leave a block in the host store** (a trial on a copy of the table, as
    /// [`Self::admit_batch`] makes, nothing changed): a seat holding a store slot already, or one the batch's growth
    /// spills into it. A slot only a cached prefix holds streams nothing (`BlockTable::rows_in_the_store`).
    pub(crate) fn batch_streams(&self, reaches: &[(usize, usize)]) -> NvidiaResult<bool> {
        if self.store.is_none() {
            return Ok(false);
        }
        if self.map().rows_in_the_store() {
            return Ok(true);
        }
        // a batch whose growth the free blocks hold spills nothing: no trial (a step's common case, no copy of the table)
        if self.batch_growth(reaches)? <= self.map().free_blocks() {
            return Ok(false);
        }
        // on the shared room road the batch's room was made at its admission, before this is asked: a growth still past
        // the free blocks may spill
        if self.card_spills {
            return Ok(true);
        }
        let mut trial = self
            .map()
            .trial_copy(reaches.iter().map(|&(_, reach)| reach));
        for &(seat, positions) in reaches {
            self.trial_spill(&mut trial, seat, positions)?;
            trial.map_through(seat, positions).map_err(refused)?;
        }
        Ok(trial.rows_in_the_store())
    }

    /// **Maps `seat`'s blocks through `positions` and answers its row**: the pool block id of each
    /// block of the window, in order, for `Engine::set_table_row`. Entries past the mapped prefix
    /// repeat its last block (or are the table's unmapped mark before any); the engine reads none
    /// past the positions it steps. Refused, with nothing mapped, when the pool cannot hold them.
    pub(crate) fn map_and_row(&mut self, seat: usize, positions: usize) -> NvidiaResult<Vec<u32>> {
        self.admit(seat)?;
        self.refuse_lanes()?;
        let row = self
            .map_mut()
            .map_and_row(seat, positions)
            .map_err(refused)?;
        if row.region() != seat {
            return Err(NvidiaRefusal::InvalidCall(
                "a mapping answered for another seat",
            ));
        }
        self.row_of(seat)
    }

    /// **Maps every lane of `seat` through `positions` and answers every lane's row** ([`SeatLanes::map_and_rows`]: a
    /// refusal maps nothing), each with the entry it begins at, in lane order: what a step of a pool of lanes writes to the
    /// engine before its pass, every lane's row and origin, whether or not the mapping moved it. One lane is
    /// [`Self::map_and_row`]'s row at origin zero.
    pub(crate) fn map_and_rows(
        &mut self,
        seat: usize,
        positions: usize,
    ) -> NvidiaResult<Vec<LaneRow>> {
        self.admit(seat)?;
        if self.lanes() == 1 {
            return Ok(vec![LaneRow {
                region: seat,
                row: self.map_and_row(seat, positions)?,
                origin: 0,
            }]);
        }
        let (table, lanes) = self.table_and_lanes();
        let _moved = lanes
            .map_and_rows(table, seat, positions)
            .map_err(refused)?;
        self.lane_rows(seat)
    }

    /// **The refusal of a road that reads a seat as one row** on a pool of ring lanes.
    fn refuse_lanes(&self) -> NvidiaResult<()> {
        if self.lanes() > 1 {
            return Err(NvidiaRefusal::InvalidCall(RING_SEAT_ONE_ROW));
        }
        Ok(())
    }

    /// The first `count` pool block ids `seat` maps, in position order.
    pub(crate) fn blocks_of(&self, seat: usize, count: usize) -> NvidiaResult<Vec<u32>> {
        self.admit(seat)?;
        self.refuse_lanes()?;
        let row = self.row_of(seat)?;
        row.get(..count)
            .map(<[u32]>::to_vec)
            .ok_or(NvidiaRefusal::InvalidCall(
                "a seat is asked for more blocks than its row holds",
            ))
    }

    /// Blocks of one window.
    pub(crate) fn window_blocks(&self) -> usize {
        self.window / self.block()
    }

    /// What one pool block costs over every attention layer.
    pub(crate) const fn block_bytes(&self) -> u64 {
        self.block_bytes
    }

    /// `seat`'s whole row, as the engine's table holds it ([`Self::row_of`]).
    pub(crate) fn table_row(&self, seat: usize) -> NvidiaResult<Vec<u32>> {
        self.refuse_lanes()?;
        self.row_of(seat)
    }

    /// Region `region`'s row for `Engine::set_table_row` (one lane's region is its seat): one pool block id per block of
    /// the window, every entry past the table's slack repeating it (`pool_device::engine_row`).
    fn row_of(&self, region: usize) -> NvidiaResult<Vec<u32>> {
        // the held entries alone are read: a window of a million positions has 65,536, and a step asks for every seat's row
        let (table, entries) = (self.map(), self.window / self.block());
        let held = table.held(region).map_err(refused)?.min(entries);
        let named = (0..held).map(|block| table.mapped(region, block));
        let mut row = Vec::with_capacity(entries);
        for block in named {
            row.push(
                block
                    .map_err(refused)?
                    .unwrap_or(tenta_cache::capacity::UNMAPPED),
            );
        }
        Ok(crate::engine::pool_device::repeat_last(row, entries))
    }

    /// **The blocks an image of `seat` standing at `end` reads, in the image's order** (ADR-0013 amendment of 2026-12-05,
    /// ring images): on a pool of ring lanes every lane's blocks from the head the image begins it at through the block
    /// `end` ends in, lane by lane (`SeatLanes::image_runs`, a read: nothing mapped, a lane that dropped past its head or
    /// holds short of the end refused); on a pool of one lane the seat's first blocks through the block `end` ends in.
    pub(crate) fn image_blocks(&mut self, seat: usize, end: usize) -> NvidiaResult<Vec<u32>> {
        self.admit(seat)?;
        if self.lanes() == 1 {
            return self.blocks_of(seat, end.div_ceil(self.block()));
        }
        let (table, lanes) = self.table_and_lanes();
        let (_, runs) = lanes.image_runs(table, seat, end, false).map_err(refused)?;
        Ok(run_blocks(&runs))
    }

    /// **Claims the empty `seat` for an image of `[0, end)`** (a restore or an import, its room asked first:
    /// [`Self::image_blocks_short`]) and answers every lane's row to write to the engine, in lane order, and the blocks the
    /// image's bytes land in, in the image's order. On a pool of ring lanes every lane's head becomes the one the image
    /// begins it at and every lane is mapped through the block `end` ends in at once (`SeatLanes::image_runs`, a claim: a
    /// refusal maps nothing and leaves the heads at zero), so the seat stands at `end` holding each ring's window there; on
    /// a pool of one lane the seat is mapped through `end` ([`Self::map_and_row`]), its row at origin zero. A pool that
    /// cannot hold the blocks is [`NvidiaRefusal::OutOfDeviceMemory`], with nothing mapped.
    pub(crate) fn claim_image(
        &mut self,
        seat: usize,
        end: usize,
    ) -> NvidiaResult<(Vec<LaneRow>, Vec<u32>)> {
        self.admit(seat)?;
        if self.lanes() == 1 {
            let row = self.map_and_row(seat, end)?;
            let blocks = row
                .get(..end.div_ceil(self.block()))
                .map(<[u32]>::to_vec)
                .ok_or(NvidiaRefusal::TooLarge)?;
            return Ok((
                vec![LaneRow {
                    region: seat,
                    row,
                    origin: 0,
                }],
                blocks,
            ));
        }
        let (table, lanes) = self.table_and_lanes();
        let (_, runs) = lanes.image_runs(table, seat, end, true).map_err(refused)?;
        Ok((self.lane_rows(seat)?, run_blocks(&runs)))
    }

    /// **The blocks a claim of an image of `[0, end)` into the empty `seat` lacks of what the table lets it map now**
    /// ([`Self::claim_image`]'s room, nothing mapped): each lane's blocks from the head the image begins it at
    /// (`SeatLanes::image_room`), never a ring's reach from zero (an empty seat's origins are zero until the claim sets
    /// them), less the seat's room ([`seat_room`]); where that leaves nothing short, what the claim's mapping lacks,
    /// counted on the table itself where it has no store ([`image_claim_counted`]: a copy of the table is 13.6 MB on E2B's
    /// served pool, and its first touch took 9 to 17 ms of a 16 to 21 ms unpark), else on a copy
    /// ([`Self::trial_image_claim`]). Zero where it maps. One lane's room is the seat's `end` on its block grid.
    pub(crate) fn image_blocks_short(&self, seat: usize, end: usize) -> NvidiaResult<usize> {
        self.admit(seat)?;
        if end > self.window {
            return Err(NvidiaRefusal::TooLarge);
        }
        let room = self.pool.lanes.image_room(seat, end);
        let mut growth = 0usize;
        for &(region, positions) in &room {
            growth += (positions / self.block())
                .saturating_sub(self.map().held(region).map_err(refused)?);
        }
        let short = growth.saturating_sub(seat_room(self.map(), &self.pool.lanes, seat)?);
        if short > 0 {
            return Ok(short);
        }
        if self.store_slots() == 0
            && let Some(answer) = image_claim_counted(self.map(), &room)
        {
            return Ok(answer.err().unwrap_or(0));
        }
        self.trial_image_claim(&room)
    }

    /// **[`Self::image_blocks_short`]'s trial**: the claim's mapping of `room` on a copy of the table, the blocks it lacks.
    fn trial_image_claim(&self, room: &[(usize, usize)]) -> NvidiaResult<usize> {
        let mut trial = self.map().trial_copy(room.iter().map(|&(_, reach)| reach));
        match trial.map_and_rows(room) {
            Ok(_) => Ok(0),
            Err(CapacityRefusal::PoolExhausted { wanted, .. }) => Ok(wanted.max(1)),
            Err(refusal) => Err(refused(refusal)),
        }
    }

    /// **The blocks an image of a seat standing at `end` holds** (`tenta_pool_runtime::image_blocks_of`): every lane's from
    /// its head through the block `end` ends in on a pool of ring lanes, at any position; `end / 16` on a pool of one lane,
    /// whose prefix images lie on the block grid. `None` for no positions or one lane off the grid.
    pub(crate) fn image_block_count(&self, end: usize) -> Option<usize> {
        tenta_pool_runtime::image_blocks_of(&self.pool.lanes, end).ok()
    }

    /// **The most blocks an image of one seat holds**: its whole window, every ring from the head the window's end leaves
    /// it (`SeatLanes::image_blocks`); a pool of one lane's window blocks.
    pub(crate) fn widest_image_blocks(&self) -> usize {
        self.pool.lanes.image_blocks(self.window)
    }

    /// **The lanes an image of a seat standing at `end` names in its header** (ADR-0013 amendment of 2026-12-05, ring
    /// images): each lane of `kv` (the engine's, `tenta_pool_runtime::image_lanes_of`: its window, first layer row and
    /// rows) with the block its part of the image begins at (`SeatLanes::image_heads`); none on a pool of one lane, whose
    /// header is what it was. `None` where `kv` is not the pool's lanes or a head is past a header's word.
    pub(crate) fn image_lanes(&self, kv: Option<&KvLanes>, end: usize) -> Option<Vec<LaneLayout>> {
        if self.lanes() == 1 {
            return Some(Vec::new());
        }
        let named = tenta_pool_runtime::image_lanes_of(kv?).ok()?;
        if named.len() != self.lanes() {
            return None;
        }
        named
            .into_iter()
            .zip(self.pool.lanes.image_heads(end))
            .map(|((window, first_row, rows), head)| {
                Some(LaneLayout {
                    window,
                    first_row,
                    rows,
                    head: u32::try_from(head).ok()?,
                })
            })
            .collect()
    }

    /// **Takes a prefix handle's reference on `seat`'s first `blocks` blocks** (group 28 `publish_prefix`): the blocks
    /// become frozen in the seat and are answered, in order, for the handle to hold until [`Self::unshare`]. **A seat of
    /// ring lanes shares each lane from its head** (`SeatLanes::share_lanes`, ADR-0069 amendment of 2026-12-05, decision
    /// 7; ABI 73): the handle holds every full lane's blocks of the prefix and each ring's window behind its end, lane by
    /// lane, so it attaches only at that end; a ring that dropped that window is refused, with no reference taken.
    pub(crate) fn share(&mut self, seat: usize, blocks: usize) -> NvidiaResult<Vec<u32>> {
        self.admit(seat)?;
        if self.lanes() > 1 {
            // (a lane's store slots are shared as its card blocks are: a ring pool's handles name them)
            let positions = blocks
                .checked_mul(self.block())
                .ok_or(NvidiaRefusal::TooLarge)?;
            let (table, lanes) = self.table_and_lanes();
            return lanes.share_lanes(table, seat, positions).map_err(refused);
        }
        // **A prefix holding a block of the host store is published where the pool spills a prefix's blocks with its seat's**
        // (`ServedModel::add_store`: the handles are renamed after every move); elsewhere a handle names card blocks alone,
        // and such a prefix is refused by name with nothing changed
        if !self.map().spills_frozen_blocks() {
            for block in 0..blocks {
                if let Some(entry) = self.map().mapped(seat, block).map_err(refused)?
                    && self.map().is_store(entry)
                {
                    return Err(refused(CapacityRefusal::StreamedBlock {
                        region: seat,
                        block,
                    }));
                }
            }
        }
        self.map_mut().share(seat, blocks).map_err(refused)
    }

    /// **Maps a handle's blocks, the handle of `[0, positions)`, as the beginning of the empty `seat`** (group 28
    /// `attach_prefix`): the seat stands at `positions`, every block frozen, and every lane's row for the engine is
    /// answered, in lane order. **A seat of ring lanes takes each lane's part from its head** (`SeatLanes::adopt_lanes`:
    /// `physical` is a handle of [`Self::share`] at exactly `positions`), so it stands only at the handle's end; one lane
    /// maps `physical`, its seat's row at origin zero.
    pub(crate) fn adopt(
        &mut self,
        seat: usize,
        positions: usize,
        physical: &[u32],
    ) -> NvidiaResult<Vec<LaneRow>> {
        self.admit(seat)?;
        if self.held(seat) != 0 || self.held_blocks(seat) != 0 {
            return Err(NvidiaRefusal::InvalidCall(
                "a prefix is attached to a seat that holds nothing",
            ));
        }
        if self.lanes() > 1 {
            let (table, lanes) = self.table_and_lanes();
            let _adopted = lanes
                .adopt_lanes(table, seat, positions, physical)
                .map_err(refused)?;
            self.set_held(seat, positions);
            return self.lane_rows(seat);
        }
        let row = self.map_mut().adopt(seat, physical).map_err(refused)?;
        if row.region() != seat {
            return Err(NvidiaRefusal::InvalidCall(
                "a mapping answered for another seat",
            ));
        }
        self.set_held(seat, physical.len() * self.block());
        Ok(vec![LaneRow {
            region: seat,
            row: self.row_of(seat)?,
            origin: 0,
        }])
    }

    /// **Gives a handle's references back** (group 28 `drop_prefix`) and answers the blocks that went to the free list.
    pub(crate) fn unshare(&mut self, physical: &[u32]) -> NvidiaResult<usize> {
        self.map_mut().unshare(physical).map_err(refused)
    }

    /// **The card's room a prefix handle of `physical` gives back when dropped** (ABI 81, the shared
    /// [`BlockTable::prefix_room_given`]): the card blocks only it holds (a store slot frees no card block and is not
    /// counted), and on a pool of rings what the live rings' take shrinks by once it no longer holds their head.
    pub(crate) fn sole_held(&self, physical: &[u32]) -> usize {
        self.map().prefix_room_given(physical)
    }

    /// How many of `seat`'s blocks only the seat holds: what cutting it to nothing would free.
    pub(crate) fn seat_sole_held(&self, seat: usize) -> NvidiaResult<usize> {
        self.admit(seat)?;
        if self.lanes() > 1 {
            // every lane's blocks the seat is the last holder of (no store below a ring pool)
            return self.pool.lanes.last_held(self.map(), seat).map_err(refused);
        }
        let blocks = self.map().held(seat).map_err(refused)?;
        let mut sole = 0;
        for block in 0..blocks {
            if let Some(physical) = self.map().mapped(seat, block).map_err(refused)?
                && !self.map().is_store(physical)
                && self.map().holders(physical) == 1
            {
                sole += 1;
            }
        }
        Ok(sole)
    }

    /// **Cuts `seat` to `positions`**: where the engine rewinds, any position; otherwise zero, or at or past where it
    /// stands, and nothing between — its recurrent state folds every position it took. Answers the blocks given back; after a cut
    /// to zero the caller zeroes the seat's state (`Engine::reset_slot`). A cut at or past where it
    /// stands keeps every position and gives back only blocks above the one `positions` ends in,
    /// which hold nothing.
    pub(crate) fn truncate(&mut self, seat: usize, positions: usize) -> NvidiaResult<usize> {
        self.admit(seat)?;
        let held = self.held(seat);
        if !tenta_core_types::truncation_is_exact(self.rewinds, positions as u64, held as u64) {
            return Err(NvidiaRefusal::InvalidCall(
                "a cut between zero and where a recurrent seat stands",
            ));
        }
        if self.lanes() > 1 {
            return self.rewind_lanes(seat, positions, held.min(positions));
        }
        let returned = self.map_mut().truncate(seat, positions).map_err(refused)?;
        self.set_held(seat, held.min(positions));
        Ok(returned)
    }

    /// **Cuts a seat of ring lanes to `positions`** ([`SeatLanes::rewind`]), standing at `held` after it: every lane kept
    /// through `positions` where the seat can stand there, else the seat released whole (its promise kept) and standing
    /// at zero, its next step from zero. The caller writes every lane's row ([`Self::lane_rows`]) before a pass reads the
    /// seat. Answers the blocks given back.
    fn rewind_lanes(&mut self, seat: usize, positions: usize, held: usize) -> NvidiaResult<usize> {
        let (table, lanes) = self.table_and_lanes();
        let (rewound, _rows, returned) = lanes.rewind(table, seat, positions).map_err(refused)?;
        self.set_held(
            seat,
            match rewound {
                tenta_pool_runtime::Rewound::Kept => held,
                tenta_pool_runtime::Rewound::Released => 0,
            },
        );
        Ok(returned)
    }

    /// **Cuts `seat` back to `positions` after a verified run** (group 22 `commit_verified`): the engine replays the
    /// recurrent state to exactly there, so unlike [`Self::truncate`] a cut inside what the seat holds is exact. The
    /// blocks above the one `positions` ends in go back to the pool.
    pub(crate) fn cut_to(&mut self, seat: usize, positions: usize) -> NvidiaResult<usize> {
        self.admit(seat)?;
        if self.lanes() > 1 {
            return self.rewind_lanes(seat, positions, positions);
        }
        let returned = self.map_mut().truncate(seat, positions).map_err(refused)?;
        self.set_held(seat, positions);
        Ok(returned)
    }

    /// **Gives `seat` back whole**: every block it holds and every block it was promised; it holds
    /// no position and has run no step for whoever takes it next, and its pin and chain count go with it
    /// ([`RingMarks::forget`]). The caller zeroes the engine's state of the seat (`Engine::reset_slot`).
    pub(crate) fn release(&mut self, seat: usize) -> NvidiaResult<()> {
        // a poisoned seat's way out: its blocks go back with it
        if let Some(poisoned) = self.poisoned.get_mut(seat) {
            *poisoned = false;
        }
        self.admit(seat)?;
        if self.lanes() == 1 {
            self.map_mut().truncate(seat, 0).map_err(refused)?;
            self.map_mut().reserve(seat, 0).map_err(refused)?;
        } else {
            // every lane's blocks, promise and head
            let (table, lanes) = self.table_and_lanes();
            let _released = lanes.release(table, seat).map_err(refused)?;
        }
        self.promised[seat] = 0;
        for (region, _) in self.pool.lanes.lane_regions(seat) {
            if let Some(granted) = self.pool.granted.get_mut(region) {
                *granted = 0;
            }
        }
        // its blocks went back: no push-out it asked or gave stands
        self.pool.forget_push_outs_of(seat, true);
        self.set_held(seat, 0);
        if let Some(slot) = self.occupancy.get_mut(seat) {
            *slot = u64::MAX;
        }
        self.pool.pin_seat(seat, false);
        self.rings.forget(seat);
        Ok(())
    }

    /// The time `seat`'s last step took, in nanoseconds, or `u64::MAX` before its first.
    pub(crate) fn occupancy(&self, seat: usize) -> u64 {
        self.occupancy.get(seat).copied().unwrap_or(u64::MAX)
    }

    /// Records the time of `seat`'s last step; `u64::MAX` stays reserved for "no step yet".
    pub(crate) fn set_occupancy(&mut self, seat: usize, nanos: u128) {
        if let Some(slot) = self.occupancy.get_mut(seat) {
            *slot = u64::try_from(nanos).unwrap_or(u64::MAX).min(u64::MAX - 1);
        }
    }

    /// Blocks `seat` holds now: on a pool of ring lanes, one past the last block it holds from position zero
    /// ([`SeatLanes::held_end`], its reach in blocks, a ring's dropped blocks counted).
    pub(crate) fn held_blocks(&self, seat: usize) -> usize {
        if self.lanes() > 1 {
            return self.pool.lanes.held_end(self.map(), seat).unwrap_or(0);
        }
        self.map().held(seat).unwrap_or(0)
    }

    /// Blocks the pool holds in all.
    pub(crate) fn pool_blocks(&self) -> usize {
        self.map().pool_blocks()
    }

    /// The first block no row may be handed: under one byte budget, what the budget leaves the blocks beside the pages and
    /// the arenas' slack.
    pub(crate) fn block_limit(&self) -> usize {
        self.map().block_limit()
    }

    /// **The blocks `get_seat_capacity` answers**: the pool's and the host store's slots and the deep slots the one staged
    /// seat reaches (the field the kv-in-host pools answer in; a workspace alone on its card under one budget answers its
    /// budget's block limit for the pool's part). A spill moves a held block from the card to the store and never changes
    /// the sum. `pool_blocks` is [`Self::pool_blocks`], counted by the caller once for every figure of its word: the count
    /// walks every block's holders (131,072 blocks on E2B's ring pool, a lane's block a third of a whole one's).
    pub(crate) fn capacity_blocks(&self, pool_blocks: usize) -> usize {
        pool_blocks + self.store_slots() + self.stage_window()
    }

    /// The deep slots the one staged seat reaches below the store (decision 8 of ADR-0069's amendment of 2026-11-23;
    /// zero where no stage window was set).
    pub(crate) fn stage_window(&self) -> usize {
        self.map().stage_window()
    }

    /// The seat the pool stages from the disk tier now.
    pub(crate) fn staged_seat(&self) -> Option<usize> {
        self.map()
            .staged_regions()
            .first()
            .map(|region| self.pool.lanes.seat_of(*region))
    }

    /// One past the highest store slot a seat holds (zero when none is).
    pub(crate) fn store_extent(&self) -> usize {
        self.map().store_extent()
    }

    /// **Whether a seat's row maps a slot of the host store** (`BlockTable::rows_in_the_store`): something streams.
    pub(crate) fn rows_in_the_store(&self) -> bool {
        self.map().rows_in_the_store()
    }

    /// The store's slots (zero without a store).
    pub(crate) fn store_slots(&self) -> usize {
        self.map().store_slots()
    }

    /// The store's slots no spilled block holds (zero without a store).
    pub(crate) fn store_free(&self) -> usize {
        self.map().store_free()
    }

    /// **The card blocks spills of `seats` (each `(seat, before)`) could move to the store now**: the blocks the table's
    /// spill picks of each, no more than the store's free slots.
    pub(crate) fn spillable_now(&self, seats: &[(usize, usize)]) -> NvidiaResult<usize> {
        Ok(self
            .map()
            .spillable(seats)
            .map_err(refused)?
            .min(self.pool.store_room()))
    }

    /// Blocks no seat holds now.
    pub(crate) fn free_blocks(&self) -> usize {
        self.map().free_blocks()
    }

    /// **The blocks `seat` can map now**: what no other seat was promised, the card's free blocks at most (the bound a
    /// mapping refuses against).
    pub(crate) fn room_for(&self, seat: usize) -> NvidiaResult<usize> {
        if self.lanes() > 1 {
            return seat_room(self.map(), &self.pool.lanes, seat);
        }
        Ok(self
            .map()
            .room_for(seat)
            .map_err(refused)?
            .min(self.map().free_blocks()))
    }

    /// What the pool's key and value caches occupy, over every attention layer.
    pub(crate) fn cache_bytes(&self) -> u64 {
        (self.pool_blocks() as u64).saturating_mul(self.block_bytes)
    }

    /// **`get_seat_capacity`'s seat figures.** No prefix store is kept (every park is a miss), so
    /// every prefix figure is zero; the engine runs a pass of any length up to its rows, so the pool
    /// asks for no minimum prefill chunk (zero: the host keeps its own; the served model answers its engine's
    /// `StepEngine::prompt_cut_grid` in its place). `pool_blocks` as [`Self::capacity_blocks`] takes it.
    pub(crate) fn capacity(
        &self,
        seat: usize,
        pool_blocks: usize,
    ) -> NvidiaResult<SeatCapacityRepr> {
        self.admit(seat)?;
        Ok(SeatCapacityRepr {
            struct_size: std::mem::size_of::<SeatCapacityRepr>(),
            held_blocks: self.held_blocks(seat) as u64,
            pool_blocks: self.capacity_blocks(pool_blocks) as u64,
            minimum_prefill_chunk: 0,
            prefix_bytes_per_block: 0,
            prefix_block_positions: 0,
            parked_prefix_capacity: 0,
            widest_parked_prefix_bytes: 0,
        })
    }

    /// **The workspace's placement report**: the pool's blocks and its caches, and what the policy
    /// asked for. No card reading is carried (`fitted_present` and `card_free_present` zero). `pool_blocks` as
    /// [`Self::capacity_blocks`] takes it.
    pub(crate) fn placement_report(
        &self,
        policy: &WorkspacePolicyRepr,
        pool_blocks: usize,
    ) -> PlacementReportRepr {
        let asked_value = match policy.pool_kind {
            WorkspacePolicyRepr::POOL_POSITIONS | WorkspacePolicyRepr::POOL_FIT_BUDGET => {
                policy.pool_value
            }
            _ => 0,
        };
        PlacementReportRepr {
            struct_size: std::mem::size_of::<PlacementReportRepr>(),
            blocks: pool_blocks as u64,
            free: self.free_blocks() as u64,
            cache_bytes: self.cache_bytes(),
            asked_kind: policy.pool_kind,
            asked_reserved: 0,
            asked_value,
            fitted_present: 0,
            card_free_present: 0,
            kfd_available: 0,
            card_free: 0,
            fitted_to_present: 0,
            reserved: 0,
            fitted_to: 0,
            // the host key/value store's figures (ABI 61), from the store's own accounting
            store_blocks: self.store_slots() as u64,
            store_free: self.store_free() as u64,
            // the card blocks committed spill jobs still carry to the store (ABI 62); a synchronous spill lands inside
            // its word and leaves none
            leaving: self.pool.leaving_blocks() as u64,
        }
    }
}

/// **What a mapping that may spill answers** ([`NvidiaSeatPool::map_spilling`]): the seat's row, every block moved to the
/// host store (`card` to `store`, whose bytes the caller copies before any step writes a freed card block), and the rows of
/// the other seats a spill moved blocks of, to send before any pass reads them.
pub(crate) struct MapSpilled {
    pub row: Vec<u32>,
    pub moves: Vec<SpilledBlock>,
    pub rows: Vec<(usize, Vec<u32>)>,
}

/// **The one spill order's classes** (idle, the tiered request's gives, the asker's own, live, pinned), each
/// `(seat, before)` in its order ([`NvidiaSeatPool::spill_classes`]).
type SpillClasses = [Vec<(usize, usize)>; 5];

/// **What [`NvidiaSeatPool::admit_batch`]'s trial answers for a batch of which only `seat` grows (through `positions`),
/// counted on `map` itself**: `Some(Ok)` where the trial maps it, `Some(Err(lacking))` where it refuses it, lacking
/// that many blocks; `None` where only a trial answers (a spill would be tried, the card's free blocks short of the
/// growth with a store behind them, or a reach past a row).
///
/// The trial's other seats grow by no block, so their spill trials and mappings move no count; the one growth then
/// maps where it fits the seat's room and the card's free blocks ([`BlockTable::map_through`]), and a refused growth
/// changes nothing, so the room the trial reads after it is the same.
fn one_growth(
    map: &BlockTable,
    store: Option<SpillRule>,
    card_spills: bool,
    seat: usize,
    positions: usize,
) -> Option<Result<(), usize>> {
    let needed = positions.div_ceil(map.geometry().block_positions());
    if needed > map.blocks_per_region() {
        return None;
    }
    let wanted = needed.saturating_sub(map.held(seat).ok()?);
    let free = map.free_blocks();
    if store.is_some() && !card_spills && wanted > free {
        return None;
    }
    let room = map.room_for(seat).ok()?.min(free);
    Some(if wanted <= room {
        Ok(())
    } else {
        Err(wanted - room)
    })
}

/// **What [`NvidiaSeatPool::admit_lane_batch`]'s trial answers for `runs` `(seat, first, reach)` none of which restarts
/// its seat, counted on `map` itself**: `Some(Ok)` where the trial maps every seat, `Some(Err(lacking))` where it lacks
/// that many blocks; `None` where only a trial answers (a seat named twice, or a lane's reach past a row, which the
/// mapping refuses by its own name). On a table with a store only `Some(Ok)` is read: the card's free blocks map the
/// batch with no spill, while a count short of them is no answer there (a spill into the store may make the room).
///
/// A region's room ([`BlockTable::room_for`]) is the free blocks less every other region's unmapped promise, so a region
/// mapped in the trial takes its blocks off the free list and those of them past its own unmapped promise off every other
/// region's room; a seat refused in the trial maps nothing. The trial's seats are distinct, so each seat's own lanes are
/// read on `map` as they stand: the trial's free blocks are `map`'s less the blocks taken, and a lane's room `map`'s less
/// the blocks overdrawn.
fn lane_batch_counted(
    map: &BlockTable,
    lanes: &SeatLanes,
    runs: &[(usize, usize, usize)],
) -> Option<Result<(), usize>> {
    let free = map.free_blocks();
    let (mut taken, mut overdrawn, mut lacking) = (0usize, 0usize, 0usize);
    let mut seats = Vec::with_capacity(runs.len());
    for &(seat, _, positions) in runs {
        if seats.contains(&seat) {
            return None;
        }
        seats.push(seat);
        // each lane's room on `map`, its unmapped promise and its growth, in lane order
        let mut seat_lanes = Vec::with_capacity(lanes.lanes());
        for (region, first) in lanes.lane_regions(seat) {
            let held = map.held(region).ok()?;
            let needed = positions
                .saturating_sub(first)
                .div_ceil(map.geometry().block_positions());
            if needed > map.blocks_per_region() {
                return None;
            }
            seat_lanes.push((
                map.room_for(region).ok()?,
                map.promised(region).ok()?.saturating_sub(held),
                needed.saturating_sub(held),
            ));
        }
        let growth: usize = seat_lanes.iter().map(|&(_, _, wanted)| wanted).sum();
        if growth == 0 {
            continue;
        }
        // [`seat_blocks_short`] on the trial: the first lane's room and every other lane's unmapped promise
        let room = seat_lanes
            .first()
            .map_or(0, |&(room, _, _)| room.saturating_sub(overdrawn))
            + seat_lanes
                .iter()
                .skip(1)
                .map(|&(_, unmapped, _)| unmapped)
                .sum::<usize>();
        let short = growth.saturating_sub(room.min(free - taken));
        if short > 0 {
            lacking += short;
            continue;
        }
        match lanes_mapped_counted(&seat_lanes, free, (taken, overdrawn)) {
            Ok(after) => (taken, overdrawn) = after,
            Err(wanted) => lacking += wanted,
        }
    }
    Some(if lacking > 0 { Err(lacking) } else { Ok(()) })
}

/// **`BlockTable::map_and_rows` of one seat's lanes, counted** ([`lane_batch_counted`], [`image_claim_counted`]): each
/// lane's `(room, unmapped promise, wanted)` read on the table as it stands, and the blocks the trial already `taken` off
/// its `free` ones and `overdrawn` off every region's room. Answers both after the lanes map, or the refused lane's want
/// (one at least): a lane refused maps none of the seat's lanes.
fn lanes_mapped_counted(
    lanes: &[(usize, usize, usize)],
    free: usize,
    (mut taken, mut overdrawn): (usize, usize),
) -> Result<(usize, usize), usize> {
    for &(room, unmapped, wanted) in lanes {
        if wanted == 0 {
            continue;
        }
        if wanted > room.saturating_sub(overdrawn).min(free - taken) {
            return Err(wanted.max(1));
        }
        taken += wanted;
        overdrawn += wanted.saturating_sub(unmapped);
    }
    Ok((taken, overdrawn))
}

/// **What [`NvidiaSeatPool::trial_image_claim`] answers for an empty seat's claim of `room`** (`SeatLanes::image_room`'s
/// `(region, positions)` a lane), counted on `map` itself (a table with no store): `Some(Ok)` where the claim maps every
/// lane, `Some(Err(wanted))` where the lane it refuses at wants that many blocks; `None` where only a trial answers (a
/// lane's reach past a row).
fn image_claim_counted(map: &BlockTable, room: &[(usize, usize)]) -> Option<Result<(), usize>> {
    let mut lanes = Vec::with_capacity(room.len());
    for &(region, positions) in room {
        let held = map.held(region).ok()?;
        let needed = positions.div_ceil(map.geometry().block_positions());
        if needed > map.blocks_per_region() {
            return None;
        }
        lanes.push((
            map.room_for(region).ok()?,
            map.promised(region).ok()?.saturating_sub(held),
            needed.saturating_sub(held),
        ));
    }
    Some(lanes_mapped_counted(&lanes, map.free_blocks(), (0, 0)).map(drop))
}

/// **The physical blocks of `runs`** (`SeatLanes::image_runs`'s `(first block, count)` runs), in order.
fn run_blocks(runs: &[(u32, usize)]) -> Vec<u32> {
    runs.iter()
        .flat_map(|&(first, count)| (first..).take(count))
        .collect()
}

/// **The blocks every lane of `seat` grows by to reach `positions`**, past what each holds (a lane's positions counted
/// from its head).
fn seat_growth(
    map: &BlockTable,
    lanes: &SeatLanes,
    seat: usize,
    positions: usize,
) -> NvidiaResult<usize> {
    let mut growth = 0;
    for (region, first) in lanes.lane_regions(seat) {
        growth += positions
            .saturating_sub(first)
            .div_ceil(map.geometry().block_positions())
            .saturating_sub(map.held(region).map_err(refused)?);
    }
    Ok(growth)
}

/// **The blocks `seat`'s lanes may map now**: each lane's promise it does not hold yet and the free blocks no other seat
/// was promised (`BlockTable::room_for` of its first lane, which counts that lane's own unmapped promise and takes every
/// other region's off), the card's free blocks at most.
fn seat_room(map: &BlockTable, lanes: &SeatLanes, seat: usize) -> NvidiaResult<usize> {
    let regions = lanes.lane_regions(seat);
    let Some(&(first, _)) = regions.first() else {
        return Ok(0);
    };
    let mut room = map.room_for(first).map_err(refused)?;
    for &(region, _) in &regions[1..] {
        room += map
            .promised(region)
            .map_err(refused)?
            .saturating_sub(map.held(region).map_err(refused)?);
    }
    Ok(room.min(map.free_blocks()))
}

/// **The blocks a mapping of `seat`'s lanes through `positions` lacks on `map`** ([`seat_growth`] less [`seat_room`]).
fn seat_blocks_short(
    map: &BlockTable,
    lanes: &SeatLanes,
    seat: usize,
    positions: usize,
) -> NvidiaResult<usize> {
    let growth = seat_growth(map, lanes, seat, positions)?;
    if growth == 0 {
        return Ok(0);
    }
    Ok(growth.saturating_sub(seat_room(map, lanes, seat)?))
}

/// **Spills what mapping `seat` through `positions` lacks** on `map` with a store of rule `store` (a tensor group's ranks'
/// road until the group map, by the shared room road's rule, `SeatPool::card_room_for`): nothing where the card's free
/// blocks hold the mapping or there is no store; else the classes of `order` ([`NvidiaSeatPool::spill_classes`]) in turn
/// until the free blocks hold it, the asking seat's own blocks at least one quantum (`rule.quantum`), another seat's
/// exactly the shortfall, each below its keep tail.
fn spill_for(
    map: &mut BlockTable,
    store: Option<SpillRule>,
    order: &SpillClasses,
    seat: usize,
    positions: usize,
) -> NvidiaResult<Vec<tenta_cache::capacity::Spilled>> {
    let Some(rule) = store else {
        return Ok(Vec::new());
    };
    let wanted = positions
        .div_ceil(map.geometry().block_positions())
        .saturating_sub(map.held(seat).map_err(refused)?);
    let mut answers = Vec::new();
    for class in order {
        let free = map.free_blocks();
        if wanted <= free {
            break;
        }
        let Some(&(first, _)) = class.first() else {
            continue;
        };
        let count = if first == seat {
            (wanted - free).max(rule.quantum)
        } else {
            wanted - free
        };
        answers.extend(map.spill_in_order(class, count).map_err(refused)?);
    }
    Ok(answers)
}

/// Bytes one pool block costs over every attention layer of `shape`, keys and values: a pool of E4M3 codes (`kv_e4m3`:
/// `kv_heads x 16 x head_dim` a key pool and as many a value pool) or of half precision
/// ([`crate::engine::pool_block_bytes_of`]).
pub(crate) fn pool_block_bytes_in(shape: &EngineShape, kv_e4m3: bool) -> NvidiaResult<u64> {
    let per_layer = crate::engine::pool_block_bytes_of(shape, kv_e4m3);
    per_layer
        .checked_mul(shape.attention_layers() as u64)
        .filter(|bytes| *bytes > 0)
        .ok_or(NvidiaRefusal::PlacementUnanswered(
            "a pool block past 64 bits or of no bytes",
        ))
}

/// **The figures of the operator's placement line** (group 16's `get_placement_ledger`) for the
/// engine of `shape` opened with `limits` over `weights` resident bytes: everything is on the card
/// (no host or disk tier), the cache is the whole pool, and the working set is the engine's own
/// step buffers, seat state, rotary and block tables. `card_before` and `card_now` are the card's
/// free figure when the engine opened and now.
pub(crate) fn placement_ledger(
    shape: &EngineShape,
    limits: &EngineLimits,
    weights: u64,
    card_before: u64,
    card_now: u64,
) -> NvidiaResult<PlacementLedgerRepr> {
    placement_ledger_in(shape, limits, weights, card_before, card_now, false, 4)
}

/// [`placement_ledger`] for a pool of E4M3 rows (`kv_e4m3`) or half precision, the recurrent state stored in
/// `state_value_bytes` bytes a value (what the engine was sealed with).
pub(crate) fn placement_ledger_in(
    shape: &EngineShape,
    limits: &EngineLimits,
    weights: u64,
    card_before: u64,
    card_now: u64,
    kv_e4m3: bool,
    state_value_bytes: u32,
) -> NvidiaResult<PlacementLedgerRepr> {
    ledger_of(
        (
            pool_block_bytes_in(shape, kv_e4m3)?,
            limits.pool_blocks as u64,
        ),
        shape.working_bytes_in(limits, state_value_bytes),
        weights,
        card_before,
        card_now,
    )
}

/// **The ledger of a vision tower** (group 16's `get_placement_ledger`): its weights, its window buffers as the working set
/// and its region pool as the cache (a block is `CUDA_POOL_BLOCK_POSITIONS` rows of `projection` half-precision values; the
/// shape's `vocabulary` is the projection), not the key/value formulas of a decoder.
pub(crate) fn tower_placement_ledger(
    shape: &EngineShape,
    limits: &EngineLimits,
    weights: u64,
    card_before: u64,
    card_now: u64,
) -> NvidiaResult<PlacementLedgerRepr> {
    let block = u64::from(crate::engine::CUDA_POOL_BLOCK_POSITIONS) * shape.vocabulary as u64 * 2;
    let rows = limits.max_blocks as u64 * u64::from(crate::engine::CUDA_POOL_BLOCK_POSITIONS);
    let working = crate::vision::scratch_bytes_for(
        shape.hidden as usize,
        shape.q_heads as usize,
        shape.feed_forward as usize,
        768,
        usize::try_from(rows * 4).unwrap_or(usize::MAX / 2),
    );
    ledger_of(
        (block, limits.pool_blocks as u64),
        working,
        weights,
        card_before,
        card_now,
    )
}

/// The ledger of `weights`, a pool of `(block bytes, blocks)` and a working set, against what the card says.
pub(crate) fn ledger_of(
    (block_bytes, blocks): (u64, u64),
    working: u64,
    weights: u64,
    card_before: u64,
    card_now: u64,
) -> NvidiaResult<PlacementLedgerRepr> {
    let unanswered = || NvidiaRefusal::PlacementUnanswered("a ledger figure past 64 bits");
    let cache = block_bytes.checked_mul(blocks).ok_or_else(unanswered)?;
    let on_card_total = weights
        .checked_add(cache)
        .and_then(|named| named.checked_add(working))
        .ok_or_else(unanswered)?;
    let card_says =
        i64::try_from(i128::from(card_before) - i128::from(card_now)).map_err(|_| unanswered())?;
    let unaccounted = i64::try_from(i128::from(card_says) - i128::from(on_card_total))
        .map_err(|_| unanswered())?;
    Ok(PlacementLedgerRepr {
        struct_size: std::mem::size_of::<PlacementLedgerRepr>(),
        card_before,
        card_now,
        weights,
        weights_on_card: weights,
        weights_in_host: 0,
        cache,
        cache_on_card: cache,
        cache_in_host: 0,
        working: on_card_total - weights - cache,
        host: 0,
        on_card_total,
        card_says,
        unaccounted,
        // weights + cache <= on_card_total holds by construction above.
        consistent: 1,
        reserved: 0,
        live_card: on_card_total,
        live_host: 0,
        parked_card: 0,
        parked_host: 0,
        parked_units: 0,
        quarantined_card: 0,
        quarantined_host: 0,
        quarantined_units: 0,
        kernel_owned_card: 0,
        kernel_owned_host: 0,
        retired_units: 0,
        blocking_queues: 0,
        queue_create_failures: 0,
        unrung_destroy_failures: 0,
        frozen_queues: 0,
        queue_quarantine_kind: PlacementLedgerRepr::QUARANTINE_NONE,
        queue_quarantine_errno: 0,
        freeze_kind: PlacementLedgerRepr::FREEZE_NONE,
        freeze_errno: 0,
        freeze_phase: 0,
        freeze_reserved: 0,
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A small hybrid shape: 4 layers, one in four attention, 2 key/value heads of 8.
    pub(crate) fn small_shape() -> EngineShape {
        EngineShape {
            layers: 4,
            hidden: 16,
            q_heads: 2,
            kv_heads: 2,
            head_dim: 8,
            rotary_dim: 4,
            rope_base: 10_000.0,
            eps: 1e-6,
            width: 4,
            key_heads: 1,
            value_heads: 2,
            taps: 4,
            interval: 4,
            vocabulary: 8,
            feed_forward: 32,
        }
    }

    /// **A seat that needs a block while the card's are spent spills its own oldest blocks, and the capacity answer holds
    /// card and store in one sum**: two seats of 8 blocks' window over 6 card blocks and a store of 4 slots (keep 2, quantum 2);
    /// `pool_blocks` is 10 before and after a spill; a seat's step past the card spills its own oldest blocks below the block
    /// it writes (the other seat's stay), and its row names store ids there; a promise past card and store is a shortfall,
    /// as is one that leaves the card fewer blocks than every seat's step writes; a release gives the slots back; a pool
    /// without a store maps as before and refuses the dry card; the placement report's store figures follow the store
    /// (4 slots, 2 after the spill, 4 after the release, none without a store) and nothing is leaving. **Mutation.** Spill the other seat's blocks or the written
    /// one, let a spill change `pool_blocks`, or skip the keep rule: this fails.
    /// **The keep tail is a lone prompt's wide one only while one seat is promised** (ABI 72: a chunk run is run only for a
    /// lone prompt): a pool whose store keeps 9 blocks and whose narrow tail is 3 keeps 9 for one promised seat, 3 once a
    /// second is promised (the spill rule answers it too), and 9 again once that one is released; a narrow tail past the
    /// store's is the store's.
    ///
    /// **Mutation.** Keep the wide tail beside a second seat, or the narrow one for a lone seat: this fails.
    #[test]
    fn the_keep_tail_narrows_once_a_second_seat_is_promised() {
        let mut pool = NvidiaSeatPool::new(2, 8 * BLOCK, 6, 1).expect("a pool");
        pool.add_store(
            4,
            SpillRule {
                keep: 9,
                quantum: 2,
            },
        )
        .expect("a store");
        pool.narrow_keep_tail(3);
        pool.reserve(0, BLOCK).expect("a promise");
        assert_eq!(pool.spill_keep(), 9, "a lone seat keeps the wide tail");
        pool.reserve(1, BLOCK).expect("a second promise");
        assert_eq!(pool.spill_keep(), 3);
        assert_eq!(pool.spill_rule().map(|rule| rule.keep), Some(3));
        pool.reserve(1, 0).expect("a release");
        assert_eq!(pool.spill_keep(), 9);
        pool.narrow_keep_tail(20);
        pool.reserve(1, BLOCK).expect("a second promise");
        assert_eq!(pool.spill_keep(), 9, "never past the store's");
    }

    /// **A prefix holding store blocks is shared where the pool spills a prefix's blocks, and refused by name elsewhere.**
    /// Seat 0 writes five blocks over a card of four with a store of four: its oldest two lie in the store. A pool that
    /// spills no prefix refuses the share with nothing frozen; with the spill of prefixes on, the handle names the two
    /// store slots before the card blocks, and an empty seat attaches them as they stand.
    ///
    /// **Mutation.** Keep the refusal whatever the table's rule is: a new chat on a full card loses its snapshot.
    #[test]
    fn a_prefix_with_stored_blocks_is_shared_where_prefixes_spill() {
        let rule = SpillRule {
            keep: 2,
            quantum: 2,
        };
        let mut pool = NvidiaSeatPool::new(2, 8 * BLOCK, 4, 1).expect("a pool");
        pool.add_store(4, rule).expect("a store");
        assert_eq!(pool.reserve(0, 5 * BLOCK).expect("asked"), None);
        pool.map_spilling(0, 4 * BLOCK, 0).expect("the card");
        let spilled = pool.map_spilling(0, 5 * BLOCK, 4).expect("a spilled step");
        assert_eq!(spilled.moves.len(), 2);
        pool.set_held(0, 5 * BLOCK);
        let blocks = pool.blocks_of(0, 4).expect("seat 0");
        assert!(blocks[..2].iter().all(|block| *block >= 4), "{blocks:?}");
        assert_eq!(pool.share(0, 4), Err(NvidiaRefusal::TooLarge));
        assert_eq!(pool.shared().table.frozen_positions(0), Ok(0));

        pool.table_mut().spill_frozen_blocks();
        assert_eq!(pool.share(0, 4).expect("the prefix"), blocks);
        pool.adopt(1, 4 * BLOCK, &blocks).expect("attached");
        assert_eq!(pool.blocks_of(1, 4).expect("seat 1"), blocks);
        assert_eq!(pool.held(1), 4 * BLOCK);
    }

    #[test]
    fn a_seat_spills_its_own_oldest_blocks_and_the_capacity_counts_card_and_store() {
        let rule = SpillRule {
            keep: 2,
            quantum: 2,
        };
        let mut pool = NvidiaSeatPool::new(2, 8 * BLOCK, 6, 1).expect("a pool");
        pool.add_store(4, rule).expect("a store");
        assert_eq!(pool.store_base(), Some(6));
        assert_eq!(pool.add_store(4, rule), Err(NvidiaRefusal::TooLarge));
        // the placement report names the store from its own accounting (ABI 61), and no block is leaving (ABI 62:
        // map_spilling's spill lands inside its word)
        let store_figures = |pool: &NvidiaSeatPool| {
            let report = pool.placement_report(&policy_of_positions(), pool.pool_blocks());
            (report.store_blocks, report.store_free, report.leaving)
        };
        assert_eq!(store_figures(&pool), (4, 4, 0));
        assert_eq!(
            pool.capacity(0, pool.pool_blocks())
                .expect("asked")
                .pool_blocks,
            10
        );
        // seat 1 holds two card blocks, seat 0 four: the card is spent
        assert_eq!(pool.reserve(1, 2 * BLOCK).expect("asked"), None);
        let MapSpilled {
            row, moves: none, ..
        } = pool.map_spilling(1, 2 * BLOCK, 0).expect("two blocks");
        assert!(none.is_empty());
        assert_eq!(&row[..2], &[0, 1]);
        assert_eq!(
            pool.reserve(0, 8 * BLOCK).expect("asked"),
            None,
            "a promise counts the store"
        );
        let none = pool
            .map_spilling(0, 4 * BLOCK, 0)
            .expect("four blocks")
            .moves;
        assert!(none.is_empty());
        assert_eq!(pool.free_blocks(), 0);
        // seat 0's next step writes block 4: it spills its oldest two (the quantum), never seat 1's
        let MapSpilled {
            row,
            moves: spilled,
            ..
        } = pool.map_spilling(0, 5 * BLOCK, 4).expect("a spilled step");
        assert_eq!(
            spilled
                .iter()
                .map(|m| (m.block, m.card))
                .collect::<Vec<_>>(),
            vec![(0, 2), (1, 3)]
        );
        assert_eq!(
            &row[..5],
            &[6, 7, 4, 5, 2],
            "store ids where it spilled, a freed card block where it grew"
        );
        assert_eq!(
            pool.blocks_of(1, 2).expect("seat 1"),
            vec![0, 1],
            "the other seat stays"
        );
        assert_eq!(
            pool.capacity(0, pool.pool_blocks())
                .expect("asked")
                .pool_blocks,
            10,
            "a spill moves a block, not the sum"
        );
        assert_eq!(pool.held_blocks(0), 5);
        assert_eq!(pool.store_free(), 2);
        assert_eq!(store_figures(&pool), (4, 2, 0), "the spill took two slots");
        // a promise past card and store together is a shortfall
        assert!(pool.reserve(1, 8 * BLOCK).expect("asked").is_some());
        pool.release(0).expect("released");
        assert_eq!(pool.store_free(), 4);
        assert_eq!(store_figures(&pool), (4, 4, 0));
        // the keep rule: the card must hold every seat's step writes beside what never spills
        let mut tight = NvidiaSeatPool::new(4, 8 * BLOCK, 4, 1).expect("a pool");
        tight
            .add_store(
                16,
                SpillRule {
                    keep: 2,
                    quantum: 1,
                },
            )
            .expect("a store");
        for seat in 0..2 {
            assert_eq!(tight.reserve(seat, 8 * BLOCK).expect("asked"), None);
        }
        assert_eq!(
            tight.reserve(2, 8 * BLOCK).expect("asked"),
            Some((6, 4)),
            "a third seat's step writes would not fit the card"
        );
        // without a store a dry card refuses as before
        let mut plain = NvidiaSeatPool::new(1, 8 * BLOCK, 2, 1).expect("a pool");
        assert!(plain.map_spilling(0, 3 * BLOCK, 0).is_err());
        assert_eq!(
            plain
                .capacity(0, plain.pool_blocks())
                .expect("asked")
                .pool_blocks,
            2
        );
        assert_eq!(
            store_figures(&plain),
            (0, 0, 0),
            "no store, no store figures"
        );
    }

    /// A positions policy for the placement report (its figures do not depend on it).
    fn policy_of_positions() -> WorkspacePolicyRepr {
        WorkspacePolicyRepr {
            struct_size: std::mem::size_of::<WorkspacePolicyRepr>(),
            pool_kind: WorkspacePolicyRepr::POOL_POSITIONS,
            pool_reserved: 0,
            pool_value: 8 * BLOCK as u64,
            weights_on_card_kind: 0,
            weights_on_card_value: 0,
            kv_in_host: 0,
            seats: 2,
            seats_reserved: 0,
            selected_context: 8 * BLOCK as u64,
            prefill_chunk_tokens: 16,
        }
    }

    /// **A spill visits the seats in the one spill order with the shared road's amounts** (ADR-0069 §3, the ranks' road
    /// [`NvidiaSeatPool::map_spilling`] until the group map): idle unpinned seats least recently mapped first, then the
    /// asking seat's own blocks below the block its step writes, then the other live seats, then the pinned ones (ABI 53),
    /// the asker moving at least a quantum and another seat exactly the shortfall. Three seats of four card blocks each
    /// over a pool of twelve (keep 1, quantum 2), mapped 0, 1, 2 in turn; with every seat in its request, seat 2's growth
    /// spills its own two oldest (a live seat gives its own before another live seat's); seats 0 and 1 then give their
    /// promises back (between requests, context kept) and seat 2's next growth spills exactly the one block it lacks from
    /// seat 0 (the least recent idle seat), answering seat 0's new row; with seat 0 live again and seat 1 pinned (idle),
    /// the next spill takes seat 2's own and never the pinned seat's. **Mutation.** Visit a live seat before the asking one,
    /// an idle seat after it, spill another seat past the shortfall, or ignore the pin: this fails.
    #[test]
    fn a_spill_visits_the_least_recent_seat_first_and_a_pinned_one_last() {
        let rule = SpillRule {
            keep: 1,
            quantum: 2,
        };
        let mut pool = NvidiaSeatPool::new(3, 8 * BLOCK, 12, 1).expect("a pool");
        pool.add_store(12, rule).expect("a store");
        for seat in 0..3 {
            assert_eq!(pool.reserve(seat, 7 * BLOCK).expect("asked"), None);
            pool.map_spilling(seat, 4 * BLOCK, 0).expect("four blocks");
            pool.set_held(seat, 2 * BLOCK);
        }
        assert_eq!(pool.free_blocks(), 0);
        let own = pool.blocks_of(2, 2).expect("seat 2");
        let MapSpilled { moves, rows, .. } =
            pool.map_spilling(2, 5 * BLOCK, 2).expect("seat 2 grows");
        assert_eq!(
            moves.iter().map(|m| m.card).collect::<Vec<_>>(),
            own,
            "every seat live: the asking seat's own oldest"
        );
        assert!(rows.is_empty());
        for seat in 0..2 {
            assert_eq!(pool.reserve(seat, 0).expect("given back"), None);
        }
        pool.set_held(2, 5 * BLOCK);
        let MapSpilled { moves, rows, .. } = pool
            .map_spilling(2, 7 * BLOCK, 5)
            .expect("seat 2 grows again");
        assert_eq!(
            moves.iter().map(|m| m.card).collect::<Vec<_>>(),
            vec![0],
            "exactly the block it lacks, the least recent idle seat's oldest"
        );
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].0, 0, "seat 0's new row is answered");
        assert!(rows[0].1[0] >= 12, "a store id where it spilled");
        pool.set_held(2, 7 * BLOCK);
        assert_eq!(pool.reserve(0, 7 * BLOCK).expect("asked"), None);
        pool.pin(1, true).expect("pinned");
        let seat1 = pool.blocks_of(1, 4).expect("seat 1");
        let own = pool.blocks_of(2, 4).expect("seat 2");
        let MapSpilled { moves, rows, .. } = pool
            .map_spilling(2, 8 * BLOCK, 7)
            .expect("seat 2 grows a third time");
        assert!(rows.is_empty(), "no other seat moved: {rows:?}");
        assert!(
            moves.iter().all(|m| own.contains(&m.card)),
            "the asking seat's own blocks before a live or a pinned seat's"
        );
        assert_eq!(
            pool.blocks_of(1, 4).expect("seat 1"),
            seat1,
            "the pinned seat kept its blocks"
        );
        pool.release(1).expect("released");
    }

    /// **Two seats over a pool of five blocks**: each maps only what it reaches, its row names
    /// distinct physical blocks, a promise is kept from the other seat, a shortfall is an answer
    /// naming both numbers, a mapping past the pool maps nothing, and release gives every block and
    /// promise back.
    ///
    /// **Mutation.** Answer a shortfall as an error or as granted, let a seat take another's
    /// promise, or keep a released seat's blocks: this fails.
    /// **A tower's ledger counts its weights, its window buffers and its region pool**, not a decoder's key/value formulas.
    ///
    /// **Mutation.** Price the pool with the decoder's block: the cache figure is not `pool_blocks` x 163,840.
    #[test]
    fn a_towers_ledger_counts_the_region_pool_and_the_window() {
        let mut shape = small_shape();
        shape.hidden = 1152;
        shape.q_heads = 16;
        shape.feed_forward = 4304;
        shape.vocabulary = 5120;
        let limits = EngineLimits {
            seats: 4,
            pool_blocks: 512,
            max_blocks: 256,
            max_rows: 64,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        let ledger = tower_placement_ledger(&shape, &limits, 915_000_000, 20 << 30, 18 << 30)
            .expect("ledger");
        assert_eq!(ledger.cache, 512 * 163_840);
        // the window of 16,384 patches, as the engine's own figure
        let window = crate::vision::scratch_bytes_for(1152, 16, 4304, 768, 16_384);
        assert_eq!(ledger.working, window);
        assert_eq!(ledger.on_card_total, 915_000_000 + 512 * 163_840 + window);
    }

    /// **`admit_batch` answers every batch as the trial on a copy answers it, over generated tables**: 6,000 tables drawn
    /// from a fixed seed (four seats of 128 positions' window on 12 card blocks; each seat promised and mapped a drawn
    /// reach, so tables run from empty to full; a third with no store, a third with a host store of 6 slots, keep 2,
    /// quantum 2, a third with that store and its spills on the shared room road), and on
    /// each a drawn batch of one to four seats, each at a drawn reach of any position up to its window's end, unaligned
    /// to the block. Every batch is answered by [`NvidiaSeatPool::admit_batch`] exactly as by its trial on a whole copy of
    /// the table ([`NvidiaSeatPool::batch_tried_on`]); a batch of one growing seat is counted on the table
    /// ([`one_growth`]) except where a store stands behind a growth past the card's free blocks (a spill would be tried),
    /// where it never is. Full tables, reaches at the window's end, spill candidates, counted admissions and counted
    /// refusals all occur.
    /// **Mutation.** Take the counted road where a spill would be tried (the store test left out of [`one_growth`]):
    /// this fails.
    #[test]
    fn admit_batch_answers_as_its_trial_over_generated_tables() {
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let mut draw = |below: usize| -> usize {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % below as u64) as usize
        };
        let (mut full, mut at_end, mut spill_candidates, mut counted_ok, mut counted_short) =
            (0usize, 0usize, 0usize, 0usize, 0usize);
        for table in 0..6000 {
            let stored = table % 3 != 0;
            let mut pool = NvidiaSeatPool::new(4, 128, 12, 1024).expect("a pool");
            if stored {
                pool.add_store(
                    6,
                    SpillRule {
                        keep: 2,
                        quantum: 2,
                    },
                )
                .expect("a store");
                if table % 3 == 2 {
                    pool.spill_on_the_card();
                }
            }
            for seat in 0..4 {
                if draw(3) == 0 {
                    let _ = pool.reserve(seat, 1 + draw(128));
                }
                let reach = draw(129);
                if reach > 0 {
                    let _ = pool.map_and_row(seat, reach);
                }
            }
            if pool.free_blocks() == 0 {
                full += 1;
            }
            let window = pool.window();
            let mut batch: Vec<(usize, usize)> = Vec::new();
            for _ in 0..1 + draw(4) {
                let seat = draw(4);
                if batch.iter().any(|(other, _)| *other == seat) {
                    continue;
                }
                let held = pool.held_blocks(seat) * BLOCK;
                let reach = if draw(4) == 0 {
                    window
                } else {
                    held + draw(window + 1 - held)
                };
                batch.push((seat, reach.max(1)));
            }
            at_end += usize::from(batch.iter().any(|(_, reach)| *reach == window));
            let answer = pool.admit_batch(&batch);
            assert_eq!(
                answer,
                pool.batch_tried_on(pool.map().clone(), &batch),
                "table {table}, batch {batch:?}"
            );
            let growing: Vec<(usize, usize)> = batch
                .iter()
                .copied()
                .filter(|&(seat, reach)| reach.div_ceil(BLOCK) > pool.held_blocks(seat))
                .collect();
            if let [(seat, reach)] = growing[..] {
                let wanted = reach.div_ceil(BLOCK) - pool.held_blocks(seat);
                let counted = one_growth(pool.map(), pool.store, pool.card_spills, seat, reach);
                if stored && !pool.card_spills && wanted > pool.free_blocks() {
                    spill_candidates += 1;
                    assert!(
                        counted.is_none(),
                        "a spill candidate is tried: table {table}, batch {batch:?}"
                    );
                } else if answer.is_ok() {
                    counted_ok += 1;
                } else {
                    counted_short += 1;
                }
            }
        }
        assert!(
            full > 0 && at_end > 0 && spill_candidates > 0 && counted_ok > 0 && counted_short > 0,
            "full {full}, at the end {at_end}, spill candidates {spill_candidates}, counted {counted_ok} / {counted_short}"
        );
    }

    /// **A batch of which one seat grows is answered on the table as its trial on a copy answers it**: over every state
    /// of three seats of four blocks' window on six card blocks (each seat holding 0 to 4 blocks, 0 to 2 for the third,
    /// any seats promised their whole window first), with no store and with a store of four slots, every batch of one
    /// growing seat (to each block count past what it holds, the other seats named at what they hold, before or after
    /// it) is admitted or refused by [`one_growth`] exactly as [`NvidiaSeatPool::trial_batch`] admits or refuses it,
    /// bytes short included; without a store every such batch is counted (no copy), and both answers occur.
    /// **Mutation.** Count the growth against the card's free blocks alone (the other seats' promises left out), or
    /// refuse a growth that fills the room exactly: this fails.
    #[test]
    fn one_growing_seat_is_admitted_on_the_table_as_its_trial_admits_it() {
        let (mut counted, mut admitted, mut refused) = (0usize, 0usize, 0usize);
        for stored in [false, true] {
            for promised in 0..8u32 {
                for held in 0..(5 * 5 * 3) {
                    let holds = [held % 5, held / 5 % 5, held / 25];
                    let mut pool = NvidiaSeatPool::new(3, 60, 6, 1024).expect("a pool");
                    if stored {
                        pool.add_store(
                            4,
                            SpillRule {
                                keep: 2,
                                quantum: 2,
                            },
                        )
                        .expect("a store");
                    }
                    for seat in 0..3 {
                        if promised & (1 << seat) != 0 {
                            let _ = pool.reserve(seat, 64);
                        }
                    }
                    for (seat, &blocks) in holds.iter().enumerate() {
                        if blocks > 0 {
                            let _ = pool.map_and_row(seat, blocks * BLOCK);
                        }
                    }
                    for seat in 0..3 {
                        let others: Vec<(usize, usize)> = (0..3)
                            .filter(|other| *other != seat)
                            .map(|other| (other, pool.held_blocks(other) * BLOCK))
                            .collect();
                        for blocks in pool.held_blocks(seat) + 1..=4 {
                            for after in [false, true] {
                                let mut batch = vec![(seat, blocks * BLOCK)];
                                if after {
                                    batch.splice(0..0, others.iter().copied());
                                } else {
                                    batch.extend(others.iter().copied());
                                }
                                let trial = pool.trial_batch(&batch);
                                let Some(answer) = one_growth(
                                    pool.map(),
                                    pool.store,
                                    pool.card_spills,
                                    seat,
                                    blocks * BLOCK,
                                ) else {
                                    assert!(stored, "a pool with no store counts every growth");
                                    continue;
                                };
                                counted += 1;
                                let answer = answer.map_err(|lacking| pool.blocks_short(lacking));
                                assert_eq!(
                                    answer, trial,
                                    "store {stored}, promised {promised:03b}, holds {holds:?}, batch {batch:?}"
                                );
                                if trial.is_ok() {
                                    admitted += 1;
                                } else {
                                    refused += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        // the sweep is worth its name only over many cases, some admitted and some refused (a count
        // of this test's cases, no capacity of any pool)
        const CASES: usize = 1000;
        assert!(
            counted > CASES && admitted > 0 && refused > 0,
            "{counted} {admitted} {refused}"
        );
    }

    #[test]
    fn promises_shortfalls_and_rows() {
        let mut pool = NvidiaSeatPool::new(2, 60, 5, 1024).expect("a pool");
        assert_eq!(
            (pool.seats(), pool.window(), pool.pool_blocks()),
            (2, 64, 5)
        );
        assert!(pool.admit(2).is_err());

        let row = pool.map_and_row(0, 20).expect("two blocks");
        assert_eq!(row.len(), 4, "one entry a block of the window, no slack");
        assert_ne!(row[0], row[1]);
        assert!(row[2..].iter().all(|entry| *entry == row[1]), "{row:?}");
        assert_eq!((pool.held_blocks(0), pool.free_blocks()), (2, 3));

        assert_eq!(pool.reserve(0, 64).expect("promised"), None);
        assert_eq!(pool.reserve(1, 64).expect("a shortfall"), Some((4, 1)));
        assert_eq!(pool.reserve(1, 16).expect("one block"), None);
        let other = pool.map_and_row(1, 16).expect("seat 1's block");
        assert!(!row[..2].contains(&other[0]));
        assert_eq!(
            pool.map_and_row(1, 32),
            Err(NvidiaRefusal::OutOfDeviceMemory),
            "seat 0's promise is kept"
        );
        // the refusal names the bytes the batch lacks: seat 1's one block beside no room, its two with seat 0 growing inside
        // its promise beside it
        assert_eq!(
            pool.admit_batch(&[(1, 32)]),
            Err(NvidiaRefusal::PoolBlocksShort { bytes_short: 1024 })
        );
        assert_eq!(
            pool.admit_batch(&[(1, 48), (0, 64)]),
            Err(NvidiaRefusal::PoolBlocksShort { bytes_short: 2048 })
        );
        assert!(pool.admit_batch(&[(0, 64), (1, 16)]).is_ok());
        // with a host store whose slots no spill can reach (seat 0's blocks all inside its keep tail), the gap is the
        // card's: seat 1's two blocks, not the store's free slots taken off them
        let mut streamed = NvidiaSeatPool::new(2, 60, 4, 1024).expect("a pool");
        streamed
            .add_store(
                8,
                SpillRule {
                    keep: 4,
                    quantum: 2,
                },
            )
            .expect("a store");
        streamed.map_and_row(0, 64).expect("four blocks");
        assert_eq!(
            streamed.admit_batch(&[(1, 32)]),
            Err(NvidiaRefusal::PoolBlocksShort { bytes_short: 2048 })
        );
        // a seat after a refused one maps into the room the refused one wanted: the gap is the batch's, 5 blocks over 2
        let small = NvidiaSeatPool::new(2, 60, 2, 1024).expect("a pool");
        assert_eq!(
            small.admit_batch(&[(0, 48), (1, 32)]),
            Err(NvidiaRefusal::PoolBlocksShort { bytes_short: 3072 })
        );
        assert_eq!(pool.held_blocks(1), 1, "a refused mapping maps nothing");
        assert_eq!(pool.admit_batch(&[(0, 65)]), Err(NvidiaRefusal::TooLarge));

        pool.set_occupancy(1, 1_500_000);
        assert_eq!(pool.occupancy(1), 1_500_000);
        pool.release(1).expect("released");
        assert_eq!((pool.held_blocks(1), pool.occupancy(1)), (0, u64::MAX));
        pool.release(0).expect("released");
        assert_eq!(pool.free_blocks(), 5);
        assert_eq!(pool.reserve(1, 64).expect("promised"), None);
    }

    /// **A recurrent seat is cut to zero or at or past where it stands, never between.**
    ///
    /// **Mutation.** Let a cut into the held positions through, or keep the positions of a cut to
    /// zero: this fails.
    #[test]
    fn a_seat_that_cannot_rewind_is_cut_to_zero_or_where_it_stands() {
        let mut pool = NvidiaSeatPool::new(1, 64, 4, 1024).expect("a pool");
        pool.map_and_row(0, 40).expect("three blocks");
        pool.set_held(0, 40);
        assert!(pool.truncate(0, 16).is_err());
        assert!(pool.truncate(0, 39).is_err());
        assert_eq!(
            (pool.held(0), pool.held_blocks(0)),
            (40, 3),
            "refused: unchanged"
        );
        assert_eq!(pool.truncate(0, 40).expect("where it stands"), 0);
        assert_eq!(pool.truncate(0, 64).expect("past it"), 0);
        assert_eq!(pool.held(0), 40);
        assert_eq!(pool.truncate(0, 0).expect("to zero"), 3);
        assert_eq!((pool.held(0), pool.free_blocks()), (0, 4));
    }

    /// **A seat that rewinds is cut to any position**, its blocks above the cut going back to the pool.
    ///
    /// **Mutation.** Refuse the cut for a rewinding seat (the first version of this pool did): this fails.
    #[test]
    fn a_seat_that_rewinds_is_cut_to_any_position() {
        let mut pool = NvidiaSeatPool::new(1, 64, 4, 1024).expect("a pool");
        pool.set_rewinds(true);
        pool.map_and_row(0, 40).expect("three blocks");
        pool.set_held(0, 40);
        assert_eq!(pool.truncate(0, 17).expect("a partial cut"), 1);
        assert_eq!((pool.held(0), pool.held_blocks(0)), (17, 2));
        assert_eq!(pool.truncate(0, 16).expect("on a block edge"), 1);
        assert_eq!((pool.held(0), pool.held_blocks(0)), (16, 1));
    }

    /// **E2B's ring lanes** (`KvRows::lanes`, the layout its pool is laid out by), its first windowed lane
    /// and that lane's window.
    pub(crate) fn e2b_lanes() -> (KvLanes, usize, usize) {
        let (shape, _) = tenta_execution_artifact::gemma4_text_shapes()
            .expect("the closed shapes")
            .into_iter()
            .next()
            .expect("E2B");
        let lanes = tenta_pool_runtime::KvRows::of(&shape)
            .expect("the rows")
            .lanes();
        assert!(
            lanes.lanes().len() > 1,
            "E2B lays a ring lane beside a full one"
        );
        let (ring, window) = lanes
            .lanes()
            .iter()
            .enumerate()
            .find_map(|(lane, of_lane)| of_lane.window.map(|window| (lane, window)))
            .expect("a windowed lane");
        (lanes, ring, window)
    }

    /// The block each lane of a seat standing at `end` begins at: a windowed lane the tile of its window's first
    /// position, a full lane zero.
    fn heads_at(lanes: &KvLanes, end: usize) -> Vec<usize> {
        lanes
            .lanes()
            .iter()
            .map(|lane| {
                lane.window
                    .map_or(0, |window| end.saturating_sub(window - 1) / BLOCK)
            })
            .collect()
    }

    /// A ring pool of E2B's lanes, two seats of four windows each over every lane's whole window, bound for a word of
    /// `word` rows; seat 0 promised its window and stepped in pieces of `word` through `end`, each piece's marks committed
    /// as a synchronous pass commits them. Answers the pool and the origins the last commits left, by region.
    fn stepped_ring_pool(word: usize, end: usize) -> (NvidiaSeatPool, KvLanes, Vec<u32>) {
        let (lanes, _, window) = e2b_lanes();
        let count = lanes.lanes().len();
        stepped_ring_pool_of(word, end, 4 * window, 2 * count * 4 * window / BLOCK)
    }

    /// [`stepped_ring_pool`] over a pool of `blocks` blocks, seat 0 promised `promise` positions.
    fn stepped_ring_pool_of(
        word: usize,
        end: usize,
        promise: usize,
        blocks: usize,
    ) -> (NvidiaSeatPool, KvLanes, Vec<u32>) {
        let (lanes, _, window) = e2b_lanes();
        let count = lanes.lanes().len();
        let seat_window = 4 * window;
        let mut pool =
            NvidiaSeatPool::in_lanes(2, seat_window, blocks, 1, (Some(&lanes), 256), BLOCK)
                .expect("a ring pool");
        pool.set_rewinds(true);
        pool.bind_word(&lanes, word, 256).expect("bound");
        assert_eq!(pool.reserve(0, promise).expect("asked"), None);
        let mut origins = vec![0; 2 * count];
        let mut at = 0;
        while at < end {
            pool.admit_ring_step(0, at, word).expect("a piece");
            let rows = pool.map_and_rows(0, at + word).expect("every lane");
            assert_eq!(
                rows.iter().map(|lane| lane.region).collect::<Vec<_>>(),
                (0..count).collect::<Vec<_>>(),
                "every lane of seat 0, in lane order"
            );
            for lane in &rows {
                assert_eq!(lane.origin, origins[lane.region], "a mapping moves no head");
            }
            let marks = pool.take_marks(std::iter::once((
                0,
                tenta_pool_runtime::next_pass_first(at, word, false),
            )));
            at += word;
            pool.set_held(0, at);
            for lane in pool.commit_marks(marks).expect("committed") {
                origins[lane.region] = lane.origin;
            }
        }
        (pool, lanes, origins)
    }

    /// **A ring pool's batch is admitted as its trial on a copy admits it, over generated tables**: 3,000 pools of E2B's
    /// lanes drawn from a fixed seed (four seats of four ring windows, 60 to 660 blocks; each seat promised a drawn reach
    /// one time in three and stepped in pieces of the word to a drawn end inside two ring windows, each piece's marks
    /// committed, so rings drop their heads and the free list takes the dropped blocks back), and on each a drawn batch of
    /// one to four seats, each from where it stands (from zero, a restart, one time in six) to a drawn reach up to a ring
    /// window past it, or to its window's end. Every batch is answered by [`NvidiaSeatPool::admit_runs`] exactly as by
    /// its trial on a whole copy ([`NvidiaSeatPool::lane_batch_tried_on`]), and a batch that restarts no seat is counted on
    /// the table ([`lane_batch_counted`]), never tried. Counted admissions, counted refusals and restarts all occur. **Mutation.**
    /// Leave a mapped lane's overdraw off the other lanes' room, count a refused seat's lanes as mapped, or read the first
    /// lane's room without the seat's other lanes' promises: this fails.
    #[test]
    fn a_ring_batch_is_admitted_as_its_trial_over_generated_tables() {
        let (lanes, _, window) = e2b_lanes();
        let (seats, word) = (4, 64);
        let seat_window = 4 * window;
        let mut seed = 0x2545_f491_4f6c_dd1d_u64;
        let mut draw = |below: usize| -> usize {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % below as u64) as usize
        };
        let (mut counted_ok, mut counted_short, mut restarted) = (0usize, 0usize, 0usize);
        for table in 0..3000 {
            let blocks = 60 + draw(601);
            let mut pool =
                NvidiaSeatPool::in_lanes(seats, seat_window, blocks, 1, (Some(&lanes), 256), BLOCK)
                    .expect("a ring pool");
            pool.set_rewinds(true);
            pool.bind_word(&lanes, word, 256).expect("bound");
            for seat in 0..seats {
                if draw(3) == 0 {
                    let _ = pool.reserve(seat, 1 + draw(seat_window));
                }
                let end = draw(2 * window + 1);
                let mut at = 0;
                while at + word <= end {
                    if pool.map_and_rows(seat, at + word).is_err() {
                        break;
                    }
                    let marks = pool.take_marks(std::iter::once((
                        seat,
                        tenta_pool_runtime::next_pass_first(at, word, false),
                    )));
                    at += word;
                    pool.set_held(seat, at);
                    pool.commit_marks(marks).expect("committed");
                }
            }
            let mut runs: Vec<(usize, usize, usize)> = Vec::new();
            for _ in 0..1 + draw(4) {
                let seat = draw(seats);
                if runs.iter().any(|&(other, _, _)| other == seat) {
                    continue;
                }
                let first = if draw(6) == 0 { 0 } else { pool.held(seat) };
                // a step's reach, a whole window's one time in four
                let reach = if draw(4) == 0 {
                    seat_window
                } else {
                    (first + 1 + draw(window)).min(seat_window)
                };
                runs.push((seat, first, reach));
            }
            let answer = pool.admit_runs(&runs);
            assert_eq!(
                answer,
                pool.lane_batch_tried_on(pool.map().clone(), &runs),
                "table {table}, runs {runs:?}"
            );
            if runs
                .iter()
                .any(|&(seat, first, _)| pool.restarts(seat, first))
            {
                restarted += 1;
                continue;
            }
            match lane_batch_counted(pool.map(), &pool.pool.lanes, &runs) {
                Some(Ok(())) => counted_ok += 1,
                Some(Err(_)) => counted_short += 1,
                None => panic!("a batch of distinct seats inside the window is counted: {runs:?}"),
            }
        }
        assert!(
            counted_ok > 300 && counted_short > 300 && restarted > 100,
            "counted {counted_ok} admitted, {counted_short} refused, {restarted} restarts"
        );
    }

    /// **An image's claim is admitted as its trial, counted on the table** ([`image_claim_counted`]): pools of E2B's lanes
    /// drawn as [`a_ring_batch_is_admitted_as_its_trial_over_generated_tables`] draws them, one seat then given back and an
    /// image of a drawn end (off the block grid one time in two, up to the seat's window) asked of it; the count answers
    /// exactly what [`NvidiaSeatPool::trial_image_claim`] answers on a copy of the table, and claims mapped and refused
    /// both occur. **Mutation.** Leave a lane's overdraw off the next lane's room, or read the free blocks for a lane's
    /// room: this fails.
    #[test]
    fn an_image_claim_is_counted_as_its_trial_over_generated_tables() {
        let (lanes, _, window) = e2b_lanes();
        let (seats, word) = (4, 64);
        let seat_window = 4 * window;
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let mut draw = |below: usize| -> usize {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % below as u64) as usize
        };
        let (mut mapped, mut short) = (0usize, 0usize);
        for table in 0..3000 {
            let blocks = 60 + draw(601);
            let mut pool =
                NvidiaSeatPool::in_lanes(seats, seat_window, blocks, 1, (Some(&lanes), 256), BLOCK)
                    .expect("a ring pool");
            pool.set_rewinds(true);
            pool.bind_word(&lanes, word, 256).expect("bound");
            for seat in 0..seats {
                if draw(3) == 0 {
                    let _ = pool.reserve(seat, 1 + draw(seat_window));
                }
                let end = draw(2 * window + 1);
                let mut at = 0;
                while at + word <= end {
                    if pool.map_and_rows(seat, at + word).is_err() {
                        break;
                    }
                    let marks = pool.take_marks(std::iter::once((
                        seat,
                        tenta_pool_runtime::next_pass_first(at, word, false),
                    )));
                    at += word;
                    pool.set_held(seat, at);
                    pool.commit_marks(marks).expect("committed");
                }
            }
            let seat = draw(seats);
            pool.release(seat).expect("released");
            let end = (1 + draw(seat_window)).min(seat_window);
            let end = if draw(2) == 0 {
                end.next_multiple_of(BLOCK).min(seat_window)
            } else {
                end
            };
            let room = pool.pool.lanes.image_room(seat, end);
            let counted = image_claim_counted(pool.map(), &room)
                .expect("a claim inside the window is counted");
            assert_eq!(
                Ok(counted.err().unwrap_or(0)),
                pool.trial_image_claim(&room),
                "table {table}, seat {seat}, end {end}"
            );
            match counted {
                Ok(()) => mapped += 1,
                Err(_) => short += 1,
            }
        }
        assert!(
            mapped > 300 && short > 300,
            "counted {mapped} mapped, {short} refused"
        );
    }

    /// **A ring seat whose whole need passes the card is promised the host store for its full lanes, one within the card
    /// the card alone** (ADR-0069 amendment of 2026-12-08, NVIDIA's Gemma 4 pool): E2B's lanes over a card that holds
    /// both seats' rings and a few full-lane blocks; without a store a seat's whole window is refused, with one it is
    /// promised past the card, and what its lanes still map past the card's free blocks is what the seal's budget backs
    /// first; a short promise of the other seat stays the card's, and a promise taken back ends the choice.
    ///
    /// **Mutation.** Cut the ring pool without `promise_the_store_past_the_card`, keep `add_store`'s refusal of ring lanes,
    /// or answer no unbacked blocks: this fails.
    #[test]
    fn a_ring_seat_past_the_card_is_promised_the_store_for_its_full_lanes() {
        let (lanes, _, window) = e2b_lanes();
        let count = lanes.lanes().len();
        let seat_window = 64 * window;
        let card = 2 * count * 2 * window / BLOCK + 64;
        let pool = || {
            let mut pool =
                NvidiaSeatPool::in_lanes(2, seat_window, card, 1, (Some(&lanes), 256), BLOCK)
                    .expect("a ring pool");
            pool.set_rewinds(true);
            pool.bind_word(&lanes, 256, 256).expect("bound");
            pool
        };
        let mut alone = pool();
        assert!(
            alone.reserve(0, seat_window).expect("asked").is_some(),
            "no store: a whole window past the card is short"
        );
        let mut stored = pool();
        stored
            .add_store(
                4 * seat_window / BLOCK,
                SpillRule {
                    keep: 17,
                    quantum: 1,
                },
            )
            .expect("a ring pool takes a store");
        assert_eq!(stored.reserve(0, seat_window).expect("asked"), None);
        assert!(stored.promised_past_the_card(0));
        assert!(
            stored.past_card_unbacked(0) > 0,
            "its full lanes map past the card's free blocks"
        );
        assert_eq!(stored.reserve(1, 4 * BLOCK).expect("asked"), None);
        assert!(
            !stored.promised_past_the_card(1),
            "a short promise is the card's"
        );
        assert_eq!(stored.past_card_unbacked(1), 0);
        stored.reserve(0, 0).expect("taken back");
        assert!(
            !stored.promised_past_the_card(0),
            "a promise taken back ends the choice"
        );
    }

    /// **A pool of ring lanes maps every lane of a seat and drops each sliding head at a pass's commit**: E2B's lanes, a
    /// seat stepped in pieces of 64 through three of its windows; every mapping answers every lane's row in lane order;
    /// a commit answers exactly the rows its drops moved, each with its lane's new origin, the tile of the window behind the
    /// seat's end on every windowed lane and zero on the full one; the blocks dropped are back on the free list (each lane
    /// holds its blocks from its head), and the seat holds its reach from zero. **Mutation.** Commit no mark, drop a full
    /// lane, answer an old origin or keep the dropped blocks: this fails.
    #[test]
    fn a_ring_pool_maps_every_lane_and_its_commits_drop_the_sliding_heads() {
        let (_, _, window) = e2b_lanes();
        let end = 3 * window;
        let (pool, lanes, origins) = stepped_ring_pool(64, end);
        let count = lanes.lanes().len();
        let heads = heads_at(&lanes, end);
        assert_eq!(
            &origins[..count],
            heads
                .iter()
                .map(|head| *head as u32)
                .collect::<Vec<_>>()
                .as_slice()
        );
        assert!(
            heads.iter().any(|head| *head > 0),
            "a ring dropped: {heads:?}"
        );
        assert_eq!(
            pool.lane_rows(0)
                .expect("rows")
                .iter()
                .map(|lane| lane.origin)
                .collect::<Vec<_>>(),
            heads.iter().map(|head| *head as u32).collect::<Vec<_>>(),
            "the table's origins are the ones answered"
        );
        assert_eq!(
            pool.held_blocks(0),
            end / BLOCK,
            "the seat's reach from zero"
        );
        let held: usize = heads.iter().map(|head| end / BLOCK - head).sum();
        assert_eq!(
            pool.free_blocks(),
            pool.pool_blocks() - held,
            "every dropped block is free"
        );
        assert_eq!(pool.admitted(), 1, "a seat once, whatever its lanes");
    }

    /// **A ring seat steps only where its rings hold the window, a piece at most its word**: behind the dropped window a step
    /// is refused by name (`INVALID`) with nothing changed, at its end it is taken, a piece one row past the word is
    /// refused, and so is every step once a ring's drop failed. **Mutation.** Drop the stand check, the word's or the
    /// fault's: this fails.
    #[test]
    fn a_ring_seat_steps_only_where_its_rings_hold_the_window() {
        let (_, _, window) = e2b_lanes();
        let end = 3 * window;
        let (mut pool, _, _) = stepped_ring_pool(64, end);
        assert!(matches!(
            pool.admit_ring_step(0, BLOCK, 1),
            Err(NvidiaRefusal::InvalidCall(_))
        ));
        pool.admit_ring_step(0, end, 64).expect("at its end");
        pool.admit_ring_step(0, 0, 64).expect("from zero");
        assert!(matches!(
            pool.admit_ring_step(0, end, 65),
            Err(NvidiaRefusal::InvalidCall(_))
        ));
        pool.ring_fault_with(&std::io::Error::other("a drop the table refused"));
        assert_eq!(
            pool.admit_ring_step(1, 0, 1),
            Err(NvidiaRefusal::InvalidCall(RING_FAULT)),
            "every later step, any seat's"
        );
    }

    /// **A cut behind a ring's dropped window releases the seat whole, and its pending marks drop nothing**: a cut the seat
    /// stands at keeps its lanes; one behind the window leaves it standing at zero with no block, its promise kept and every
    /// origin back at zero; the marks taken before it commit no row. **Mutation.** Keep the lanes of a seat cut behind its
    /// window, clear its promise, or let a stale mark drop: this fails.
    #[test]
    fn a_cut_behind_a_rings_dropped_window_releases_the_seat_whole() {
        let (_, _, window) = e2b_lanes();
        let end = 3 * window;
        let (mut pool, lanes, _) = stepped_ring_pool(64, end);
        // the nearest position behind the end every ring still reads its window from
        let stands = lanes
            .lanes()
            .iter()
            .zip(heads_at(&lanes, end))
            .filter_map(|(lane, head)| lane.window.map(|window| head * BLOCK + window - 1))
            .max()
            .expect("a ring");
        assert!(stands < end);
        pool.truncate(0, stands).expect("where it stands");
        assert_eq!(
            (pool.held(0), pool.held_blocks(0)),
            (stands, stands.div_ceil(BLOCK)),
            "kept"
        );
        pool.truncate(0, stands - 1).expect("one behind it");
        assert_eq!(
            (pool.held(0), pool.held_blocks(0)),
            (0, 0),
            "released whole"
        );
        // a pool stepped again to its end, with marks pending
        let (mut pool, _, _) = stepped_ring_pool(64, end);
        let marks = pool.take_marks(std::iter::once((0, end)));
        pool.truncate(0, BLOCK).expect("behind the window");
        assert_eq!(
            (pool.held(0), pool.held_blocks(0)),
            (0, 0),
            "released whole"
        );
        assert_eq!(pool.free_blocks(), pool.pool_blocks());
        assert_eq!(pool.admitted(), 1, "its promise kept");
        assert!(
            pool.lane_rows(0)
                .expect("rows")
                .iter()
                .all(|lane| lane.origin == 0),
            "every head back at zero"
        );
        assert!(
            pool.commit_marks(marks).expect("stale").is_empty(),
            "a stale mark drops nothing"
        );
        pool.admit_ring_step(0, 0, 64).expect("from zero");
        pool.map_and_rows(0, 64).expect("mapped again");
    }

    /// **A failed pass commits nothing; a pass that ran commits its own marks**: a pass's marks taken and never committed (the
    /// pass failed, its seat starting again at zero) leave every head where it stood, and are stale once the seat starts
    /// again; the next pass's marks drop the rings. **Mutation.** Commit a failed pass's marks, or keep marks across a
    /// restart: this fails.
    #[test]
    fn a_failed_pass_commits_nothing() {
        let (_, _, window) = e2b_lanes();
        let end = 3 * window;
        let (mut pool, lanes, origins) = stepped_ring_pool(64, end);
        let count = lanes.lanes().len();
        let failed = pool.take_marks(std::iter::once((0, end + 64)));
        // the pass failed: nothing committed, the seat recorded as holding nothing, its next step from zero
        pool.set_held(0, 0);
        assert_eq!(
            pool.lane_rows(0)
                .expect("rows")
                .iter()
                .map(|lane| lane.origin)
                .collect::<Vec<_>>(),
            origins[..count].to_vec(),
            "no head moved"
        );
        pool.restart_rings(0).expect("from zero");
        assert!(pool.commit_marks(failed).expect("stale").is_empty());
        assert_eq!(pool.free_blocks(), pool.pool_blocks());
    }

    /// **A seat with a ring runs at most `RING_CHAIN` chained passes before its chain drains** (decision 4): the next is
    /// refused, another seat's is not; rounds completed before the chain drains commit nothing; once it drains every
    /// round's marks are answered, and their commit starts the count again. A pool of one lane never refuses a chain.
    /// **Mutation.** Count no chained pass, answer marks before the chain drains, or keep the count after a commit: this
    /// fails.
    #[test]
    fn a_ring_seats_chain_is_refused_after_ring_chain_passes_until_it_drains() {
        let (_, _, window) = e2b_lanes();
        let end = 3 * window;
        let (mut pool, _, _) = stepped_ring_pool(64, end);
        for pass in 0..tenta_pool_runtime::RING_CHAIN {
            assert!(!pool.chain_refused(std::iter::once(0)), "pass {pass}");
            let marks = pool.take_marks(std::iter::once((0, end + pass)));
            pool.chain_submitted(marks, std::iter::once(0));
            pool.set_held(0, end + pass + 1);
        }
        assert!(pool.chain_refused(std::iter::once(0)));
        assert!(
            !pool.chain_refused(std::iter::once(1)),
            "another seat's chain"
        );
        for _ in 1..tenta_pool_runtime::RING_CHAIN {
            assert!(pool.chain_completed(true, false).is_empty(), "not drained");
        }
        let marks = pool.chain_completed(true, true);
        assert_eq!(
            marks.len(),
            tenta_pool_runtime::RING_CHAIN,
            "a mark a round"
        );
        pool.commit_marks(marks).expect("committed");
        assert!(
            !pool.chain_refused(std::iter::once(0)),
            "the count starts again"
        );

        let mut plain = NvidiaSeatPool::new(1, 64, 4, 1024).expect("a pool");
        for _ in 0..2 * tenta_pool_runtime::RING_CHAIN {
            let marks = plain.take_marks(std::iter::once((0, 0)));
            assert!(marks.is_empty(), "one lane takes no mark");
            plain.chain_submitted(marks, std::iter::once(0));
        }
        assert!(!plain.chain_refused(std::iter::once(0)));
    }

    /// **A seat's chain count goes with its request** (decision 4's `C`): `RING_CHAIN` chained passes that failed before
    /// the chain drained commit nothing, so the count stood and the seat's next request was refused a chain until a plain
    /// step committed; a restart at zero and a release forget it, another seat's count stands. **Mutation.** Forget no
    /// count in `restart_rings` or in `release`, or forget every seat's: this fails.
    #[test]
    fn a_restarted_or_released_ring_seat_forgets_its_chain() {
        let (_, _, window) = e2b_lanes();
        let end = 3 * window;
        let (mut pool, _, _) = stepped_ring_pool(64, end);
        let chain = |pool: &mut NvidiaSeatPool| {
            for _ in 0..tenta_pool_runtime::RING_CHAIN {
                pool.chain_submitted(Vec::new(), [0, 1].into_iter());
            }
            // every round failed: the chain drains with nothing to commit
            for round in 1..=tenta_pool_runtime::RING_CHAIN {
                let drained = round == tenta_pool_runtime::RING_CHAIN;
                assert!(pool.chain_completed(false, drained).is_empty());
            }
        };
        chain(&mut pool);
        assert!(pool.chain_refused(std::iter::once(0)), "the count stood");
        pool.set_held(0, 0);
        pool.restart_rings(0).expect("from zero");
        assert!(!pool.chain_refused(std::iter::once(0)), "restarted");
        assert!(
            pool.chain_refused(std::iter::once(1)),
            "seat 1's count stands"
        );
        chain(&mut pool);
        assert!(pool.chain_refused(std::iter::once(0)));
        pool.release(0).expect("released");
        assert!(!pool.chain_refused(std::iter::once(0)), "released");
        assert!(pool.chain_refused(std::iter::once(1)));
        pool.release(1).expect("released");
        assert!(!pool.chain_refused([0, 1].into_iter()));
    }

    /// **The spill order's recency and pin are a seat's every lane region** (ABI 53; road (3b), decision 9): the shared
    /// pool keeps them a region, so a seat of E2B's three lanes stamped or pinned as one region marked another seat's lane.
    /// Stamping seat 1 stamps its three regions and no other; pinning seat 2 pins its three and no other; its release lifts
    /// them. A pool of one lane stamps and pins the seat's own region, as before. **Mutation.** Stamp or pin `seat` as a
    /// region: this fails.
    #[test]
    fn a_ring_seat_is_stamped_and_pinned_over_every_lane() {
        let (lanes, _, window) = e2b_lanes();
        let count = lanes.lanes().len();
        let mut pool = NvidiaSeatPool::in_lanes(
            3,
            2 * window,
            3 * count * 2 * window / BLOCK,
            1,
            (Some(&lanes), 256),
            BLOCK,
        )
        .expect("a ring pool");
        let regions = |seat: usize| (seat * count..(seat + 1) * count).collect::<Vec<_>>();
        assert_eq!(
            pool.pool
                .lanes
                .lane_regions(1)
                .into_iter()
                .map(|(region, _)| region)
                .collect::<Vec<_>>(),
            regions(1)
        );
        pool.stamp(1);
        let stamped: Vec<usize> = (0..3 * count)
            .filter(|&region| pool.pool.kv_use.last_mapped[region] > 0)
            .collect();
        assert_eq!(stamped, regions(1), "seat 1's lanes and no other seat's");
        pool.pin(2, true).expect("pinned");
        let pinned: Vec<usize> = (0..3 * count)
            .filter(|&region| pool.pool.kv_use.is_pinned(region))
            .collect();
        assert_eq!(pinned, regions(2), "seat 2's lanes and no other seat's");
        pool.release(2).expect("released");
        assert!((0..3 * count).all(|region| !pool.pool.kv_use.is_pinned(region)));

        let mut plain = NvidiaSeatPool::new(3, 64, 12, 1024).expect("a pool");
        plain.stamp(1);
        plain.pin(2, true).expect("pinned");
        assert_eq!(plain.pool.kv_use.last_mapped, vec![0, 1, 0]);
        assert_eq!(plain.pool.kv_use.pinned, vec![false, false, true]);
    }

    /// **The word a ring pool is bound for lies from a chain's rows to the widest pass**, refused by name otherwise
    /// (`NOT_COMPUTED`, the load's refusal); it is bound before anything is promised (`INVALID` after). One lane takes any
    /// word. **Mutation.** Bind a ring pool to a word below `RING_CHAIN` or past the widest pass, or rebind a pool in use:
    /// this fails.
    #[test]
    fn a_ring_pools_word_lies_between_a_chain_and_the_widest_pass() {
        let (lanes, _, window) = e2b_lanes();
        let count = lanes.lanes().len();
        assert!(matches!(
            NvidiaSeatPool::in_lanes(
                1,
                window,
                count * window / BLOCK,
                1,
                (Some(&lanes), 8),
                BLOCK
            ),
            Err(NvidiaRefusal::NotComputed(_))
        ));
        let mut pool = NvidiaSeatPool::in_lanes(
            1,
            2 * window,
            2 * count * window / BLOCK,
            1,
            (Some(&lanes), 256),
            BLOCK,
        )
        .expect("a ring pool");
        for word in [tenta_pool_runtime::RING_CHAIN - 1, 257] {
            assert!(
                matches!(pool.bind_word(&lanes, word, 256), Err(NvidiaRefusal::NotComputed(why)) if why.contains("decision 4")),
                "{word} rows"
            );
        }
        pool.bind_word(&lanes, tenta_pool_runtime::RING_CHAIN, 256)
            .expect("a chain's rows");
        pool.bind_word(&lanes, 256, 256).expect("the widest pass");
        pool.set_rewinds(true);
        pool.map_and_rows(0, 16).expect("a block");
        assert!(matches!(
            pool.bind_word(&lanes, 64, 256),
            Err(NvidiaRefusal::InvalidCall(_))
        ));
        let mut plain = NvidiaSeatPool::new(1, 64, 4, 1024).expect("a pool");
        plain
            .bind_word(&lanes, 8, 256)
            .expect("one lane holds no ring");
        plain
            .admit_ring_step(0, 0, 4096)
            .expect("one lane takes any piece");
    }

    /// **A pool of one lane is the pool it was**: built from no lanes or from one, every mapping answers the seat's own row
    /// at origin zero as [`NvidiaSeatPool::map_and_row`] does, a cut answers no lane rows, a pass takes no mark and a
    /// commit of none moves nothing (the rest of this module's tests are the proof of its figures). **Mutation.** Lay a
    /// pool of one lane out by lanes, or answer a row of another region: this fails.
    #[test]
    fn one_lane_is_the_pool_it_was() {
        let one = tenta_pool_runtime::KvRows::of(
            &tenta_execution_artifact::gemma4_text_shapes().expect("the closed shapes")[0].0,
        )
        .expect("the rows")
        .one_lane();
        for kv in [None, Some(&one)] {
            let mut pool =
                NvidiaSeatPool::in_lanes(2, 60, 5, 1024, (kv, 256), BLOCK).expect("a pool");
            let mut twin = NvidiaSeatPool::new(2, 60, 5, 1024).expect("a pool");
            assert_eq!(pool.lanes(), 1);
            let rows = pool.map_and_rows(1, 20).expect("two blocks");
            assert_eq!(
                rows,
                vec![LaneRow {
                    region: 1,
                    row: twin.map_and_row(1, 20).expect("two blocks"),
                    origin: 0,
                }]
            );
            assert!(pool.lane_rows(1).expect("rows").is_empty());
            let marks = pool.take_marks(std::iter::once((1, 20)));
            assert!(marks.is_empty());
            assert!(pool.commit_marks(marks).expect("nothing").is_empty());
            assert_eq!(
                (pool.held_blocks(1), pool.free_blocks(), pool.admitted()),
                (twin.held_blocks(1), twin.free_blocks(), twin.admitted())
            );
        }
    }

    /// **A handle of a seat of ring lanes holds every lane from the head its end begins it at, and adopts only there**
    /// (ADR-0069 amendment of 2026-12-05, decision 7): E2B's lanes, seat 0 stepped through three windows; its handle at
    /// its end holds exactly the blocks an image of that end reads, in the image's order, and takes no free block; seat 1
    /// adopts it standing at that end, every lane's row from the handle's part with the lane's head as its origin, no
    /// block its own; a list of another end's count is refused with seat 1 left empty; a share behind the seat's end,
    /// past a window a ring dropped, is refused with no reference taken, so dropping the handle and releasing both seats
    /// gives the whole pool back. **Mutation.** Share a ring from zero, adopt with zero origins, slice the handle by
    /// `positions / 16`, or keep a reference of a refused share: this fails.
    #[test]
    fn a_ring_handle_shares_every_lane_from_its_head_and_adopts_only_at_its_end() {
        let (_, _, window) = e2b_lanes();
        let end = 3 * window;
        let (mut pool, lanes, _) = stepped_ring_pool(64, end);
        let count = lanes.lanes().len();
        let heads = heads_at(&lanes, end);
        let all = pool.pool_blocks();
        let free = pool.free_blocks();
        let handle = pool
            .share(0, end / BLOCK)
            .expect("a handle at the seat's end");
        assert_eq!(Some(handle.len()), pool.image_block_count(end));
        assert!(
            handle.len() < count * end / BLOCK,
            "the rings' blocks below their heads are not the handle's"
        );
        assert_eq!(
            handle,
            pool.image_blocks(0, end).expect("the seat's image"),
            "the handle is the image's blocks, in its order"
        );
        assert_eq!(pool.free_blocks(), free, "a share takes references only");

        let rows = pool.adopt(1, end, &handle).expect("adopted at its end");
        assert_eq!(
            rows.iter().map(|lane| lane.region).collect::<Vec<_>>(),
            (count..2 * count).collect::<Vec<_>>(),
            "every lane of seat 1, in lane order"
        );
        assert_eq!(
            rows.iter()
                .map(|lane| lane.origin as usize)
                .collect::<Vec<_>>(),
            heads,
            "each lane's head is its origin"
        );
        assert_eq!(rows, pool.lane_rows(1).expect("rows"));
        assert_eq!((pool.held(1), pool.held_blocks(1)), (end, end / BLOCK));
        assert_eq!(
            pool.image_blocks(1, end).expect("the adopted image"),
            handle
        );
        assert_eq!(
            pool.free_blocks(),
            free,
            "an adoption maps the handle's blocks"
        );
        assert_eq!(
            pool.seat_sole_held(1),
            Ok(0),
            "every block of seat 1 is shared"
        );

        pool.release(1).expect("released");
        assert!(
            pool.adopt(1, end - BLOCK, &handle).is_err(),
            "another end's count"
        );
        assert_eq!(pool.held_blocks(1), 0);
        assert!(
            pool.lane_rows(1)
                .expect("rows")
                .iter()
                .all(|lane| lane.origin == 0),
            "a refused adoption leaves no head"
        );

        let behind = pool.share(0, (end - window) / BLOCK);
        assert!(behind.is_err(), "a ring dropped the window behind that end");
        assert_eq!(
            pool.unshare(&handle),
            Ok(0),
            "seat 0 still holds every block"
        );
        pool.release(0).expect("released");
        assert_eq!(pool.free_blocks(), all, "no reference outlived its holder");
    }

    /// **An image of a seat of ring lanes may end inside a block, and its claim takes every lane from its head**
    /// (ADR-0013 amendment of 2026-12-05, ring images): seat 0 stepped through three windows and cut one position back,
    /// off the block grid; its image reads every lane from the head that end begins it at through the block the end lies
    /// in, the count `image_block_count` names; a claim of it into the empty seat 1 lacks nothing, maps exactly that many
    /// free blocks and answers every lane's row with its head as its origin; a second claim into the seat is refused with
    /// nothing mapped. A pool of one lane names no image off its grid. **Mutation.** Read a ring from zero, refuse an end
    /// off the grid, or claim from heads at zero: this fails.
    #[test]
    fn a_ring_image_off_the_block_grid_claims_every_lane_from_its_head() {
        let (_, _, window) = e2b_lanes();
        let (mut pool, lanes, _) = stepped_ring_pool(64, 3 * window);
        let end = 3 * window - 1;
        pool.truncate(0, end).expect("a cut the seat stands at");
        assert_eq!(pool.held(0), end);
        let heads = heads_at(&lanes, end);
        let image = pool.image_blocks(0, end).expect("the seat's image");
        let blocks = end.div_ceil(BLOCK);
        assert_eq!(
            image.len(),
            heads.iter().map(|head| blocks - head).sum::<usize>()
        );
        assert_eq!(pool.image_block_count(end), Some(image.len()));

        let free = pool.free_blocks();
        assert_eq!(pool.image_blocks_short(1, end), Ok(0));
        let (rows, claimed) = pool.claim_image(1, end).expect("claimed");
        assert_eq!(claimed.len(), image.len());
        assert_eq!(free - pool.free_blocks(), image.len());
        assert!(claimed.iter().all(|block| !image.contains(block)));
        assert_eq!(
            rows.iter()
                .map(|lane| lane.origin as usize)
                .collect::<Vec<_>>(),
            heads
        );
        assert_eq!(
            pool.image_blocks(1, end).expect("the claimed image"),
            claimed
        );
        let free = pool.free_blocks();
        assert!(
            pool.claim_image(1, end).is_err(),
            "the seat holds the image"
        );
        assert_eq!(pool.free_blocks(), free);

        let one = NvidiaSeatPool::new(2, 64, 8, 1024).expect("a pool of one lane");
        assert_eq!(one.image_block_count(2 * BLOCK), Some(2));
        assert_eq!(one.image_block_count(2 * BLOCK - 1), None);
    }

    /// **A step that starts a seat of ring lanes again from zero is admitted from its heads at zero** (ADR-0069 amendment
    /// of 2026-12-05, decision 6): seat 0 stepped through three windows on a pool of exactly its promise, its handle held
    /// at its end, so its restart gives no block back and its lanes from zero need fresh ones the pool lacks; the
    /// admission of a run from zero (a prompt's and a decode step's at position zero) refuses it as short of blocks, with
    /// nothing changed, where the seat's reach alone would grow by nothing; with the handle dropped the same run is admitted
    /// and its restart maps. **Mutation.** Count a restart's growth from where the seat stands: this fails.
    #[test]
    fn a_restart_of_a_ring_seat_is_admitted_from_its_heads_at_zero() {
        let (lanes, _, window) = e2b_lanes();
        let end = 3 * window;
        let word = 64;
        let asked = lanes.request_blocks(end, word, BLOCK);
        let (mut pool, _, _) =
            stepped_ring_pool_of(word, end, end, asked.may_go_below + asked.card_only);
        let count = lanes.lanes().len();
        let handle = pool
            .share(0, end / BLOCK)
            .expect("a handle at the seat's end");
        assert!(
            pool.free_blocks() < count * word / BLOCK,
            "the pool cannot map a restart beside the handle"
        );
        let (free, rows) = (pool.free_blocks(), pool.lane_rows(0).expect("rows"));
        assert!(matches!(
            pool.admit_runs(&[(0, 0, word)]),
            Err(NvidiaRefusal::PoolBlocksShort { .. })
        ));
        assert!(matches!(
            pool.admit_batch(&[(0, 1)]),
            Err(NvidiaRefusal::PoolBlocksShort { .. })
        ));
        assert_eq!(
            (
                pool.free_blocks(),
                pool.held(0),
                pool.lane_rows(0).expect("rows")
            ),
            (free, end, rows),
            "a refusal changes nothing"
        );
        assert_eq!(
            pool.admit_runs(&[(0, end, end)]),
            Ok(()),
            "no growth past its end"
        );

        pool.unshare(&handle).expect("dropped");
        assert_eq!(pool.admit_runs(&[(0, 0, word)]), Ok(()));
        pool.restart_rings(0).expect("restarted");
        let rows = pool.map_and_rows(0, word).expect("the restart maps");
        assert!(rows.iter().all(|lane| lane.origin == 0));
    }

    /// **One lane shares, images and restarts as it did**: on a pool of one lane a handle is the seat's first blocks, an
    /// adoption maps them as one row at origin zero, an image's blocks are the seat's first through its end and its claim
    /// the row a mapping answers, and a run from zero is admitted as the batch of its reach.
    #[test]
    fn one_lane_shares_images_and_restarts_as_it_did() {
        let mut pool = NvidiaSeatPool::new(3, 64, 12, 1024).expect("a pool");
        pool.set_rewinds(true);
        let row = pool.map_and_row(0, 40).expect("three blocks");
        pool.set_held(0, 40);
        assert_eq!(pool.image_blocks(0, 40).expect("blocks"), row[..3].to_vec());
        let handle = pool.share(0, 2).expect("two blocks");
        assert_eq!(handle, row[..2].to_vec());
        let adopted = pool.adopt(1, 32, &handle).expect("adopted");
        assert_eq!(
            adopted,
            vec![LaneRow {
                region: 1,
                row: pool.table_row(1).expect("row"),
                origin: 0,
            }]
        );
        assert_eq!(pool.held(1), 32);
        let (rows, blocks) = pool.claim_image(2, 20).expect("claimed");
        assert_eq!(rows.len(), 1);
        assert_eq!((rows[0].region, rows[0].origin), (2, 0));
        assert_eq!(blocks, rows[0].row[..2].to_vec());
        assert_eq!(pool.image_blocks_short(2, 20), Ok(0));
        assert_eq!(
            pool.admit_runs(&[(0, 0, 40)]),
            pool.admit_batch(&[(0, 40)]),
            "one lane's runs are its reaches"
        );
    }

    /// **The ledger holds to the ABI's own admission**, and its cache is the pool's.
    #[test]
    fn the_ledger_is_admitted() {
        let shape = small_shape();
        let limits = EngineLimits {
            seats: 2,
            pool_blocks: 8,
            max_blocks: 4,
            max_rows: 16,
            verify_lanes: 2,
            state_pages: 0,
            attention_accumulate: None,
        };
        let pool = NvidiaSeatPool::for_engine(&shape, &limits).expect("a pool");
        let ledger = placement_ledger(&shape, &limits, 1 << 20, 10 << 30, 9 << 30).expect("ledger");
        ledger.admit(0).expect("an admissible ledger");
        assert_eq!(ledger.cache, pool.cache_bytes());
        // One attention layer, 2 heads of 8, 16 positions, keys and values, 2 bytes a value.
        assert_eq!(pool.cache_bytes(), 8 * 2 * (2 * 16 * 8) * 2);
        assert_eq!(ledger.working, shape.working_bytes(&limits));
    }
}
