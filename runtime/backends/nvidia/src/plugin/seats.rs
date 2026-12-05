// =============================================================================
// File: seats.rs
// Description: The seats of one NVIDIA workspace over the engine's one shared paged key/value pool
//              (ABI groups 15 and 16): the neutral block table that maps each seat's blocks, what
//              each seat holds, its promises and shortfalls, and the figures the capacity, report
//              and ledger words answer.
// Example: let mut pool = NvidiaSeatPool::for_engine(&shape, &limits)?;
//          let row = pool.map_and_row(seat, positions)?; engine.set_table_row(seat, &row)?;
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
    /// **Whether the pool's spills are the shared room road's** (`SeatPool::card_room_for` over one card's device, ADR-0069
    /// N1; [`Self::spill_on_the_card`]): its admissions try no spill and its steps never spill through
    /// [`Self::map_spilling`]. `false` for a tensor group's ranks, which spill on their own road until the group map.
    card_spills: bool,
    /// **The seats whose rows a compaction renamed and could not write to the engine** ([`Self::poison`]): every word
    /// naming one is refused by name until it is released, since its row and the table name different blocks.
    poisoned: Vec<bool>,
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

    /// The pool's one card's whole table (the disk tier's deep slots are added behind its store's).
    pub(crate) fn table_mut(&mut self) -> &mut BlockTable {
        self.map_mut()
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
        if seats == 0 || pool_blocks == 0 {
            return Err(NvidiaRefusal::Empty);
        }
        let window = window
            .div_ceil(BLOCK)
            .max(1)
            .checked_mul(BLOCK)
            .ok_or(NvidiaRefusal::TooLarge)?;
        // One element a position: the table is asked for blocks and rows, never for element
        // offsets, which are the engine's (its pool is addressed by block id).
        let geometry = CacheGeometry::new(window, seats, 1, BLOCK).map_err(refused)?;
        let map = BlockTable::pooled(geometry, pool_blocks).map_err(refused)?;
        Ok(Self {
            pool: SeatPool::cut(KvTable::Whole(map), None, seats, None, &[]),
            held: vec![0; seats],
            window,
            occupancy: vec![u64::MAX; seats],
            block_bytes,
            rewinds: false,
            promised: vec![0; seats],
            store: None,
            card_spills: false,
            poisoned: vec![false; seats],
        })
    }

    /// **Gives the pool a host store of `slots` slots** (plan role `kv-host-store`): a seat that needs a block while the
    /// card's free blocks are spent spills blocks into it in the one spill order (the shared room road on one card, the
    /// ranks' [`Self::map_spilling`] on a tensor group), and a promise counts its slots. Set once, before the pool is backed
    /// in extents (a seal adds the store first, then puts the pool under its budget).
    ///
    /// # Errors
    /// [`NvidiaRefusal::TooLarge`] for a second store, no slot, a rule of no block, ids past the table's, or a pool already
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

    /// Whether the pool's store is the disk tier itself (one depth).
    pub(crate) fn store_is_the_tier(&self) -> bool {
        self.map().store_is_the_tier()
    }

    /// **The seat the tier's slots are promised to now** (decision 9, `BlockTable::tiered_region`): the one live request
    /// whose own need passes the card, set by its promise and cleared when that promise ends; `None` on a pool whose store
    /// is not the tier.
    pub(crate) fn tiered_seat(&self) -> Option<usize> {
        self.map()
            .tiered_region()
            .filter(|_| self.map().store_is_the_tier())
    }

    /// The host store's spill rule, `None` without a store.
    pub(crate) const fn spill_rule(&self) -> Option<SpillRule> {
        self.store
    }

    /// The blocks a seat that spills keeps on the card (the blocks its widest step writes and one more), zero without a
    /// store.
    pub(crate) fn spill_keep(&self) -> usize {
        self.store.map_or(0, |rule| rule.keep)
    }

    /// Stamps `seat` as mapped for a step now (the spill order's recency, least recently mapped first).
    pub(crate) fn stamp(&mut self, seat: usize) {
        self.pool.kv_use.stamp(seat);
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
        let mut pool = SeatPool::cut(
            self.pool.table.clone(),
            Some(extents),
            self.seats(),
            account_cap,
            arenas,
        );
        pool.table
            .limit_blocks(extents.limit(extents.backed))
            .map_err(refused)?;
        pool.kv_use = std::mem::take(&mut self.pool.kv_use);
        pool.granted = std::mem::take(&mut self.pool.granted);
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
        Self::for_engine_in(shape, limits, false)
    }

    /// [`Self::for_engine`] for a pool of E4M3 rows (`kv_e4m3`) or half precision.
    pub(crate) fn for_engine_in(
        shape: &EngineShape,
        limits: &EngineLimits,
        kv_e4m3: bool,
    ) -> NvidiaResult<Self> {
        let window = limits
            .max_blocks
            .checked_mul(BLOCK)
            .ok_or(NvidiaRefusal::TooLarge)?;
        Self::new(
            limits.seats,
            window,
            limits.pool_blocks,
            pool_block_bytes_in(shape, kv_e4m3)?,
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
        self.map().promised_regions()
    }

    /// The blocks `seat` was promised ([`Self::reserve`]), zero for none.
    pub(crate) fn promised_blocks(&self, seat: usize) -> usize {
        self.promised.get(seat).copied().unwrap_or(0)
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
            * BLOCK
    }

    /// **The blocks promised and not yet held**, over every seat: what the pool may still map for the promises it made.
    pub(crate) fn promised_unheld(&self) -> usize {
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
        let blocks = positions.div_ceil(BLOCK).min(self.window / BLOCK);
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
        match self.map_mut().reserve(seat, positions) {
            Ok(()) => {
                self.promised[seat] = blocks;
                // the shared pool reads a live seat by its granted promise (the spill order's classes)
                if let Some(granted) = self.pool.granted.get_mut(seat) {
                    *granted = positions;
                }
                Ok(None)
            }
            Err(CapacityRefusal::PoolExhausted { wanted, free }) => Ok(Some((wanted, free))),
            Err(refusal) => Err(refused(refusal)),
        }
    }

    /// **The card blocks no spill can move**: every seat's frozen blocks (counted for each seat that holds them) and the
    /// blocks only prefix handles hold.
    fn unspillable(&self) -> usize {
        let frozen: usize = (0..self.seats())
            .map(|seat| self.map().frozen_positions(seat).unwrap_or(0) / BLOCK)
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
        self.pool.kv_use.stamp(seat);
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
        self.pool.kv_use.pin(seat, pinned);
        Ok(())
    }

    /// **Admits every seat's block demand together**, `(seat, positions it will reach)`, without
    /// changing the map: a step inside blocks already held needs no trial; growth is tried on a copy
    /// with the table's exact promise accounting. A tensor group's ranks try their spills on the copy too
    /// ([`spill_for`], their own road); a pool whose spills are the shared room road's ([`Self::card_spills`]) tries none,
    /// since the room road makes room before its mapping, never inside a trial.
    ///
    /// **One growing seat that no spill is tried for is counted on the table itself** ([`one_growth`]): the trial's
    /// answer, with no copy of a table that holds every seat's whole window (8 MB at 128 seats of 262,144 positions,
    /// copied and dropped at every prompt chunk).
    pub(crate) fn admit_batch(&self, reaches: &[(usize, usize)]) -> NvidiaResult<()> {
        let mut growing = Vec::new();
        for &(seat, positions) in reaches {
            self.admit(seat)?;
            if positions > self.window {
                return Err(NvidiaRefusal::TooLarge);
            }
            if positions.div_ceil(BLOCK) > self.map().held(seat).map_err(refused)? {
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

    /// **[`Self::admit_batch`]'s trial of a batch that grows**: every seat's spill trial and mapping in turn, on a copy of
    /// the table.
    fn trial_batch(&self, reaches: &[(usize, usize)]) -> NvidiaResult<()> {
        let mut trial = self.map().clone();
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
            growth += positions
                .div_ceil(BLOCK)
                .saturating_sub(self.map().held(seat).map_err(refused)?);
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
        let order = self.spill_classes(seat, self.held(seat) / BLOCK)?;
        spill_for(trial, self.store, &order, seat, positions).map(drop)
    }

    /// **Whether a batch reaching `reaches` grows its seats past the card's free blocks** (the count
    /// [`Self::batch_streams`] makes first, no trial): the batch that would spill or be refused.
    pub(crate) fn batch_outgrows_free(&self, reaches: &[(usize, usize)]) -> NvidiaResult<bool> {
        Ok(self.batch_growth(reaches)? > self.map().free_blocks())
    }

    /// **Whether a batch reaching `reaches` would leave a block in the host store** (a trial on a copy of the table, as
    /// [`Self::admit_batch`] makes, nothing changed): a seat holding a store slot already, or one the batch's growth
    /// spills into it.
    pub(crate) fn batch_streams(&self, reaches: &[(usize, usize)]) -> NvidiaResult<bool> {
        if self.store.is_none() {
            return Ok(false);
        }
        if self.store_extent() > 0 {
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
        let mut trial = self.map().clone();
        for &(seat, positions) in reaches {
            self.trial_spill(&mut trial, seat, positions)?;
            trial.map_through(seat, positions).map_err(refused)?;
        }
        Ok(trial.store_extent() > 0)
    }

    /// **Maps `seat`'s blocks through `positions` and answers its row**: the pool block id of each
    /// block of the window, in order, for `Engine::set_table_row`. Entries past the mapped prefix
    /// repeat its last block (or are the table's unmapped mark before any); the engine reads none
    /// past the positions it steps. Refused, with nothing mapped, when the pool cannot hold them.
    pub(crate) fn map_and_row(&mut self, seat: usize, positions: usize) -> NvidiaResult<Vec<u32>> {
        self.admit(seat)?;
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

    /// The first `count` pool block ids `seat` maps, in position order.
    pub(crate) fn blocks_of(&self, seat: usize, count: usize) -> NvidiaResult<Vec<u32>> {
        self.admit(seat)?;
        let row = self.row_of(seat)?;
        row.get(..count)
            .map(<[u32]>::to_vec)
            .ok_or(NvidiaRefusal::InvalidCall(
                "a seat is asked for more blocks than its row holds",
            ))
    }

    /// Blocks of one window.
    pub(crate) const fn window_blocks(&self) -> usize {
        self.window / BLOCK
    }

    /// What one pool block costs over every attention layer.
    pub(crate) const fn block_bytes(&self) -> u64 {
        self.block_bytes
    }

    /// `seat`'s whole row, as the engine's table holds it ([`Self::row_of`]).
    pub(crate) fn table_row(&self, seat: usize) -> NvidiaResult<Vec<u32>> {
        self.row_of(seat)
    }

    /// `seat`'s row for `Engine::set_table_row`: one pool block id per block of the window, every entry past the table's
    /// slack repeating it (`pool_device::engine_row`).
    fn row_of(&self, seat: usize) -> NvidiaResult<Vec<u32>> {
        let bytes = self.map().row_le_bytes(seat).map_err(refused)?;
        Ok(crate::engine::pool_device::engine_row(
            &bytes,
            self.window / BLOCK,
        ))
    }

    /// **Takes a prefix handle's reference on `seat`'s first `blocks` blocks** (group 28 `publish_prefix`): the blocks
    /// become frozen in the seat and are answered, in order, for the handle to hold until [`Self::unshare`].
    pub(crate) fn share(&mut self, seat: usize, blocks: usize) -> NvidiaResult<Vec<u32>> {
        self.admit(seat)?;
        // **A prefix holding a block of the host store is not published here** (the table shares store slots since
        // AMD's 2026-11-17 slice; this backend's exports and attaches read card blocks): refused by name, as the table
        // refused it before, with nothing changed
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
        self.map_mut().share(seat, blocks).map_err(refused)
    }

    /// **Maps a handle's blocks as the beginning of the empty `seat`** (group 28 `attach_prefix`): the seat stands at
    /// those blocks' positions, all frozen, and the row for the engine is answered.
    pub(crate) fn adopt(&mut self, seat: usize, physical: &[u32]) -> NvidiaResult<Vec<u32>> {
        self.admit(seat)?;
        if self.held(seat) != 0 || self.map().held(seat).map_err(refused)? != 0 {
            return Err(NvidiaRefusal::InvalidCall(
                "a prefix is attached to a seat that holds nothing",
            ));
        }
        let row = self.map_mut().adopt(seat, physical).map_err(refused)?;
        if row.region() != seat {
            return Err(NvidiaRefusal::InvalidCall(
                "a mapping answered for another seat",
            ));
        }
        self.set_held(seat, physical.len() * BLOCK);
        self.row_of(seat)
    }

    /// **Gives a handle's references back** (group 28 `drop_prefix`) and answers the blocks that went to the free list.
    pub(crate) fn unshare(&mut self, physical: &[u32]) -> NvidiaResult<usize> {
        self.map_mut().unshare(physical).map_err(refused)
    }

    /// How many of `physical` only one holder has on the card: what giving that holder back would free (a store slot
    /// frees no card block and is not counted, as before the table counted a slot's holders).
    pub(crate) fn sole_held(&self, physical: &[u32]) -> usize {
        physical
            .iter()
            .filter(|block| !self.map().is_store(**block) && self.map().holders(**block) == 1)
            .count()
    }

    /// How many of `seat`'s blocks only the seat holds: what cutting it to nothing would free.
    pub(crate) fn seat_sole_held(&self, seat: usize) -> NvidiaResult<usize> {
        self.admit(seat)?;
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
        let returned = self.map_mut().truncate(seat, positions).map_err(refused)?;
        self.set_held(seat, held.min(positions));
        Ok(returned)
    }

    /// **Cuts `seat` back to `positions` after a verified run** (group 22 `commit_verified`): the engine replays the
    /// recurrent state to exactly there, so unlike [`Self::truncate`] a cut inside what the seat holds is exact. The
    /// blocks above the one `positions` ends in go back to the pool.
    pub(crate) fn cut_to(&mut self, seat: usize, positions: usize) -> NvidiaResult<usize> {
        self.admit(seat)?;
        let returned = self.map_mut().truncate(seat, positions).map_err(refused)?;
        self.set_held(seat, positions);
        Ok(returned)
    }

    /// **Gives `seat` back whole**: every block it holds and every block it was promised; it holds
    /// no position and has run no step for whoever takes it next. The caller zeroes the engine's
    /// state of the seat (`Engine::reset_slot`).
    pub(crate) fn release(&mut self, seat: usize) -> NvidiaResult<()> {
        // a poisoned seat's way out: its blocks go back with it
        if let Some(poisoned) = self.poisoned.get_mut(seat) {
            *poisoned = false;
        }
        self.admit(seat)?;
        self.map_mut().truncate(seat, 0).map_err(refused)?;
        self.map_mut().reserve(seat, 0).map_err(refused)?;
        self.promised[seat] = 0;
        if let Some(granted) = self.pool.granted.get_mut(seat) {
            *granted = 0;
        }
        self.set_held(seat, 0);
        if let Some(slot) = self.occupancy.get_mut(seat) {
            *slot = u64::MAX;
        }
        self.pool.kv_use.pin(seat, false);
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

    /// Blocks `seat` holds now.
    pub(crate) fn held_blocks(&self, seat: usize) -> usize {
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
    /// the sum.
    pub(crate) fn capacity_blocks(&self) -> usize {
        self.pool_blocks() + self.store_slots() + self.stage_window()
    }

    /// The deep slots the one staged seat reaches below the store (decision 8 of ADR-0069's amendment of 2026-11-23;
    /// zero where no stage window was set).
    pub(crate) fn stage_window(&self) -> usize {
        self.map().stage_window()
    }

    /// The seat the pool stages from the disk tier now.
    pub(crate) fn staged_seat(&self) -> Option<usize> {
        // (one lane: the staged region is the seat)
        self.map().staged_regions().first().copied()
    }

    /// One past the highest store slot a seat holds (zero when none is).
    pub(crate) fn store_extent(&self) -> usize {
        self.map().store_extent()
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
    /// `StepEngine::prompt_cut_grid` in its place).
    pub(crate) fn capacity(&self, seat: usize) -> NvidiaResult<SeatCapacityRepr> {
        self.admit(seat)?;
        Ok(SeatCapacityRepr {
            struct_size: std::mem::size_of::<SeatCapacityRepr>(),
            held_blocks: self.held_blocks(seat) as u64,
            pool_blocks: self.capacity_blocks() as u64,
            minimum_prefill_chunk: 0,
            prefix_bytes_per_block: 0,
            prefix_block_positions: 0,
            parked_prefix_capacity: 0,
            widest_parked_prefix_bytes: 0,
        })
    }

    /// **The workspace's placement report**: the pool's blocks and its caches, and what the policy
    /// asked for. No card reading is carried (`fitted_present` and `card_free_present` zero).
    pub(crate) fn placement_report(&self, policy: &WorkspacePolicyRepr) -> PlacementReportRepr {
        let asked_value = match policy.pool_kind {
            WorkspacePolicyRepr::POOL_POSITIONS | WorkspacePolicyRepr::POOL_FIT_BUDGET => {
                policy.pool_value
            }
            _ => 0,
        };
        PlacementReportRepr {
            struct_size: std::mem::size_of::<PlacementReportRepr>(),
            blocks: self.pool_blocks() as u64,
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
    let needed = positions.div_ceil(BLOCK);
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
        .div_ceil(BLOCK)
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

/// Bytes one pool block costs over every attention layer of `shape`, keys and values: a pool of E4M3 rows (`kv_e4m3`: `kv_heads x 16 x (head_dim + 4)` a key pool and as many a
/// value pool) or of half precision.
pub(crate) fn pool_block_bytes_in(shape: &EngineShape, kv_e4m3: bool) -> NvidiaResult<u64> {
    let per_layer = if kv_e4m3 {
        2 * crate::emitter::kernels::kv_e4m3::block_bytes(
            shape.kv_heads,
            crate::engine::CUDA_POOL_BLOCK_POSITIONS,
            shape.head_dim,
        )
    } else {
        shape.kv_block_bytes_per_layer()
    };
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
fn ledger_of(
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
            let report = pool.placement_report(&policy_of_positions());
            (report.store_blocks, report.store_free, report.leaving)
        };
        assert_eq!(store_figures(&pool), (4, 4, 0));
        assert_eq!(pool.capacity(0).expect("asked").pool_blocks, 10);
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
            pool.capacity(0).expect("asked").pool_blocks,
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
        assert_eq!(plain.capacity(0).expect("asked").pool_blocks, 2);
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
    /// to the block. Every batch is answered by [`NvidiaSeatPool::admit_batch`] exactly as by
    /// [`NvidiaSeatPool::trial_batch`]; a batch of one growing seat is counted on the table ([`one_growth`]) except where
    /// a store stands behind a growth past the card's free blocks (a spill would be tried), where it never is. Full
    /// tables, reaches at the window's end, spill candidates, counted admissions and counted refusals all occur.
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
                pool.trial_batch(&batch),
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
