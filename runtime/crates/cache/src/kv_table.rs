// =============================================================================
// File: kv_table.rs
// Description: The hybrid engine's block table: one pool's table, or — on a card of a
//              tensor-parallel grid (ADR-0049 slice S24-8) — every sequence slice's tables, the
//              card's own slice's rows for its attention and its append's row by true block.
// Example: let row = table.map_and_row(seat, reach)?;
// =============================================================================

//! **Why a wrapper and not a second road.** The engine maps a region in one place and gives blocks
//! back in two, and its census counts those calls (AMD's `schedule.rs`, `every_road_to_a_row_address`).
//! A grid card answers the same calls through [`KvTable::map_and_row`] and
//! [`KvTable::truncate_and_row`]: the row they answer is the attention's (the card's own slice,
//! compacted), and the append's row the same mapping moved is held until the engine takes it
//! ([`KvTable::take_append`]) and sends it beside the first. One mapping, two rows, both from it.

use crate::capacity::MappedRow;
use crate::{BlockTable, CacheGeometry, CapacityRefusal, CapacityResult, SlicedTable};

/// **The positions of a seat's first `reach` this card's attention reads** ([`ReachMap::of`]): all of
/// them, or its grid slice's ([`SlicedTable::positions_of`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReachMap {
    block: usize,
    slice: usize,
    slices: usize,
}

impl ReachMap {
    /// The positions of the first `reach` this card's attention reads.
    pub const fn of(self, reach: usize) -> usize {
        SlicedTable::positions_of(reach, self.block, self.slice, self.slices)
    }
}

/// **The engine's block table**: a pool's, or a grid card's slices' (see the module).
// (one table a pool and never in a collection: a box around the pool's table would put a pointer
// hop in every row read to save bytes no engine holds twice)
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug)]
pub enum KvTable {
    Whole(BlockTable),
    Sliced {
        table: SlicedTable,
        /// The append row the last mapping or truncation answered, until the engine sends it.
        append: Option<MappedRow>,
    },
}

impl KvTable {
    /// A grid card's tables ([`SlicedTable::pooled`]).
    pub fn sliced(
        geometry: CacheGeometry,
        per_slice: usize,
        slices: usize,
        slice: usize,
    ) -> CapacityResult<Self> {
        Ok(Self::Sliced {
            table: SlicedTable::pooled(geometry, per_slice, slices, slice)?,
            append: None,
        })
    }

    /// **What maps a seat's reach to the positions this card's attention reads**, by value, so a
    /// row-table closure holds no borrow of the engine ([`ReachMap`]).
    pub fn reach_map(&self) -> ReachMap {
        match self {
            Self::Whole(table) => ReachMap {
                block: table.geometry().block_positions(),
                slice: 0,
                slices: 1,
            },
            Self::Sliced { table, .. } => {
                let (slice, slices) = table.slice();
                ReachMap {
                    block: table.geometry().block_positions(),
                    slice,
                    slices,
                }
            }
        }
    }

    /// The blocks of the pool every card of the group reports.
    pub fn pool_blocks(&self) -> usize {
        match self {
            Self::Whole(table) => table.pool_blocks(),
            Self::Sliced { table, .. } => table.pool_blocks(),
        }
    }

    /// The blocks of the pool no region holds.
    pub fn free_blocks(&self) -> usize {
        match self {
            Self::Whole(table) => table.free_blocks(),
            Self::Sliced { table, .. } => table.free_blocks(),
        }
    }

    /// **The card blocks a region's mapping may take now** ([`BlockTable::room_for`] within the free
    /// blocks, as a mapping counts them); none on a grid card, whose rows are a slice's.
    pub fn mapping_room(&self, region: usize) -> CapacityResult<usize> {
        match self {
            Self::Whole(table) => Ok(table.room_for(region)?.min(table.free_blocks())),
            Self::Sliced { .. } => Ok(0),
        }
    }

    /// How many blocks a region holds, over every slice of a grid.
    pub fn held(&self, region: usize) -> CapacityResult<usize> {
        match self {
            Self::Whole(table) => table.held(region),
            Self::Sliced { table, .. } => table.held(region),
        }
    }

    /// How many blocks a region is promised ([`BlockTable::promised`]); none on a grid card, which has no store.
    pub fn promised(&self, region: usize) -> CapacityResult<usize> {
        match self {
            Self::Whole(table) => table.promised(region),
            Self::Sliced { .. } => Ok(0),
        }
    }

    /// Promise a region room for `positions` ([`BlockTable::reserve`], [`SlicedTable::reserve`]).
    pub fn reserve(&mut self, region: usize, positions: usize) -> CapacityResult<()> {
        match self {
            Self::Whole(table) => table.reserve(region, positions),
            Self::Sliced { table, .. } => table.reserve(region, positions),
        }
    }

    /// [`BlockTable::limit_blocks`]; a grid card's pool is cut for its seats and takes no limit.
    pub fn limit_blocks(&mut self, limit: usize) -> CapacityResult<()> {
        match self {
            Self::Whole(table) => table.limit_blocks(limit),
            Self::Sliced { .. } => Err(CapacityRefusal::OffsetOverflow { at: limit }),
        }
    }

    /// [`BlockTable::block_limit`] (a grid card's whole pool).
    pub fn block_limit(&self) -> usize {
        match self {
            Self::Whole(table) => table.block_limit(),
            Self::Sliced { .. } => usize::MAX,
        }
    }

    /// [`BlockTable::held_extent`] (a grid card's whole pool).
    pub fn held_extent(&self) -> usize {
        match self {
            Self::Whole(table) => table.held_extent(),
            Self::Sliced { .. } => usize::MAX,
        }
    }

    /// [`BlockTable::blocks_in_use`]: the distinct blocks rows or prefix handles hold; a grid card's
    /// whole pool.
    pub fn blocks_in_use(&self) -> usize {
        match self {
            Self::Whole(table) => table.blocks_in_use(),
            Self::Sliced { .. } => usize::MAX,
        }
    }

    /// [`BlockTable::holders`]: the holders of card block `physical`; none on a grid card.
    pub fn holders(&self, physical: u32) -> u32 {
        match self {
            Self::Whole(table) => table.holders(physical),
            Self::Sliced { .. } => 0,
        }
    }

    /// [`BlockTable::renumber_below`]; a grid card moves no block (`None`, nothing changed).
    pub fn renumber_below(
        &mut self,
        target: usize,
    ) -> CapacityResult<Option<crate::capacity::Renumbered>> {
        match self {
            Self::Whole(table) => table.renumber_below(target),
            Self::Sliced { .. } => Ok(None),
        }
    }

    /// [`BlockTable::row_to_send`]; a grid card's rows are its own.
    pub fn row_to_send(&self, region: usize) -> CapacityResult<Option<MappedRow>> {
        match self {
            Self::Whole(table) => table.row_to_send(region).map(Some),
            Self::Sliced { .. } => Ok(None),
        }
    }

    /// [`BlockTable::relocate`]; a grid card moves no block.
    pub fn relocate(&mut self, from: u32) -> CapacityResult<Option<(MappedRow, u32)>> {
        match self {
            Self::Whole(table) => table.relocate(from),
            Self::Sliced { .. } => Ok(None),
        }
    }

    /// **The first store id** of the pool's host store ([`BlockTable::store_base`], the memory plan's
    /// section 3.6b); a grid card holds no store (a card test's reading, and the KV ring's).
    pub fn store_base(&self) -> usize {
        match self {
            Self::Whole(table) if table.store_slots() > 0 => table.store_base() as usize,
            _ => usize::MAX,
        }
    }

    /// Whether the pool has a host store.
    pub fn has_store(&self) -> bool {
        matches!(self, Self::Whole(table) if table.store_slots() > 0)
    }

    /// The store's slots ([`BlockTable::store_slots`]); none on a grid card.
    pub fn store_slots(&self) -> usize {
        match self {
            Self::Whole(table) => table.store_slots(),
            Self::Sliced { .. } => 0,
        }
    }

    /// [`BlockTable::blocks_per_region`]: the blocks one region holds at most; none on a grid card.
    pub fn blocks_per_region(&self) -> usize {
        match self {
            Self::Whole(table) => table.blocks_per_region(),
            Self::Sliced { .. } => 0,
        }
    }

    /// [`BlockTable::store_extent`]: one past the highest store slot a row holds (a grid card holds none).
    #[must_use]
    pub fn store_extent(&self) -> usize {
        match self {
            Self::Whole(table) => table.store_extent(),
            Self::Sliced { .. } => 0,
        }
    }

    /// The store's slots that hold a spilled block now (a landed write-through copy's slot is free room,
    /// [`BlockTable::store_free`]).
    pub fn store_held(&self) -> usize {
        match self {
            Self::Whole(table) => table.store_slots() - table.store_free(),
            Self::Sliced { .. } => 0,
        }
    }

    /// [`BlockTable::promised_regions`]: the regions holding a promise (a grid card's counts none here).
    pub fn promised_regions(&self) -> usize {
        match self {
            Self::Whole(table) => table.promised_regions(),
            Self::Sliced { .. } => 0,
        }
    }

    /// [`BlockTable::spill_in_order`]: each region that moved a block, with its row to send and its
    /// moves, in the order given (least recently used first); a grid card spills nothing.
    pub fn spill_in_order(
        &mut self,
        regions: &[(usize, usize)],
        count: usize,
    ) -> CapacityResult<Vec<crate::capacity::Spilled>> {
        match self {
            Self::Whole(table) => table.spill_in_order(regions, count),
            Self::Sliced { .. } => Ok(Vec::new()),
        }
    }

    /// [`BlockTable::cut_store`]; a grid card holds no store.
    pub fn cut_store(&mut self, slots: usize) -> CapacityResult<()> {
        match self {
            Self::Whole(table) => table.cut_store(slots),
            Self::Sliced { .. } => Ok(()),
        }
    }

    /// [`BlockTable::plan_spill_in_order`]: a plan a region that has a move, in the order given; a
    /// grid card plans nothing.
    pub fn plan_spill_in_order(
        &mut self,
        regions: &[(usize, usize)],
        count: usize,
    ) -> CapacityResult<Vec<crate::PlannedSpill>> {
        match self {
            Self::Whole(table) => table.plan_spill_in_order(regions, count),
            Self::Sliced { .. } => Ok(Vec::new()),
        }
    }

    /// [`BlockTable::plan_handle_spill`]: a plan of the blocks of `blocks` only prefix handles hold;
    /// a grid card plans nothing (an empty plan of no region).
    pub fn plan_handle_spill(
        &mut self,
        blocks: &[u32],
        count: usize,
    ) -> CapacityResult<crate::PlannedSpill> {
        match self {
            Self::Whole(table) => table.plan_handle_spill(blocks, count),
            Self::Sliced { .. } => Err(CapacityRefusal::SharingUnsupported),
        }
    }

    /// [`BlockTable::plan_handle_mirror`]: the write-through copy of a published prefix's blocks; a grid card copies
    /// nothing.
    pub fn plan_handle_mirror(
        &mut self,
        blocks: &[u32],
        count: usize,
    ) -> CapacityResult<crate::PlannedSpill> {
        match self {
            Self::Whole(table) => table.plan_handle_mirror(blocks, count),
            Self::Sliced { .. } => Err(CapacityRefusal::SharingUnsupported),
        }
    }

    /// [`BlockTable::land_mirror`]: the copies that stand; none on a grid card.
    pub fn land_mirror(&mut self, plan: crate::PlannedSpill) -> usize {
        match self {
            Self::Whole(table) => table.land_mirror(plan),
            Self::Sliced { .. } => 0,
        }
    }

    /// [`BlockTable::committable_mirrors`]: the card blocks a commit of landed copies frees now; none on a grid card.
    pub fn committable_mirrors(&self, blocks: &[u32], count: usize) -> Vec<u32> {
        match self {
            Self::Whole(table) => table.committable_mirrors(blocks, count),
            Self::Sliced { .. } => Vec::new(),
        }
    }

    /// [`BlockTable::commit_mirrors`]: the moves committed; none on a grid card.
    pub fn commit_mirrors(&mut self, blocks: &[u32], count: usize) -> Vec<crate::SpilledBlock> {
        match self {
            Self::Whole(table) => table.commit_mirrors(blocks, count),
            Self::Sliced { .. } => Vec::new(),
        }
    }

    /// [`BlockTable::unmapped_mirrors`]: handle-only card blocks with a landed copy; none on a grid card.
    pub fn unmapped_mirrors(&self, count: usize) -> Vec<u32> {
        match self {
            Self::Whole(table) => table.unmapped_mirrors(count),
            Self::Sliced { .. } => Vec::new(),
        }
    }

    /// [`BlockTable::row_mirrors`]: the blocks a spill of `regions` finds copied already; none on a grid card.
    ///
    /// # Errors
    /// As [`BlockTable::row_mirrors`].
    pub fn row_mirrors(
        &self,
        regions: &[(usize, usize)],
        count: usize,
    ) -> CapacityResult<Vec<u32>> {
        match self {
            Self::Whole(table) => table.row_mirrors(regions, count),
            Self::Sliced { .. } => Ok(Vec::new()),
        }
    }

    /// [`BlockTable::commit_row_mirrors`]: the rows to send and the moves committed; none on a grid card.
    ///
    /// # Errors
    /// As [`BlockTable::commit_row_mirrors`].
    pub fn commit_row_mirrors(
        &mut self,
        regions: &[(usize, usize)],
        count: usize,
    ) -> CapacityResult<Vec<crate::capacity::Spilled>> {
        match self {
            Self::Whole(table) => table.commit_row_mirrors(regions, count),
            Self::Sliced { .. } => Ok(Vec::new()),
        }
    }

    /// [`BlockTable::split_mirror`]: the asked live copies of a write-through, at most `most`, as a plan of their own;
    /// none on a grid card.
    pub fn split_mirror(
        &mut self,
        plan: &mut crate::PlannedSpill,
        blocks: &[u32],
        most: usize,
    ) -> Option<crate::PlannedSpill> {
        match self {
            Self::Whole(table) => table.split_mirror(plan, blocks, most),
            Self::Sliced { .. } => None,
        }
    }

    /// [`BlockTable::mirrored_slots`]: the store slots landed copies hold; none on a grid card.
    pub fn mirrored_slots(&self) -> usize {
        match self {
            Self::Whole(table) => table.mirrored_slots(),
            Self::Sliced { .. } => 0,
        }
    }

    /// [`BlockTable::commit_spill`]: the row to send and the moves committed. A grid card holds no
    /// plan to commit.
    pub fn commit_spill(
        &mut self,
        plan: crate::PlannedSpill,
    ) -> CapacityResult<crate::capacity::Spilled> {
        match self {
            Self::Whole(table) => table.commit_spill(plan),
            Self::Sliced { .. } => Err(CapacityRefusal::SharingUnsupported),
        }
    }

    /// [`BlockTable::cancel_spill`].
    pub fn cancel_spill(&mut self, plan: crate::PlannedSpill) {
        if let Self::Whole(table) = self {
            table.cancel_spill(plan);
        }
    }

    /// [`BlockTable::abandon_spill`].
    pub fn abandon_spill(&mut self, plan: crate::PlannedSpill) {
        if let Self::Whole(table) = self {
            table.abandon_spill(plan);
        }
    }

    /// [`BlockTable::plan_fill`]: up to `count` of a region's store slots planned back onto the card,
    /// newest first. A grid card holds no store.
    pub fn plan_fill(&mut self, region: usize, count: usize) -> CapacityResult<crate::PlannedFill> {
        match self {
            Self::Whole(table) => table.plan_fill(region, count),
            Self::Sliced { .. } => Err(CapacityRefusal::SharingUnsupported),
        }
    }

    /// [`BlockTable::writes_below_the_card`]; nothing on a grid card, which holds no store.
    pub fn writes_below_the_card(
        &self,
        region: usize,
        positions: usize,
    ) -> CapacityResult<crate::WritesBelow> {
        match self {
            Self::Whole(table) => table.writes_below_the_card(region, positions),
            Self::Sliced { .. } => Ok(crate::WritesBelow::default()),
        }
    }

    /// [`BlockTable::plan_fill_for_write`]: the one block a step is about to write planned back
    /// onto the card. A grid card holds no store.
    pub fn plan_fill_for_write(
        &mut self,
        region: usize,
        block: usize,
    ) -> CapacityResult<crate::PlannedFill> {
        match self {
            Self::Whole(table) => table.plan_fill_for_write(region, block),
            Self::Sliced { .. } => Err(CapacityRefusal::SharingUnsupported),
        }
    }

    /// [`BlockTable::fill_planned_of`]; never on a grid card.
    pub fn fill_planned_of(&self, region: usize, block: usize) -> CapacityResult<bool> {
        match self {
            Self::Whole(table) => table.fill_planned_of(region, block),
            Self::Sliced { .. } => Ok(false),
        }
    }

    /// [`BlockTable::commit_fill`]: the row to send and the moves committed.
    pub fn commit_fill(
        &mut self,
        plan: crate::PlannedFill,
    ) -> CapacityResult<crate::capacity::Spilled> {
        match self {
            Self::Whole(table) => table.commit_fill(plan),
            Self::Sliced { .. } => Err(CapacityRefusal::SharingUnsupported),
        }
    }

    /// [`BlockTable::cancel_fill`].
    pub fn cancel_fill(&mut self, plan: crate::PlannedFill) {
        if let Self::Whole(table) = self {
            table.cancel_fill(plan);
        }
    }

    /// [`BlockTable::deep_slots`]; none on a grid card.
    pub fn deep_slots(&self) -> usize {
        match self {
            Self::Whole(table) => table.deep_slots(),
            Self::Sliced { .. } => 0,
        }
    }

    /// [`BlockTable::deep_free`]; none on a grid card.
    pub fn deep_free(&self) -> usize {
        match self {
            Self::Whole(table) => table.deep_free(),
            Self::Sliced { .. } => 0,
        }
    }

    /// [`BlockTable::sinkable_store_slots`]; none on a grid card.
    pub fn sinkable_store_slots(&self, region: Option<usize>) -> usize {
        match self {
            Self::Whole(table) => table.sinkable_store_slots(region),
            Self::Sliced { .. } => 0,
        }
    }

    /// [`BlockTable::staged_regions`]; none on a grid card.
    #[must_use]
    pub fn staged_regions(&self) -> &[usize] {
        match self {
            Self::Whole(table) => table.staged_regions(),
            Self::Sliced { .. } => &[],
        }
    }

    /// [`BlockTable::is_staged`]; never on a grid card.
    #[must_use]
    pub fn is_staged(&self, region: usize) -> bool {
        match self {
            Self::Whole(table) => table.is_staged(region),
            Self::Sliced { .. } => false,
        }
    }

    /// [`BlockTable::tiered_region`]; none on a grid card.
    #[must_use]
    pub fn tiered_region(&self) -> Option<usize> {
        match self {
            Self::Whole(table) => table.tiered_region(),
            Self::Sliced { .. } => None,
        }
    }

    /// [`BlockTable::store_is_the_tier`]; never on a grid card.
    #[must_use]
    pub fn store_is_the_tier(&self) -> bool {
        match self {
            Self::Whole(table) => table.store_is_the_tier(),
            Self::Sliced { .. } => false,
        }
    }

    /// [`BlockTable::tier_floor_blocks`]; zero on a grid card.
    #[must_use]
    pub fn tier_floor_blocks(&self) -> usize {
        match self {
            Self::Whole(table) => table.tier_floor_blocks(),
            Self::Sliced { .. } => 0,
        }
    }

    /// [`BlockTable::promises_from_the_card`]; never on a grid card.
    #[must_use]
    pub fn promises_from_the_card(&self) -> bool {
        matches!(self, Self::Whole(table) if table.promises_from_the_card())
    }

    /// [`BlockTable::promised_from_the_card_alone`]; never on a grid card, which has no store.
    #[must_use]
    pub fn promised_from_the_card_alone(&self, region: usize) -> bool {
        match self {
            Self::Whole(table) => table.promised_from_the_card_alone(region),
            Self::Sliced { .. } => false,
        }
    }

    /// [`BlockTable::stage_window`]; none on a grid card.
    #[must_use]
    pub fn stage_window(&self) -> usize {
        match self {
            Self::Whole(table) => table.stage_window(),
            Self::Sliced { .. } => 0,
        }
    }

    /// [`BlockTable::set_stage_window`]; refused on a grid card, which has no store.
    pub fn set_stage_window(&mut self, slots: usize) -> CapacityResult<()> {
        match self {
            Self::Whole(table) => table.set_stage_window(slots),
            Self::Sliced { .. } => Err(CapacityRefusal::SharingUnsupported),
        }
    }

    /// [`BlockTable::deep_held`]; none on a grid card.
    pub fn deep_held(&self, region: usize) -> CapacityResult<usize> {
        match self {
            Self::Whole(table) => table.deep_held(region),
            Self::Sliced { .. } => Ok(0),
        }
    }

    /// [`BlockTable::plan_sink`]; refused on a grid card, which has no store.
    pub fn plan_sink(
        &mut self,
        region: usize,
        count: usize,
        before: usize,
    ) -> CapacityResult<crate::PlannedShift> {
        match self {
            Self::Whole(table) => table.plan_sink(region, count, before),
            Self::Sliced { .. } => Err(crate::CapacityRefusal::SharingUnsupported),
        }
    }

    /// [`BlockTable::plan_rise`]; refused on a grid card.
    pub fn plan_rise(
        &mut self,
        region: usize,
        count: usize,
    ) -> CapacityResult<crate::PlannedShift> {
        match self {
            Self::Whole(table) => table.plan_rise(region, count),
            Self::Sliced { .. } => Err(crate::CapacityRefusal::SharingUnsupported),
        }
    }

    /// [`BlockTable::commit_shift`]: the row to send and the moves committed.
    pub fn commit_shift(&mut self, plan: crate::PlannedShift) -> CapacityResult<crate::Shifted> {
        match self {
            Self::Whole(table) => table.commit_shift(plan),
            Self::Sliced { .. } => Err(crate::CapacityRefusal::SharingUnsupported),
        }
    }

    /// [`BlockTable::cancel_shift`].
    pub fn cancel_shift(&mut self, plan: crate::PlannedShift) {
        if let Self::Whole(table) = self {
            table.cancel_shift(plan);
        }
    }

    /// [`BlockTable::abandon_shift`].
    pub fn abandon_shift(&mut self, plan: crate::PlannedShift) {
        if let Self::Whole(table) = self {
            table.abandon_shift(plan);
        }
    }

    /// [`BlockTable::abandon_fill`].
    pub fn abandon_fill(&mut self, plan: crate::PlannedFill) {
        if let Self::Whole(table) = self {
            table.abandon_fill(plan);
        }
    }

    /// [`BlockTable::promised_unmapped`]: the blocks the regions' promises still map; none on a grid
    /// card.
    pub fn promised_unmapped(&self) -> usize {
        match self {
            Self::Whole(table) => table.promised_unmapped(),
            Self::Sliced { .. } => 0,
        }
    }

    /// **The store's free slots [`Self::promised_card_beside`] counts against the promises of every region but
    /// `regions`** (the slots their unmapped blocks take before the card does): [`BlockTable::promised_unmapped_beside`]
    /// within [`BlockTable::store_free`]; none on a table that promises from the card (its promises are the card's
    /// whole) and on a grid card. A room road that counts these slots against the others' promises counts them nowhere
    /// else.
    #[must_use]
    pub fn promised_store_beside(&self, regions: &[usize]) -> usize {
        match self {
            Self::Whole(table) if !table.promises_from_the_card() => table
                .promised_unmapped_beside(regions)
                .min(table.store_free()),
            _ => 0,
        }
    }

    /// [`BlockTable::promised_unmapped_beside`] past [`BlockTable::store_free`]: the card blocks the promises of every
    /// region but `regions` still map beyond what the store's free slots take; none on a grid card. **On a table that
    /// promises from the card** ([`BlockTable::promises_from_the_card`]) a promise within the card is the card's whole,
    /// whatever the store holds free ([`BlockTable::card_taken_beside`]).
    #[must_use]
    pub fn promised_card_beside(&self, regions: &[usize]) -> usize {
        match self {
            Self::Whole(table) if table.promises_from_the_card() => {
                table.card_taken_beside(regions)
            }
            Self::Whole(table) => table
                .promised_unmapped_beside(regions)
                .saturating_sub(table.store_free()),
            Self::Sliced { .. } => 0,
        }
    }

    /// [`BlockTable::promised_card_unmapped`]: the card blocks the regions' promises still map; none
    /// on a grid card.
    pub fn promised_card_unmapped(&self) -> usize {
        match self {
            Self::Whole(table) => table.promised_card_unmapped(),
            Self::Sliced { .. } => 0,
        }
    }

    /// [`BlockTable::fill_keeps`]: the card blocks a fill of `region` must leave the promises; none on
    /// a grid card.
    pub fn fill_keeps(&self, region: usize) -> usize {
        match self {
            Self::Whole(table) => table.fill_keeps(region),
            Self::Sliced { .. } => 0,
        }
    }

    /// [`BlockTable::bound_the_tiered_writes`]: how far the tiered region's request writes; nothing on
    /// a grid card.
    pub fn bound_the_tiered_writes(&mut self, positions: usize) {
        if let Self::Whole(table) = self {
            table.bound_the_tiered_writes(positions);
        }
    }

    /// [`BlockTable::held_by_spills`]: the card blocks planned spills will free at their commits.
    pub fn held_by_spills(&self) -> usize {
        match self {
            Self::Whole(table) => table.held_by_spills(),
            Self::Sliced { .. } => 0,
        }
    }

    /// [`BlockTable::held_by_spill`]: the card blocks one planned spill will free at its commit.
    pub fn held_by_spill(&self, plan: &crate::PlannedSpill) -> usize {
        match self {
            Self::Whole(table) => table.held_by_spill(plan),
            Self::Sliced { .. } => 0,
        }
    }

    /// **How many blocks spills of `regions` (each `(region, before)`) would move now**, the store's room aside
    /// ([`BlockTable::spillable`]: each region's own on-card blocks, and the frozen blocks no other row maps where the
    /// table spills them, counted in one pass); none on a grid card.
    pub fn spillable(&self, regions: &[(usize, usize)]) -> CapacityResult<usize> {
        match self {
            Self::Whole(table) => table.spillable(regions),
            Self::Sliced { .. } => Ok(0),
        }
    }

    /// [`BlockTable::blocks_past`]: what lies at or past card block `boundary` for a spill of `regions` aimed at the
    /// extents past it; nothing on a grid card.
    pub fn blocks_past(
        &self,
        boundary: usize,
        regions: &[(usize, usize)],
    ) -> CapacityResult<crate::BlocksPast> {
        match self {
            Self::Whole(table) => table.blocks_past(boundary, regions),
            Self::Sliced { .. } => Ok(crate::BlocksPast::default()),
        }
    }

    /// [`BlockTable::spill_from`]: the lowest card block a spill may pick (zero: every block); nothing on a grid card.
    pub fn spill_from(&mut self, floor: usize) {
        if let Self::Whole(table) = self {
            table.spill_from(floor);
        }
    }

    /// [`BlockTable::take_renamed`]: the frozen blocks spills moved to the store since the last call, `(card, store)`;
    /// none on a grid card.
    pub fn take_renamed(&mut self) -> Vec<(u32, u32)> {
        match self {
            Self::Whole(table) => table.take_renamed(),
            Self::Sliced { .. } => Vec::new(),
        }
    }

    /// **How many of `region`'s last `tail` blocks are on the card** (not in the host store).
    pub fn card_blocks_in_tail(&self, region: usize, tail: usize) -> CapacityResult<usize> {
        let Self::Whole(table) = self else {
            return Ok(0);
        };
        let held = table.held(region)?;
        let mut count = 0;
        for block in held.saturating_sub(tail)..held {
            if table
                .mapped(region, block)?
                .is_some_and(|entry| !table.is_store(entry))
            {
                count += 1;
            }
        }
        Ok(count)
    }

    /// **Whether a cut of `region` to `positions` releases blocks of the host store**: a cut to
    /// nothing of a region whose row names a store slot (the engine names the store's counters then,
    /// `report_kv_store`); any other cut, or a row that names none, answers `false`.
    pub fn release_leaves_store(&self, region: usize, positions: usize) -> bool {
        positions == 0 && self.holds_store_blocks(region).unwrap_or(false)
    }

    /// **Whether `region`'s row names a store slot** in the blocks it holds (a streamed block): a seat
    /// that does is not parked (a swap) nor moved as a seat image (ABI 49), both refused by name. Its
    /// prefix is published, attached and exported with its store blocks (the table counts a slot's
    /// holders as a card block's, and an export reads a store block where it lies).
    pub fn holds_store_blocks(&self, region: usize) -> CapacityResult<bool> {
        match self {
            Self::Whole(table) => {
                let held = table.held(region)?;
                Ok((0..held).any(|block| {
                    table
                        .mapped(region, block)
                        .ok()
                        .flatten()
                        .is_some_and(|entry| table.is_store(entry))
                }))
            }
            Self::Sliced { .. } => Ok(false),
        }
    }

    /// **Map a region through `positions`, answering the attention's row**; a grid card holds the
    /// append's row the same mapping answered for [`Self::take_append`].
    pub fn map_and_row(&mut self, region: usize, positions: usize) -> CapacityResult<MappedRow> {
        match self {
            Self::Whole(table) => table.map_and_row(region, positions),
            Self::Sliced { table, append } => {
                let rows = table.map_and_rows(region, positions)?;
                *append = Some(rows.append);
                Ok(rows.attend)
            }
        }
    }

    /// **Give back what a region holds above `positions`, answering the attention's row and the
    /// blocks returned**; a grid card holds the append's row for [`Self::take_append`].
    pub fn truncate_and_row(
        &mut self,
        region: usize,
        positions: usize,
    ) -> CapacityResult<(MappedRow, usize)> {
        match self {
            Self::Whole(table) => table.truncate_and_row(region, positions),
            Self::Sliced { table, append } => {
                let (rows, returned) = table.truncate_and_rows(region, positions)?;
                *append = Some(rows.append);
                Ok((rows.attend, returned))
            }
        }
    }

    /// **The append row the last mapping or truncation answered**, once; `None` on a pool's table,
    /// whose one row serves both.
    pub fn take_append(&mut self) -> Option<MappedRow> {
        match self {
            Self::Whole(_) => None,
            Self::Sliced { append, .. } => append.take(),
        }
    }

    /// **A window of a region's row** ([`BlockTable::window_row`]); a grid card's attention row is
    /// its slice's, which no packed encode reads (a spanned model refuses the encode word).
    pub fn window_row(
        &self,
        region: usize,
        first_block: usize,
        blocks: usize,
    ) -> CapacityResult<MappedRow> {
        match self {
            Self::Whole(table) => table.window_row(region, first_block, blocks),
            Self::Sliced { .. } => Err(CapacityRefusal::OffsetOverflow { at: first_block }),
        }
    }

    /// **The whole append table**, every region's row: what a grid card uploads first.
    pub fn append_le_bytes(&self) -> CapacityResult<Option<Vec<u8>>> {
        match self {
            Self::Whole(_) => Ok(None),
            Self::Sliced { table, .. } => table.append_le_bytes().map(Some),
        }
    }

    // ---- prefix blocks shared between seats (ADR-0052, and ADR-0053 for this engine) -----------
    //
    // A pool's table shares as the dense engine's does ([`BlockTable::share`] and the rest). **A
    // grid card shares nothing**: its rows are a slice's, compacted, and a handle of one slice's
    // blocks would be a second road to a seat's history beside the append table. Every word below
    // refuses there by the table's own `SharingUnsupported`, which crosses the plugin boundary as a
    // cache refusal and never as a lost device.

    /// The pool's table, or the grid card's refusal.
    fn whole_mut(&mut self) -> CapacityResult<&mut BlockTable> {
        match self {
            Self::Whole(table) => Ok(table),
            Self::Sliced { .. } => Err(CapacityRefusal::SharingUnsupported),
        }
    }

    /// Whether this table can share blocks at all: a pool's, not a grid card's.
    pub const fn shares(&self) -> bool {
        matches!(self, Self::Whole(_))
    }

    /// A handle's reference on a region's first `blocks` blocks ([`BlockTable::share`]).
    pub fn share(&mut self, region: usize, blocks: usize) -> CapacityResult<Vec<u32>> {
        self.whole_mut()?.share(region, blocks)
    }

    /// A handle's blocks as the beginning of an empty region ([`BlockTable::adopt`]).
    pub fn adopt(&mut self, region: usize, physical: &[u32]) -> CapacityResult<MappedRow> {
        self.whole_mut()?.adopt(region, physical)
    }

    /// A handle's references given back ([`BlockTable::unshare`]).
    pub fn unshare(&mut self, physical: &[u32]) -> CapacityResult<usize> {
        self.whole_mut()?.unshare(physical)
    }

    /// **The physical blocks of a region's first `blocks` blocks, in order** (ADR-0055: what a
    /// swapped-out seat's copy is read from and written back into), or `None` on a grid card, whose
    /// rows are a slice's and which keeps no parked seat. A block the region does not hold is the
    /// table's refusal.
    pub fn physical(&self, region: usize, blocks: usize) -> CapacityResult<Option<Vec<u32>>> {
        let Self::Whole(table) = self else {
            return Ok(None);
        };
        (0..blocks)
            .map(|block| {
                table
                    .mapped(region, block)?
                    .ok_or(CapacityRefusal::OffsetOverflow { at: block })
            })
            .collect::<CapacityResult<Vec<u32>>>()
            .map(Some)
    }

    /// The leading positions of a region no step may write; zero on a grid card, which shares none.
    pub fn frozen_positions(&self, region: usize) -> CapacityResult<usize> {
        match self {
            Self::Whole(table) => table.frozen_positions(region),
            Self::Sliced { .. } => Ok(0),
        }
    }

    /// What a region may still grow into ([`BlockTable::room_for`]); nothing on a grid card, which
    /// takes no transfer image.
    pub fn room_for(&self, region: usize) -> CapacityResult<usize> {
        match self {
            Self::Whole(table) => table.room_for(region),
            Self::Sliced { .. } => Ok(0),
        }
    }

    /// **The physical blocks of a region's first `blocks` blocks**, in order (ABI 28: where an
    /// imported image's bytes land); refused on a grid card and for a block the region does not map.
    pub fn region_blocks(&self, region: usize, blocks: usize) -> CapacityResult<Vec<u32>> {
        let Self::Whole(table) = self else {
            return Err(CapacityRefusal::SharingUnsupported);
        };
        (0..blocks)
            .map(|block| {
                table
                    .mapped(region, block)?
                    .ok_or(CapacityRefusal::OffsetOverflow { at: block })
            })
            .collect()
    }

    /// How many of `physical` a handle is the last holder of ([`BlockTable::last_held_of`]).
    pub fn last_held_of(&self, physical: &[u32]) -> usize {
        match self {
            Self::Whole(table) => table.last_held_of(physical),
            Self::Sliced { .. } => 0,
        }
    }

    /// The card's room a prefix handle of `physical` gives back when dropped ([`BlockTable::prefix_room_given`]).
    pub fn prefix_room_given(&self, physical: &[u32]) -> usize {
        match self {
            Self::Whole(table) => table.prefix_room_given(physical),
            Self::Sliced { .. } => 0,
        }
    }

    /// How many of a region's blocks it is the last holder of; every block it holds on a grid
    /// card, which shares none.
    pub fn region_last_held(&self, region: usize) -> CapacityResult<usize> {
        match self {
            Self::Whole(table) => table.region_last_held(region),
            Self::Sliced { table, .. } => table.held(region),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A release names the store only where the seat held store blocks**: a pool of six card
    /// blocks and a store of four; seat 0 spills two blocks into the store, seat 1 holds card blocks
    /// only. A cut of seat 0 to nothing releases store blocks (and gives every slot back), a cut to
    /// some positions does not, and seat 1's release never does. **Mutation.** Answer `true` for a
    /// cut that keeps positions, or for a seat without a store block: this fails.
    #[test]
    fn a_release_names_the_store_only_where_the_seat_held_store_blocks() {
        let geometry = CacheGeometry::new(256, 2, 8, 16).expect("a geometry");
        let mut table = BlockTable::pooled(geometry, 6).expect("a pool");
        table.add_store(4).expect("a store");
        table.reserve(0, 8 * 16).expect("a promise past the card");
        table.map_through(0, 64).expect("four blocks");
        table.map_through(1, 32).expect("two blocks");
        let _spilled = table.spill(0, 2, 3).expect("a spill");
        let mut map = KvTable::Whole(table);
        assert_eq!(map.store_held(), 2);
        assert!(map.release_leaves_store(0, 0));
        assert!(
            !map.release_leaves_store(0, 32),
            "a cut that keeps positions"
        );
        assert!(
            !map.release_leaves_store(1, 0),
            "a seat without a store block"
        );
        let _cut = map.truncate_and_row(0, 0).expect("a release");
        assert_eq!(map.store_held(), 0);
        assert!(!map.release_leaves_store(0, 0));
    }
}
