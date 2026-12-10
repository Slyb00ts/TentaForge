// =============================================================================
// File: capacity/mirrors.rs
// Description: A published prefix's blocks written through into the host store while they stay on the card: the mirror
//              plan, its landing, the commit that frees a landed copy's card block with no copy, and its voiding.
// Example: let plan = table.plan_handle_mirror(&blocks, room)?; /* copy each move */ table.land_mirror(plan);
//          let freed = table.commit_mirrors(&blocks, count);
// =============================================================================

//! **A write-through of a published prefix** (the 31B's 2K behind an 8K on a 3090, 2026-12-09: the room road waited 83 ms
//! for the 8K handle's spill to copy). A handle's frozen blocks never change while a holder stands, so their copy into the
//! host store can be made right after the publication, beside the steps, while the card block stays where every holder
//! reads it: a **mirror**. The handle keeps its card names; the store slot holds the copy. When the room road asks the
//! handle's blocks ([`BlockTable::commit_mirrors`]), each landed copy whose card block no row maps is committed at once:
//! every holder moves to the slot and the card block is free, with no copy and no wait.
//!
//! - A mirror plan is a [`PlannedSpill`] of the region [`BlockTable::MIRROR_REGION`]; it is never in the spill plans, so
//!   it frees nothing on its own: [`BlockTable::held_by_spills`] and the room a landing gives leave it out, and it holds
//!   no block against a spill, a relocation, a renumbering or a ring's head drop.
//! - **A card block that leaves its place voids its copy**: given back with its last holder, spilled, relocated or
//!   renumbered ([`BlockTable::void_mirror`]). A landed copy's slot goes back at once; one still in flight goes back at
//!   its landing, after the copy that writes it ended.
//! - **A landed copy's slot is store room**: counted in [`BlockTable::store_free`] and taken back, oldest first, by any
//!   plan that finds the store's free list empty ([`BlockTable::take_store_slot`]), so a live seat never waits on a copy.

use super::MappedRow;
use super::{BlockTable, CapacityRefusal, CapacityResult, PlannedSpill, Spilled, SpilledBlock};

/// **A table's write-through copies**: each plan's record and the plan whose live copy each card block has.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct Mirrors {
    /// Each plan, oldest first: its id, whether its copies landed, and its moves, a move voided (`true`) once its card
    /// block left its place (a landed plan keeps no voided move: its slot went back at once).
    plans: Vec<MirrorPlan>,
    /// **The plan holding each card block's live copy**: a block is copied once while it stays.
    of_card: std::collections::BTreeMap<u32, u64>,
    /// The id the last plan took (ids start at one).
    last: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct MirrorPlan {
    id: u64,
    landed: bool,
    moves: Vec<(SpilledBlock, bool)>,
}

impl BlockTable {
    /// **The region a write-through plan names** ([`Self::plan_handle_mirror`]): no region of any geometry, and not
    /// [`Self::NO_REGION`].
    pub const MIRROR_REGION: usize = usize::MAX - 1;

    /// **Plans the copy of up to `count` of a published prefix's `blocks` into the host store, the card blocks staying**
    /// (the module's doc): each card block of the list, in its order, that a holder holds, that is in no spill plan and
    /// has no live copy, given the lowest free store slot; a landed copy's slot is never taken for it. The caller copies
    /// each move behind the compute work that wrote the block, then hands the plan to [`Self::land_mirror`] (or
    /// [`Self::cancel_spill`]). Refused on a table without a store and where frozen blocks do not spill
    /// ([`Self::spill_frozen_blocks`]); an empty plan where nothing is copied.
    pub fn plan_handle_mirror(
        &mut self,
        blocks: &[u32],
        count: usize,
    ) -> CapacityResult<PlannedSpill> {
        if self.store_slots == 0 || !self.spill_frozen {
            return Err(CapacityRefusal::SharingUnsupported);
        }
        if self.store_unordered {
            self.store_free.sort_unstable_by(|a, b| b.cmp(a));
            self.store_unordered = false;
        }
        let mirrors = self.mirrors.get_or_insert_with(Box::default);
        mirrors.last += 1;
        let id = mirrors.last;
        let mut moves = Vec::new();
        for (index, &physical) in blocks.iter().enumerate() {
            if moves.len() == count {
                break;
            }
            let copied = !self.is_store(physical)
                && !self.is_planned(physical)
                && !self.is_mirrored(physical)
                && self
                    .refs
                    .get(physical as usize)
                    .is_some_and(|holders| *holders > 0);
            if !copied {
                continue;
            }
            let Some(slot) = self.store_free.pop() else {
                break;
            };
            if let Some(mirrors) = self.mirrors.as_mut() {
                mirrors.of_card.insert(physical, id);
            }
            moves.push(SpilledBlock {
                block: index,
                card: physical,
                store: slot,
            });
        }
        if !moves.is_empty()
            && let Some(mirrors) = self.mirrors.as_mut()
        {
            mirrors.plans.push(MirrorPlan {
                id,
                landed: false,
                moves: moves.iter().map(|moved| (*moved, false)).collect(),
            });
        }
        Ok(PlannedSpill {
            id,
            region: Self::MIRROR_REGION,
            moves,
        })
    }

    /// **A write-through plan whose copies landed**: its live copies stand beside their card blocks from now on, and
    /// the slot of each move voided while it was in flight goes back. Answers the copies that stand. A plan of another
    /// region, or one the table no longer holds, changes nothing.
    pub fn land_mirror(&mut self, plan: PlannedSpill) -> usize {
        if plan.region != Self::MIRROR_REGION {
            return 0;
        }
        let Some(record) = self
            .mirrors
            .as_mut()
            .and_then(|mirrors| mirrors.plans.iter_mut().find(|record| record.id == plan.id))
        else {
            return 0;
        };
        record.landed = true;
        let voided: Vec<u32> = record
            .moves
            .iter()
            .filter(|(_, void)| *void)
            .map(|(moved, _)| moved.store)
            .collect();
        record.moves.retain(|(_, void)| !void);
        let standing = record.moves.len();
        if standing == 0
            && let Some(mirrors) = self.mirrors.as_mut()
        {
            mirrors.plans.retain(|record| record.id != plan.id);
        }
        self.store_free.extend(voided);
        self.store_unordered = true;
        standing
    }

    /// **Commits the landed copies of up to `count` of `blocks`** (the room road's ask of a cached prefix, before any
    /// block of it is copied): each card block of the list with a landed live copy, that a holder holds and no row maps,
    /// takes every holder to its slot (named in [`Self::take_renamed`]) and is free. A copy whose card block a row maps
    /// stays a copy. Answers the moves committed. **The caller runs it at rest** (no pass in flight reads a freed block)
    /// and after every copy job that reads the freed blocks ([`Self::committable_mirrors`] names them first).
    pub fn commit_mirrors(&mut self, blocks: &[u32], count: usize) -> Vec<SpilledBlock> {
        let committable = self.committable_mirrors(blocks, count);
        let mut committed = Vec::with_capacity(committable.len());
        for physical in committable {
            let Some(moved) = self.take_live_mirror(physical) else {
                continue;
            };
            let holders = self
                .refs
                .get_mut(physical as usize)
                .map_or(0, std::mem::take);
            if let Some(count) = self.holder_count_mut(moved.store) {
                *count = holders;
            }
            self.note_renamed(physical, moved.store);
            self.free.push(physical);
            self.free_unordered = true;
            committed.push(moved);
        }
        committed
    }

    /// **The card blocks of `blocks` (up to `count`) whose landed copy a commit takes now** ([`Self::commit_mirrors`]):
    /// a holder holds each and no row maps it.
    #[must_use]
    pub fn committable_mirrors(&self, blocks: &[u32], count: usize) -> Vec<u32> {
        let Some(mirrors) = self.mirrors.as_ref() else {
            return Vec::new();
        };
        let rows = self.row_holders();
        blocks
            .iter()
            .copied()
            .filter(|&physical| {
                mirrors.of_card.get(&physical).is_some_and(|id| {
                    mirrors
                        .plans
                        .iter()
                        .any(|record| record.id == *id && record.landed)
                }) && rows.get(physical as usize).copied() == Some(0)
                    && self
                        .refs
                        .get(physical as usize)
                        .is_some_and(|holders| *holders > 0)
            })
            .take(count)
            .collect()
    }

    /// **The handle-only card blocks whose landed copy a commit takes now** (a fill-back's room, [`Self::commit_mirrors`] of
    /// them): up to `count` card blocks with a landed live copy that a holder holds and no row maps, lowest first.
    #[must_use]
    pub fn unmapped_mirrors(&self, count: usize) -> Vec<u32> {
        let Some(mirrors) = self.mirrors.as_ref() else {
            return Vec::new();
        };
        let cards: Vec<u32> = mirrors.of_card.keys().copied().collect();
        self.committable_mirrors(&cards, count)
    }

    /// **The card blocks a spill of `regions` (each `(region, before)`, as [`Self::spill`]) finds copied already**: up to
    /// `count` of the blocks the spill would pick, in its order, whose landed live copy stands
    /// ([`Self::commit_row_mirrors`] commits these).
    ///
    /// # Errors
    /// A region outside the geometry.
    pub fn row_mirrors(
        &self,
        regions: &[(usize, usize)],
        count: usize,
    ) -> CapacityResult<Vec<u32>> {
        Ok(self
            .row_mirror_picks(regions, count)?
            .into_iter()
            .map(|(_, _, physical)| physical)
            .collect())
    }

    /// **A spill of `regions` that takes the landed copies first, with no copy** (a record's room or a step's spill asked
    /// of a seat whose blocks a write-through copied): each block [`Self::row_mirrors`] names, up to `count`, takes its
    /// copy's slot, every holder with it (this row, the handles named in [`Self::take_renamed`]), and the card block is
    /// free. Answers each changed region's row to send and its moves, in [`Self::spill`]'s shape. **The caller runs it
    /// with no pass in flight** and after every copy job that reads the freed blocks.
    ///
    /// # Errors
    /// A region outside the geometry, with nothing moved.
    pub fn commit_row_mirrors(
        &mut self,
        regions: &[(usize, usize)],
        count: usize,
    ) -> CapacityResult<Vec<Spilled>> {
        let picks = self.row_mirror_picks(regions, count)?;
        let mut answers: Vec<Spilled> = Vec::new();
        for (region, block, physical) in picks {
            let Some(copy) = self.take_live_mirror(physical) else {
                continue;
            };
            let entry = self.entry_index(region, block)?;
            if let Some(cell) = self.entries.get_mut(entry) {
                *cell = copy.store;
            }
            let holders = self
                .refs
                .get_mut(physical as usize)
                .map_or(1, std::mem::take);
            if let Some(count) = self.holder_count_mut(copy.store) {
                *count = holders;
            }
            if holders > 1 {
                self.note_renamed(physical, copy.store);
            }
            self.free.push(physical);
            self.free_unordered = true;
            let moved = SpilledBlock {
                block,
                card: physical,
                store: copy.store,
            };
            match answers.last_mut() {
                Some((row, moves)) if row.region() == region => moves.push(moved),
                _ => answers.push((MappedRow::sent(0, None, region), vec![moved])),
            }
        }
        for (row, _) in &mut answers {
            let region = row.region();
            let held = self.filled.get(region).copied().unwrap_or(0);
            let _tail = self.fill_tail(region, held)?;
            *row = MappedRow::sent(
                self.row_offset_bytes(region)?,
                Some(self.row_le_bytes(region)?),
                region,
            );
        }
        Ok(answers)
    }

    /// [`Self::row_mirrors`]' picks, `(region, block, card block)` each, in the spill's order.
    fn row_mirror_picks(
        &self,
        regions: &[(usize, usize)],
        count: usize,
    ) -> CapacityResult<Vec<(usize, usize, u32)>> {
        let Some(mirrors) = self.mirrors.as_ref() else {
            return Ok(Vec::new());
        };
        if !self.spill_frozen || mirrors.of_card.is_empty() {
            return Ok(Vec::new());
        }
        let landed = |physical: u32| {
            mirrors.of_card.get(&physical).is_some_and(|id| {
                mirrors
                    .plans
                    .iter()
                    .any(|record| record.id == *id && record.landed)
            })
        };
        let rows = self.row_holders();
        let mut picks = Vec::new();
        for &(region, before) in regions {
            let index = self.geometry.region(region)?.index();
            if self.live_ring(index) {
                continue;
            }
            let held = self.filled.get(index).copied().unwrap_or(0);
            let frozen = self.frozen.get(index).copied().unwrap_or(0);
            for block in 0..before.min(held) {
                if picks.len() == count {
                    return Ok(picks);
                }
                let physical = self
                    .entries
                    .get(self.entry_index(index, block)?)
                    .copied()
                    .unwrap_or(super::UNMAPPED);
                if self.spills(physical, block >= frozen, Some(&rows)) && landed(physical) {
                    picks.push((index, block, physical));
                }
            }
        }
        Ok(picks)
    }

    /// **Splits off the live copies of `plan` whose card blocks are among `blocks`, at most `most` of them** (the room
    /// road asks one handle's blocks while a write-through of several is in flight, and only as many as it still lacks):
    /// those moves leave `plan` for a plan of their own, the same copies under a new id, which lands with them; the asked
    /// copies past `most` ride `plan` as copies. A voided move, or one whose card block another copy names now, stays.
    /// `None` where no move is asked or `most` is zero.
    pub fn split_mirror(
        &mut self,
        plan: &mut PlannedSpill,
        blocks: &[u32],
        most: usize,
    ) -> Option<PlannedSpill> {
        if plan.region != Self::MIRROR_REGION {
            return None;
        }
        let id = plan.id;
        let mirrors = self.mirrors.as_mut()?;
        let at = mirrors.plans.iter().position(|record| record.id == id)?;
        let record = mirrors.plans.get(at)?;
        let mut asked = 0_usize;
        let (taken, kept): (Vec<_>, Vec<_>) =
            record.moves.iter().copied().partition(|(moved, void)| {
                let takes = asked < most
                    && !void
                    && blocks.contains(&moved.card)
                    && mirrors.of_card.get(&moved.card) == Some(&id);
                asked += usize::from(takes);
                takes
            });
        if taken.is_empty() {
            return None;
        }
        let landed = record.landed;
        mirrors.last += 1;
        let split = mirrors.last;
        for (moved, _) in &taken {
            mirrors.of_card.insert(moved.card, split);
        }
        if let Some(record) = mirrors.plans.get_mut(at) {
            record.moves = kept;
        }
        mirrors.plans.push(MirrorPlan {
            id: split,
            landed,
            moves: taken.clone(),
        });
        plan.moves
            .retain(|moved| !taken.iter().any(|(gone, _)| gone.card == moved.card));
        Some(PlannedSpill {
            id: split,
            region: Self::MIRROR_REGION,
            moves: taken.into_iter().map(|(moved, _)| moved).collect(),
        })
    }

    /// **The store slots landed copies hold**: free store room a plan takes back ([`Self::take_store_slot`]).
    #[must_use]
    pub fn mirrored_slots(&self) -> usize {
        self.mirrors.as_ref().map_or(0, |mirrors| {
            mirrors
                .plans
                .iter()
                .filter(|record| record.landed)
                .map(|record| record.moves.len())
                .sum()
        })
    }

    /// Whether card block `physical` has a live copy, landed or in flight.
    #[must_use]
    pub fn is_mirrored(&self, physical: u32) -> bool {
        self.mirrors
            .as_ref()
            .is_some_and(|mirrors| mirrors.of_card.contains_key(&physical))
    }

    /// **The card blocks a write-through plan's commit would free** ([`Self::commit_spill`] of it): its live moves, landed
    /// or not; zero for a plan the table no longer holds.
    pub(super) fn held_by_mirror(&self, plan: &PlannedSpill) -> usize {
        self.mirrors
            .as_ref()
            .and_then(|mirrors| mirrors.plans.iter().find(|record| record.id == plan.id))
            .map_or(0, |record| {
                record.moves.iter().filter(|(_, void)| !void).count()
            })
    }

    /// **[`Self::commit_spill`] of a write-through plan** (one the room road waited for while its copies were in flight):
    /// it lands, then its live copies whose card blocks no row maps are committed as [`Self::commit_mirrors`] commits them;
    /// the rest stay copies.
    pub(super) fn commit_mirror_plan(&mut self, plan: PlannedSpill) -> Spilled {
        let cards: Vec<u32> = plan.moves.iter().map(|moved| moved.card).collect();
        let id = plan.id;
        self.land_mirror(plan);
        let own: Vec<u32> = cards
            .into_iter()
            .filter(|card| {
                self.mirrors
                    .as_ref()
                    .is_some_and(|mirrors| mirrors.of_card.get(card) == Some(&id))
            })
            .collect();
        let committed = self.commit_mirrors(&own, usize::MAX);
        (MappedRow::sent(0, None, Self::NO_REGION), committed)
    }

    /// **Ends a write-through plan**: each move's card block has no copy any more, and its slot goes back
    /// (`give_back`), or stays reserved for the table's life where a copy may still write it (a queue lost uncertainly).
    pub(super) fn end_mirror_plan(&mut self, plan: &PlannedSpill, give_back: bool) {
        let Some(mirrors) = self.mirrors.as_mut() else {
            return;
        };
        let Some(at) = mirrors.plans.iter().position(|record| record.id == plan.id) else {
            return;
        };
        let record = mirrors.plans.remove(at);
        for (moved, _) in record.moves {
            if mirrors.of_card.get(&moved.card) == Some(&record.id) {
                mirrors.of_card.remove(&moved.card);
            }
            if give_back {
                self.store_free.push(moved.store);
                self.store_unordered = true;
            }
        }
    }

    /// **Card block `physical` leaves its place** (given back, spilled, relocated or renumbered): its copy is void. A
    /// landed copy's slot goes back now; one in flight goes back at its landing ([`Self::land_mirror`]).
    pub(super) fn void_mirror(&mut self, physical: u32) {
        let Some(mirrors) = self.mirrors.as_mut() else {
            return;
        };
        let Some(id) = mirrors.of_card.remove(&physical) else {
            return;
        };
        let Some(record) = mirrors.plans.iter_mut().find(|record| record.id == id) else {
            return;
        };
        let Some(at) = record
            .moves
            .iter()
            .position(|(moved, void)| moved.card == physical && !void)
        else {
            return;
        };
        if !record.landed {
            if let Some((_, void)) = record.moves.get_mut(at) {
                *void = true;
            }
            return;
        }
        let (moved, _) = record.moves.remove(at);
        if record.moves.is_empty() {
            mirrors.plans.retain(|record| record.id != id);
        }
        self.store_free.push(moved.store);
        self.store_unordered = true;
    }

    /// **A store slot for a plan**: the lowest free one, else the slot of the oldest landed copy, taken back (its card
    /// block stays the holders', uncopied). `None` where the store has neither.
    pub(super) fn take_store_slot(&mut self) -> Option<u32> {
        if let Some(slot) = self.store_free.pop() {
            return Some(slot);
        }
        let physical = self.mirrors.as_ref().and_then(|mirrors| {
            mirrors
                .plans
                .iter()
                .find(|record| record.landed && !record.moves.is_empty())
                .and_then(|record| record.moves.first())
                .map(|(moved, _)| moved.card)
        })?;
        self.take_live_mirror(physical).map(|moved| moved.store)
    }

    /// **Removes card block `physical`'s landed live copy**, answering its move; the slot is the caller's.
    fn take_live_mirror(&mut self, physical: u32) -> Option<SpilledBlock> {
        let mirrors = self.mirrors.as_mut()?;
        let id = *mirrors.of_card.get(&physical)?;
        let record = mirrors
            .plans
            .iter_mut()
            .find(|record| record.id == id && record.landed)?;
        let at = record
            .moves
            .iter()
            .position(|(moved, _)| moved.card == physical)?;
        let (moved, _) = record.moves.remove(at);
        if record.moves.is_empty() {
            mirrors.plans.retain(|record| record.id != id);
        }
        mirrors.of_card.remove(&physical);
        Some(moved)
    }
}

#[cfg(test)]
mod tests {
    use super::super::{BlockTable, CacheGeometry};

    /// A pooled table of 8 card blocks and a store of `store` slots, frozen blocks spilling; region 0 maps four blocks
    /// and a handle holds them.
    fn published(store: usize) -> (BlockTable, Vec<u32>) {
        let geometry = CacheGeometry::new(256, 2, 8, 16).expect("a geometry");
        let mut table = BlockTable::pooled(geometry, 8).expect("a pool");
        table.add_store(store).expect("a store");
        table.spill_frozen_blocks();
        table.map_through(0, 64).expect("four blocks");
        let handle = table.share(0, 4).expect("a handle");
        (table, handle)
    }

    /// **A mirror frees nothing until it is asked, and its landed slots are store room** (the module's doc): the plan
    /// copies the handle's four blocks while the row maps them, the card keeps them, the spill plans hold none of them,
    /// and once landed the four slots read as free store room.
    ///
    /// **Mutation caught:** a mirror counted among the spills' held blocks (`held_by_spills` reads 4), or landed slots
    /// left out of the store's free room (`store_free` reads 0).
    #[test]
    fn held_by_spills_leaves_mirrors_out() {
        let (mut table, handle) = published(4);
        let plan = table.plan_handle_mirror(&handle, 8).expect("a plan");
        assert_eq!(plan.moves().len(), 4);
        assert_eq!(table.held_by_spills(), 0);
        assert_eq!(table.free_blocks(), 4);
        assert_eq!(table.store_free(), 0, "the copies are in flight");
        assert_eq!(table.land_mirror(plan), 4);
        assert_eq!(table.held_by_spills(), 0);
        assert_eq!(table.store_free(), 4, "landed copies are room");
        assert_eq!(table.mirrored_slots(), 4);
        // a second plan copies nothing again
        let again = table.plan_handle_mirror(&handle, 8).expect("a plan");
        assert!(again.is_empty());
        table.cancel_spill(again);
    }

    /// **A commit frees only the landed copies no row maps; the rest stay copies** (a seat that attached the prefix
    /// keeps reading the card block): with the seat still mapping the handle's blocks nothing commits; once it is
    /// released all four commit in one call, the handle renamed to the slots and the card blocks free, no copy made.
    ///
    /// **Mutation caught:** a committed block a row still maps (the first commit frees four), or no rename of the
    /// handle (`take_renamed` is empty).
    #[test]
    fn a_mirror_keeps_a_block_a_row_attached() {
        let (mut table, handle) = published(4);
        let plan = table.plan_handle_mirror(&handle, 8).expect("a plan");
        table.land_mirror(plan);
        assert!(
            table.commit_mirrors(&handle, 8).is_empty(),
            "the row maps them"
        );
        assert_eq!(table.mirrored_slots(), 4);
        table.release(0).expect("the seat is gone");
        let committed = table.commit_mirrors(&handle, 8);
        assert_eq!(committed.len(), 4);
        assert_eq!(table.free_blocks(), 8);
        assert_eq!(table.mirrored_slots(), 0);
        assert_eq!(table.store_free(), 0, "the handle holds the slots");
        let renamed = table.take_renamed();
        assert_eq!(renamed.len(), 4);
        assert!(
            renamed
                .iter()
                .all(|(card, slot)| table.is_store(*slot) && !table.is_store(*card))
        );
    }

    /// **A card block that leaves its place voids its copy, and a spill takes a landed copy's slot back**: the handle
    /// dropped while its copies are in flight frees its card blocks at once and its slots only at the landing; a landed
    /// copy's slot is taken by a spill of another region when the store's free list is empty.
    ///
    /// **Mutation caught:** a slot given back before its copy landed (`store_free` reads 2 under the copies), a void copy
    /// still standing after its landing (`mirrored_slots` reads 2), or a spill refused room a copy held (no move).
    #[test]
    fn a_dropped_handle_voids_its_copies_and_a_spill_takes_a_copys_slot() {
        let (mut table, handle) = published(2);
        table.release(0).expect("the seat is gone");
        let plan = table.plan_handle_mirror(&handle, 2).expect("a plan");
        assert_eq!(plan.moves().len(), 2);
        table.unshare(&handle).expect("dropped");
        assert_eq!(table.free_blocks(), 8);
        assert_eq!(
            table.store_free(),
            0,
            "the copies may still write the slots"
        );
        assert_eq!(table.land_mirror(plan), 0);
        assert_eq!((table.store_free(), table.mirrored_slots()), (2, 0));
        // a landed copy's slot is a spill's to take
        let (mut table, handle) = published(2);
        let plan = table.plan_handle_mirror(&handle, 2).expect("a plan");
        table.land_mirror(plan);
        table.map_through(1, 48).expect("three blocks");
        let (_, spilled) = table.spill(1, 2, 3).expect("a spill");
        assert_eq!(spilled.len(), 2, "the copies' slots were taken back");
        assert_eq!(table.mirrored_slots(), 0);
        assert!(table.commit_mirrors(&handle, 4).is_empty());
    }

    /// **A spill of a row takes its landed copies with no copy** (a record's room asked of a seat that attached a
    /// written-through prefix): the four blocks the row and the handle hold move to their copies' slots, the row names the
    /// slots, the handle is renamed and the card blocks are free; a copy still in flight is no spill's.
    ///
    /// **Mutation caught:** a copy in flight committed (the first call moves four), or the handle not renamed
    /// (`take_renamed` is empty).
    #[test]
    fn a_rows_spill_takes_its_landed_copies() {
        let (mut table, handle) = published(4);
        let plan = table.plan_handle_mirror(&handle, 8).expect("a plan");
        assert!(table.row_mirrors(&[(0, 4)], 8).expect("picks").is_empty());
        assert!(
            table
                .commit_row_mirrors(&[(0, 4)], 8)
                .expect("a commit")
                .is_empty(),
            "the copies are in flight"
        );
        table.land_mirror(plan);
        assert_eq!(table.row_mirrors(&[(0, 4)], 3).expect("picks").len(), 3);
        let spilled = table.commit_row_mirrors(&[(0, 4)], 8).expect("a commit");
        assert_eq!(spilled.len(), 1);
        let (row, moves) = &spilled[0];
        assert_eq!(moves.len(), 4);
        assert!(row.to_send().is_some());
        assert_eq!(table.free_blocks(), 8);
        assert_eq!(table.mirrored_slots(), 0);
        assert!((0..4).all(|block| {
            table
                .mapped(0, block)
                .expect("the row")
                .is_some_and(|physical| table.is_store(physical))
        }));
        assert_eq!(table.take_renamed().len(), 4);
    }

    /// **A handle-only block's landed copy is a fill's room**: with the seat mapping the blocks none is offered; once it
    /// is gone all four are.
    ///
    /// **Mutation caught:** a block a row maps offered (the first read answers four).
    #[test]
    fn unmapped_mirrors_leave_a_mapped_block_out() {
        let (mut table, handle) = published(4);
        let plan = table.plan_handle_mirror(&handle, 8).expect("a plan");
        table.land_mirror(plan);
        assert!(table.unmapped_mirrors(8).is_empty());
        table.release(0).expect("the seat is gone");
        assert_eq!(table.unmapped_mirrors(8).len(), 4);
        assert_eq!(table.unmapped_mirrors(2).len(), 2);
    }

    /// **A split takes only the asked handle's live copies** (the review of 2f32b6b5a, its Medium 1): one write-through of
    /// two handles' blocks, the second handle dropped and one of its card blocks mapped again by a row, is asked for every
    /// block of both; only the first handle's four moves leave, the voided ones stay with the write-through, and both
    /// plans land.
    ///
    /// **Mutation caught:** a voided move or another copy's block taken (the split moves five or seven), or the split's
    /// moves still counted on the write-through (its `held_by_spill` reads seven).
    #[test]
    fn a_split_takes_the_asked_live_copies_alone() {
        let (mut table, first) = published(8);
        table.map_through(1, 48).expect("three blocks");
        let second = table.share(1, 3).expect("a handle");
        let both: Vec<u32> = first.iter().chain(second.iter()).copied().collect();
        let mut plan = table.plan_handle_mirror(&both, 8).expect("a plan");
        assert_eq!(plan.moves().len(), 7);
        table.release(1).expect("the second seat is gone");
        table.unshare(&second).expect("dropped");
        table.map_through(1, 16).expect("a block again");
        let asked = table.split_mirror(&mut plan, &both, 8).expect("a split");
        assert_eq!(asked.moves().len(), 4);
        assert!(
            asked
                .moves()
                .iter()
                .all(|moved| first.contains(&moved.card))
        );
        assert_eq!(table.held_by_spill(&asked), 4);
        assert_eq!(table.held_by_spill(&plan), 0);
        assert!(table.split_mirror(&mut plan, &both, 8).is_none());
        assert_eq!(table.land_mirror(asked), 4);
        assert_eq!(table.land_mirror(plan), 0);
        assert_eq!(table.mirrored_slots(), 4);
    }
}
