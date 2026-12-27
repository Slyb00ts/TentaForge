// =============================================================================
// File: nano/extents.rs
// Description: The extents of a NemoChonk Nano pool: which seats and prefix handles hold each, the copy a seat writes into where
//              its last one is another's, and the buffers as a pass borrows them.
// Example: extents.grow((&mut pool, device), seat, held, end)?;
// =============================================================================

//! **An extent is one block of the shared table** ([`BlockTable`]), of [`LIMIT`] positions. A seat's row names its own, a prefix
//! handle is one more holder of them (ABI group 28), and an extent nobody holds gives its buffer and its record back.
//!
//! A handle ends inside an extent nearly always. The seat that wrote it writes on behind that end, for a holder reads none but
//! the rows under its own; a seat that attached the handle takes a copy as it grows past it ([`SeatExtents::grow`]). So an extent
//! has one writer, and no row is written twice.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

use tenta_cache::CapacityRefusal;
use tenta_cache::capacity::{BlockTable, CacheGeometry};

use crate::device::{MetalBuffer, MetalDevice};
use crate::nano_price::{
    HEAD_BLOCK, INDEX, LIMIT, RECORD, extent_bytes, extent_record_bytes, extents, index_at,
    plane_at,
};
use crate::refusal::{AppleRefusal, AppleResult};
use crate::seats::SeatPool;

use super::take_record;

pub(super) struct SeatExtents {
    table: BlockTable,
    /// The buffer of every extent somebody holds, by its number in the table.
    made: Vec<Option<MetalBuffer>>,
    /// Whether the last extent of a seat is one that another seat writes.
    attached: Vec<bool>,
    /// Whether each holds rows of the prediction head beside the target's.
    head: bool,
    /// What one is charged.
    bytes: u64,
}

/// **The extents a pass borrows**, each once however many of its seats share it.
#[derive(Default)]
pub(super) struct LentExtents {
    pub(super) buffers: Vec<MetalBuffer>,
    places: BTreeMap<u32, usize>,
}

fn refused(error: CapacityRefusal) -> AppleRefusal {
    AppleRefusal::NotComputed(format!("NemoChonk Nano's extents: {error}"))
}

/// The bytes of some rows of one block of an extent: its keys and values, and its index.
fn rows_of(block: usize, rows: &Range<usize>) -> [Range<usize>; 2] {
    [(plane_at(block), RECORD), (index_at(block), INDEX)]
        .map(|(at, width)| at + rows.start * width..at + rows.end * width)
}

/// The first `rows` positions of an extent, from one into another.
fn copy_rows(from: &MetalBuffer, to: &mut MetalBuffer, rows: usize) {
    let (from, to) = (from.as_bytes(), to.as_bytes_mut());
    let blocks = from.len() / plane_at(1);
    for own in (0..blocks).flat_map(|block| rows_of(block, &(0..rows))) {
        to[own.clone()].copy_from_slice(&from[own]);
    }
}

impl SeatExtents {
    /// At most `most` extents in pages of `page` bytes, for `seats` seats of `window` positions and their handles.
    pub(super) fn new(seats: usize, window: usize, most: usize, page: u64) -> AppleResult<Self> {
        let positions = window.next_multiple_of(LIMIT);
        let geometry = CacheGeometry::new(positions, seats, 1, LIMIT).map_err(refused)?;
        let most = most.clamp(1, seats * extents(window));
        let table = BlockTable::pooled(geometry, most).map_err(refused)?;
        let made = (0..most).map(|_| None).collect();
        Ok(Self {
            table,
            made,
            attached: vec![false; seats],
            head: false,
            bytes: extent_record_bytes(page, false),
        })
    }

    /// **From here on every extent has rows of the prediction head**, or none has. Refused, with `false`, while a seat or a handle
    /// holds one: those stay what they are, and rows of a head in them are the rows of the head that wrote them.
    pub(super) fn hold_the_head(&mut self, head: bool, page: u64) -> bool {
        let empty = self.in_use() == 0;
        if empty {
            (self.head, self.bytes) = (head, extent_record_bytes(page, head));
        }
        empty
    }

    /// Whether every extent has rows of a prediction head, attached or not.
    pub(super) const fn holds_the_head(&self) -> bool {
        self.head
    }

    /// What one is charged.
    pub(super) const fn charged(&self) -> u64 {
        self.bytes
    }

    /// The positions `seat`, which holds `held`, may write without another extent.
    pub(super) fn reach(&self, seat: usize, held: usize) -> usize {
        if self.lacking(seat, held, held + 1) > 0 {
            return held;
        }
        self.held(seat) * LIMIT
    }

    /// Makes the head's rows of some `positions` of `seat` ones that say nothing.
    pub(super) fn blank(&mut self, seat: usize, positions: Range<usize>) {
        if !self.head {
            return;
        }
        for (at, own) in self.row(seat).into_iter().enumerate() {
            let first = positions.start.max(at * LIMIT);
            let end = positions.end.min((at + 1) * LIMIT);
            if let (true, Some(extent)) = (first < end, &mut self.made[own as usize]) {
                for bytes in rows_of(HEAD_BLOCK, &(first - at * LIMIT..end - at * LIMIT)) {
                    extent.as_bytes_mut()[bytes].fill(0);
                }
            }
        }
    }

    /// The extents seats and handles hold.
    pub(super) fn in_use(&self) -> usize {
        self.table.blocks_in_use()
    }

    /// The extents nobody holds.
    pub(super) fn free(&self) -> usize {
        self.table.free_blocks()
    }

    /// The extents `seat` holds.
    pub(super) fn held(&self, seat: usize) -> usize {
        self.table.held(seat).unwrap_or(0)
    }

    /// Their numbers in the table, in order.
    fn row(&self, seat: usize) -> Vec<u32> {
        let held = 0..self.held(seat);
        let row = held.map_while(|at| self.table.mapped(seat, at).ok().flatten());
        row.collect()
    }

    /// The positions of `seat` that lie in extents it shares, or shared.
    pub(super) fn shared_positions(&self, seat: usize) -> usize {
        self.table.frozen_positions(seat).unwrap_or(0)
    }

    /// The extent of another writer into which the row behind the `held` positions of `seat` would go.
    fn attached_behind(&self, seat: usize, held: usize) -> Option<u32> {
        let attached = self.attached.get(seat).copied().unwrap_or(false);
        let own = self.table.mapped(seat, held / LIMIT).ok().flatten();
        own.filter(|_| attached && !held.is_multiple_of(LIMIT))
    }

    /// **The extents `seat`, which holds `held` positions, lacks to hold `positions`**, the copy of another's among them.
    pub(super) fn lacking(&self, seat: usize, held: usize, positions: usize) -> usize {
        let other = self
            .attached_behind(seat, held)
            .filter(|_| positions > held);
        let copied = other.is_some_and(|own| self.table.holders(own) > 1);
        extents(positions).saturating_sub(self.held(seat)) + usize::from(copied)
    }

    /// **Holds extents for `positions` positions of `seat`**, which holds `held`: all of them, or no more than before.
    pub(super) fn grow(
        &mut self,
        (pool, device): (&mut SeatPool, &MetalDevice),
        seat: usize,
        held: usize,
        positions: usize,
    ) -> AppleResult<()> {
        let lacking = self.lacking(seat, held, positions);
        if lacking > self.free() {
            return Err(AppleRefusal::BudgetShort {
                asked: self.bytes,
                free: 0,
            });
        }
        let mut made = Vec::with_capacity(lacking);
        while made.len() < lacking {
            match take_record(pool, device, self.bytes, &[extent_bytes(self.head)]) {
                Ok(own) => made.extend(own),
                Err(refusal) => {
                    while made.pop().is_some() {
                        pool.release_record(self.bytes)?;
                    }
                    return Err(refusal);
                }
            }
        }
        let reach = extents(positions).max(self.held(seat));
        if let Some(last) = self
            .attached_behind(seat, held)
            .filter(|_| positions > held)
        {
            if self.table.holders(last) > 1 {
                let from = self.made[last as usize].take();
                let mut own = made.pop();
                if let (Some(from), Some(to)) = (&from, &mut own) {
                    copy_rows(from, to, held % LIMIT);
                }
                self.made[last as usize] = from;
                // the last one it holds, for it attached no more and has not grown since
                let before = held / LIMIT * LIMIT;
                self.table.truncate(seat, before).map_err(refused)?;
                self.table
                    .map_through(seat, before + LIMIT)
                    .map_err(refused)?;
                let taken = self.table.mapped(seat, held / LIMIT).map_err(refused)?;
                self.made[taken.ok_or(AppleRefusal::OutOfRange)? as usize] = own;
            }
            self.attached[seat] = false;
        }
        self.table
            .map_through(seat, reach * LIMIT)
            .map_err(refused)?;
        for own in self.row(seat) {
            let place = &mut self.made[own as usize];
            if place.is_none() {
                *place = made.pop();
            }
        }
        Ok(())
    }

    /// Gives back the extents of `seat` behind its first `kept`, and answers how many nobody holds any more.
    pub(super) fn keep(
        &mut self,
        pool: &mut SeatPool,
        seat: usize,
        kept: usize,
    ) -> AppleResult<usize> {
        if self.held(seat) <= kept {
            return Ok(0);
        }
        self.table.truncate(seat, kept * LIMIT).map_err(refused)?;
        self.attached[seat] &= kept > 0;
        self.give_back(pool)
    }

    /// Gives back what nobody holds any more.
    fn give_back(&mut self, pool: &mut SeatPool) -> AppleResult<usize> {
        let mut given = 0;
        for (own, made) in (0..).zip(&mut self.made) {
            if made.is_some() && self.table.holders(own) == 0 {
                *made = None;
                pool.release_record(self.bytes)?;
                given += 1;
            }
        }
        Ok(given)
    }

    // ---- prefix handles --------------------------------------------------------------------------

    /// **Another holder of the extents under the first `positions` of `seat`**, which it has written, and their numbers. The
    /// seat goes on in them.
    pub(super) fn share(&mut self, seat: usize, positions: usize) -> AppleResult<Vec<u32>> {
        self.table.share(seat, extents(positions)).map_err(refused)
    }

    /// `seat`, which holds none, holds the extents a handle of `positions` names, and writes in none of them.
    pub(super) fn adopt(
        &mut self,
        seat: usize,
        positions: usize,
        shared: &[u32],
    ) -> AppleResult<()> {
        self.table.adopt(seat, shared).map_err(refused)?;
        self.attached[seat] = !positions.is_multiple_of(LIMIT);
        Ok(())
    }

    /// Gives a handle's extents back, and answers how many nobody holds any more.
    pub(super) fn unshare(&mut self, pool: &mut SeatPool, shared: &[u32]) -> AppleResult<usize> {
        self.table.unshare(shared).map_err(refused)?;
        self.give_back(pool)
    }

    /// How many extents handles hold and no seat does.
    pub(super) fn held_by_handles(&self) -> usize {
        let seats = (0..self.attached.len()).flat_map(|seat| self.row(seat));
        self.in_use() - seats.collect::<BTreeSet<_>>().len()
    }

    /// How many extents a handle of `shared` and the `seat` each hold alone.
    pub(super) fn held_alone(&self, shared: &[u32], seat: usize) -> [usize; 2] {
        let seat = self.table.region_last_held(seat).unwrap_or(0);
        [self.table.last_held_of(shared), seat]
    }

    // ---- a pass ----------------------------------------------------------------------------------

    /// Moves the extents of `seat` to those `lent`, and answers where they lie there, in order.
    pub(super) fn lend(&mut self, seat: usize, lent: &mut LentExtents) -> Vec<usize> {
        let mut places = Vec::with_capacity(self.held(seat));
        for own in self.row(seat) {
            if let Some(buffer) = self.made[own as usize].take() {
                lent.places.insert(own, lent.buffers.len());
                lent.buffers.push(buffer);
            }
            places.extend(lent.places.get(&own));
        }
        places
    }

    /// Takes them back.
    pub(super) fn take_back(&mut self, lent: LentExtents) {
        let mut buffers = lent.buffers.into_iter().map(Some).collect::<Vec<_>>();
        for (own, place) in lent.places {
            self.made[own as usize] = buffers.get_mut(place).and_then(Option::take);
        }
    }

    /// Tests: the buffers of `seat`, in order.
    #[cfg(test)]
    pub(super) fn of_seat(&self, seat: usize) -> impl Iterator<Item = &MetalBuffer> {
        let row = self.row(seat).into_iter();
        row.filter_map(|own| self.made[own as usize].as_ref())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PAGE: u64 = 16_384;

    /// **Mutation:** answer whether the extents have such rows already: a second head reads those the first one wrote.
    #[test]
    fn extents_that_are_held_take_no_other_head() {
        let mut extents = SeatExtents::new(2, 4 * LIMIT, 8, PAGE).expect("a pool");
        let [plain, headed] = [false, true].map(|head| extent_record_bytes(PAGE, head));
        assert!(plain < headed);
        assert!(extents.hold_the_head(true, PAGE));
        assert_eq!(extents.charged(), headed);
        extents.table.map_through(0, LIMIT).expect("an extent");
        let shared = extents.share(0, LIMIT).expect("a handle");
        extents.table.truncate(0, 0).expect("a seat that ends");
        assert_eq!(extents.in_use(), 1);
        // the head goes and another comes while the handle stands
        for head in [false, true] {
            assert!(!extents.hold_the_head(head, PAGE), "head={head}");
            assert!(extents.holds_the_head());
            assert_eq!(extents.charged(), headed);
        }
        extents.table.unshare(&shared).expect("the handle goes");
        assert!(extents.hold_the_head(false, PAGE));
        assert!(!extents.holds_the_head());
        assert_eq!(extents.charged(), plain);
        assert!(extents.hold_the_head(true, PAGE));
    }
}
