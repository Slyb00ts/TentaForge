// =============================================================================
// File: stored_lanes.rs
// Description: A stored block's part kept on the card (ADR-0069 amendment of 2026-12-13): where a copy into a store slot
//              lands on the card too, the landing job that copies the parts already stored onto the card once their map
//              is made, and the reach below which a step reads a stored block's part on the card.
// Example: if let Some((arena, at, bytes)) = lanes.card_part(copy.dst, copy.bytes) { /* the card's copy too */ }
// =============================================================================

//! **The rule.** A device keeps a part of every stored block on the card (NVIDIA's `Stream` engine: each QSA layer's
//! indexer lane) in arenas indexed by the block id, so a store slot's part lies at the slot's own id. The pool's hold
//! ([`crate::StoredHold`]) maps those parts once no seat writes its prompt; then:
//!
//! - **A copy into a store slot's part writes the card's copy too** where the slot is mapped
//!   ([`StoredLanes::card_part`]), in the same submission, so the two land together.
//! - **A landing** ([`StoredLanes::landing_copies`]: a stored part copied onto itself, the card's copy alone) copies the
//!   parts already stored when their map was made, a job of the card's one job table. Every job of a card runs on one
//!   copy queue in submission order, so a spill submitted before the map (no card copy of its own) lands before the
//!   landing reads its host bytes, and one submitted after it writes its card copy itself: whichever is fed first, the
//!   card's copy ends as the store's. The landing reads the slots the store held at its start ([`LaneLanding::next`]);
//!   a slot past them is free then, and whatever writes it later does so with the map made. **A synchronous copy (on the
//!   compute stream, outside the job table) into a slot the landing in flight covers waits for the landing first**
//!   ([`StoredLanes::landing_covers`]): the landing may read the slot's old host bytes before that copy writes them and
//!   land them after it, over the new card copy (a free hole below the store's extent is reused so).
//! - **The reach** ([`LaneLanding::reach`]): a step reads a stored part on the card below it and over the link past it,
//!   the same bits either way. It rises only once the landing job is done, so no step waits for a landing: until it
//!   lands, the step reads the store where it lies.

use crate::place::{ArenaId, CopyOp, Loc};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

/// **The stored parts' arenas on the card, as every copy reads them**: the arenas (`first_arena..first_arena + lanes`),
/// the first store id, a part's bytes a block, the store slots mapped on the card and the slots the landing in flight
/// covers (shared by every view).
#[derive(Clone, Debug)]
pub struct StoredLanes {
    first_arena: u32,
    lanes: u32,
    resident: u32,
    part_bytes: u64,
    mapped: Arc<AtomicU32>,
    /// The landing in flight's slots `from << 32 | to`, zero for none.
    landing: Arc<AtomicU64>,
}

impl StoredLanes {
    /// The parts of `lanes` arenas from `first_arena`, store ids from `resident`, `part_bytes` a block; nothing mapped.
    #[must_use]
    pub fn new(first_arena: u32, lanes: u32, resident: u32, part_bytes: u64) -> Self {
        Self {
            first_arena,
            lanes,
            resident,
            part_bytes,
            mapped: Arc::new(AtomicU32::new(0)),
            landing: Arc::new(AtomicU64::new(0)),
        }
    }

    /// The first store id.
    #[must_use]
    pub const fn resident(&self) -> u32 {
        self.resident
    }

    /// The bytes of one block's part in one arena.
    #[must_use]
    pub const fn part_bytes(&self) -> u64 {
        self.part_bytes
    }

    /// The store slots mapped on the card, from the store's first.
    #[must_use]
    pub fn mapped(&self) -> u32 {
        self.mapped.load(Ordering::Acquire)
    }

    /// **The store slots mapped on the card**: raised once a map is made (before a landing is planned over it), lowered
    /// before a map is given back.
    pub fn set_mapped(&self, slots: u32) {
        self.mapped.store(slots, Ordering::Release);
    }

    /// **The card's part of a copy into a store slot's part**: `(arena, byte in the arena's id-indexed buffer, bytes)`,
    /// the copy's prefix inside the mapped slots. `None` for a copy into no stored part, or wholly past the map.
    #[must_use]
    pub fn card_part(&self, dst: Loc, bytes: u64) -> Option<(ArenaId, u64, u64)> {
        let Loc::Block {
            arena,
            block,
            offset,
        } = dst
        else {
            return None;
        };
        if arena.0 < self.first_arena
            || arena.0 >= self.first_arena + self.lanes
            || block < self.resident
        {
            return None;
        }
        let start = u64::from(block)
            .checked_mul(self.part_bytes)?
            .checked_add(offset)?;
        let end = start.checked_add(bytes)?;
        let mapped =
            (u64::from(self.resident) + u64::from(self.mapped())).checked_mul(self.part_bytes)?;
        let card_end = end.min(mapped);
        (card_end > start).then(|| (arena, start, card_end - start))
    }

    /// **Whether a copy of `bytes` into `dst` writes a slot the landing in flight covers**: a synchronous copy that
    /// does waits for the landing first (the module's rule). `false` with no landing in flight, or for a copy into no
    /// stored part.
    #[must_use]
    pub fn landing_covers(&self, dst: Loc, bytes: u64) -> bool {
        let landing = self.landing.load(Ordering::Acquire);
        let (from, to) = ((landing >> 32) as u32, landing as u32);
        let Loc::Block {
            arena,
            block,
            offset,
        } = dst
        else {
            return false;
        };
        if from >= to
            || arena.0 < self.first_arena
            || arena.0 >= self.first_arena + self.lanes
            || block < self.resident
            || bytes == 0
        {
            return false;
        }
        let part = self.part_bytes.max(1);
        let first = u64::from(block - self.resident) + offset / part;
        let last = u64::from(block - self.resident) + (offset + bytes - 1) / part;
        first < u64::from(to) && last >= u64::from(from)
    }

    /// The landing in flight's slots, `None` when it ended ([`LaneLanding`] states them).
    fn set_landing(&self, slots: Option<(u32, u32)>) {
        let word = slots.map_or(0, |(from, to)| u64::from(from) << 32 | u64::from(to));
        self.landing.store(word, Ordering::Release);
    }

    /// **Whether `copy` is a landing**: a stored part copied onto itself, which writes the card's copy alone.
    #[must_use]
    pub fn is_landing(copy: &CopyOp) -> bool {
        copy.src == copy.dst
    }

    /// **The landing copies of store slots `from..to`**: one an arena and run, each at most `most_bytes`, a run cut
    /// where `piece(arena, slot, count)` says a piece of the store ends (the slots it keeps whole from `slot`).
    pub fn landing_copies(
        &self,
        (from, to): (u32, u32),
        most_bytes: u64,
        piece: impl Fn(u32, u32, u32) -> u32,
    ) -> Vec<CopyOp> {
        let most = u32::try_from((most_bytes / self.part_bytes.max(1)).max(1)).unwrap_or(u32::MAX);
        let mut copies = Vec::new();
        for arena in self.first_arena..self.first_arena + self.lanes {
            let mut slot = from;
            while slot < to {
                let wanted = (to - slot).min(most);
                let count = piece(arena, slot, wanted).clamp(1, wanted);
                let place = Loc::Block {
                    arena: ArenaId(arena),
                    block: self.resident + slot,
                    offset: 0,
                };
                copies.push(CopyOp {
                    dst: place,
                    src: place,
                    bytes: u64::from(count) * self.part_bytes,
                });
                slot += count;
            }
        }
        copies
    }
}

/// **The landing of the stored parts**: the slots landed (the reach past the card's blocks), and the job in flight with
/// the map it lands up to.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LaneLanding {
    landed: u32,
    in_flight: Option<(u64, u32)>,
}

impl LaneLanding {
    /// The store slots landed, from the store's first.
    #[must_use]
    pub const fn landed(&self) -> u32 {
        self.landed
    }

    /// The landing job in flight, `None` for none.
    #[must_use]
    pub fn in_flight(&self) -> Option<u64> {
        self.in_flight.map(|(id, _)| id)
    }

    /// **The slots to land now**: those the store held when `extent` was read (one past its highest held slot) inside
    /// the `mapped` slots, past what landed; `None` while a landing is in flight, and where none is held past what
    /// landed the map lands at once (a slot past the store's held ones is free, and written with the map made).
    pub fn next(&mut self, mapped: u32, extent: u32) -> Option<(u32, u32)> {
        if self.in_flight.is_some() || self.landed >= mapped {
            return None;
        }
        let to = extent.min(mapped);
        if to <= self.landed {
            self.landed = mapped;
            return None;
        }
        Some((self.landed, to))
    }

    /// **A landing job `id` started** over [`Self::next`]'s `slots`, with `mapped` slots mapped: done, it lands them
    /// all. `lanes` names the slots it covers to every synchronous copy ([`StoredLanes::landing_covers`]).
    pub fn start(&mut self, lanes: &StoredLanes, id: u64, mapped: u32, slots: (u32, u32)) {
        self.in_flight = Some((id, mapped));
        lanes.set_landing(Some(slots));
    }

    /// **The landing job is done**: the map it was planned over has landed.
    pub fn finish(&mut self, lanes: &StoredLanes) {
        if let Some((_, mapped)) = self.in_flight.take() {
            self.landed = self.landed.max(mapped);
        }
        lanes.set_landing(None);
    }

    /// **The landing job ended moving nothing** (its queue failed, or it was cancelled and drained): nothing more
    /// landed.
    pub fn cancel(&mut self, lanes: &StoredLanes) {
        self.in_flight = None;
        lanes.set_landing(None);
    }

    /// **The map is cut to `mapped` slots** (the store quiet, no landing in flight): what landed past it goes.
    pub fn cut(&mut self, mapped: u32) {
        self.landed = self.landed.min(mapped);
    }

    /// **The block ids a step reads a stored part of on the card**: the card's blocks and the landed slots.
    #[must_use]
    pub const fn reach(&self, resident: u32) -> u32 {
        resident + self.landed
    }
}

#[cfg(test)]
#[path = "stored_lanes_tests.rs"]
mod tests;
