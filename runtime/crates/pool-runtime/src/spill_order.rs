// =============================================================================
// File: spill_order.rs
// Description: The one spill order of ADR-0069 section 3 (slice 2b-5, decided change a): idle unpinned seats, the tiered request's gives, then the asking seat's own blocks below the block its step writes, then the other live unpinned seats, then the pinned seats idle or live, each class least recently mapped first, a seat a move holds or with nothing below its keep tail never in it.
// Example: let order = spill_order(&[(seat, write_block)], &holds); for class in order.classes() { /* spill */ }
// =============================================================================

//! **One order on every road** (ADR-0069 section 3, amended 2026-11-18; the step 2b plan's slice
//! 2b-5, `evidence/TF-P02-104/adr0069-step2b-plan-20261119.md`):
//!
//! 1. idle unpinned seats' unshared blocks, least recently mapped first;
//! 2. the tiered request's blocks above its floor, where the store is the device's lowest tier
//!    and one live request is promised its slots (decision 9 of the amendment of 2026-11-23:
//!    that request gives way; pinned or not, as the table counts them in every other request's
//!    room, `BlockTable::tier_gives`);
//! 3. the asking seat's own oldest unshared blocks below the block its step writes, pinned or not;
//! 4. the other live unpinned seats' blocks below their keep tails, least recently mapped first;
//! 5. the pinned seats, idle or live, below their keep tails, least recently mapped first.
//!
//! A keep tail is never spilled (a [`SeatHold::before`] of zero puts the seat in no class) and a
//! seat a move holds is never touched ([`SeatHold::moving`]). "Idle" is "holds no promise": a seat
//! whose last granted promise named no positions. The order is the classes; how much each class
//! gives (the asker at least a spill's blocks, the others exactly the shortfall) is the road's; a
//! seat promised from the card alone on a table whose store is the tier gives of its own exactly
//! the shortfall, and nothing where the blocks landing hold its step
//! (`SeatPool::card_alone_under_the_tier`).
//!
//! **What changed against AMD's roads before it** (the one decided behaviour change of the
//! series): the road without jobs (a tensor group's ranks, a span's stages, a card whose copy
//! queue was lost uncertainly) took the asker's own blocks first and merged the idle and live
//! unpinned seats into one list; a pinned asker's own blocks waited for every unpinned seat's on
//! both roads; and a record's room road put a pinned idle seat into the idle seats' job and the
//! live and idle seats into one list without jobs. The import's road already read this order
//! with no asker.

/// **One seat as the order reads it.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SeatHold {
    /// The seat.
    pub seat: usize,
    /// **The block a spill takes this seat's blocks below** (`(seat, before)` of
    /// `BlockTable::spill_in_order`): its blocks held less its keep tail; zero puts it in no class.
    pub before: usize,
    /// Whether it holds a promise now (a live request).
    pub promised: bool,
    /// Whether it is pinned (ABI 53).
    pub pinned: bool,
    /// **Whether it is the table's tiered region** (`BlockTable::tiered_region`): the one request
    /// whose own need passes the card. Live, its blocks above its floor give before the asker's
    /// own ([`SpillOrder::gives`]); `before` is then its blocks held less that floor. A staged region gives the
    /// same way (`BlockTable::is_staged`: its pass reads its blocks below the store), below its keep tail.
    pub tiered: bool,
    /// Whether a move (a transfer) holds it: it is never touched.
    pub moving: bool,
    /// When it was last mapped (the pool's clock), the class's order.
    pub last_mapped: u64,
}

/// **The order's five classes**, each `(seat, before)` in its order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SpillOrder {
    /// Idle unpinned seats, least recently mapped first.
    pub idle: Vec<(usize, usize)>,
    /// The live tiered request's blocks above its floor (one seat at most; none where it asks
    /// itself, holds no promise or no table tiers a request).
    pub gives: Vec<(usize, usize)>,
    /// The asker's own blocks below the block its step writes (none without an asker).
    pub own: Vec<(usize, usize)>,
    /// The other live unpinned seats, least recently mapped first.
    pub live: Vec<(usize, usize)>,
    /// The pinned seats, idle or live, least recently mapped first.
    pub pinned: Vec<(usize, usize)>,
    /// The recency of every seat of `idle`, `gives` and `live`, so they can be read as one list.
    unpinned_keys: Vec<(u64, usize, usize)>,
}

impl SpillOrder {
    /// **The classes in their order**: idle, the tiered request's gives, own, live, pinned.
    #[must_use]
    pub fn classes(&self) -> [&[(usize, usize)]; 5] {
        [&self.idle, &self.gives, &self.own, &self.live, &self.pinned]
    }

    /// **The idle and live unpinned seats and the tiered request as one list, least recently
    /// mapped first** (the import's second step, which takes the keep tail from any such seat
    /// after the idle ones gave).
    #[must_use]
    pub fn unpinned(&self) -> Vec<(usize, usize)> {
        let mut keys = self.unpinned_keys.clone();
        keys.sort_unstable();
        keys.into_iter()
            .map(|(_, seat, before)| (seat, before))
            .collect()
    }
}

/// **The one spill order** for `asker` (each of the asking seat's regions with the block its step writes there, one
/// region a lane ([`crate::SeatLanes::lane_regions`]); empty for a road with no asker: room for another account, a
/// record or an import) over `holds` (every region, the asker's among them or not; the asker's own holds are never a
/// class but its own).
#[must_use]
pub fn spill_order(asker: &[(usize, usize)], holds: &[SeatHold]) -> SpillOrder {
    let mut sorted: Vec<&SeatHold> = holds
        .iter()
        .filter(|hold| {
            asker.iter().all(|&(seat, _)| seat != hold.seat) && !hold.moving && hold.before > 0
        })
        .collect();
    sorted.sort_by_key(|hold| (hold.last_mapped, hold.seat));
    let mut order = SpillOrder {
        own: asker.to_vec(),
        ..SpillOrder::default()
    };
    for hold in sorted {
        let entry = (hold.seat, hold.before);
        // (the tiered request gives whatever its pin: the table counts its blocks above its
        // floor in every other request's room)
        let gives = hold.tiered && hold.promised;
        if hold.pinned && !gives {
            order.pinned.push(entry);
        } else {
            order
                .unpinned_keys
                .push((hold.last_mapped, hold.seat, hold.before));
            if gives {
                order.gives.push(entry);
            } else if hold.promised {
                order.live.push(entry);
            } else {
                order.idle.push(entry);
            }
        }
    }
    order
}
