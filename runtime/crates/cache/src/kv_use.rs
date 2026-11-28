// =============================================================================
// File: kv_use.rs
// Description: A key/value pool's spill counters and each seat's recency and pin (ADR-0069 step 2b-0, moved from AMD's kv_budget.rs): the order the other seats' blocks spill in, unpinned first, each kind least recently mapped first.
// Example: let order = kv_use.least_recent_first(asking);
// =============================================================================

//! **The spill order's input.** The pool stamps a seat each time a pass maps it, and the host pins
//! a seat while its request leads a prefix publication (ABI 53); [`KvUse::least_recent_first`] is
//! the order AMD's roads spill the other seats in today (the one spill order of ADR-0069 lands in
//! slice 2b-5).

/// **Spill counters since the cut, and each seat's recency**: blocks spilled to the store, the time
/// spent backing and spilling, and when each seat was last mapped for a step (the host tier's plain
/// LRU).
#[derive(Clone, Debug, Default)]
pub struct KvUse {
    pub spilled: u64,
    /// **The time spent backing key/value extents and spilling blocks** since the cut (a phase line
    /// reads their growth across one word, `import_map`).
    pub backing: std::time::Duration,
    pub spilling: std::time::Duration,
    /// **When each seat was last mapped for a step**, a tick of [`Self::clock`] (zero for never):
    /// the backend's last-step order of the seat, a prompt chunk's mapping included, which
    /// the engine's `card_room_for` stamps for every pass a seat rides in. The least recently
    /// used seat spills first.
    pub last_mapped: Vec<u64>,
    /// The ticks handed out so far.
    pub clock: u64,
    /// **Which seats the host pinned** (ABI 53 `pin_seat`): a pinned seat's blocks spill only when
    /// nothing unpinned can ([`Self::least_recent_first`]); the pin goes with the seat's release or
    /// retirement ([`Self::pin`] with `false`).
    pub pinned: Vec<bool>,
}

impl KvUse {
    /// No spill yet, and no seat mapped. (`seats` is the id bound: one tick a seat.)
    pub fn new(seats: usize) -> Self {
        Self {
            last_mapped: vec![0; seats],
            pinned: vec![false; seats],
            ..Self::default()
        }
    }

    /// **Pins `seat`, or lifts its pin** (ABI 53): advisory, it moves no block and no bit, and only
    /// orders the spill. A seat past the id bound is no seat and is left alone.
    pub fn pin(&mut self, seat: usize, pinned: bool) {
        if let Some(pin) = self.pinned.get_mut(seat) {
            *pin = pinned;
        }
    }

    /// Whether the host pinned `seat`.
    pub fn is_pinned(&self, seat: usize) -> bool {
        self.pinned.get(seat).copied().unwrap_or(false)
    }

    /// **Stamps `seat` as the most recently mapped.**
    pub fn stamp(&mut self, seat: usize) {
        self.clock += 1;
        if let Some(tick) = self.last_mapped.get_mut(seat) {
            *tick = self.clock;
        }
    }

    /// **The seats other than `seat`, unpinned first, each kind least recently mapped first** (ties
    /// by id): the order the other seats' blocks spill in, so a pinned seat's blocks move only when
    /// no unpinned seat's can (ABI 53).
    pub fn least_recent_first(&self, seat: usize) -> Vec<usize> {
        let mut others: Vec<usize> = (0..self.last_mapped.len())
            .filter(|other| *other != seat)
            .collect();
        others.sort_by_key(|other| {
            (
                self.is_pinned(*other),
                self.last_mapped.get(*other).copied().unwrap_or(0),
                *other,
            )
        });
        others
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A pinned seat spills last** (ABI 53): the other seats' order is every unpinned seat least
    /// recently mapped first, then the pinned ones in the same order, and a lifted pin puts the
    /// seat back in its place. **Mutation caught:** the pin left out of the sort key, or a lift
    /// that does not clear it.
    #[test]
    fn a_pinned_seat_spills_only_after_every_unpinned_one() {
        let mut use_ = KvUse::new(5);
        // mapped in the order 3, 0, 4, 1, 2: 3 is the least recently used
        for seat in [3, 0, 4, 1, 2] {
            use_.stamp(seat);
        }
        assert_eq!(use_.least_recent_first(2), vec![3, 0, 4, 1]);
        use_.pin(3, true);
        use_.pin(4, true);
        assert!(use_.is_pinned(3) && use_.is_pinned(4) && !use_.is_pinned(0));
        assert_eq!(use_.least_recent_first(2), vec![0, 1, 3, 4]);
        // the asking seat is never in its own order, pinned or not
        assert_eq!(use_.least_recent_first(3), vec![0, 1, 2, 4]);
        use_.pin(3, false);
        assert_eq!(use_.least_recent_first(2), vec![3, 0, 1, 4]);
        // a seat past the id bound is no seat
        use_.pin(9, true);
        assert!(!use_.is_pinned(9));
        assert_eq!(use_.least_recent_first(usize::MAX), vec![3, 0, 1, 2, 4]);
    }
}
