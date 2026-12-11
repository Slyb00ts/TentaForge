// =============================================================================
// File: ring_pool.rs
// Description: The DFlash drafter's ring pool on the shared record tables (ADR-0069 step 4b): which seat holds which ring
//              is tenta-pool-runtime's PoolRecords (the Ring kind), the reclaim of a dry pool is its one ring_victim policy
//              (the 64-pass second tier included), a released ring kept mapped as a spare (ruling 2's hysteresis,
//              RELEASED_RINGS_STAY_SPARE, on since the serving part of step 4b) until room is asked or a shared card's
//              trim keeps one, and the ring records' map and unmap are the engine's, behind the RecordDevice a take calls.
// Example: if !pool.take(seat, true) { if let Some(victim) = pool.reclaim(seat, &busy) { /* forget the victim */ } }
// =============================================================================

//! **What moved here** (the engine side of ADR-0069 step 4b): the ring slots the drafter's `rings` and `pool` vectors
//! kept, its take (`acquire_ring`), its release and the idle-ring reclaim (`take_idle_ring` over `idle_ring_holder`). The
//! rings themselves (a fixed set made at attach: allocated beside a pool of seats, reserved records of `P` with nothing
//! mapped under the one byte budget) stay the drafter's, indexed by the slot this table hands out.
//!
//! **Two behaviours change, by the coordinator's rulings 1 and 2 of 2026-11-22**:
//!
//! 1. **The reclaim keeps a second tier** (ruling 1): a seat with no promise (one the host noted between requests,
//!    [`DrafterRings::note_idle`]) gives its ring first, the least recently followed first, as before; a seat that holds a
//!    promise but followed none of the last [`tenta_pool_runtime::RING_RECLAIM_PASSES`] (64) passes gives its ring next.
//!    Before the move NVIDIA had the first tier alone (a seat with a promise never gave its ring).
//! 2. **A released ring stays mapped as a spare** (ruling 2, [`RELEASED_RINGS_STAY_SPARE`], on since the serving part
//!    of step 4b): the next take reuses it with no map, and it goes back only when room is asked
//!    ([`DrafterRings::give_back_spares`], which the engine's trim, the host's give-back road, calls, and which the
//!    serving roads that release a ring for its bytes call at once) or when a workspace sharing its card trims
//!    ([`DrafterRings::trim_spares`], one spare kept).
//!
//! **What is kept**: the pool's size is the drafter's (a counted table of [`super::dflash_pool_rings`] slots, the rings
//! made at attach: ruling 4's uncapped table waits for rings reserved as they are taken), a take under the one budget is
//! all or nothing on the budget's room, and a reclaimed ring goes straight to the newcomer (the very ring, still mapped:
//! before the move the victim's ring was unmapped and mapped again for the newcomer). Which free ring a take reaches
//! changes (the shared table's free order, the ring free longest first, a spare before a ring with no memory; the
//! drafter's vector popped its last ring); no row's bits depend on it.

use super::{EngineError, R};
use tenta_pool_runtime::{
    DeviceErrors, PoolRecords, PoolRefusal, RecordAsk, RecordCaps, RecordDevice, RecordKind,
    RecordMapped, RecordPart, RecordPlace, RecordResize, RecordRule, RecordSlot, RecordTable,
    Short, SlotBacking, TakeOutcome,
};

/// **Whether a released ring stays mapped as a spare** (ruling 2's hysteresis): **on** since the serving part of ADR-0069
/// step 4b, which landed with it the calls that make the gap it opened close (`evidence/TF-P02-104/
/// adr0069-step4a-record-pools-20261122.md`, sections "Step 4b, the engine side" and "Step 4b, the serving part"):
/// `ServedModel::reserve_seat`'s and `promise_room`'s releases that expect a ring's bytes back give the spares back before
/// their refit (`ServedModel::give_back_spare_drafter_records`), `promise_room` gives them back before it answers a shortfall, a
/// retire gives them back (the host's room road retires for bytes), `Engine::dflash_spare_ring_bytes()` is counted beside
/// `idle_record_bytes` / `idle_room_beside` and as the shared demand's spare record bytes, and a workspace sharing its
/// card trims the spares past the one kept. `false` gives a released ring's record back to `P` before
/// [`DrafterRings::give`] returns, NVIDIA's behaviour before step 4b.
pub(super) const RELEASED_RINGS_STAY_SPARE: bool = true;

/// The refusal an unmap the driver refused answers: the ring stays a spare, mapped and charged.
const RING_UNMAP_REFUSED: &str = "a ring record's unmap was refused: kept mapped and charged";

/// **The drafter's side of a ring**: its record's map and unmap (the engine's, ruling 5).
pub(super) trait RingMemory {
    /// **Maps ring `ring`'s record whole**, all or nothing; `false` (nothing mapped) where the budget or the card cannot
    /// back it now. `counted`: a take at a sequence's first pass, whose refusal is counted as a seat that drafts nothing.
    fn map(&mut self, ring: usize, counted: bool) -> bool;

    /// **Unmaps ring `ring`'s record**, its bytes back to `P`; answers them, `Err` where the driver refused (the record
    /// stays mapped and charged).
    fn unmap(&mut self, ring: usize) -> Result<u64, ()>;

    /// Keeps the first `rings` rings, giving back the rest (right after the attach, no seat holding one).
    fn keep(&mut self, rings: usize);
}

/// The table's device: [`RingMemory`] behind the shared [`RecordDevice`].
struct RingDevice<'a, M> {
    memory: &'a mut M,
    counted: bool,
}

impl<M> DeviceErrors for RingDevice<'_, M> {
    type Error = EngineError;

    fn pool_refusal(refusal: PoolRefusal) -> EngineError {
        EngineError(refusal.to_string())
    }

    /// A refused unmap leaves the ring a spare: the one refusal a give-back passes over.
    fn is_ordinary_busy(error: &EngineError) -> bool {
        error.0 == RING_UNMAP_REFUSED
    }

    fn torn(error: EngineError) -> EngineError {
        error
    }
}

impl<M: RingMemory> RecordDevice for RingDevice<'_, M> {
    fn map_record(&mut self, ask: RecordAsk<'_>) -> R<RecordMapped> {
        Ok(if self.memory.map(ask.slot.slot as usize, self.counted) {
            RecordMapped::Mapped
        } else {
            RecordMapped::NeedsRoom {
                short: Short::Device,
            }
        })
    }

    /// A ring never changes size.
    fn resize_record(&mut self, _ask: RecordResize<'_>) -> R<RecordMapped> {
        Err(EngineError("a drafter ring is never resized".into()))
    }

    fn unmap_record(&mut self, slot: RecordSlot) -> R<u64> {
        self.memory
            .unmap(slot.slot as usize)
            .map_err(|()| EngineError(RING_UNMAP_REFUSED.into()))
    }

    /// **A spare ring handed to another seat is not zeroed**: a ring's rows are read only below the positions its seat's
    /// context holds, which a new sequence starts at zero and its appends write first (as a ring of a pool of seats was
    /// always reused).
    fn zero_record(&mut self, _slot: RecordSlot) -> R<()> {
        Ok(())
    }
}

/// **The drafter's ring slots**: the shared table and the rings' memory.
pub(super) struct DrafterRings<M> {
    table: PoolRecords,
    memory: M,
    /// The bytes of one ring record.
    record_bytes: u64,
    /// Whether the rings are records of `P`, mapped when a seat takes one; `false` beside a pool of seats, whose rings
    /// are allocated at attach and backed at the cut.
    records: bool,
    /// Whether a released ring stays a spare ([`RELEASED_RINGS_STAY_SPARE`] in the engine).
    keep_spares: bool,
}

impl<M: RingMemory> DrafterRings<M> {
    /// A pool of `rings` rings for `seats` seat ids, each `record_bytes`; `records` where the rings are records of `P`;
    /// `keep_spares` where a released ring stays mapped as a spare (the engine passes [`RELEASED_RINGS_STAY_SPARE`]).
    pub(super) fn new(
        seats: usize,
        rings: usize,
        record_bytes: u64,
        records: bool,
        keep_spares: bool,
        memory: M,
    ) -> Self {
        let mut pool = Self {
            table: Self::table(seats, rings, record_bytes, records),
            memory,
            record_bytes,
            records,
            keep_spares,
        };
        if !records {
            for ring in 0..rings {
                pool.set_backed(ring);
            }
        }
        pool
    }

    fn table(seats: usize, rings: usize, record_bytes: u64, records: bool) -> PoolRecords {
        PoolRecords::new(
            seats,
            RecordCaps::counted(0, 0, 0, rings),
            RecordRule {
                ring: records.then_some(record_bytes),
                ..RecordRule::default()
            },
        )
    }

    fn part(&self) -> [RecordPart; 1] {
        [RecordPart {
            place: RecordPlace::Card(0),
            bytes: self.record_bytes,
        }]
    }

    fn set_backed(&mut self, ring: usize) {
        let parts = self.part().to_vec();
        self.table.set_backing(
            RecordSlot {
                table: RecordTable::Rings,
                slot: ring as u32,
            },
            Some(SlotBacking {
                parts,
                backed: self.record_bytes,
                reserve: self.record_bytes,
            }),
        );
    }

    /// The ring `seat` holds, if any.
    pub(super) fn holds(&self, seat: usize) -> Option<usize> {
        self.table
            .slot(RecordKind::Ring, seat)
            .map(|ring| ring as usize)
    }

    /// **Gives `seat` a ring when it holds none**: a spare first (mapped, nothing asked), else a free ring whose record
    /// is mapped now, all or nothing. `false` where none is free by count or the budget cannot back one (nothing taken).
    pub(super) fn take(&mut self, seat: usize, counted: bool) -> bool {
        if self.holds(seat).is_some() {
            return true;
        }
        let part = self.part();
        let bytes = self.record_bytes;
        matches!(
            self.table.take_mapped(
                &mut RingDevice {
                    memory: &mut self.memory,
                    counted,
                },
                RecordKind::Ring,
                seat,
                &part,
                (bytes, bytes),
            ),
            Ok(TakeOutcome::Taken { .. })
        )
    }

    /// **Gives `seat`'s ring back**; answers the ring. Where spares are kept (ruling 2, NVIDIA's
    /// [`RELEASED_RINGS_STAY_SPARE`]) it stays mapped as a spare; otherwise its record goes back to `P` before this returns, through
    /// the shared give-back (an unmap the driver refuses leaves it a spare, mapped and charged, given back at the next
    /// release or trim).
    pub(super) fn give(&mut self, seat: usize) -> Option<usize> {
        let ring = self
            .table
            .give(RecordKind::Ring, seat)
            .map(|ring| ring as usize);
        if ring.is_some() && !self.keep_spares {
            let _ = self.give_back_spares();
        }
        ring
    }

    /// **Hands `newcomer`, whose take found no ring, the ring of [`PoolRecords::ring_victim`]'s seat** (the one reclaim
    /// policy, its two tiers; never a seat of `busy` or `newcomer`): the very ring, still mapped. Answers the victim, whose
    /// drafter context the caller forgets.
    pub(super) fn reclaim(&mut self, newcomer: usize, busy: &[usize]) -> Option<usize> {
        self.table.reclaim_ring_beside_unbacked(newcomer, busy)
    }

    /// **Notes the seats between requests** (`idle`, holding no promise): their rings are the reclaim's first tier; every
    /// other seat holds a promise, its ring reclaimed only once idle [`tenta_pool_runtime::RING_RECLAIM_PASSES`] passes.
    pub(super) fn note_idle(&mut self, idle: &[usize]) {
        for seat in 0..self.table.seats() {
            self.table.promise(seat, !idle.contains(&seat));
        }
    }

    /// **A target pass ran and the drafter followed `seats`**: the reclaim's clock.
    pub(super) fn appended(&mut self, seats: impl IntoIterator<Item = usize>) {
        self.table.appended(seats);
    }

    /// Whether a ring is free by count (a take may find one, its record's room aside).
    pub(super) fn free_by_count(&self) -> bool {
        self.table.takeable(RecordKind::Ring) > 0
    }

    /// The rings of the pool (held or not).
    pub(super) fn rings(&self) -> usize {
        self.table.caps().ring.unwrap_or(0)
    }

    /// The spare rings: free and still mapped.
    pub(super) fn spares(&self) -> usize {
        self.table.spares(RecordTable::Rings)
    }

    /// **The bytes of the spare rings** where the rings are records of `P` (zero beside a pool of seats).
    pub(super) fn spare_bytes(&self) -> u64 {
        if self.records {
            self.spares() as u64 * self.record_bytes
        } else {
            0
        }
    }

    /// **How many rings with no memory `wanting` takes would map**: past the spares, the free rings with none.
    pub(super) fn unbacked_takes(&self, wanting: usize) -> usize {
        let free = self.table.free_slots(RecordTable::Rings).len();
        let spares = self.spares();
        wanting
            .saturating_sub(spares)
            .min(free.saturating_sub(spares))
    }

    /// **Gives every spare ring's record back to `P`** (the one byte budget; nothing beside a pool of seats, whose rings
    /// are the drafter's fixed allocations): what room asked of the records frees. A ring whose unmap the driver refuses
    /// stays a spare. Answers the bytes given back.
    ///
    /// # Errors
    /// None today: every refusal the memory answers is passed over.
    pub(super) fn give_back_spares(&mut self) -> R<u64> {
        if !self.records {
            return Ok(0);
        }
        self.table.give_back_all_spares(&mut RingDevice {
            memory: &mut self.memory,
            counted: false,
        })
    }

    /// **Gives the spare rings past the kept one back to `P`** (the hysteresis rule's trim: [`PoolRecords::spares_past_kept`],
    /// [`tenta_pool_runtime::SPARE_RECORDS_KEPT`] kept mapped, the ring a take would reach last given first): what a
    /// workspace sharing its card's budget leaves the others when its seats' blocks fall. A ring whose unmap the driver
    /// refuses stays a spare. Answers the bytes given back; nothing beside a pool of seats.
    pub(super) fn trim_spares(&mut self) -> u64 {
        if !self.records {
            return 0;
        }
        let mut freed = 0;
        for ring in self.table.spares_past_kept(RecordTable::Rings) {
            if let Ok(bytes) = self.memory.unmap(ring as usize) {
                self.table.set_backing(
                    RecordSlot {
                        table: RecordTable::Rings,
                        slot: ring,
                    },
                    None,
                );
                freed += bytes;
            }
        }
        freed
    }

    /// **Keeps the first `rings` rings** (a group keeps the rings its poorest rank made), right after the attach: no seat
    /// holds one.
    pub(super) fn keep(&mut self, rings: usize) {
        if rings >= self.rings() {
            return;
        }
        let backed: Vec<bool> = (0..rings)
            .map(|ring| {
                self.table
                    .backing(RecordSlot {
                        table: RecordTable::Rings,
                        slot: ring as u32,
                    })
                    .is_some()
            })
            .collect();
        self.table = Self::table(self.table.seats(), rings, self.record_bytes, self.records);
        for (ring, backed) in backed.into_iter().enumerate() {
            if backed {
                self.set_backed(ring);
            }
        }
        self.memory.keep(rings);
    }

    /// The rings' memory.
    pub(super) const fn memory(&self) -> &M {
        &self.memory
    }

    /// The rings' memory, to change.
    pub(super) const fn memory_mut(&mut self) -> &mut M {
        &mut self.memory
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tenta_pool_runtime::RING_RECLAIM_PASSES;

    /// **Scripted ring records**: a room in rings past which a map is refused, which rings are mapped, and unmaps refused
    /// on request.
    struct Records {
        room: usize,
        mapped: Vec<bool>,
        refuse_unmap: bool,
        maps: usize,
    }

    impl Records {
        fn new(rings: usize, room: usize) -> Self {
            Self {
                room,
                mapped: vec![false; rings],
                refuse_unmap: false,
                maps: 0,
            }
        }

        fn mapped(&self) -> usize {
            self.mapped.iter().filter(|mapped| **mapped).count()
        }
    }

    impl RingMemory for Records {
        fn map(&mut self, ring: usize, _counted: bool) -> bool {
            if self.mapped() >= self.room {
                return false;
            }
            self.maps += 1;
            self.mapped[ring] = true;
            true
        }

        fn unmap(&mut self, ring: usize) -> Result<u64, ()> {
            if self.refuse_unmap {
                return Err(());
            }
            self.mapped[ring] = false;
            Ok(80)
        }

        fn keep(&mut self, rings: usize) {
            self.mapped.truncate(rings);
        }
    }

    fn one_budget(seats: usize, rings: usize, room: usize) -> DrafterRings<Records> {
        DrafterRings::new(seats, rings, 80, true, true, Records::new(rings, room))
    }

    /// **A dry pool's ring is the one of the idle seat that followed a pass longest ago** (the 27B after twelve clients:
    /// the warm idle seats held every ring and a new sequence drafted nothing), never a seat of the pass or the asking
    /// one, the lower seat on a tie; the victim's very ring goes to the newcomer. The port of
    /// `a_dry_pool_takes_the_ring_of_the_idle_seat_that_followed_longest_ago` onto the shared table.
    ///
    /// **Mutation.** Take the most recent idle seat, a seat of the pass, or a seat with a promise before 64 idle passes:
    /// this fails.
    #[test]
    fn a_dry_pool_takes_the_ring_of_the_idle_seat_that_followed_longest_ago() {
        let mut pool = one_budget(5, 4, 4);
        for seat in [0, 1, 2, 4] {
            assert!(pool.take(seat, true));
        }
        assert!(!pool.take(3, true), "every ring held");
        // followed at passes: seat 1 first, then 2, then 4, then 0 (the reclaim's clock)
        for seat in [1, 2, 4, 0] {
            pool.appended([seat]);
        }
        pool.note_idle(&[0, 2, 4]);
        let ring_of_2 = pool.holds(2);
        assert_eq!(pool.reclaim(3, &[]), Some(2), "the oldest idle");
        assert_eq!(pool.holds(3), ring_of_2, "the victim's very ring");
        assert_eq!(pool.holds(2), None);
        // seat 2 asks again: seat 4 is the oldest idle holder now, but it is in the pass
        assert_eq!(pool.reclaim(2, &[4]), Some(0), "never a seat of the pass");
        assert_eq!(pool.reclaim(0, &[]), Some(4));
        // seat 1 holds a promise and followed recently: never taken
        pool.note_idle(&[]);
        assert_eq!(pool.reclaim(4, &[]), None, "a promised seat keeps its ring");
        // a tie: two idle holders followed at the same pass, the lower seat goes
        let mut tie = one_budget(3, 2, 2);
        assert!(tie.take(1, true) && tie.take(2, true));
        tie.note_idle(&[1, 2]);
        assert_eq!(tie.reclaim(0, &[]), Some(1), "the lower on a tie");
    }

    /// **The second tier** (ruling 1, new to NVIDIA): a seat holding a promise gives its ring once it followed none of
    /// the last [`RING_RECLAIM_PASSES`] passes, and only after every idle holder.
    ///
    /// **Mutation.** Drop the second tier, take it at 63 passes, or take a promised seat before an idle one: this fails.
    #[test]
    fn a_promised_seat_idle_sixty_four_passes_gives_its_ring_after_every_idle_holder() {
        let mut pool = one_budget(4, 2, 2);
        assert!(pool.take(0, true) && pool.take(1, true));
        pool.note_idle(&[]);
        for _ in 0..RING_RECLAIM_PASSES - 1 {
            pool.appended([2]);
        }
        assert_eq!(pool.reclaim(2, &[]), None, "63 idle passes keep the ring");
        pool.appended([2]);
        pool.note_idle(&[1]);
        assert_eq!(pool.reclaim(2, &[]), Some(1), "the idle holder first");
        assert_eq!(
            pool.reclaim(3, &[]),
            Some(0),
            "then the promised seat idle 64 passes"
        );
    }

    /// **A released ring stays mapped as a spare** (ruling 2, new to NVIDIA): the next take reuses it with no map; room
    /// asked of the records unmaps every spare; an unmap the driver refuses leaves the ring a spare; a take the budget
    /// cannot back takes nothing.
    ///
    /// **Mutation.** Unmap at the release, reuse a ring with no memory before a spare, or forget a refused unmap's ring:
    /// this fails.
    #[test]
    fn a_released_ring_stays_mapped_as_a_spare_until_room_is_asked() {
        let mut pool = one_budget(3, 2, 1);
        assert!(pool.take(0, true));
        assert_eq!((pool.memory().mapped(), pool.memory().maps), (1, 1));
        assert!(!pool.take(1, true), "the room holds one ring");
        assert_eq!(pool.holds(1), None, "nothing taken");
        let ring = pool.give(0);
        assert_eq!(pool.memory().mapped(), 1, "the released ring stays mapped");
        assert_eq!((pool.spares(), pool.spare_bytes()), (1, 80));
        assert_eq!(pool.unbacked_takes(1), 0, "a spare maps nothing");
        assert_eq!(pool.unbacked_takes(2), 1);
        assert!(pool.take(1, true), "the spare");
        assert_eq!(pool.holds(1), ring);
        assert_eq!(pool.memory().maps, 1, "no map for a spare");
        let _ = pool.give(1);
        pool.memory_mut().refuse_unmap = true;
        assert_eq!(pool.give_back_spares().expect("passed over"), 0);
        assert_eq!(pool.spares(), 1, "a refused unmap keeps the spare");
        pool.memory_mut().refuse_unmap = false;
        assert_eq!(pool.give_back_spares().expect("the spare"), 80);
        assert_eq!((pool.memory().mapped(), pool.spares()), (0, 0));
        assert!(pool.take(2, false), "a ring mapped again");
        assert_eq!(pool.memory().maps, 2);
    }

    /// **A shared card's trim keeps one spare ring and gives the rest back** ([`tenta_pool_runtime::SPARE_RECORDS_KEPT`]):
    /// three rings released, two unmapped, the one a take reaches first kept mapped; a refused unmap keeps its spare; a
    /// pool of seats trims nothing.
    ///
    /// **Mutation.** Trim every spare, or none: this fails.
    #[test]
    fn a_trim_keeps_one_spare_ring_and_gives_the_rest_back() {
        let mut pool = one_budget(4, 3, 3);
        for seat in 0..3 {
            assert!(pool.take(seat, true));
        }
        for seat in 0..3 {
            let _ = pool.give(seat);
        }
        assert_eq!((pool.spares(), pool.memory().mapped()), (3, 3));
        assert_eq!(pool.trim_spares(), 160, "two spares given back");
        assert_eq!((pool.spares(), pool.memory().mapped()), (1, 1), "one kept");
        assert_eq!(pool.trim_spares(), 0, "the kept spare stays");
        let maps = pool.memory().maps;
        assert!(pool.take(3, true), "the kept spare");
        assert_eq!(pool.memory().maps, maps, "reused with no map");
        let _ = pool.give(3);
        assert!(pool.take(0, true) && pool.take(1, true));
        let _ = (pool.give(0), pool.give(1));
        pool.memory_mut().refuse_unmap = true;
        assert_eq!(pool.trim_spares(), 0);
        assert_eq!(pool.spares(), 2, "a refused unmap keeps its spare");
        let mut seats = DrafterRings::new(4, 3, 80, false, true, Records::new(3, 0));
        assert!(seats.take(0, true));
        let _ = seats.give(0);
        assert_eq!(seats.trim_spares(), 0, "a pool of seats trims nothing");
    }

    /// **With the hysteresis switched off (NVIDIA before the serving part of step 4b) a released ring's record goes back
    /// to `P` at once**, as before step 4b: the release unmaps it, no spare is left, and the next take maps a ring again; a
    /// refused unmap leaves it a spare, given back at the next release.
    ///
    /// **Mutation.** Keep the spare at the release with `keep_spares` false: this fails.
    #[test]
    fn with_the_hysteresis_off_a_released_ring_goes_back_at_once() {
        let mut pool = DrafterRings::new(3, 2, 80, true, false, Records::new(2, 2));
        assert!(pool.take(0, true) && pool.take(1, true));
        assert_eq!(pool.memory().mapped(), 2);
        let _ = pool.give(0);
        assert_eq!(
            (pool.memory().mapped(), pool.spares()),
            (1, 0),
            "unmapped at release"
        );
        pool.memory_mut().refuse_unmap = true;
        let _ = pool.give(1);
        assert_eq!(pool.spares(), 1, "a refused unmap stays a spare");
        pool.memory_mut().refuse_unmap = false;
        assert!(pool.take(2, true));
        let _ = pool.give(2);
        assert_eq!((pool.memory().mapped(), pool.spares()), (0, 0));
    }

    /// **Beside a pool of seats every ring is backed at the cut**: a take maps nothing, a release keeps the ring, room
    /// asked gives nothing back; keeping fewer rings cuts the table.
    #[test]
    fn beside_a_pool_of_seats_the_rings_are_backed_at_the_cut() {
        let mut pool = DrafterRings::new(4, 3, 80, false, true, Records::new(3, 0));
        assert!(pool.take(0, true) && pool.take(1, true) && pool.take(2, true));
        assert_eq!(pool.memory().maps, 0, "nothing mapped");
        assert!(!pool.free_by_count());
        let _ = pool.give(1);
        assert!(pool.free_by_count());
        assert_eq!(pool.give_back_spares().expect("nothing"), 0);
        assert_eq!(pool.spare_bytes(), 0, "no ring is a record of the budget");
        let mut kept = DrafterRings::new(4, 3, 80, false, true, Records::new(3, 0));
        kept.keep(2);
        assert_eq!(kept.rings(), 2);
        assert!(kept.take(0, true) && kept.take(1, true));
        assert!(!kept.take(2, true), "two rings kept");
    }
}
