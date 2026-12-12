// =============================================================================
// File: state_pages.rs
// Description: The recurrent state and window slots of AMD's hybrid engine as a pool (ADR-0067 step 2), held in the engine's one records table of tenta-pool-runtime (ADR-0069 step 4): a seat's own slot and a verify run's shadow in the shared State/Shadow table, the drafter's rings in the same table while it is attached (lent to the drafter, SharedRecords), and the housings' mapping noted into the table before every reading of the demand (note_housings); the memory behind each slot stays the engine's StateRecords and the drafter's RingCache.
// Example: cargo test -p tenta-backend-amd --lib state_pages
// =============================================================================

//! **The recurrent state and window slots of a hybrid engine, as a pool** (ADR-0067 step 2).
//!
//! The state and window buffers are cut as `pages + shadows` slots of `recurrent_layers * span`.
//! A seat that is *acquired* holds one slot for its own recurrence (at most `pages` seats at once,
//! a figure of memory and not of the id range); a verify run walks a **shadow** in another slot
//! (at most `shadows` runs at once). The kernels take the slot's *address*, so which slot a seat
//! holds never enters an arithmetic result: only where its bytes sit changes. A commit that keeps
//! a whole run adopts the shadow as the seat's slot and the old slot goes back to the pool.
//!
//! A pool built for direct use ([`StatePages::new`]) hands every seat its own slot at once; a
//! resident model that acquires seats on demand empties it first ([`StatePages::release_all`]).
//!
//! **The table is the shared one** (ADR-0069 step 4, AMD's adoption): owners, the free slots
//! (lowest first), the caps of a counted road and the shadow's adoption are
//! [`tenta_pool_runtime::PoolRecords`]'s State and Shadow kinds over one table of `pages + shadows`
//! slots. Which slots hold memory stays the housing's ([`super::state_records::StateRecords`]), read
//! through the `prefer` of each take. On a counted road the records are one buffer of
//! `pages + shadows` slots ([`super::state_pool_for`], [`super::STATE_ARENA_BYTES_MOST`]), and the
//! table keeps those caps.
//!
//! **Under the one byte budget no slot cap** (ADR-0069 step 4's ruling 4): the table is built with
//! [`RecordCaps::ONE_BUDGET`] ([`StatePages::under_one_budget`]) over an arena reserved for an own
//! record and a shadow an id, address space alone until a record is mapped from `P`; the counted
//! road keeps its caps and its buffer byte for byte. The drafter's rings stay counted at the draft
//! call's width on every road: the ring count is a measured serving choice, not a record cap.
//!
//! **One table for the engine and its drafter** (ADR-0069 step 4, the shared demand): the table is
//! the engine's, held behind a shared handle ([`SharedRecords`]) that the engine lends its drafter at
//! the attach and takes back at the detach (`RingPool::lend_to`, `RingPool::take_back`), so the
//! drafter's rings, their pass clock, pins, rides and known contexts sit beside the states and
//! shadows, and the promise marks follow the key/value pool's grants. The shared demand
//! ([`tenta_pool_runtime::PoolRecords::wanted`] and its readers) reads that one table. The housings
//! map and unmap on their own (a refused zeroing, a trim, the rings' draw and undraw), so their
//! mapping is noted into the table's backing before every reading ([`note_housings`]); every
//! record of the one byte budget is charged its stride in whole granules of the engine's ledger.

use std::cell::{Ref, RefCell, RefMut};
use std::rc::Rc;
use tenta_pool_runtime::{
    GiveBackOrder, PoolRecords, RecordCaps, RecordKind, RecordPart, RecordPlace, RecordRule,
    RecordSlot, RecordTable, SlotBacking, TakeOutcome,
};

/// **The engine's one records table behind a handle it lends its drafter** (ADR-0069 step 4): the
/// engine and its attached drafter make their words on the same table, one word at a time (a borrow
/// never outlives the word that took it).
pub(crate) type SharedRecords = Rc<RefCell<PoolRecords>>;

/// **AMD's give-back of every spare** (`give_back_spare_records`): the spare states and shadows
/// first, then the drafter's spare rings.
pub(crate) const AMD_GIVE_BACK_ORDER: GiveBackOrder = GiveBackOrder(&[
    &[RecordKind::State, RecordKind::Shadow],
    &[RecordKind::Ring],
]);

/// A pool with no slot to give.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct NoStatePage;

#[derive(Debug)]
pub(crate) struct StatePages {
    /// The engine's one table: the State/Shadow table at a counted road's caps or, under the one
    /// byte budget, with no slot cap ([`RecordCaps::ONE_BUDGET`]); the drafter's rings while one is
    /// attached ([`SharedRecords`]).
    records: SharedRecords,
    /// **The verify shadows the records arena holds a slot for**: a counted road's `shadows`; under
    /// the one byte budget one an id where the model verifies ([`StatePages::under_one_budget`]).
    shadow_slots: usize,
}

impl Default for StatePages {
    fn default() -> Self {
        Self::new(0, 0, 0)
    }
}

/// A slot of the table as the engine names it.
fn slot_of(slot: u32) -> usize {
    usize::try_from(slot).unwrap_or(usize::MAX)
}

/// The engine's `prefer` over the table's slots.
fn preferring(prefer: &dyn Fn(usize) -> bool) -> impl Fn(u32) -> bool + '_ {
    move |slot| prefer(slot_of(slot))
}

impl StatePages {
    /// `seats` ids over `pages` own slots (`pages <= seats`) and `shadows` more for verify runs.
    /// The first `pages` seats hold slot `seat`; the rest hold none.
    pub(crate) fn new(seats: usize, pages: usize, shadows: usize) -> Self {
        let pages = pages.min(seats);
        let mut records = PoolRecords::new(
            seats,
            RecordCaps::counted(pages, shadows, 0, 0),
            RecordRule::default(),
        )
        .give_back_in(AMD_GIVE_BACK_ORDER);
        // the lowest free slot first: seat `seat` takes slot `seat`
        for seat in 0..pages {
            let _ = records.take(RecordKind::State, seat);
        }
        Self {
            records: Rc::new(RefCell::new(records)),
            shadow_slots: shadows,
        }
    }

    /// **`seats` ids under the one byte budget** (ADR-0069 step 4's ruling 4: no slot cap where `P`
    /// alone bounds the records): the table grows a slot as one is taken, none held at the cut. The
    /// records arena is reserved for an own record and, where the model verifies (`shadows`), a
    /// shadow an id ([`super::ScratchBytes::for_pool`]): a seat holds one state and takes at most one
    /// shadow, so every slot the table can hand out has an address, and a slot is address space
    /// alone until its record is mapped from `P`. Every take answers the slot the counted table of
    /// `seats` pages and `seats` shadows answers (the lowest free one, a record still mapped
    /// preferred; a slot past every one taken so far is the lowest never taken).
    pub(crate) fn under_one_budget(seats: usize, shadows: bool) -> Self {
        // a model that does not verify keeps its arena of one record an id: no shadow is taken
        let caps = RecordCaps {
            shadow: (!shadows).then_some(0),
            ..RecordCaps::ONE_BUDGET
        };
        let records =
            PoolRecords::new(seats, caps, RecordRule::default()).give_back_in(AMD_GIVE_BACK_ORDER);
        Self {
            records: Rc::new(RefCell::new(records)),
            shadow_slots: if shadows { seats } else { 0 },
        }
    }

    /// **The table's handle**, for the drafter it is lent to and for a walk that must not hold it.
    pub(crate) fn shared(&self) -> SharedRecords {
        Rc::clone(&self.records)
    }

    /// **How many hold the table's handle**: the engine alone, or the engine and the drafter it
    /// lent it to (each rank of a split drafter lends to its own rank engine, never another's), so
    /// no handle outlives the engine that moves it between threads.
    pub(crate) fn holders(&self) -> usize {
        Rc::strong_count(&self.records)
    }

    /// The table, read (a word of its own: the borrow ends with it).
    pub(crate) fn records(&self) -> Ref<'_, PoolRecords> {
        self.records.borrow()
    }

    /// The table, written (a word of its own: the borrow ends with it).
    pub(crate) fn records_mut(&self) -> RefMut<'_, PoolRecords> {
        self.records.borrow_mut()
    }

    /// The verify shadows the pool holds a slot for.
    pub(crate) const fn shadow_slots(&self) -> usize {
        self.shadow_slots
    }

    /// The slot of `seat`'s own recurrence, `None` while it holds none.
    pub(crate) fn own(&self, seat: usize) -> Option<usize> {
        self.records().slot(RecordKind::State, seat).map(slot_of)
    }

    /// The slot of `seat`'s shadow, `None` while it holds none.
    pub(crate) fn shadow(&self, seat: usize) -> Option<usize> {
        self.records().slot(RecordKind::Shadow, seat).map(slot_of)
    }

    pub(crate) fn shadows_held(&self) -> usize {
        self.records().held(RecordKind::Shadow)
    }

    /// The free slots, in no order the caller may rely on (the highest first, as the pool's free
    /// list held them before the shared table).
    pub(crate) fn free_slots(&self) -> Vec<usize> {
        self.records()
            .free_slots(RecordTable::States)
            .into_iter()
            .rev()
            .map(slot_of)
            .collect()
    }

    /// A take of `kind` for `seat`, `prefer` naming the slots still mapped.
    fn take(
        &mut self,
        kind: RecordKind,
        seat: usize,
        prefer: &dyn Fn(usize) -> bool,
    ) -> Result<usize, NoStatePage> {
        match self
            .records_mut()
            .take_preferring(kind, seat, preferring(prefer))
        {
            TakeOutcome::Taken { slot, .. } => Ok(slot_of(slot)),
            TakeOutcome::NoSlot | TakeOutcome::Dry { .. } => Err(NoStatePage),
        }
    }

    /// Takes the lowest free slot as `seat`'s own (the one it holds, if it holds one).
    #[cfg(test)]
    pub(crate) fn take_own(&mut self, seat: usize) -> Result<usize, NoStatePage> {
        self.take_own_preferring(seat, &|_| false)
    }

    /// [`Self::take_own`] taking the lowest free slot `prefer` holds true of where there is one (a
    /// record still mapped after its holder gave it back, so the take maps nothing).
    pub(crate) fn take_own_preferring(
        &mut self,
        seat: usize,
        prefer: &dyn Fn(usize) -> bool,
    ) -> Result<usize, NoStatePage> {
        self.take(RecordKind::State, seat, prefer)
    }

    /// Gives `seat`'s own slot back; answers whether it held one.
    pub(crate) fn release_own(&mut self, seat: usize) -> bool {
        self.records_mut().give(RecordKind::State, seat).is_some()
    }

    /// Gives every seat's own slot back (a model that acquires seats on demand starts here).
    pub(crate) fn release_all(&mut self) {
        let seats = self.records().seats();
        for seat in 0..seats {
            self.release_own(seat);
        }
    }

    /// Takes a shadow slot for `seat` (the one it already holds, if it holds one).
    #[cfg(test)]
    pub(crate) fn take_shadow(&mut self, seat: usize) -> Result<usize, NoStatePage> {
        self.take_shadow_preferring(seat, &|_| false)
    }

    /// [`Self::take_shadow`] taking the lowest free slot `prefer` holds true of where there is one.
    pub(crate) fn take_shadow_preferring(
        &mut self,
        seat: usize,
        prefer: &dyn Fn(usize) -> bool,
    ) -> Result<usize, NoStatePage> {
        self.take(RecordKind::Shadow, seat, prefer)
    }

    /// Gives `seat`'s shadow back; its own slot stays its state.
    pub(crate) fn discard_shadow(&mut self, seat: usize) {
        let _ = self.records_mut().give(RecordKind::Shadow, seat);
    }

    /// The shadow becomes `seat`'s state and the slot it held goes back to the pool.
    pub(crate) fn adopt_shadow(&mut self, seat: usize) {
        let _ = self.records_mut().adopt(seat);
    }

    /// Own slots a seat can still take (bounded by the pages and by the free slots; under the one
    /// byte budget by the ids that hold none, one record an id).
    pub(crate) fn own_spare(&self) -> usize {
        let records = self.records();
        records
            .takeable(RecordKind::State)
            .min(records.seats() - records.held(RecordKind::State))
    }

    /// Slots in all, own and shadow.
    #[cfg(test)]
    pub(crate) fn spare(&self) -> usize {
        self.records().free_slots(RecordTable::States).len()
    }
}

/// **The charges of AMD's records under the one byte budget** (ADR-0069 step 4): every record is
/// charged its stride in whole `granule`s of the engine's ledger, a state record where the engine
/// has recurrent layers and maps its records on demand (`state_stride`), a verify shadow beside it
/// where the engine's verifies take one, a drafter ring where an attached drafter maps its rings
/// from the budget (`ring_charge`, the ring housing's own charge: its stride in whole granules of
/// the same ledger). Nothing where the pool draws on no ledger (`granule` `None`).
pub(crate) fn amd_record_rule(
    granule: Option<u64>,
    state_stride: Option<u64>,
    verifies_take_shadows: bool,
    ring_charge: Option<u64>,
) -> RecordRule {
    let Some(granule) = granule else {
        return RecordRule::default();
    };
    let state = state_stride.map(|stride| RecordRule::whole(stride, granule));
    RecordRule {
        granule: Some(granule),
        state,
        shadow: state.filter(|_| verifies_take_shadows),
        lane: None,
        ring: ring_charge,
        replay: None,
    }
}

/// **Notes the housings' mapping into the table** (ADR-0069 step 4): the `rule` the engine states
/// now, and for every slot of the State/Shadow table and of the ring table whether memory sits
/// behind it (`state_mapped`, `ring_mapped`: the housings' own answer), each charged its kind's
/// record charge; a slot with no charge (records backed at the cut, rings backed at the load) is
/// noted as holding none, so no spare or backed record of it is counted, as before the shared
/// demand. A note that already holds is left as it is.
pub(crate) fn note_housings(
    records: &mut PoolRecords,
    rule: RecordRule,
    state_mapped: impl Fn(usize) -> bool,
    ring_mapped: impl Fn(usize) -> bool,
) {
    records.set_rule(rule);
    for (table, charge, mapped) in [
        (
            RecordTable::States,
            rule.state,
            &state_mapped as &dyn Fn(usize) -> bool,
        ),
        (RecordTable::Rings, rule.ring, &ring_mapped),
    ] {
        for slot in 0..records.table_slots(table) {
            let Ok(at) = u32::try_from(slot) else {
                break;
            };
            let at = RecordSlot { table, slot: at };
            let noted = records.backing(at).map(|backing| backing.reserve);
            let wanted = charge.filter(|_| mapped(slot));
            if noted == wanted {
                continue;
            }
            records.set_backing(
                at,
                wanted.map(|charge| SlotBacking {
                    parts: vec![RecordPart {
                        place: RecordPlace::Card(0),
                        bytes: charge,
                    }],
                    backed: charge,
                    reserve: charge,
                }),
            );
        }
    }
}

/// **The bytes a new promise of `seat` leaves for its drafter ring** (`one_budget_room`'s ring, the
/// ring rule of 2026-11-19): where the rings are the budget's records, `seat` holds none and one is
/// free by count, what a new request's ring takes past the spare rings
/// (`PoolRecords::ring_wanted_by_a_new_request`); zero otherwise.
pub(crate) fn ring_room_wanted(records: &PoolRecords, seat: usize) -> u64 {
    match records.rule().ring {
        Some(charge)
            if records.slot(RecordKind::Ring, seat).is_none()
                && records.ring_free_by_count(seat) =>
        {
            records.ring_wanted_by_a_new_request(seat, records.spares(RecordTable::Rings), charge)
        }
        _ => 0,
    }
}

/// **The bytes a ring's take for the seats `seats` must leave free** (`PoolRecords::ring_take_keep`,
/// the ring rule's review M3), `need` what the seats still need: the takers are the seats of `seats`
/// whose context is known and that hold no ring, each counted once. Answers `(keep, the rings riding
/// other promises)`.
pub(crate) fn ring_take_keep_of(records: &PoolRecords, need: u64, seats: &[usize]) -> (u64, u64) {
    let mut takers: Vec<usize> = seats
        .iter()
        .copied()
        .filter(|&seat| {
            records.context_known(seat) && records.slot(RecordKind::Ring, seat).is_none()
        })
        .collect();
    takers.sort_unstable();
    takers.dedup();
    records.ring_take_keep(need, seats, takers.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A shadow is taken from the pool and a commit returns it.**
    ///
    /// **Mutation.** Drop the `push_free` of the old slot in `adopt_shadow`: the pool leaks a
    /// slot per adopted run and the final accounting fails.
    /// **An undrafted seat wants no verify shadow of `P`** (the shared `SeatPool::store_promise_drafts`, adopted by the
    /// mixed engine's promise): over the engine's one records table under the one budget, a promised drafting seat's
    /// verify records are its shadow, and once it is marked undrafted the promised seats want that shadow less, its
    /// verify records are none and it no longer drafts; marked drafting again, the shadow is wanted again. A model that
    /// takes no shadow answers no verify record.
    ///
    /// **Mutation caught:** an undrafted seat's shadow still counted in the demand or in its verify records, or a seat
    /// marked drafting again left without its shadow.
    #[test]
    fn an_undrafted_seat_wants_no_verify_shadow_of_the_budget() {
        let granule = 2_u64 << 20;
        let rule = RecordRule {
            granule: Some(granule),
            state: Some(3 * granule),
            shadow: Some(5 * granule),
            ..RecordRule::default()
        };
        let pages = StatePages::under_one_budget(4, true);
        note_housings(&mut pages.records_mut(), rule, |_| false, |_| false);
        for seat in 0..2 {
            pages.records_mut().promise(seat, true);
        }
        let drafted = pages.records().records_still_wanted(Some(1), false);
        assert_eq!(pages.records().verify_records_of(1), 5 * granule);
        pages.records_mut().draft(1, false);
        assert!(!pages.records().drafts(1));
        assert_eq!(pages.records().verify_records_of(1), 0);
        assert_eq!(
            pages.records().records_still_wanted(Some(1), false),
            drafted - 5 * granule
        );
        pages.records_mut().draft(1, true);
        assert_eq!(
            pages.records().records_still_wanted(Some(1), false),
            drafted
        );
        // a model that verifies with no shadow (none in its rule) answers no verify record
        let plain = StatePages::under_one_budget(4, false);
        note_housings(
            &mut plain.records_mut(),
            RecordRule {
                shadow: None,
                ..rule
            },
            |_| false,
            |_| false,
        );
        plain.records_mut().promise(0, true);
        assert_eq!(plain.records().verify_records_of(0), 0);
    }

    #[test]
    fn a_shadow_is_taken_from_the_pool_and_returned_by_a_commit() {
        let mut pages = StatePages::new(4, 4, 2);
        assert_eq!((pages.own(0), pages.own(3)), (Some(0), Some(3)));
        assert_eq!(pages.spare(), 2);
        let first = pages.take_shadow(0).expect("a spare slot");
        let second = pages.take_shadow(1).expect("a spare slot");
        assert_ne!(first, second);
        assert!(
            first >= 4 && second >= 4,
            "a shadow never aliases a seat's own slot"
        );
        assert_eq!(
            pages.take_shadow(0),
            Ok(first),
            "asked again, the same slot"
        );
        assert_eq!(pages.take_shadow(2), Err(NoStatePage), "the pool is dry");
        pages.adopt_shadow(0);
        assert_eq!(pages.own(0), Some(first));
        assert_eq!(pages.shadow(0), None);
        assert_eq!(pages.spare(), 1);
        pages.discard_shadow(1);
        assert_eq!(pages.own(1), Some(1));
        assert_eq!(pages.spare(), 2);
        let mut all: Vec<usize> = (0..4).filter_map(|seat| pages.own(seat)).collect();
        all.extend(pages.free_slots());
        all.sort_unstable();
        assert_eq!(all, vec![0, 1, 2, 3, 4, 5]);
    }

    /// **A take prefers a slot still mapped**, the lowest of them, and otherwise the lowest free one.
    ///
    /// **Mutation.** Ignore `prefer`, or take the highest preferred slot: the second assertion fails.
    #[test]
    fn a_take_prefers_a_record_still_mapped() {
        let mut pages = StatePages::new(8, 8, 2);
        pages.release_all();
        let mapped = |slot: usize| slot == 5 || slot == 7;
        assert_eq!(pages.take_own_preferring(0, &mapped), Ok(5));
        assert_eq!(pages.take_own_preferring(1, &mapped), Ok(7));
        assert_eq!(pages.take_own_preferring(2, &mapped), Ok(0));
        assert_eq!(pages.take_shadow_preferring(0, &|slot| slot == 9), Ok(9));
        assert!(!pages.free_slots().contains(&9));
        assert_eq!(pages.free_slots().len(), 6);
    }

    /// **Own slots come from a pool smaller than the id range, lowest first, and go back.**
    ///
    /// **Mutation.** Let `take_own` ignore `pages`: the third acquire is answered.
    #[test]
    fn own_slots_come_from_a_pool_smaller_than_the_id_range() {
        let mut pages = StatePages::new(8, 2, 1);
        pages.release_all();
        assert_eq!(pages.own_spare(), 2);
        assert_eq!(
            pages.take_own(5),
            Ok(0),
            "the lowest free slot, whatever the id"
        );
        assert_eq!(pages.take_own(2), Ok(1));
        assert_eq!(pages.take_own(2), Ok(1), "asked again, the same slot");
        assert_eq!(
            pages.take_own(7),
            Err(NoStatePage),
            "two pages, three seats"
        );
        assert_eq!(pages.own_spare(), 0);
        // a shadow still has its own slot beside the full pool of pages
        assert_eq!(pages.take_shadow(5), Ok(2));
        assert!(pages.release_own(5));
        assert!(!pages.release_own(5), "a seat that holds none gives none");
        assert_eq!(
            pages.take_own(7),
            Ok(0),
            "the slot a retired seat gave is the lowest"
        );
        // adopting a shadow keeps the number of own slots
        pages.adopt_shadow(5);
        assert_eq!(pages.own(5), None, "a seat that holds no slot adopts none");
    }

    /// **The engine's pool before the shared table, transcribed as the oracle** (the source of
    /// `StatePages` on main before ADR-0069 step 4's AMD adoption, its doc lines left out): the
    /// adopted pool must answer every take, give, adoption and count as this did.
    #[derive(Clone, Debug)]
    struct StatePagesOracle {
        own: Vec<Option<usize>>,
        shadow: Vec<Option<usize>>,
        free: Vec<usize>,
        pages: usize,
        shadows: usize,
    }

    impl StatePagesOracle {
        fn new(seats: usize, pages: usize, shadows: usize) -> Self {
            let pages = pages.min(seats);
            Self {
                own: (0..seats)
                    .map(|seat| (seat < pages).then_some(seat))
                    .collect(),
                shadow: vec![None; seats],
                free: (pages..pages + shadows).rev().collect(),
                pages,
                shadows,
            }
        }

        const fn shadow_slots(&self) -> usize {
            self.shadows
        }

        fn own(&self, seat: usize) -> Option<usize> {
            self.own.get(seat).copied().flatten()
        }

        fn shadow(&self, seat: usize) -> Option<usize> {
            self.shadow.get(seat).copied().flatten()
        }

        fn own_held(&self) -> usize {
            self.own.iter().flatten().count()
        }

        fn shadows_held(&self) -> usize {
            self.shadow.iter().flatten().count()
        }

        fn pop_lowest(&mut self) -> Option<usize> {
            self.free.pop()
        }

        fn pop_preferring(&mut self, prefer: &dyn Fn(usize) -> bool) -> Option<usize> {
            // the free list is highest first: the last match is the lowest preferred slot
            match self.free.iter().rposition(|&slot| prefer(slot)) {
                Some(at) => Some(self.free.remove(at)),
                None => self.pop_lowest(),
            }
        }

        fn free_slots(&self) -> &[usize] {
            &self.free
        }

        fn push_free(&mut self, slot: usize) {
            let at = self.free.partition_point(|held| *held > slot);
            self.free.insert(at, slot);
        }

        fn take_own(&mut self, seat: usize) -> Result<usize, NoStatePage> {
            self.take_own_preferring(seat, &|_| false)
        }

        fn take_own_preferring(
            &mut self,
            seat: usize,
            prefer: &dyn Fn(usize) -> bool,
        ) -> Result<usize, NoStatePage> {
            if let Some(held) = self.own(seat) {
                return Ok(held);
            }
            if seat >= self.own.len() || self.own_held() >= self.pages {
                return Err(NoStatePage);
            }
            let slot = self.pop_preferring(prefer).ok_or(NoStatePage)?;
            self.own[seat] = Some(slot);
            Ok(slot)
        }

        fn release_own(&mut self, seat: usize) -> bool {
            match self.own.get_mut(seat).and_then(Option::take) {
                Some(slot) => {
                    self.push_free(slot);
                    true
                }
                None => false,
            }
        }

        fn release_all(&mut self) {
            for seat in 0..self.own.len() {
                self.release_own(seat);
            }
        }

        fn take_shadow(&mut self, seat: usize) -> Result<usize, NoStatePage> {
            self.take_shadow_preferring(seat, &|_| false)
        }

        fn take_shadow_preferring(
            &mut self,
            seat: usize,
            prefer: &dyn Fn(usize) -> bool,
        ) -> Result<usize, NoStatePage> {
            if let Some(held) = self.shadow(seat) {
                return Ok(held);
            }
            if seat >= self.shadow.len() || self.shadows_held() >= self.shadows {
                return Err(NoStatePage);
            }
            let slot = self.pop_preferring(prefer).ok_or(NoStatePage)?;
            self.shadow[seat] = Some(slot);
            Ok(slot)
        }

        fn discard_shadow(&mut self, seat: usize) {
            if let Some(slot) = self.shadow.get_mut(seat).and_then(Option::take) {
                self.push_free(slot);
            }
        }

        fn adopt_shadow(&mut self, seat: usize) {
            let Some(slot) = self.shadow.get_mut(seat).and_then(Option::take) else {
                return;
            };
            match self.own.get_mut(seat) {
                Some(own) if own.is_some() => {
                    if let Some(old) = own.replace(slot) {
                        self.push_free(old);
                    }
                }
                _ => self.push_free(slot),
            }
        }

        fn own_spare(&self) -> usize {
            self.pages
                .saturating_sub(self.own_held())
                .min(self.free.len())
        }

        fn spare(&self) -> usize {
            self.free.len()
        }
    }

    /// A splitmix64 stream: the parity runs are the same on every machine.
    struct Draw(u64);

    impl Draw {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }

        fn below(&mut self, bound: usize) -> usize {
            usize::try_from(self.next() % bound.max(1) as u64).unwrap_or(0)
        }
    }

    /// **The adopted pool answers the oracle's every word** (ADR-0069 step 4, AMD's adoption: the
    /// shared State/Shadow table in place of the engine's own free list): 400 random pools of 1 to 12
    /// ids, pages and shadows, 300 random words each (takes of an own slot and a shadow with a random
    /// set of mapped slots preferred, gives, discards, adoptions, a release of every own slot), every
    /// answer and, after each word, every seat's own slot and shadow, the free slots in their order,
    /// the spare own slots and the shadows held are the oracle's.
    ///
    /// **Mutation.** Hand out the highest free slot (`FreeOrder::Oldest` for the states table), or
    /// let `adopt` keep the old slot: the first differing word fails.
    #[test]
    fn the_adopted_pool_answers_the_oracles_every_word() {
        let mut draw = Draw(0x5eed_0069_0004);
        for _ in 0..400 {
            let seats = 1 + draw.below(12);
            let pages = draw.below(seats + 2);
            let shadows = draw.below(seats + 1);
            let mut pool = StatePages::new(seats, pages, shadows);
            let mut oracle = StatePagesOracle::new(seats, pages, shadows);
            if draw.below(2) == 0 {
                pool.release_all();
                oracle.release_all();
            }
            for word in 0..300 {
                let seat = draw.below(seats + 1);
                let mapped = draw.next();
                let prefer = move |slot: usize| slot < 64 && (mapped >> slot) & 1 == 1;
                match draw.below(9) {
                    0 => assert_eq!(pool.take_own(seat), oracle.take_own(seat), "{word}"),
                    1 | 2 => assert_eq!(
                        pool.take_own_preferring(seat, &prefer),
                        oracle.take_own_preferring(seat, &prefer),
                        "{word}"
                    ),
                    3 => assert_eq!(pool.take_shadow(seat), oracle.take_shadow(seat), "{word}"),
                    4 => assert_eq!(
                        pool.take_shadow_preferring(seat, &prefer),
                        oracle.take_shadow_preferring(seat, &prefer),
                        "{word}"
                    ),
                    5 => assert_eq!(pool.release_own(seat), oracle.release_own(seat), "{word}"),
                    6 => {
                        pool.discard_shadow(seat);
                        oracle.discard_shadow(seat);
                    }
                    7 => {
                        pool.adopt_shadow(seat);
                        oracle.adopt_shadow(seat);
                    }
                    _ => {
                        if draw.below(20) == 0 {
                            pool.release_all();
                            oracle.release_all();
                        }
                    }
                }
                for seat in 0..=seats {
                    assert_eq!(pool.own(seat), oracle.own(seat), "{word} own {seat}");
                    assert_eq!(
                        pool.shadow(seat),
                        oracle.shadow(seat),
                        "{word} shadow {seat}"
                    );
                }
                assert_eq!(pool.free_slots(), oracle.free_slots().to_vec(), "{word}");
                assert_eq!(pool.own_spare(), oracle.own_spare(), "{word}");
                assert_eq!(pool.shadows_held(), oracle.shadows_held(), "{word}");
                assert_eq!(pool.shadow_slots(), oracle.shadow_slots(), "{word}");
                assert_eq!(pool.spare(), oracle.spare(), "{word}");
            }
        }
    }

    use crate::kernels::dflash::RingPool;
    use tenta_pool_runtime::{RoomDevice, RoomOrder, RoomStep, walk_room};

    /// **The facts the engine's demand is read under**: the ledger's granule, the state records'
    /// stride where they are the budget's, whether verifies take shadows, whether a drafter is
    /// attached and whether its rings are the budget's, one ring's charge.
    #[derive(Clone, Copy, Debug)]
    struct Facts {
        granule: Option<u64>,
        state_on: bool,
        stride: u64,
        shadows: bool,
        drafter: bool,
        ring_on: bool,
        ring_charge: u64,
    }

    impl Facts {
        fn rule(self) -> RecordRule {
            amd_record_rule(
                self.granule,
                self.state_on.then_some(self.stride),
                self.shadows,
                (self.drafter && self.ring_on).then_some(self.ring_charge),
            )
        }

        fn whole(self, bytes: u64) -> u64 {
            let granule = self.granule.unwrap_or(1).max(1);
            bytes.div_ceil(granule) * granule
        }
    }

    /// **One engine and its drafter, as the words move them**: the state pages, the drafter's ring
    /// pool, the housings' mapping, the drafter's `held` and the pool's grants. `shared` is the
    /// shared demand's world (the rings lent to the engine's table, the drafter's known contexts
    /// noted into it); otherwise the world before it (two tables, no context noted).
    struct World {
        states: StatePages,
        rings: RingPool,
        held: Vec<Option<usize>>,
        granted: Vec<usize>,
        state_mapped: Vec<bool>,
        ring_mapped: Vec<bool>,
        shared: bool,
    }

    impl World {
        fn new(seats: usize, pages: usize, shadows: usize, rings: usize, shared: bool) -> Self {
            let states = StatePages::new(seats, pages, shadows);
            let mut pool = RingPool::new(seats, rings);
            if shared {
                assert!(pool.lend_to(&states.shared()));
            }
            Self {
                states,
                rings: pool,
                held: vec![Some(0); seats],
                granted: vec![0; seats],
                state_mapped: vec![false; pages.min(seats) + shadows],
                ring_mapped: vec![false; rings],
                shared,
            }
        }

        fn note_context(&mut self, seat: usize, known: bool) {
            if self.shared {
                self.rings.note_context(seat, known);
            }
        }

        /// The drafter's `forget_seat`.
        fn forget_seat(&mut self, seat: usize) {
            if let Some(held) = self.held.get_mut(seat) {
                *held = None;
            }
            self.note_context(seat, false);
            self.rings.give(seat);
            self.rings.hold_ahead(seat, false);
        }

        /// The drafter's `truncate(seat, 0)`.
        fn truncate_to_nothing(&mut self, seat: usize) {
            if let Some(held) = self.held.get_mut(seat) {
                *held = Some(0);
            }
            self.note_context(seat, true);
            self.rings.give(seat);
        }

        /// The drafter's `start_at`.
        fn start_at(&mut self, seat: usize, position: usize) {
            if let Some(held) = self.held.get_mut(seat) {
                *held = Some(position);
            }
            self.note_context(seat, true);
        }

        /// The drafter's `ring_runs` over `seats` (`refuse` the housing's refusal of a map).
        fn append(&mut self, seats: &[usize], refuse: bool, ring_on: bool) {
            let busy = seats.to_vec();
            let mut ringed = Vec::new();
            for &seat in seats {
                if self.rings.region(seat).is_some() {
                    ringed.push(seat);
                } else if self.held.get(seat).copied().flatten().is_some() {
                    let mapped = &self.ring_mapped;
                    let taken = self
                        .rings
                        .take_preferring(seat, |ring| mapped.get(ring).copied().unwrap_or(false));
                    let acquired = match taken {
                        Some(ring) if !refuse => {
                            self.ring_mapped[ring] = true;
                            true
                        }
                        Some(_) => {
                            self.rings.give(seat);
                            false
                        }
                        None => false,
                    };
                    if acquired {
                        ringed.push(seat);
                        continue;
                    }
                    let idle = if ring_on {
                        self.rings.reclaim_unbacked(seat, &busy)
                    } else {
                        self.rings.reclaim(seat, &busy)
                    };
                    if let Some(idle) = idle {
                        self.forget_seat(idle);
                        ringed.push(seat);
                    } else {
                        self.rings.count_dry();
                        self.forget_seat(seat);
                    }
                }
            }
            self.rings.appended(ringed);
        }

        /// The engine's grant of `positions` to `seat` and its promise mark.
        fn grant(&mut self, seat: usize, positions: usize) {
            if let Some(granted) = self.granted.get_mut(seat) {
                *granted = positions;
            }
            if self.shared {
                self.states.records_mut().promise(seat, positions > 0);
            } else {
                self.rings.promise(seat, positions > 0);
            }
        }

        fn promised(&self, seat: usize) -> bool {
            self.granted.get(seat).is_some_and(|granted| *granted > 0)
        }

        fn has_ring(&self, seat: usize) -> bool {
            self.rings.region(seat).is_some()
        }

        fn held(&self, seat: usize) -> Option<usize> {
            self.held.get(seat).copied().flatten()
        }

        fn ring_backed(&self, ring: usize) -> bool {
            self.ring_mapped.get(ring).copied().unwrap_or(false)
        }

        fn state_backed(&self, slot: usize) -> bool {
            self.state_mapped.get(slot).copied().unwrap_or(false)
        }

        /// The shared world's table, its notes set from the housings under `facts`.
        fn noted(&self, facts: Facts) -> std::cell::RefMut<'_, PoolRecords> {
            let mut records = self.states.records_mut();
            note_housings(
                &mut records,
                facts.rule(),
                |slot| facts.state_on && self.state_backed(slot),
                |ring| facts.drafter && facts.ring_on && self.ring_backed(ring),
            );
            records
        }
    }

    /// **The demand before the shared one, transcribed as the oracle** (`kv_budget.rs` on main
    /// before ADR-0069 step 4's shared demand: `records_unbacked`, `rings_held_ahead_bytes`,
    /// `rings_riding`, `ring_free_by_count`, `hold_ring_ahead`, `ring_take_keep`,
    /// `spare_record_bytes`, `records_still_wanted_riding`, `one_budget_room`'s ring, the module's
    /// `ring_wanted_by_a_new_request`, the drafter's `ring_bytes_wanted`, `spare_backed_rings` and
    /// `ring_held_ahead`, `seat_record_charges`), over the world before it.
    struct OldDemand<'a> {
        world: &'a World,
        facts: Facts,
    }

    impl OldDemand<'_> {
        fn seats(&self) -> usize {
            self.world.held.len()
        }

        fn ring_held_ahead(&self, seat: usize) -> bool {
            self.world.rings.held_ahead(seat)
                && self.world.held(seat).is_some()
                && !self.world.has_ring(seat)
        }

        fn spare_backed_rings(&self) -> usize {
            self.world
                .rings
                .free_list()
                .into_iter()
                .filter(|&ring| self.world.ring_backed(ring))
                .count()
        }

        fn ring_bytes_wanted(&self, seats: &[usize]) -> u64 {
            if !self.facts.ring_on {
                return 0;
            }
            let mut seats: Vec<usize> = seats
                .iter()
                .copied()
                .filter(|&seat| !self.world.has_ring(seat) && self.world.held(seat).is_some())
                .collect();
            seats.sort_unstable();
            seats.dedup();
            seats.len().saturating_sub(self.spare_backed_rings()) as u64 * self.facts.ring_charge
        }

        fn ring_wanted_by_a_new_request(&self, seat: usize) -> u64 {
            let asked = if self.world.held(seat).is_some() {
                Some(seat)
            } else {
                (0..self.seats())
                    .find(|&other| self.world.held(other).is_some() && !self.world.has_ring(other))
            };
            asked.map_or(self.facts.ring_charge, |asked| {
                self.ring_bytes_wanted(&[asked])
            })
        }

        fn records_unbacked(&self, seat: usize, spare_left: usize) -> (u64, u64) {
            let record = self.facts.whole(self.facts.stride);
            let backed =
                |slot: Option<usize>| slot.is_some_and(|slot| self.world.state_backed(slot));
            let (mut mandatory, mut optional) = (0, 0);
            if self.facts.state_on {
                if !backed(self.world.states.own(seat)) {
                    mandatory += record;
                }
                if self.facts.shadows && !backed(self.world.states.shadow(seat)) {
                    mandatory += record;
                }
            }
            if self.facts.drafter
                && self.facts.ring_on
                && !self.ring_held_ahead(seat)
                && !self
                    .world
                    .rings
                    .region(seat)
                    .is_some_and(|ring| self.world.ring_backed(ring))
            {
                optional += if spare_left == self.spare_backed_rings() {
                    self.facts.whole(self.ring_wanted_by_a_new_request(seat))
                } else if spare_left > 0 {
                    0
                } else {
                    self.facts.whole(self.facts.ring_charge)
                };
            }
            (mandatory, optional)
        }

        fn rings_riding(&self, counted: impl Fn(usize) -> bool) -> usize {
            if !self.facts.drafter {
                return 0;
            }
            (0..self.seats())
                .filter(|&seat| counted(seat) && self.ring_held_ahead(seat))
                .count()
        }

        fn rings_held_ahead_bytes(&self, counted: impl Fn(usize) -> bool) -> u64 {
            if !self.facts.drafter || !self.facts.ring_on {
                return 0;
            }
            tenta_pool_runtime::riding_ring_bytes(
                self.rings_riding(counted),
                self.spare_backed_rings(),
                self.facts.ring_charge,
            )
        }

        fn ring_free_by_count(&self, seat: usize) -> bool {
            self.facts.drafter && {
                let riding = (0..self.seats())
                    .filter(|&other| other != seat && self.ring_held_ahead(other))
                    .count();
                self.world.rings.free() > riding
            }
        }

        fn hold_ring_ahead_rides(&self, seat: usize) -> bool {
            if !self.facts.drafter {
                return false;
            }
            if self.ring_held_ahead(seat) {
                return true;
            }
            self.facts.ring_on
                && self.world.held(seat).is_some()
                && !self.world.has_ring(seat)
                && self.ring_free_by_count(seat)
        }

        fn ring_take_keep(&self, need: u64, seats: &[usize]) -> (u64, u64) {
            if !self.facts.drafter {
                return (need, 0);
            }
            let promised = |seat: usize| self.world.promised(seat);
            let mut takers: Vec<usize> = seats
                .iter()
                .copied()
                .filter(|&seat| self.world.held(seat).is_some() && !self.world.has_ring(seat))
                .collect();
            takers.sort_unstable();
            takers.dedup();
            let others = if self.facts.ring_on {
                tenta_pool_runtime::riding_ring_bytes(
                    self.rings_riding(|seat| promised(seat) && !seats.contains(&seat)),
                    self.spare_backed_rings().saturating_sub(takers.len()),
                    self.facts.ring_charge,
                )
            } else {
                0
            };
            (
                need.saturating_sub(self.rings_held_ahead_bytes(promised)) + others,
                others,
            )
        }

        fn spare_record_bytes(&self) -> u64 {
            if !self.facts.state_on {
                return 0;
            }
            self.world
                .states
                .free_slots()
                .iter()
                .filter(|&&slot| self.world.state_backed(slot))
                .count() as u64
                * self.facts.whole(self.facts.stride)
        }

        fn records_still_wanted_riding(
            &self,
            region: Option<usize>,
            optional: bool,
            riding: bool,
        ) -> u64 {
            if self.facts.granule.is_none() {
                return 0;
            }
            let promised = |seat: usize| Some(seat) == region || self.world.promised(seat);
            let spare = if self.facts.drafter {
                self.spare_backed_rings()
            } else {
                0
            };
            let spare_left = if riding {
                spare.saturating_sub(self.rings_riding(promised))
            } else {
                spare
            };
            let wanted: u64 = (0..self.seats())
                .filter(|&seat| promised(seat))
                .map(|seat| {
                    let (mandatory, drafting) = self.records_unbacked(seat, spare_left);
                    mandatory + if optional { drafting } else { 0 }
                })
                .sum();
            let rings = if riding {
                self.rings_held_ahead_bytes(promised)
            } else {
                0
            };
            wanted.saturating_sub(self.spare_record_bytes()) + rings
        }

        fn ring_room_wanted(&self, seat: usize) -> u64 {
            if self.facts.drafter
                && self.facts.ring_on
                && !self.world.has_ring(seat)
                && self.ring_free_by_count(seat)
            {
                self.facts.whole(self.ring_wanted_by_a_new_request(seat))
            } else {
                0
            }
        }

        fn seat_record_charges(&self) -> (u64, u64, u64) {
            if self.facts.granule.is_none() {
                return (0, 0, 0);
            }
            let record = if self.facts.state_on {
                self.facts.whole(self.facts.stride)
            } else {
                0
            };
            let shadow = if self.facts.shadows { record } else { 0 };
            let ring = if self.facts.drafter && self.facts.ring_on {
                self.facts.ring_charge
            } else {
                0
            };
            (record, shadow, ring)
        }
    }

    /// **The shared demand over the engine's one table answers the demand before it, word for word**
    /// (ADR-0069 step 4, the shared demand and the drafter's rings lent to the engine's table): 300
    /// random engines (1 to 9 ids, pages, shadows and rings, the facts the demand is read under:
    /// a ledger or none, records on demand or backed at the cut, verifies with shadows or without, a
    /// drafter or none, rings of the budget or backed at the load) of 400 random words each (takes,
    /// gives, discards and adoptions of states and shadows, the housings mapping and unmapping on
    /// their own, the drafter's appends with a refused map, its reclaim and forgotten contexts, cuts
    /// to nothing and starts, the grants and their promise marks, the rides held and let go, the
    /// passes, the pins). After every word the two worlds' tables hand out the same slots and rings
    /// (the context noted changes no ring), and every reading is the old one: what the promised
    /// seats' records still want with and without `region`, optional and riding, the spare records,
    /// the seat's charges, whether a ring rides, a ring take's keep and a new promise's ring room.
    ///
    /// **Mutation.** Note no context (`note_context` a no-op), the spare states left out of the
    /// notes, the shadows charged where verifies take none, a promise noted where none is granted:
    /// the first differing word fails.
    #[test]
    fn the_shared_demand_over_one_table_answers_the_old_demand_every_word() {
        let mut draw = Draw(0x5eed_0069_0043);
        for engine in 0..300 {
            let seats = 1 + draw.below(9);
            let pages = draw.below(seats + 2);
            let shadows = draw.below(seats + 1);
            let rings = draw.below(seats + 2);
            let granule = 2_u64 << 20;
            let mut facts = Facts {
                granule: (draw.below(6) != 0).then_some(granule),
                state_on: draw.below(4) != 0,
                stride: 1 + draw.next() % (5 * granule),
                shadows: draw.below(3) != 0,
                drafter: draw.below(5) != 0,
                ring_on: draw.below(4) != 0,
                ring_charge: (1 + draw.next() % 4) * granule,
            };
            // records and rings are mapped on demand only from a ledger (the one byte budget)
            if facts.granule.is_none() {
                facts.state_on = false;
                facts.ring_on = false;
            }
            let mut old = World::new(seats, pages, shadows, rings, false);
            let mut new = World::new(seats, pages, shadows, rings, true);
            if draw.below(2) == 0 {
                old.states.release_all();
                new.states.release_all();
            }
            for word in 0..400 {
                let seat = draw.below(seats + 1).min(seats.saturating_sub(1));
                let mapped = draw.next();
                let prefer = |world: &World| {
                    let flags = world.state_mapped.clone();
                    move |slot: usize| flags.get(slot).copied().unwrap_or(false)
                };
                let at = format!("engine {engine} word {word} facts {facts:?}");
                match draw.below(17) {
                    0 => {
                        let (a, b) = (prefer(&old), prefer(&new));
                        assert_eq!(
                            old.states.take_own_preferring(seat, &a),
                            new.states.take_own_preferring(seat, &b),
                            "{at}"
                        );
                    }
                    1 => assert_eq!(
                        old.states.release_own(seat),
                        new.states.release_own(seat),
                        "{at}"
                    ),
                    2 => {
                        let (a, b) = (prefer(&old), prefer(&new));
                        assert_eq!(
                            old.states.take_shadow_preferring(seat, &a),
                            new.states.take_shadow_preferring(seat, &b),
                            "{at}"
                        );
                    }
                    3 => {
                        old.states.discard_shadow(seat);
                        new.states.discard_shadow(seat);
                    }
                    4 => {
                        old.states.adopt_shadow(seat);
                        new.states.adopt_shadow(seat);
                    }
                    5 => {
                        let slot = usize::try_from(mapped % 64).unwrap_or(0);
                        for world in [&mut old, &mut new] {
                            if let Some(flag) = world.state_mapped.get_mut(slot) {
                                *flag = !*flag;
                            }
                        }
                    }
                    6 => {
                        let ring = usize::try_from(mapped % 64).unwrap_or(0);
                        for world in [&mut old, &mut new] {
                            if let Some(flag) = world.ring_mapped.get_mut(ring) {
                                *flag = !*flag;
                            }
                        }
                    }
                    7 | 8 => {
                        let runs: Vec<usize> = (0..seats)
                            .filter(|&other| (mapped >> other) & 1 == 1)
                            .collect();
                        let refuse = draw.below(6) == 0;
                        old.append(&runs, refuse, facts.ring_on);
                        new.append(&runs, refuse, facts.ring_on);
                    }
                    9 => {
                        old.truncate_to_nothing(seat);
                        new.truncate_to_nothing(seat);
                    }
                    10 => {
                        old.forget_seat(seat);
                        new.forget_seat(seat);
                    }
                    11 => {
                        let position = draw.below(64);
                        old.start_at(seat, position);
                        new.start_at(seat, position);
                    }
                    12 => {
                        let positions = if draw.below(2) == 0 {
                            0
                        } else {
                            1 + draw.below(9)
                        };
                        old.grant(seat, positions);
                        new.grant(seat, positions);
                    }
                    13 => {
                        let rides = OldDemand { world: &old, facts }.hold_ring_ahead_rides(seat);
                        if rides {
                            old.rings.hold_ahead(seat, true);
                        }
                        let shared = facts.drafter && {
                            let mut records = new.noted(facts);
                            let known = records.context_known(seat);
                            records.ride(seat, known)
                        };
                        assert_eq!(rides, shared, "{at}: whether seat {seat}'s ring rides");
                    }
                    14 => {
                        let all = draw.below(2) == 0;
                        let pick = |other: usize| all || other == seat;
                        let before: Vec<usize> = if facts.drafter {
                            let ahead = OldDemand { world: &old, facts };
                            (0..seats)
                                .filter(|&other| pick(other) && ahead.ring_held_ahead(other))
                                .collect()
                        } else {
                            Vec::new()
                        };
                        for &other in &before {
                            old.rings.hold_ahead(other, false);
                        }
                        let shared = if facts.drafter {
                            new.states.records_mut().drop_rings_ahead(pick)
                        } else {
                            Vec::new()
                        };
                        assert_eq!(before, shared, "{at}: the rides let go");
                    }
                    15 => {
                        old.rings.appended(std::iter::empty());
                        new.rings.appended(std::iter::empty());
                    }
                    _ => {
                        let pinned = draw.below(2) == 0;
                        old.rings.pin(seat, pinned);
                        new.rings.pin(seat, pinned);
                    }
                }
                // the context noted moves no slot and no ring
                for other in 0..seats {
                    assert_eq!(old.states.own(other), new.states.own(other), "{at}");
                    assert_eq!(old.states.shadow(other), new.states.shadow(other), "{at}");
                    assert_eq!(old.rings.region(other), new.rings.region(other), "{at}");
                }
                assert_eq!(old.states.free_slots(), new.states.free_slots(), "{at}");
                assert_eq!(old.rings.free_list(), new.rings.free_list(), "{at}");
                assert_eq!(old.rings.free(), new.rings.free(), "{at}");
                assert_eq!(old.rings.dry(), new.rings.dry(), "{at}");
                assert_eq!(old.state_mapped, new.state_mapped, "{at}");
                assert_eq!(old.ring_mapped, new.ring_mapped, "{at}");
                // every reading
                let oracle = OldDemand { world: &old, facts };
                let records = new.noted(facts);
                for region in std::iter::once(None).chain((0..seats).map(Some)) {
                    for optional in [false, true] {
                        for riding in [false, true] {
                            assert_eq!(
                                records.wanted(region, optional, riding),
                                oracle.records_still_wanted_riding(region, optional, riding),
                                "{at}: wanted {region:?} {optional} {riding}"
                            );
                        }
                        assert_eq!(
                            records.records_still_wanted(region, optional),
                            oracle.records_still_wanted_riding(region, optional, region.is_none()),
                            "{at}: still wanted {region:?} {optional}"
                        );
                    }
                }
                if facts.granule.is_some() {
                    assert_eq!(
                        records.spare_record_bytes(),
                        oracle.spare_record_bytes(),
                        "{at}: spare records"
                    );
                }
                let charges = records.seat_record_charges();
                assert_eq!(
                    (charges.state, charges.shadow, charges.ring),
                    oracle.seat_record_charges(),
                    "{at}: charges"
                );
                let need = draw.next() % (8 * granule);
                let takers: Vec<usize> = (0..seats).filter(|_| draw.below(2) == 0).collect();
                assert_eq!(
                    ring_take_keep_of(&records, need, &takers),
                    oracle.ring_take_keep(need, &takers),
                    "{at}: keep {takers:?}"
                );
                if facts.drafter && facts.granule.is_some() {
                    for other in 0..seats {
                        assert_eq!(
                            ring_room_wanted(&records, other),
                            oracle.ring_room_wanted(other),
                            "{at}: ring room {other}"
                        );
                    }
                }
            }
        }
    }

    /// **A record map's room, the way the engine gives it**: the state records arena (a slot
    /// mapped or not, a budget of free bytes), the drafter's ring housing, the key/value pool's top
    /// extents and its spill, every call logged.
    #[derive(Clone, Debug)]
    struct Room {
        state_mapped: Vec<bool>,
        ring_mapped: Vec<bool>,
        free: u64,
        record: u64,
        ring: u64,
        extents: u64,
        extent: u64,
        /// The extents a give-back finds free at a time (it gives at most these, short of the record).
        free_extents: u64,
        spill: Option<u64>,
        rings_on_demand: bool,
        log: Vec<String>,
    }

    impl Room {
        fn map(&mut self, slot: usize) -> bool {
            if self.state_mapped[slot] {
                return true;
            }
            if self.free < self.record {
                self.log.push(format!("map {slot} dry"));
                return false;
            }
            self.free -= self.record;
            self.state_mapped[slot] = true;
            self.log.push(format!("map {slot}"));
            true
        }

        /// `StateRecords::back` before the walk: settle, map, and on a want of room the spares of
        /// `spare` one at a time, the highest first.
        fn old_back(&mut self, slot: usize, spare: &[usize]) -> bool {
            if self.state_mapped[slot] {
                return true;
            }
            self.log.push("trim".to_owned());
            let mut spare: Vec<usize> = spare
                .iter()
                .copied()
                .filter(|&held| held != slot && self.state_mapped[held])
                .collect();
            spare.sort_unstable();
            loop {
                if self.map(slot) {
                    return true;
                }
                let Some(given) = spare.pop() else {
                    return false;
                };
                self.unmap_state(given);
            }
        }

        fn unmap_state(&mut self, slot: usize) -> bool {
            if !self.state_mapped[slot] {
                return false;
            }
            self.state_mapped[slot] = false;
            self.free += self.record;
            self.log.push(format!("unmap state {slot}"));
            true
        }

        fn unmap_ring(&mut self, ring: usize) -> bool {
            if !self.ring_mapped[ring] {
                return false;
            }
            self.ring_mapped[ring] = false;
            self.free += self.ring;
            self.log.push(format!("unmap ring {ring}"));
            true
        }

        fn give_back_kv_for(&mut self) -> bool {
            if self.extents == 0 {
                return false;
            }
            let count = self
                .record
                .saturating_sub(self.free)
                .div_ceil(self.extent)
                .clamp(1, self.extents)
                .min(self.free_extents.max(1));
            self.extents -= count;
            self.free += count * self.extent;
            self.log.push(format!("extents {count}"));
            true
        }

        fn make_kv_room_for(&mut self) -> bool {
            let Some(bytes) = self.spill.take() else {
                return false;
            };
            self.free += bytes;
            self.log.push("spill".to_owned());
            true
        }

        /// **`back_record` before the walk, transcribed** (its spares the free state slots, the
        /// highest first, and the ring pool's free list).
        fn old_back_record(&mut self, slot: usize, spare: &[usize], free_rings: &[usize]) -> bool {
            if self.old_back(slot, spare) {
                return true;
            }
            if self.rings_on_demand {
                self.log.push("wait".to_owned());
                let mut given = 0;
                for &ring in free_rings {
                    if self.unmap_ring(ring) {
                        given += 1;
                    }
                }
                if given > 0 && self.old_back(slot, spare) {
                    return true;
                }
            }
            while self.give_back_kv_for() {
                if self.old_back(slot, spare) {
                    return true;
                }
            }
            if self.make_kv_room_for() {
                return self.old_back(slot, spare);
            }
            false
        }
    }

    /// The room as the walk's device, backing state slot `asked`.
    struct RoomWalker<'a> {
        room: &'a mut Room,
        asked: usize,
    }

    impl tenta_pool_runtime::DeviceErrors for RoomWalker<'_> {
        type Error = String;

        fn pool_refusal(refusal: tenta_pool_runtime::PoolRefusal) -> String {
            format!("{refusal:?}")
        }

        fn is_ordinary_busy(_error: &String) -> bool {
            false
        }

        fn torn(error: String) -> String {
            error
        }
    }

    impl tenta_pool_runtime::RecordDevice for RoomWalker<'_> {
        fn map_record(
            &mut self,
            _ask: tenta_pool_runtime::RecordAsk<'_>,
        ) -> Result<tenta_pool_runtime::RecordMapped, String> {
            Err("not asked".to_owned())
        }

        fn resize_record(
            &mut self,
            _ask: tenta_pool_runtime::RecordResize<'_>,
        ) -> Result<tenta_pool_runtime::RecordMapped, String> {
            Err("not asked".to_owned())
        }

        fn unmap_record(&mut self, slot: RecordSlot) -> Result<u64, String> {
            let at = usize::try_from(slot.slot).unwrap_or(usize::MAX);
            Ok(match slot.table {
                RecordTable::States if self.room.unmap_state(at) => self.room.record,
                RecordTable::Rings if self.room.unmap_ring(at) => self.room.ring,
                _ => 0,
            })
        }

        fn zero_record(&mut self, _slot: RecordSlot) -> Result<(), String> {
            Ok(())
        }
    }

    impl RoomDevice for RoomWalker<'_> {
        fn ask_map(&mut self, settle: bool) -> Result<bool, String> {
            if self.room.state_mapped[self.asked] {
                return Ok(true);
            }
            if settle {
                self.room.log.push("trim".to_owned());
            }
            Ok(self.room.map(self.asked))
        }

        fn before_every_spare(&mut self, kinds: &[RecordKind]) -> Result<(), String> {
            if kinds.contains(&RecordKind::Ring) && self.room.rings_on_demand {
                self.room.log.push("wait".to_owned());
            }
            Ok(())
        }

        fn room_step(&mut self, step: u32) -> Result<bool, String> {
            Ok(match step {
                super::super::pool_device::ROOM_KV_EXTENTS => self.room.give_back_kv_for(),
                super::super::pool_device::ROOM_KV_SPILL => self.room.make_kv_room_for(),
                _ => false,
            })
        }
    }

    /// A log with each run of ring unmaps in one order (a step that gives every spare ring gives
    /// them back with no map, take or read between: the set is what it gives).
    fn rings_as_sets(log: &[String]) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        let mut run: Vec<String> = Vec::new();
        for line in log {
            if line.starts_with("unmap ring") {
                run.push(line.clone());
                continue;
            }
            run.sort();
            out.append(&mut run);
            out.push(line.clone());
        }
        run.sort();
        out.append(&mut run);
        out
    }

    /// **`back_record` walked by its stated order gives what it gave, in its order** (ADR-0069 step
    /// 4: `BACK_RECORD_ORDER` over the shared `walk_room` in place of AMD's own sequence): 2,000
    /// random engines (a states table of up to 12 slots with seats holding some, a ring pool with
    /// seats holding some, each housing mapping a random set, a budget of free bytes, key/value
    /// extents and a spill or none, rings of the budget or backed at the load), one map asked of an
    /// unmapped slot. The walk answers what the old sequence answered, and its log of settles,
    /// maps, unmaps, waits, extents and spills is the old one's, line for line, every run of ring
    /// unmaps taken as a set (a step that gives every spare ring makes no map, take or read between
    /// them; the walk gives them the ring a take reaches last first, the old one the free list's
    /// front first).
    ///
    /// **Mutation.** Every spare state given at once (`EverySpare` for the states), the rings asked
    /// before the states, the extents not repeated, a settle where the old map settled none: the
    /// first differing engine fails.
    #[test]
    fn back_record_walked_by_its_order_gives_what_it_gave() {
        let order: RoomOrder = super::super::pool_device::BACK_RECORD_ORDER;
        assert!(matches!(order.0.first(), Some(RoomStep::EachSpare(_))));
        let mut draw = Draw(0x5eed_0069_0044);
        let granule = 2_u64 << 20;
        for engine in 0..2_000 {
            let seats = 1 + draw.below(8);
            let pages = draw.below(seats + 1);
            let shadows = draw.below(5);
            let rings = draw.below(6);
            let states = StatePages::new(seats, pages, shadows);
            let mut pool = RingPool::new(seats, rings);
            assert!(pool.lend_to(&states.shared()));
            let mut states = states;
            states.release_all();
            for seat in 0..seats {
                if draw.below(2) == 0 {
                    let _ = states.take_own_preferring(seat, &|_| false);
                }
                if draw.below(4) == 0 {
                    let _ = pool.take_preferring(seat, |_| false);
                }
            }
            let slots = pages.min(seats) + shadows;
            let Some(asked) = (0..slots).find(|&slot| {
                !states.free_slots().contains(&slot)
                    && (0..seats).any(|seat| states.own(seat) == Some(slot))
            }) else {
                continue;
            };
            let record = 1 + draw.next() % (4 * granule);
            let rings_on_demand = draw.below(4) != 0;
            let mut room = Room {
                state_mapped: (0..slots)
                    .map(|slot| slot != asked && draw.below(2) == 0)
                    .collect(),
                ring_mapped: (0..rings).map(|_| draw.below(2) == 0).collect(),
                free: draw.next() % (2 * record),
                record,
                ring: (1 + draw.next() % 2) * granule,
                extents: u64::try_from(draw.below(6)).unwrap_or(0),
                extent: 1 + draw.next() % (2 * record),
                free_extents: 1 + u64::try_from(draw.below(3)).unwrap_or(0),
                spill: (draw.below(2) == 0).then(|| draw.next() % (2 * record)),
                rings_on_demand,
                log: Vec::new(),
            };
            let mut old = room.clone();
            let spare = states.free_slots();
            let free_rings = pool.free_list();
            let old_mapped = old.old_back_record(asked, &spare, &free_rings);
            let facts = Facts {
                granule: Some(granule),
                state_on: true,
                stride: record,
                shadows: true,
                drafter: true,
                ring_on: rings_on_demand,
                ring_charge: room.ring,
            };
            let spares = {
                let mut records = states.records_mut();
                note_housings(
                    &mut records,
                    facts.rule(),
                    |slot| room.state_mapped.get(slot).copied().unwrap_or(false),
                    |ring| rings_on_demand && room.ring_mapped.get(ring).copied().unwrap_or(false),
                );
                records.room_spares(order)
            };
            let walk = walk_room(
                order,
                &spares,
                &mut RoomWalker {
                    room: &mut room,
                    asked,
                },
            )
            .expect("no refusal");
            assert_eq!(walk.mapped, old_mapped, "engine {engine}");
            assert_eq!(
                rings_as_sets(&room.log),
                rings_as_sets(&old.log),
                "engine {engine}"
            );
            assert_eq!(room.free, old.free, "engine {engine}");
            assert_eq!(room.state_mapped, old.state_mapped, "engine {engine}");
            assert_eq!(room.ring_mapped, old.ring_mapped, "engine {engine}");
        }
    }

    /// **Under the one byte budget every id takes a state and a shadow with an address, and nothing
    /// is backed until asked** (ADR-0069 step 4's ruling 4): 128 ids take 128 states and 128 shadows
    /// (a counted pool held at most 64 shadows), every slot inside the arena of a state and a shadow
    /// an id, the table noting no memory behind any of them; a model that does not verify holds no
    /// shadow slot. Over 200 random tables of 300 words each, every take, give, adoption, own spare
    /// and free list is the counted table's of `seats` pages and `seats` shadows, so a seat gets the
    /// slot it got (a record mapped being one the table handed out before: the housing maps only a
    /// held slot, through `back_record`'s walk).
    ///
    /// **Mutation.** Keep the 64-shadow cap under the one budget, or let `own_spare` read the
    /// uncapped table: the first assertions fail; hand out a new slot before a free one: the parity
    /// fails.
    #[test]
    fn under_one_budget_every_id_takes_a_state_and_a_shadow_with_an_address() {
        let seats = 128;
        let mut pages = StatePages::under_one_budget(seats, true);
        assert_eq!(pages.shadow_slots(), seats);
        assert_eq!(pages.own_spare(), seats);
        let mut highest = 0;
        for seat in 0..seats {
            highest = highest.max(pages.take_own(seat).expect("a state an id"));
        }
        for seat in 0..seats {
            highest = highest.max(pages.take_shadow(seat).expect("a shadow past 64"));
        }
        assert_eq!(
            highest + 1,
            2 * seats,
            "inside the arena of a state and a shadow an id"
        );
        assert_eq!((pages.own_spare(), pages.shadows_held()), (0, seats));
        {
            let records = pages.records();
            assert!((0..2 * seats).all(|slot| {
                records
                    .backing(RecordSlot {
                        table: RecordTable::States,
                        slot: u32::try_from(slot).unwrap_or(u32::MAX),
                    })
                    .is_none()
            }));
            assert_eq!(records.spares(RecordTable::States), 0, "nothing backed");
        }
        let mut plain = StatePages::under_one_budget(seats, false);
        assert_eq!(plain.shadow_slots(), 0);
        assert_eq!(plain.take_own(0), Ok(0));
        assert_eq!(
            plain.take_shadow(0),
            Err(NoStatePage),
            "an arena of one record an id"
        );
        let mut draw = Draw(0x5eed_0069_004a);
        for _ in 0..200 {
            let seats = 1 + draw.below(12);
            let mut counted = StatePages::new(seats, seats, seats);
            counted.release_all();
            let mut lifted = StatePages::under_one_budget(seats, true);
            for word in 0..300 {
                let seat = draw.below(seats);
                // a record is mapped only for a slot a seat holds (`back_record`'s walk): a slot
                // the housing holds mapped is one the table handed out before
                let grown = lifted.records().table_slots(RecordTable::States);
                let mapped = draw.next();
                let prefer = move |slot: usize| slot < grown.min(64) && (mapped >> slot) & 1 == 1;
                match draw.below(6) {
                    0 | 1 => assert_eq!(
                        counted.take_own_preferring(seat, &prefer),
                        lifted.take_own_preferring(seat, &prefer),
                        "{word}"
                    ),
                    2 => assert_eq!(
                        counted.take_shadow_preferring(seat, &prefer),
                        lifted.take_shadow_preferring(seat, &prefer),
                        "{word}"
                    ),
                    3 => assert_eq!(
                        counted.release_own(seat),
                        lifted.release_own(seat),
                        "{word}"
                    ),
                    4 => {
                        counted.discard_shadow(seat);
                        lifted.discard_shadow(seat);
                    }
                    _ => {
                        counted.adopt_shadow(seat);
                        lifted.adopt_shadow(seat);
                    }
                }
                for other in 0..seats {
                    assert_eq!(counted.own(other), lifted.own(other), "{word}");
                    assert_eq!(counted.shadow(other), lifted.shadow(other), "{word}");
                }
                assert_eq!(counted.own_spare(), lifted.own_spare(), "{word}");
                assert_eq!(counted.shadows_held(), lifted.shadows_held(), "{word}");
                // the counted table's free slots are the lifted table's and those it never grew to
                let grown = lifted.records().table_slots(RecordTable::States);
                let free = lifted.free_slots();
                assert!(
                    counted
                        .free_slots()
                        .into_iter()
                        .all(|slot| free.contains(&slot) || slot >= grown),
                    "{word}"
                );
            }
        }
    }
}
