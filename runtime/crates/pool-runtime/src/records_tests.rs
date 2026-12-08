// =============================================================================
// File: records_tests.rs
// Description: Host tests of the shared record pools (ADR-0069 steps 4a and 4a-2): the replay rows taken at least their size with the widest spare kept and wanted beside the shadows, the give-back order a device states, the floor of spare states, a held slot with no memory mapped, AMD's StatePages and RingPool behaviour on the shared tables, the two-tier ring reclaim, adopt, the hysteresis and the give-back's C2 rule, the demand against AMD's formulas, a drafter's rings lent to its target's table and taken back, a lane beside a drafting promise, a Dry take that takes nothing, and SeatPool's readers over RecordsOn; a scripted RecordDevice.
// Example: cargo test -p tenta-pool-runtime records_tests
// =============================================================================

use crate::*;
use std::collections::BTreeMap;
use tenta_cache::device_ledger::DeviceLedger;
use tenta_cache::kv_extents::KvExtents;
use tenta_cache::kv_table::KvTable;
use tenta_cache::{BlockTable, CacheGeometry};

/// **A scripted record device**: a budget of bytes each map takes its reserve from and each unmap
/// gives back; every call logged.
#[derive(Default)]
struct Scripted {
    budget: u64,
    mapped: BTreeMap<RecordSlot, u64>,
    log: Vec<String>,
    /// Unmaps answered with this error (`busy ...` is the ordinary `BUSY`).
    refuse_unmap: Option<String>,
}

impl DeviceErrors for Scripted {
    type Error = String;

    fn pool_refusal(refusal: PoolRefusal) -> String {
        refusal.to_string()
    }

    fn is_ordinary_busy(error: &String) -> bool {
        error.starts_with("busy")
    }

    fn torn(error: String) -> String {
        format!("torn: {error}")
    }
}

impl RecordDevice for Scripted {
    fn map_record(&mut self, ask: RecordAsk<'_>) -> Result<RecordMapped, String> {
        self.log
            .push(format!("map {:?} {}", ask.slot.table, ask.slot.slot));
        if ask.reserve > self.budget {
            return Ok(RecordMapped::NeedsRoom {
                short: Short::Device,
            });
        }
        self.budget -= ask.reserve;
        self.mapped.insert(ask.slot, ask.reserve);
        Ok(RecordMapped::Mapped)
    }

    fn resize_record(&mut self, ask: RecordResize<'_>) -> Result<RecordMapped, String> {
        let now = self.mapped.get(&ask.slot).copied().unwrap_or(0);
        if ask.reserve > now + self.budget {
            return Ok(RecordMapped::NeedsRoom {
                short: Short::Device,
            });
        }
        self.budget = self.budget + now - ask.reserve;
        self.mapped.insert(ask.slot, ask.reserve);
        self.log.push(format!("resize {}", ask.slot.slot));
        Ok(RecordMapped::Mapped)
    }

    fn unmap_record(&mut self, slot: RecordSlot) -> Result<u64, String> {
        if let Some(error) = &self.refuse_unmap {
            return Err(error.clone());
        }
        self.log
            .push(format!("unmap {:?} {}", slot.table, slot.slot));
        let bytes = self.mapped.remove(&slot).unwrap_or(0);
        self.budget += bytes;
        Ok(bytes)
    }

    fn zero_record(&mut self, slot: RecordSlot) -> Result<(), String> {
        self.log
            .push(format!("zero {:?} {}", slot.table, slot.slot));
        Ok(())
    }
}

const STATE: u64 = 100;
const RING: u64 = 1_000;
const LANE: u64 = 10;

/// Every kind a record of `P`, shadows taken.
const fn rule() -> RecordRule {
    RecordRule {
        granule: Some(1),
        state: Some(STATE),
        shadow: Some(STATE),
        lane: None,
        ring: Some(RING),
        replay: None,
    }
}

fn whole(bytes: u64) -> SlotBacking {
    SlotBacking {
        parts: vec![RecordPart {
            place: RecordPlace::Card(0),
            bytes,
        }],
        backed: bytes,
        reserve: bytes,
    }
}

fn back(records: &mut PoolRecords, table: RecordTable, slot: u32, bytes: u64) {
    records.set_backing(RecordSlot { table, slot }, Some(whole(bytes)));
}

fn taken(outcome: TakeOutcome) -> Option<u32> {
    match outcome {
        TakeOutcome::Taken { slot, .. } => Some(slot),
        _ => None,
    }
}

/// AMD's `StatePages::new(seats, pages, shadows)`: the first `pages` seats hold slot `seat`.
fn state_pages(seats: usize, pages: usize, shadows: usize, direct: bool) -> PoolRecords {
    let mut records = PoolRecords::new(seats, RecordCaps::counted(pages, shadows, 0, 0), rule());
    if direct {
        for seat in 0..pages.min(seats) {
            assert_eq!(
                taken(records.take(RecordKind::State, seat)),
                Some(seat as u32)
            );
        }
    }
    records
}

/// AMD's `RingPool::new(seats, rings)`.
fn ring_pool(seats: usize, rings: usize) -> PoolRecords {
    PoolRecords::new(seats, RecordCaps::counted(0, 0, 0, rings), rule())
}

fn ring(records: &PoolRecords, seat: usize) -> Option<u32> {
    records.slot(RecordKind::Ring, seat)
}

// ---------------------------------------------------------------- AMD's StatePages, ported

/// **A shadow is taken from the pool and a commit returns it** (AMD's
/// `a_shadow_is_taken_from_the_pool_and_returned_by_a_commit`).
///
/// **Mutation.** Drop the release of the old slot in `adopt`: the pool leaks a slot per adopted run
/// and the final accounting fails.
#[test]
fn records_a_shadow_is_taken_from_the_pool_and_returned_by_a_commit() {
    let mut pages = state_pages(4, 4, 2, true);
    assert_eq!(pages.free_slots(RecordTable::States).len(), 2);
    let first = taken(pages.take(RecordKind::Shadow, 0)).expect("a spare slot");
    let second = taken(pages.take(RecordKind::Shadow, 1)).expect("a spare slot");
    assert_ne!(first, second);
    assert!(
        first >= 4 && second >= 4,
        "a shadow never aliases a seat's own slot"
    );
    assert_eq!(
        taken(pages.take(RecordKind::Shadow, 0)),
        Some(first),
        "asked again, the same"
    );
    assert_eq!(
        pages.take(RecordKind::Shadow, 2),
        TakeOutcome::NoSlot,
        "the pool is dry"
    );
    assert_eq!(pages.adopt(0), Some(0), "the state's old slot goes back");
    assert_eq!(pages.slot(RecordKind::State, 0), Some(first));
    assert_eq!(pages.slot(RecordKind::Shadow, 0), None);
    assert_eq!(pages.free_slots(RecordTable::States).len(), 1);
    assert_eq!(pages.give(RecordKind::Shadow, 1), Some(second));
    assert_eq!(pages.slot(RecordKind::State, 1), Some(1));
    assert_eq!(pages.free_slots(RecordTable::States).len(), 2);
    let mut all: Vec<u32> = (0..4)
        .filter_map(|seat| pages.slot(RecordKind::State, seat))
        .collect();
    all.extend(pages.free_slots(RecordTable::States));
    all.sort_unstable();
    assert_eq!(all, vec![0, 1, 2, 3, 4, 5]);
}

/// **A take prefers a slot still mapped**, the lowest of them, and otherwise the lowest free one
/// (AMD's `a_take_prefers_a_record_still_mapped`).
///
/// **Mutation.** Ignore the preference for backed slots in `next_slot`: the first take answers 0.
#[test]
fn records_a_take_prefers_a_record_still_mapped() {
    let mut pages = state_pages(8, 8, 2, false);
    back(&mut pages, RecordTable::States, 5, STATE);
    back(&mut pages, RecordTable::States, 7, STATE);
    assert_eq!(
        pages.take(RecordKind::State, 0),
        TakeOutcome::Taken {
            slot: 5,
            backed: true
        }
    );
    assert_eq!(taken(pages.take(RecordKind::State, 1)), Some(7));
    assert_eq!(
        pages.take(RecordKind::State, 2),
        TakeOutcome::Taken {
            slot: 0,
            backed: false
        }
    );
    back(&mut pages, RecordTable::States, 9, STATE);
    assert_eq!(taken(pages.take(RecordKind::Shadow, 0)), Some(9));
    assert!(!pages.free_slots(RecordTable::States).contains(&9));
    assert_eq!(pages.free_slots(RecordTable::States).len(), 6);
}

/// **A take whose housing keeps the memory prefers what the housing names** (`take_preferring`,
/// AMD's `take_own_preferring` and `RingPool::take_preferring`): the table's own backing notes are
/// not read, the lowest preferred free slot of a states table is taken, and a ring table takes the
/// preferred ring free longest; without a preferred slot, the first free one.
///
/// **Mutation.** Read the table's backing notes in `next_slot_preferring` in place of `prefer`:
/// the first take answers 0.
#[test]
fn records_a_take_preferring_reads_the_housings_mapping() {
    let mut pages = state_pages(8, 8, 2, false);
    // a note the housing contradicts is not read
    back(&mut pages, RecordTable::States, 3, STATE);
    let mapped = |slot: u32| slot == 5 || slot == 7;
    assert_eq!(
        pages.take_preferring(RecordKind::State, 0, mapped),
        TakeOutcome::Taken {
            slot: 5,
            backed: false
        }
    );
    assert_eq!(
        taken(pages.take_preferring(RecordKind::State, 1, mapped)),
        Some(7)
    );
    assert_eq!(
        taken(pages.take_preferring(RecordKind::State, 2, mapped)),
        Some(0)
    );
    assert_eq!(
        taken(pages.take_preferring(RecordKind::State, 2, |_| true)),
        Some(0),
        "a seat that holds a slot keeps it"
    );
    let mut rings = PoolRecords::new(4, RecordCaps::counted(0, 0, 0, 3), RecordRule::default());
    assert_eq!(
        taken(rings.take_preferring(RecordKind::Ring, 0, |_| false)),
        Some(0)
    );
    assert_eq!(rings.give(RecordKind::Ring, 0), Some(0));
    // free rings 1, 2, 0: ring 0 preferred, else ring 1 first
    assert_eq!(
        taken(rings.take_preferring(RecordKind::Ring, 1, |ring| ring == 0)),
        Some(0)
    );
    assert_eq!(
        taken(rings.take_preferring(RecordKind::Ring, 2, |_| false)),
        Some(1)
    );
    assert_eq!(rings.free_slots(RecordTable::Rings), vec![2]);
}

/// **Own slots come from a pool smaller than the id range, lowest first, and go back** (AMD's
/// `own_slots_come_from_a_pool_smaller_than_the_id_range`).
///
/// **Mutation.** Let `takeable` ignore the kind's cap: the third acquire is answered.
#[test]
fn records_own_slots_come_from_a_pool_smaller_than_the_id_range() {
    let mut pages = state_pages(8, 2, 1, false);
    assert_eq!(pages.takeable(RecordKind::State), 2);
    assert_eq!(
        taken(pages.take(RecordKind::State, 5)),
        Some(0),
        "the lowest, whatever the id"
    );
    assert_eq!(taken(pages.take(RecordKind::State, 2)), Some(1));
    assert_eq!(
        taken(pages.take(RecordKind::State, 2)),
        Some(1),
        "asked again, the same"
    );
    assert_eq!(
        pages.take(RecordKind::State, 7),
        TakeOutcome::NoSlot,
        "two pages, three seats"
    );
    assert_eq!(pages.takeable(RecordKind::State), 0);
    assert_eq!(
        taken(pages.take(RecordKind::Shadow, 5)),
        Some(2),
        "a shadow beside a full pool"
    );
    assert_eq!(pages.give(RecordKind::State, 5), Some(0));
    assert_eq!(
        pages.give(RecordKind::State, 5),
        None,
        "a seat that holds none gives none"
    );
    assert_eq!(
        taken(pages.take(RecordKind::State, 7)),
        Some(0),
        "the slot given is the lowest"
    );
    assert_eq!(
        pages.adopt(5),
        Some(2),
        "a seat holding no state adopts nothing"
    );
    assert_eq!(pages.slot(RecordKind::State, 5), None);
    assert_eq!(
        pages.take(RecordKind::State, 9),
        TakeOutcome::NoSlot,
        "outside the id bound"
    );
}

// ---------------------------------------------------------------- AMD's RingPool, ported

/// A ring is taken once per seat, a dry pool answers none and takes nothing, no two seats share a
/// ring (AMD's `rings_are_taken_returned_and_never_shared`).
#[test]
fn records_rings_are_taken_returned_and_never_shared() {
    let mut pool = ring_pool(40, 16);
    let mut regions = Vec::new();
    for seat in 0..16 {
        let ring = taken(pool.take(RecordKind::Ring, seat)).expect("a free ring");
        assert_eq!(
            taken(pool.take(RecordKind::Ring, seat)),
            Some(ring),
            "a seat keeps its ring"
        );
        regions.push(ring);
    }
    regions.sort_unstable();
    regions.dedup();
    assert_eq!(regions.len(), 16);
    for seat in 16..40 {
        assert_eq!(pool.take(RecordKind::Ring, seat), TakeOutcome::NoSlot);
        assert_eq!(ring(&pool, seat), None);
    }
    assert!(pool.free_slots(RecordTable::Rings).is_empty());
}

/// **A ring given back is taken by a later seat, the longest free first** (AMD's
/// `a_ring_is_taken_after_earlier_seats_released`).
///
/// **Mutation.** Make the rings' free order `Lowest`: seat 20 takes ring 3 and seat 21 ring 9 all
/// the same, but the later takes after `give(9)`, `give(3)` take 3 first, which fails.
#[test]
fn records_a_ring_is_taken_after_earlier_seats_released() {
    let mut pool = ring_pool(32, 16);
    let first: Vec<u32> = (0..16)
        .map(|seat| taken(pool.take(RecordKind::Ring, seat)).expect("ring"))
        .collect();
    assert_eq!(pool.take(RecordKind::Ring, 20), TakeOutcome::NoSlot);
    pool.give(RecordKind::Ring, 3);
    pool.give(RecordKind::Ring, 9);
    assert_eq!(ring(&pool, 3), None);
    assert_eq!(
        taken(pool.take(RecordKind::Ring, 20)),
        Some(first[3]),
        "the longest free first"
    );
    assert_eq!(taken(pool.take(RecordKind::Ring, 21)), Some(first[9]));
    assert_eq!(pool.take(RecordKind::Ring, 22), TakeOutcome::NoSlot);
    assert_eq!(
        pool.give(RecordKind::Ring, 30),
        None,
        "a seat holding none gives none"
    );
    // the free order is the order of giving back, not the slot order
    pool.give(RecordKind::Ring, 21);
    pool.give(RecordKind::Ring, 20);
    assert_eq!(taken(pool.take(RecordKind::Ring, 22)), Some(first[9]));
    assert_eq!(taken(pool.take(RecordKind::Ring, 23)), Some(first[3]));
}

/// **The one budget's rings** (AMD's
/// `a_take_prefers_a_backed_ring_and_a_reclaim_beside_unbacked_ones_hands_over_the_idle_ring`).
///
/// **Mutation.** Hand the newcomer the front of the free list in `reclaim_ring_beside_unbacked`
/// (a take, not the victim's ring): `region(3)` is 1, not 2.
#[test]
fn records_a_take_prefers_a_backed_ring_and_a_reclaim_beside_unbacked_hands_over_the_idle_ring() {
    let mut pool = ring_pool(4, 3);
    back(&mut pool, RecordTable::Rings, 2, RING);
    assert_eq!(taken(pool.take(RecordKind::Ring, 0)), Some(2));
    assert_eq!(
        taken(pool.take(RecordKind::Ring, 1)),
        Some(0),
        "the front without a backed ring"
    );
    assert_eq!(pool.free_slots(RecordTable::Rings), vec![1]);
    pool.appended([0, 1]);
    for _ in 0..RING_RECLAIM_PASSES {
        pool.appended([1]);
    }
    assert_eq!(
        pool.reclaim_ring(3, &[]),
        None,
        "a free ring is taken, not reclaimed"
    );
    assert_eq!(pool.reclaim_ring_beside_unbacked(3, &[1]), Some(0));
    assert_eq!(ring(&pool, 3), Some(2), "that very ring");
    assert_eq!(pool.free_slots(RecordTable::Rings), vec![1]);
    assert_eq!(
        pool.reclaim_ring_beside_unbacked(3, &[]),
        None,
        "a seat holding a ring takes none"
    );
}

/// **The reclaim's two tiers** (ruling 1, AMD's
/// `a_dry_pool_hands_a_newcomer_the_ring_of_a_seat_whose_request_is_over`): a seat holding no
/// promise is reclaimed at once, the least recently followed first; a busy, pinned or promised one
/// only by the idle-pass rule; an unpromised seat followed just now goes before a promised one idle
/// past the bound.
///
/// **Mutation.** Drop the promise from `ring_victim`'s filter: the first reclaim after the burst
/// answers `None` where it should answer seat 2. Drop it from the order: the unpromised seat 1 loses
/// to the promised seat 0 idle past the bound.
#[test]
fn records_the_reclaim_takes_a_seat_whose_request_is_over_first() {
    let mut pool = ring_pool(6, 3);
    for seat in 0..3 {
        assert_eq!(taken(pool.take(RecordKind::Ring, seat)), Some(seat as u32));
    }
    pool.appended([0, 1, 2]);
    pool.appended([1, 2]);
    assert_eq!(pool.reclaim_ring(4, &[]), None, "every seat is promised");
    pool.promise(0, false);
    pool.promise(2, false);
    assert_eq!(
        pool.reclaim_ring(4, &[0]),
        Some(2),
        "a busy seat keeps its ring"
    );
    assert_eq!(ring(&pool, 4), Some(2));
    assert_eq!(
        pool.reclaim_ring(5, &[]),
        Some(0),
        "the least recently followed first"
    );
    assert_eq!(ring(&pool, 5), Some(0));
    pool.promise(1, false);
    pool.pin(1, true);
    assert_eq!(
        pool.reclaim_ring(3, &[]),
        None,
        "a pinned seat keeps its ring"
    );
    pool.promise(4, false);
    assert_eq!(
        pool.reclaim_ring(3, &[]),
        Some(4),
        "then the next seat whose request is over"
    );

    let mut pool = ring_pool(4, 2);
    assert_eq!(taken(pool.take(RecordKind::Ring, 0)), Some(0));
    pool.appended([0]);
    for _ in 0..RING_RECLAIM_PASSES {
        pool.appended(std::iter::empty());
    }
    assert_eq!(taken(pool.take(RecordKind::Ring, 1)), Some(1));
    pool.appended([1]);
    pool.promise(1, false);
    assert_eq!(
        pool.ring_victim(2, &[]),
        Some(1),
        "tier one before tier two"
    );
    assert_eq!(pool.reclaim_ring(2, &[]), Some(1));

    let mut pool = ring_pool(4, 2);
    assert_eq!(taken(pool.take(RecordKind::Ring, 0)), Some(0));
    assert_eq!(taken(pool.take(RecordKind::Ring, 1)), Some(1));
    pool.appended([1]);
    pool.appended([0]);
    pool.promise(0, false);
    pool.promise(1, false);
    assert_eq!(
        pool.reclaim_ring(2, &[]),
        Some(1),
        "seat 1 was followed longest ago"
    );
}

/// **A pinned seat's ring is never reclaimed** (AMD's `a_pinned_seats_ring_is_never_reclaimed`).
///
/// **Mutation.** Leave the pin out of `ring_victim`'s filter: the importing seat's ring is handed
/// over.
#[test]
fn records_a_pinned_seats_ring_is_never_reclaimed() {
    let mut pool = ring_pool(4, 2);
    pool.take(RecordKind::Ring, 0);
    pool.take(RecordKind::Ring, 1);
    pool.pin(0, true);
    for _ in 0..=RING_RECLAIM_PASSES {
        pool.appended([1]);
    }
    assert_eq!(
        pool.reclaim_ring(2, &[]),
        None,
        "only the pinned seat is idle"
    );
    assert!(ring(&pool, 0).is_some());
    assert_eq!(pool.reclaim_ring_beside_unbacked(2, &[]), None);
    pool.pin(0, false);
    assert_eq!(
        pool.reclaim_ring(2, &[]),
        Some(0),
        "unpinned, it is reclaimed"
    );
}

/// **The second tier: the ring idle longest, once idle for the bound** (AMD's
/// `a_dry_pool_reclaims_the_ring_idle_longest`).
///
/// **Mutation.** `>` for `>=` against `RING_RECLAIM_PASSES` in `ring_victim`: seat 0, idle exactly
/// the bound, is not reclaimed.
#[test]
fn records_a_dry_pool_reclaims_the_ring_idle_longest() {
    let mut pool = ring_pool(8, 3);
    for seat in 0..3 {
        pool.take(RecordKind::Ring, seat);
    }
    pool.appended([0, 1, 2]);
    pool.appended([1]);
    assert_eq!(pool.reclaim_ring(5, &[]), None, "nobody idle long enough");
    for _ in 0..RING_RECLAIM_PASSES - 1 {
        pool.appended([]);
    }
    assert_eq!(
        pool.reclaim_ring(5, &[]),
        Some(0),
        "the longest idle, the lower seat first"
    );
    assert_eq!(ring(&pool, 0), None);
    assert!(ring(&pool, 5).is_some());
    assert_eq!(
        pool.reclaim_ring(6, &[2]),
        None,
        "seat 2 is busy, seat 1 not idle long enough"
    );
    pool.appended([]);
    assert_eq!(pool.reclaim_ring(6, &[]), Some(2));
    assert_eq!(
        pool.reclaim_ring(5, &[]),
        None,
        "a seat that holds a ring takes none"
    );
    pool.give(RecordKind::Ring, 6);
    assert_eq!(
        pool.reclaim_ring(7, &[]),
        None,
        "a free ring is taken, not reclaimed"
    );
    assert_eq!(pool.held(RecordKind::Ring), 2);
}

/// A reset returns every ring (AMD's `a_reset_returns_every_ring`).
#[test]
fn records_a_reset_returns_every_ring() {
    let mut pool = ring_pool(8, 4);
    for seat in 0..4 {
        pool.take(RecordKind::Ring, seat);
    }
    pool.reset_rings();
    assert_eq!(pool.free_slots(RecordTable::Rings), vec![0, 1, 2, 3]);
    assert!((0..8).all(|seat| ring(&pool, seat).is_none()));
}

/// **A ring that rides a seat's promise is held until it is taken or the promise goes** (AMD's
/// `a_ring_rides_its_seats_promise_until_the_promise_goes`).
///
/// **Mutation.** Leave `ahead` set in `commit_take`: a ring given back after its take revives the
/// ride, which fails.
#[test]
fn records_a_ring_rides_its_seats_promise_until_the_promise_goes() {
    let mut pool = ring_pool(4, 2);
    assert!(!pool.held_ahead(0));
    pool.hold_ahead(0, true);
    pool.hold_ahead(2, true);
    assert!(pool.held_ahead(0) && pool.held_ahead(2) && !pool.held_ahead(1));
    assert!(!pool.held_ahead(9), "a seat outside the pool rides nothing");
    pool.promise(0, true);
    assert!(pool.held_ahead(0), "a promise kept keeps its ring riding");
    pool.promise(0, false);
    assert!(
        !pool.held_ahead(0),
        "a promise given back takes its ring's hold with it"
    );
    assert!(pool.held_ahead(2));
    assert_eq!(taken(pool.take(RecordKind::Ring, 2)), Some(0));
    assert!(!pool.held_ahead(2), "a ring taken ends its ride");
    pool.give(RecordKind::Ring, 2);
    assert!(
        !pool.held_ahead(2),
        "a ring given back never revives the ride"
    );
    pool.hold_ahead(3, true);
    pool.reset_rings();
    assert!(!pool.held_ahead(3), "a reset lets every ring go");
}

/// **A ring rides where one is free by count beyond the others' rides** (AMD's `hold_ring_ahead`
/// and `ring_free_by_count`): two rings, two riders, a third rides nothing; an unknown context and
/// a held ring ride nothing; `drop_rings_ahead` answers the seats it let go.
///
/// **Mutation.** Count the seat itself among the riders in `ring_free_by_count`: a rider's own ride
/// is counted against it, and seat 1 reads no ring free by count beside seat 0.
#[test]
fn records_a_ring_rides_where_one_is_free_by_count() {
    let mut pool = ring_pool(4, 2);
    assert!(!pool.ride(0, false), "an unknown context rides nothing");
    assert!(pool.ride(1, true));
    assert!(pool.ride(1, true), "a rider keeps riding");
    assert!(pool.ride(0, true));
    assert!(
        pool.ring_free_by_count(1),
        "a rider's own ride is not counted against it"
    );
    assert!(!pool.ride(2, true), "two rings, two riders");
    pool.take(RecordKind::Ring, 3);
    assert!(!pool.ride(3, true), "a seat holding a ring rides nothing");
    assert_eq!(pool.drop_rings_ahead(|seat| seat != 1), vec![0]);
    assert!(pool.held_ahead(1));
    let mut none = PoolRecords::new(
        4,
        RecordCaps::counted(0, 0, 0, 2),
        RecordRule {
            ring: None,
            ..rule()
        },
    );
    assert!(!none.ride(0, true), "rings backed at the load ride nothing");
}

// ---------------------------------------------------------------- the device road

/// **A Dry take takes nothing**: the map short of room leaves the seat without a slot, the slot
/// free, the ring's ride and clock as they were; with room the slot is mapped once, and a spare
/// handed to another seat is zeroed and not mapped again.
///
/// **Mutation.** Commit the take before the map in `take_mapped`: the first take answers `Taken`
/// with nothing mapped, not `Dry`.
#[test]
fn records_a_dry_take_takes_nothing() {
    let mut device = Scripted {
        budget: RING - 1,
        ..Scripted::default()
    };
    let mut pool = ring_pool(4, 2);
    pool.hold_ahead(0, true);
    let parts = [RecordPart {
        place: RecordPlace::Card(0),
        bytes: RING,
    }];
    let answer = pool
        .take_mapped(&mut device, RecordKind::Ring, 0, &parts, (RING, RING))
        .expect("no device error");
    assert_eq!(
        answer,
        TakeOutcome::Dry {
            short: Short::Device
        }
    );
    assert_eq!(ring(&pool, 0), None);
    assert_eq!(pool.free_slots(RecordTable::Rings), vec![0, 1]);
    assert!(pool.held_ahead(0), "the ride stands");
    device.budget = RING;
    assert_eq!(
        pool.take_mapped(&mut device, RecordKind::Ring, 0, &parts, (RING, RING)),
        Ok(TakeOutcome::Taken {
            slot: 0,
            backed: true
        })
    );
    assert!(!pool.held_ahead(0));
    // the hysteresis: given back, the ring stays backed; the next seat reuses it, zeroed
    assert_eq!(pool.give(RecordKind::Ring, 0), Some(0));
    assert_eq!(pool.spares(RecordTable::Rings), 1);
    assert_eq!(
        pool.take_mapped(&mut device, RecordKind::Ring, 2, &parts, (RING, RING)),
        Ok(TakeOutcome::Taken {
            slot: 0,
            backed: true
        })
    );
    assert_eq!(device.log, ["map Rings 0", "map Rings 0", "zero Rings 0"]);
}

/// **One hysteresis rule** (ruling 2): a record given back stays backed as a spare; a trim gives back
/// every spare past [`SPARE_RECORDS_KEPT`], the slot a take reaches last first.
///
/// **Mutation.** Let `spares_past_kept` skip the kept count: three spares come back, not two.
#[test]
fn records_a_trim_keeps_one_spare() {
    let mut pages = state_pages(4, 4, 0, true);
    for slot in 0..4 {
        back(&mut pages, RecordTable::States, slot, STATE);
    }
    for seat in 0..3 {
        pages.give(RecordKind::State, seat);
    }
    assert_eq!(pages.spares(RecordTable::States), 3);
    assert_eq!(pages.spares_past_kept(RecordTable::States), vec![2, 1]);
}

/// **The give-back's candidates, for a device that walks several pools itself** (the CPU's give-back across its
/// workspaces, ADR-0069 step 4): the spares in the give-back's own order (the slot a take reaches last first), each with
/// its memory, a room ask only those with an unbacked part, a held record and a slot with no memory never.
///
/// **Mutation (by reading).** Leave the room filter out: the fully backed spare is a room candidate.
#[test]
fn records_the_give_back_candidates_are_its_spares_in_its_order() {
    let mut pages = state_pages(4, 4, 0, true);
    for slot in 0..3 {
        back(&mut pages, RecordTable::States, slot, STATE);
    }
    pages.set_backing(
        RecordSlot {
            table: RecordTable::States,
            slot: 1,
        },
        Some(SlotBacking {
            backed: STATE / 2,
            ..whole(STATE)
        }),
    );
    for seat in 0..2 {
        pages.give(RecordKind::State, seat);
    }
    let slots = |ask: GiveAsk| -> Vec<u32> {
        pages
            .give_back_candidates(ask)
            .into_iter()
            .map(|(at, _)| at.slot)
            .collect()
    };
    // slot 2 is held and slot 3 has no memory: spares 0 and 1, the one a take reaches last first
    assert_eq!(slots(GiveAsk::Records), vec![1, 0]);
    assert_eq!(
        slots(GiveAsk::Room),
        vec![1],
        "only the record with an unbacked part"
    );
    assert_eq!(
        pages.give_back_candidates(GiveAsk::Records)[0].1.backed,
        STATE / 2,
        "each with its memory"
    );
}

/// **The give-back's C2 rule**: nothing given where the ask fits already; nothing given where every
/// spare together is short; otherwise rings first, then states, one at a time until it fits; a room
/// ask moves only a record with an unbacked part; an ordinary `BUSY` unmap is passed over.
///
/// **Mutation.** Drop the prediction (the `reclaimable` check) in `give_back_spare`: the short ask
/// unmaps every spare and the log is not empty.
#[test]
fn records_the_give_back_frees_nothing_when_short_and_no_more_than_needed() {
    let build = |device: &mut Scripted| {
        let mut pool = PoolRecords::new(4, RecordCaps::ONE_BUDGET, rule());
        let state = [RecordPart {
            place: RecordPlace::Card(0),
            bytes: STATE,
        }];
        let ring_parts = [RecordPart {
            place: RecordPlace::Card(0),
            bytes: RING,
        }];
        for seat in 0..2 {
            pool.take_mapped(device, RecordKind::State, seat, &state, (STATE, STATE))
                .expect("mapped");
        }
        pool.take_mapped(device, RecordKind::Ring, 0, &ring_parts, (RING / 2, RING))
            .expect("mapped");
        for seat in 0..2 {
            pool.give(RecordKind::State, seat);
        }
        pool.give(RecordKind::Ring, 0);
        device.log.clear();
        pool
    };
    let mut device = Scripted {
        budget: 10_000,
        ..Scripted::default()
    };
    let mut pool = build(&mut device);
    assert_eq!(
        pool.give_back_spare(&mut device, GiveAsk::Records, |_| true),
        Ok(GiveBack::Enough(RecordGivers::default()))
    );
    assert_eq!(
        pool.give_back_spare(&mut device, GiveAsk::Records, |freed| freed.records
            > RING + 2 * STATE),
        Ok(GiveBack::Short(RecordGivers::default()))
    );
    assert!(device.log.is_empty(), "short: nothing given");
    let answer = pool
        .give_back_spare(&mut device, GiveAsk::Records, |freed| {
            freed.records >= RING + STATE
        })
        .expect("given");
    let GiveBack::Enough(givers) = answer else {
        panic!("enough: {answer:?}");
    };
    assert_eq!(device.log, ["unmap Rings 0", "unmap States 1"]);
    assert_eq!(
        givers.freed,
        RecordsFreed {
            records: RING + STATE,
            promised: RING / 2
        }
    );
    assert_eq!(pool.spares(RecordTable::States), 1, "no more than needed");

    // a room ask: only the ring carries an unbacked part
    let mut device = Scripted {
        budget: 10_000,
        ..Scripted::default()
    };
    let mut pool = build(&mut device);
    assert_eq!(
        pool.give_back_spare(&mut device, GiveAsk::Room, |freed| freed.records > RING),
        Ok(GiveBack::Short(RecordGivers::default()))
    );
    let answer = pool
        .give_back_spare(&mut device, GiveAsk::Room, |freed| {
            freed.promised >= RING / 2
        })
        .expect("given");
    assert!(matches!(answer, GiveBack::Enough(_)));
    assert_eq!(device.log, ["unmap Rings 0"]);

    // an ordinary BUSY is passed over and the ask ends short with nothing given; another refusal ends it
    let mut device = Scripted {
        budget: 10_000,
        ..Scripted::default()
    };
    let mut pool = build(&mut device);
    device.refuse_unmap = Some("busy: in flight".to_owned());
    assert_eq!(
        pool.give_back_spare(&mut device, GiveAsk::Records, |freed| freed.records
            >= STATE),
        Ok(GiveBack::Short(RecordGivers::default()))
    );
    assert_eq!(
        pool.spares(RecordTable::States) + pool.spares(RecordTable::Rings),
        3
    );
    device.refuse_unmap = Some("lost".to_owned());
    assert_eq!(
        pool.give_back_spare(&mut device, GiveAsk::Records, |freed| freed.records
            >= STATE),
        Err("lost".to_owned())
    );
    device.refuse_unmap = None;
    assert_eq!(pool.give_back_all_spares(&mut device), Ok(RING + 2 * STATE));
    assert_eq!(device.budget, 10_000);
}

/// **A resize is a grant or a give-back of the difference, by place**; one the device cannot give
/// leaves the record as it was, and a seat holding none is a fault.
///
/// **Mutation.** Note the new parts before the device answers in `resize`: the refused resize
/// leaves the larger parts recorded.
#[test]
fn records_a_resize_moves_the_difference() {
    let from = [
        RecordPart {
            place: RecordPlace::Card(0),
            bytes: 100,
        },
        RecordPart {
            place: RecordPlace::Card(1),
            bytes: 100,
        },
    ];
    let to = [
        RecordPart {
            place: RecordPlace::Card(0),
            bytes: 300,
        },
        RecordPart {
            place: RecordPlace::Card(1),
            bytes: 100,
        },
        RecordPart {
            place: RecordPlace::Host,
            bytes: 50,
        },
    ];
    let slot = RecordSlot {
        table: RecordTable::Rings,
        slot: 0,
    };
    let resize = RecordResize {
        slot,
        from: &from,
        to: &to,
        backed: 450,
        reserve: 450,
    };
    assert_eq!(
        resize.difference(),
        vec![(RecordPlace::Card(0), 200), (RecordPlace::Host, 50)]
    );
    assert_eq!(RecordPart::charged_to_the_budget(&to, false), 400);
    assert_eq!(RecordPart::charged_to_the_budget(&to, true), 450);

    let mut device = Scripted {
        budget: 250,
        ..Scripted::default()
    };
    let mut pool = ring_pool(2, 2);
    pool.take_mapped(&mut device, RecordKind::Ring, 0, &from, (200, 200))
        .expect("mapped");
    assert_eq!(
        pool.resize(&mut device, RecordKind::Ring, 0, &to, (450, 450)),
        Ok(RecordMapped::NeedsRoom {
            short: Short::Device
        })
    );
    assert_eq!(pool.backing(slot).map(|backing| backing.reserve), Some(200));
    device.budget = 250;
    assert_eq!(
        pool.resize(&mut device, RecordKind::Ring, 0, &to, (450, 450)),
        Ok(RecordMapped::Mapped)
    );
    assert_eq!(
        pool.backing(slot).map(|backing| backing.parts.len()),
        Some(3)
    );
    assert!(
        pool.resize(&mut device, RecordKind::Ring, 1, &to, (1, 1))
            .is_err()
    );
}

// ---------------------------------------------------------------- the demand

/// One seat's inputs to the AMD formula.
#[derive(Clone, Copy, Debug, Default)]
struct SeatIn {
    granted: bool,
    own: Option<bool>,
    shadow: Option<bool>,
    ring: Option<bool>,
    ahead: bool,
    /// The drafter forgot the seat's context (AMD's `held(seat)` is `None`).
    forgotten: bool,
}

/// **AMD's `ring_wanted_by_a_new_request` over its drafter's `ring_bytes_wanted`, transcribed**
/// (kv_budget.rs, dflash.rs and dspine.rs): asked of `seat` where its context is known, else of the
/// first other seat whose context is known and that holds no ring, else one whole ring; the seat
/// asked wants one ring past the spare rings where it holds none and its context is known, else
/// nothing (`has_ring` is any ring, with memory or not).
fn amd_ring_wanted_by_a_new_request(seats: &[SeatIn], seat: usize, spare: usize) -> u64 {
    let known = |seat: usize| !seats[seat].forgotten;
    let has_ring = |seat: usize| seats[seat].ring.is_some();
    let asked = if known(seat) {
        Some(seat)
    } else {
        (0..seats.len()).find(|&other| known(other) && !has_ring(other))
    };
    asked.map_or(RING, |asked| {
        // ring_bytes_wanted(&[AppendRun { seat: asked, .. }])
        let counted = usize::from(!has_ring(asked) && known(asked));
        counted.saturating_sub(spare) as u64 * RING
    })
}

/// **AMD's `records_still_wanted_riding`, transcribed** (kv_budget.rs), over plain inputs; `seats`
/// are every seat of the drafter (the spare seats too, which `ring_wanted_by_a_new_request` may
/// ask), `ring_held_ahead` is AMD's (held ahead, context known, no ring).
fn amd_wanted(
    seats: &[SeatIn],
    spare_states: usize,
    spare_rings: usize,
    region: Option<usize>,
    optional: bool,
    riding: bool,
) -> u64 {
    let promised = |seat: usize| Some(seat) == region || seats[seat].granted;
    let ring_held_ahead = |seat: usize| {
        let input = seats[seat];
        input.ahead && !input.forgotten && input.ring.is_none()
    };
    let rings_riding = (0..seats.len())
        .filter(|&seat| promised(seat) && ring_held_ahead(seat))
        .count();
    let spare = spare_rings;
    let spare_left = if riding {
        spare.saturating_sub(rings_riding)
    } else {
        spare
    };
    let wanted: u64 = (0..seats.len())
        .filter(|&seat| promised(seat))
        .map(|seat| {
            let input = seats[seat];
            let mut mandatory = 0;
            if input.own != Some(true) {
                mandatory += STATE;
            }
            if input.shadow != Some(true) {
                mandatory += STATE;
            }
            let mut drafting = 0;
            if !ring_held_ahead(seat) && input.ring != Some(true) {
                drafting += if spare_left == spare {
                    amd_ring_wanted_by_a_new_request(seats, seat, spare)
                } else if spare_left > 0 {
                    0
                } else {
                    RING
                };
            }
            mandatory + if optional { drafting } else { 0 }
        })
        .sum();
    let rings = if riding {
        rings_riding.saturating_sub(spare) as u64 * RING
    } else {
        0
    };
    wanted.saturating_sub(spare_states as u64 * STATE) + rings
}

/// A small deterministic generator.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self, bound: u64) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) % bound
    }
}

/// Builds the shared tables standing where `seats` say.
fn standing(seats: &[SeatIn]) -> PoolRecords {
    let mut pool = PoolRecords::new(seats.len(), RecordCaps::ONE_BUDGET, rule());
    for (seat, input) in seats.iter().enumerate() {
        pool.promise(seat, input.granted);
        for (kind, held, table) in [
            (RecordKind::State, input.own, RecordTable::States),
            (RecordKind::Shadow, input.shadow, RecordTable::States),
            (RecordKind::Ring, input.ring, RecordTable::Rings),
        ] {
            if let Some(backed) = held {
                let slot = taken(pool.take(kind, seat)).expect("no cap");
                if backed {
                    back(
                        &mut pool,
                        table,
                        slot,
                        if kind == RecordKind::Ring {
                            RING
                        } else {
                            STATE
                        },
                    );
                }
            }
        }
        // forgotten first, then held ahead: the flag stands on a seat whose context is unknown, as
        // AMD's pool flag may, and `held_ahead` reads it as AMD's `ring_held_ahead` does
        if input.forgotten {
            pool.note_context(seat, false);
        }
        if input.ahead && input.ring.is_none() {
            pool.hold_ahead(seat, true);
        }
    }
    pool
}

/// **The demand is AMD's on the same inputs** (`records_still_wanted_riding`,
/// `ring_wanted_by_a_new_request` and `spare_record_bytes`): 2,000 random standings, every (region,
/// optional, riding), forgotten contexts and unbacked rings among them (step 4a-2: the model follows
/// AMD's `ring_bytes_wanted`, so a seat holding an unbacked ring with a known context wants no ring).
///
/// **Mutation.** Subtract the spare states after adding the riding rings in `wanted`: the riding
/// rings are covered by state spares and a standing with both fails. Count riding rings past
/// `spare_left` instead of `spare`: fails where a ring rides beside a spare. (4a-2) Answer a new
/// request's ring as `spare > 0 ? 0 : ring` again: fails on an unbacked ring with a known context.
/// Let `held_ahead` ignore the context: fails on a forgotten seat held ahead.
#[test]
fn records_the_demand_is_amds_on_the_same_inputs() {
    let mut random = Lcg(7);
    for _ in 0..2_000 {
        let count = 1 + random.next(6) as usize;
        let mut seats = Vec::new();
        for _ in 0..count {
            let pick = |random: &mut Lcg| match random.next(3) {
                0 => None,
                1 => Some(false),
                _ => Some(true),
            };
            let own = pick(&mut random);
            let shadow = pick(&mut random);
            let ring = pick(&mut random);
            let ahead = ring.is_none() && random.next(2) == 0;
            seats.push(SeatIn {
                granted: random.next(3) > 0,
                own,
                shadow,
                ring,
                ahead,
                forgotten: random.next(4) == 0,
            });
        }
        let spare_states = random.next(3) as usize;
        let spare_rings = random.next(3) as usize;
        let pool = standing_with_spares(&seats, spare_states, spare_rings);
        // the drafter's every seat, the spare seats too (known, no ring, never promised)
        let every = with_spare_seats(&seats, spare_states, spare_rings);
        let seats = &every;
        assert_eq!(pool.spares(RecordTable::States), spare_states);
        assert_eq!(pool.spares(RecordTable::Rings), spare_rings);
        assert_eq!(pool.spare_record_bytes(), spare_states as u64 * STATE);
        for region in [None, Some(0), Some(count - 1)] {
            for optional in [false, true] {
                for riding in [false, true] {
                    assert_eq!(
                        pool.wanted(region, optional, riding),
                        amd_wanted(seats, spare_states, spare_rings, region, optional, riding),
                        "{seats:?} spare {spare_states}/{spare_rings} {region:?} {optional} {riding}"
                    );
                }
            }
            assert_eq!(
                pool.records_still_wanted(region, true),
                amd_wanted(
                    seats,
                    spare_states,
                    spare_rings,
                    region,
                    true,
                    region.is_none()
                )
            );
        }
    }
}

/// `seats` and the spare seats [`standing_with_spares`] adds past them.
fn with_spare_seats(seats: &[SeatIn], spare_states: usize, spare_rings: usize) -> Vec<SeatIn> {
    let mut wider: Vec<SeatIn> = seats.to_vec();
    wider.extend(std::iter::repeat_n(
        SeatIn::default(),
        spare_states.max(spare_rings),
    ));
    wider
}

/// [`standing`] with the spares made: each a slot taken for a spare seat and given back, backed.
fn standing_with_spares(seats: &[SeatIn], spare_states: usize, spare_rings: usize) -> PoolRecords {
    let spares = spare_states.max(spare_rings);
    let mut pool = standing(&with_spare_seats(seats, spare_states, spare_rings));
    // every spare taken first and then given, so no take reuses another's spare
    for (kind, table, bytes, count) in [
        (RecordKind::State, RecordTable::States, STATE, spare_states),
        (RecordKind::Ring, RecordTable::Rings, RING, spare_rings),
    ] {
        for extra in 0..count {
            let slot = taken(pool.take(kind, seats.len() + extra)).expect("no cap");
            back(&mut pool, table, slot, bytes);
        }
        for extra in 0..count {
            pool.give(kind, seats.len() + extra);
        }
    }
    // the spare seats never promised: they want nothing
    for extra in 0..spares {
        pool.promise(seats.len() + extra, false);
    }
    pool
}

/// **Nothing is wanted where the records are backed at the cut**, and a seat's charges are the rule's.
#[test]
fn records_backed_at_the_cut_want_nothing() {
    let mut pool = PoolRecords::new(
        2,
        RecordCaps::counted(2, 2, 0, 2),
        RecordRule {
            granule: None,
            ..rule()
        },
    );
    pool.promise(0, true);
    assert_eq!(pool.wanted(None, true, true), 0);
    assert_eq!(pool.spare_record_bytes(), 0);
    assert_eq!(
        ring_pool(1, 1).seat_record_charges(),
        RecordCharges {
            state: STATE,
            shadow: STATE,
            ring: RING
        }
    );
    assert_eq!(RecordRule::whole(5, 4), 8);
    assert_eq!(RecordRule::whole(5, 0), 5);
}

/// **A lane is mandatory beside a drafting seat's promise** (ruling 3): a promised seat holding a
/// ring, or whose ring rides, wants a lane even without `optional`; one whose ring is optional wants
/// one only with `optional`; a seat holding a lane, an unpromised seat and the spare lanes want
/// none; the lane cap bounds them together.
///
/// **Mutation.** Count a drafting seat's lane as optional in `lanes_wanted`: the first assertion
/// reads zero.
#[test]
fn records_a_lane_is_mandatory_beside_a_drafting_promise() {
    let lanes = RecordRule {
        state: None,
        shadow: None,
        lane: Some(LANE),
        ..rule()
    };
    let mut pool = PoolRecords::new(6, RecordCaps::counted(0, 0, 3, 6), lanes);
    pool.take(RecordKind::Ring, 0);
    pool.hold_ahead(1, true);
    for seat in 0..4 {
        pool.promise(seat, true);
    }
    // seat 2 drafts maybe (no ring yet), seat 3 holds a lane
    pool.take(RecordKind::Ring, 3);
    for seat in [0, 3] {
        let slot = ring(&pool, seat).expect("a ring");
        back(&mut pool, RecordTable::Rings, slot, RING);
    }
    pool.take_lanes(&[3]).expect("a lane");
    // the riding ring of seat 1 is charged too (no spare ring): one ring
    assert_eq!(pool.wanted(None, false, true), 2 * LANE + RING);
    assert_eq!(pool.wanted(None, false, false), 2 * LANE);
    // seat 2's optional ring (no spare ring) and its lane, past the cap of three lanes: one left
    assert_eq!(pool.wanted(None, true, false), 2 * LANE + RING);
    // a spare lane covers one drafting seat's
    pool.take_lanes(&[5]).expect("a lane");
    let slot = pool.slot(RecordKind::Lane, 5).expect("held");
    back(&mut pool, RecordTable::Lanes, slot, LANE);
    pool.give(RecordKind::Lane, 5);
    assert_eq!(pool.spare_record_bytes(), LANE);
    assert_eq!(pool.wanted(None, false, false), LANE);
}

/// **Lanes go all or none for a verify pass**: three lanes, a pass of four seats takes none.
#[test]
fn records_lanes_are_taken_all_or_none() {
    let mut pool = PoolRecords::new(8, RecordCaps::counted(0, 0, 3, 0), rule());
    assert_eq!(pool.take_lanes(&[0, 1, 2, 3]), Err(TakeOutcome::NoSlot));
    assert_eq!(pool.held(RecordKind::Lane), 0);
    assert_eq!(pool.take_lanes(&[4, 1]), Ok(vec![0, 1]));
    assert_eq!(
        pool.take_lanes(&[1, 2]),
        Ok(vec![1, 2]),
        "a seat holding one keeps it"
    );
    assert_eq!(pool.give(RecordKind::Lane, 4), Some(0));
    assert_eq!(
        pool.take_lanes(&[9]),
        Err(TakeOutcome::NoSlot),
        "outside the id bound"
    );
}

/// **A ring's take keeps the others' riding rings** (AMD's `ring_take_keep`).
///
/// **Mutation.** Leave `takers` out of the spares in `ring_take_keep`: `others` reads one ring where
/// the spare serves the taker and both other riders are charged.
#[test]
fn records_a_ring_take_keeps_the_others_riding_rings() {
    let mut pool = ring_pool(4, 4);
    let slot = taken(pool.take(RecordKind::Ring, 3)).expect("a ring");
    back(&mut pool, RecordTable::Rings, slot, RING);
    pool.give(RecordKind::Ring, 3);
    for seat in 0..3 {
        pool.promise(seat, true);
        pool.hold_ahead(seat, true);
    }
    // need 5,000 counts every riding ring: three past one spare
    let (keep, others) = pool.ring_take_keep(5_000, &[0], 1);
    assert_eq!(
        others,
        2 * RING,
        "seats 1 and 2 ride, the spare is the taker's"
    );
    assert_eq!(keep, 5_000 - 2 * RING + 2 * RING);
    let (_, others) = pool.ring_take_keep(5_000, &[0], 0);
    assert_eq!(others, RING, "no taker: the spare covers one rider");
}

// ---------------------------------------------------------------- the one budget

/// **Under the one budget no cap bounds the records**: the tables grow a slot as one is taken, a
/// ring is always free by count (so a dry reclaim never fires; the reclaim beside unbacked rings
/// does), and a counted road keeps its caps.
///
/// **Mutation.** Give `RecordCaps::ONE_BUDGET` a ring cap of `Some(0)`: the first take answers
/// `NoSlot`.
#[test]
fn records_under_one_budget_no_cap_bounds_them() {
    let mut pool = PoolRecords::new(100, RecordCaps::ONE_BUDGET, rule());
    for seat in 0..100 {
        assert_eq!(taken(pool.take(RecordKind::Ring, seat)), Some(seat as u32));
        assert!(taken(pool.take(RecordKind::State, seat)).is_some());
    }
    assert_eq!(pool.takeable(RecordKind::Ring), usize::MAX);
    assert!(pool.ring_free_by_count(0));
    pool.promise(4, false);
    assert_eq!(pool.give(RecordKind::Ring, 99), Some(99));
    assert_eq!(pool.reclaim_ring(99, &[]), None, "a ring is free by count");
    assert_eq!(pool.reclaim_ring_beside_unbacked(99, &[]), Some(4));
    assert_eq!(ring(&pool, 99), Some(4));
    let counted = PoolRecords::new(4, RecordCaps::counted(1, 1, 1, 1), rule());
    assert_eq!(counted.takeable(RecordKind::State), 1);
}

// ---------------------------------------------------------------- SeatPool's readers

/// **SeatPool's readers read the shared tables through [`RecordsOn`]**: the hold of the promised
/// records is the tables' demand, a riding ring included, and the give-back of spares is theirs.
#[test]
fn records_seat_pools_readers_read_the_shared_tables() {
    let extents = KvExtents {
        extent_blocks: 4,
        slack_blocks: 1,
        extents: 6,
        pool_blocks: 23,
        backed: 0,
        host_extents: 0,
    };
    let table = BlockTable::pooled(CacheGeometry::new(1024, 4, 64, 16).expect("a geometry"), 23)
        .expect("a table");
    let mut table = KvTable::Whole(table);
    table.limit_blocks(0).expect("nothing backed");
    let arenas: Vec<ArenaGeometry> = (0..2)
        .map(|arena| ArenaGeometry {
            kind: if arena == 0 {
                ArenaKind::Key { layer: 0 }
            } else {
                ArenaKind::Value { layer: 0 }
            },
            base: DeviceAddr(0),
            block_bytes: 256,
            extent_bytes: 1_024,
            extents: 6,
            host_extents: 0,
            scratch_block: None,
        })
        .collect();
    let pool = SeatPool::cut(table, Some(extents), 4, None, &arenas);
    let ledger = DeviceLedger::new();
    let account = ledger.account(1 << 20, 1).expect("an account");
    let mut device = Scripted {
        budget: 1 << 20,
        ..Scripted::default()
    };
    let mut records = PoolRecords::new(4, RecordCaps::ONE_BUDGET, rule());
    records.promise(0, true);
    records.promise(1, true);
    assert!(records.ride(1, true));
    let state = [RecordPart {
        place: RecordPlace::Card(0),
        bytes: STATE,
    }];
    records
        .take_mapped(&mut device, RecordKind::State, 2, &state, (STATE, STATE))
        .expect("mapped");
    records.give(RecordKind::State, 2);
    let wanted = records.records_still_wanted(None, false);
    // seats 0 and 1: a state and a shadow each, one spare state, seat 1's riding ring
    assert_eq!(wanted, 4 * STATE - STATE + RING);
    let mut on = RecordsOn {
        records: &mut records,
        device: &mut device,
    };
    assert_eq!(on.records_still_wanted(None, false), wanted);
    assert_eq!(on.spare_record_bytes(1), STATE);
    assert_eq!(on.record_granule(), Some(1));
    pool.hold_promised_records(Some(&account), &on)
        .expect("the hold");
    assert_eq!(account.held_ahead(), wanted);
    assert_eq!(
        pool.card_free_blocks_past(Some(&account), &on, false),
        pool.card_free_blocks_past(Some(&account), &Wanted(wanted), false)
    );
    on.give_back_spare_records().expect("given back");
    assert_eq!(on.spare_record_bytes(1), 0);
    assert_eq!(device.budget, 1 << 20);
}

/// A fixed demand, the readers' other side.
struct Wanted(u64);

impl DeviceErrors for Wanted {
    type Error = String;

    fn pool_refusal(refusal: PoolRefusal) -> String {
        refusal.to_string()
    }

    fn is_ordinary_busy(_error: &String) -> bool {
        false
    }

    fn torn(error: String) -> String {
        error
    }
}

impl RecordDemand for Wanted {
    fn record_granule(&self) -> Option<u64> {
        Some(1)
    }

    fn spare_record_bytes(&self, _granule: u64) -> u64 {
        0
    }

    fn records_still_wanted(&self, _region: Option<usize>, _optional: bool) -> u64 {
        self.0
    }

    fn seat_record_charges(&self) -> RecordCharges {
        RecordCharges::default()
    }

    fn give_back_spare_records(&mut self) -> Result<(), String> {
        Ok(())
    }
}

// ---------------------------------------------------------------- step 4a-2

const REPLAY: u64 = 3_200;

fn card(bytes: u64) -> [RecordPart; 1] {
    [RecordPart {
        place: RecordPlace::Card(0),
        bytes,
    }]
}

/// Every kind a record of `P`, the replay rows' widest charge [`REPLAY`].
const fn replay_rule() -> RecordRule {
    RecordRule {
        replay: Some(REPLAY),
        ..rule()
    }
}

/// **A held slot with no memory behind it is mapped** (step 4a's review, Medium 1): after a
/// bookkeeping `take`, or a `set_backing(None)`, `take_mapped` maps the slot the seat holds, a held
/// slot with memory calls nothing, and a map short of room answers `Dry`, the seat keeping its slot
/// still without memory.
///
/// **Mutation.** Skip the map for a slot the seat holds (step 4a's `if held` around the whole
/// device road): the first `take_mapped` answers `backed: true` with nothing mapped.
#[test]
fn records_a_take_mapped_maps_a_held_slot_with_no_memory() {
    let mut device = Scripted {
        budget: STATE,
        ..Scripted::default()
    };
    let mut pool = PoolRecords::new(2, RecordCaps::ONE_BUDGET, rule());
    let parts = card(STATE);
    assert_eq!(
        pool.take(RecordKind::State, 0),
        TakeOutcome::Taken {
            slot: 0,
            backed: false
        }
    );
    assert_eq!(
        pool.take_mapped(&mut device, RecordKind::State, 0, &parts, (STATE, STATE)),
        Ok(TakeOutcome::Taken {
            slot: 0,
            backed: true
        })
    );
    assert!(pool.backed(RecordKind::State, 0));
    assert_eq!(device.log, ["map States 0"]);
    // held and backed: nothing called
    assert_eq!(
        pool.take_mapped(&mut device, RecordKind::State, 0, &parts, (STATE, STATE)),
        Ok(TakeOutcome::Taken {
            slot: 0,
            backed: true
        })
    );
    assert_eq!(device.log, ["map States 0"]);
    // the caller unmapped it: mapped again
    let slot = RecordSlot {
        table: RecordTable::States,
        slot: 0,
    };
    assert_eq!(device.unmap_record(slot), Ok(STATE));
    pool.set_backing(slot, None);
    assert_eq!(
        pool.take_mapped(&mut device, RecordKind::State, 0, &parts, (STATE, STATE)),
        Ok(TakeOutcome::Taken {
            slot: 0,
            backed: true
        })
    );
    assert_eq!(
        device.log,
        ["map States 0", "unmap States 0", "map States 0"]
    );
    // short of room: Dry, the seat keeps its slot without memory
    assert_eq!(device.unmap_record(slot), Ok(STATE));
    pool.set_backing(slot, None);
    device.budget = 0;
    assert_eq!(
        pool.take_mapped(&mut device, RecordKind::State, 0, &parts, (STATE, STATE)),
        Ok(TakeOutcome::Dry {
            short: Short::Device
        })
    );
    assert_eq!(pool.slot(RecordKind::State, 0), Some(0));
    assert!(!pool.backed(RecordKind::State, 0));
}

/// **A replay record is taken "at least this size", and one spare is kept, the widest** (step
/// 4a-2, the Apple GPU's replay rows): a spare at least as large as asked is taken (zeroed, nothing
/// mapped); a wider ask maps a new record at its size, the narrower spare left; a give beside a
/// wider spare gives the narrower back, a give of a wider one gives the narrower spare back; a slot
/// no call holds is a fault; a take short of room takes nothing.
///
/// **Mutation.** Let `take_replay` take any spare (`holds_at_least` answering `true`): the 6,400-byte
/// call takes the 3,200-byte spare. Keep the narrowest spare in `give_replay` (`min_by_key`): the
/// first narrower give answers the wide record given back.
#[test]
fn records_a_replay_record_is_taken_at_least_its_size_and_the_widest_spare_is_kept() {
    let mut device = Scripted {
        budget: 100_000,
        ..Scripted::default()
    };
    let mut pool = PoolRecords::new(2, RecordCaps::ONE_BUDGET, replay_rule());
    let take = |pool: &mut PoolRecords, device: &mut Scripted, bytes: u64| {
        taken(
            pool.take_replay(device, &card(bytes), (bytes, bytes))
                .expect("no device error"),
        )
    };
    let reserve = |pool: &PoolRecords, slot: u32| {
        pool.backing(RecordSlot {
            table: RecordTable::Replay,
            slot,
        })
        .map(|backing| backing.reserve)
    };
    // two calls in flight: 8 rows and 32 rows
    assert_eq!(take(&mut pool, &mut device, 800), Some(0));
    assert_eq!(take(&mut pool, &mut device, REPLAY), Some(1));
    assert_eq!(pool.held(RecordKind::Replay), 2);
    assert_eq!(pool.slot(RecordKind::Replay, 0), None, "no seat owns one");
    assert_eq!(
        pool.give_replay(&mut device, 1),
        Ok(vec![]),
        "the only spare"
    );
    assert_eq!(
        pool.give_replay(&mut device, 0),
        Ok(vec![0]),
        "narrower than the spare"
    );
    assert_eq!(pool.spares(RecordTable::Replay), 1);
    assert_eq!(reserve(&pool, 1), Some(REPLAY));
    // a call of 16 rows, and one of 32: the spare, zeroed, nothing mapped
    device.log.clear();
    assert_eq!(take(&mut pool, &mut device, 1_600), Some(1));
    assert_eq!(pool.give_replay(&mut device, 1), Ok(vec![]));
    assert_eq!(take(&mut pool, &mut device, REPLAY), Some(1));
    assert_eq!(pool.give_replay(&mut device, 1), Ok(vec![]));
    assert_eq!(device.log, ["zero Replay 1", "zero Replay 1"]);
    // wider than the spare: a new record at its size; given back, the narrower spare goes
    assert_eq!(take(&mut pool, &mut device, 6_400), Some(0));
    assert_eq!(pool.spares(RecordTable::Replay), 1);
    assert_eq!(pool.give_replay(&mut device, 0), Ok(vec![1]));
    assert_eq!(reserve(&pool, 0), Some(6_400));
    assert_eq!(reserve(&pool, 1), None);
    assert_eq!(
        device.log,
        [
            "zero Replay 1",
            "zero Replay 1",
            "map Replay 0",
            "unmap Replay 1"
        ]
    );
    assert!(
        pool.give_replay(&mut device, 1).is_err(),
        "no call holds it"
    );
    // short of room: nothing taken
    device.budget = 0;
    assert_eq!(
        pool.take_replay(&mut device, &card(9_000), (9_000, 9_000)),
        Ok(TakeOutcome::Dry {
            short: Short::Device
        })
    );
    assert_eq!(pool.held(RecordKind::Replay), 0);
    assert_eq!(pool.spares(RecordTable::Replay), 1);
}

/// **The replay rows are wanted beside the shadows** (step 4a-2): one record of the widest charge
/// where a seat is promised and the model verifies, until a replay record held or spare holds that
/// charge; a narrower spare does not cover it; a model without shadows wants none; the spare's
/// bytes count among the spares.
///
/// **Mutation.** Drop the shadow condition from `replay_wanted`: the model that does not verify
/// wants a replay record. Drop `replay_covers`: a held widest record is still wanted.
#[test]
fn records_the_replay_rows_are_wanted_beside_the_shadows() {
    let verifies = RecordRule {
        state: None,
        ring: None,
        ..replay_rule()
    };
    let mut device = Scripted {
        budget: 100_000,
        ..Scripted::default()
    };
    let mut pool = PoolRecords::new(2, RecordCaps::ONE_BUDGET, verifies);
    assert_eq!(pool.wanted(None, false, false), 0, "no seat promised");
    assert_eq!(pool.wanted(Some(1), false, false), REPLAY, "the region");
    pool.promise(0, true);
    assert_eq!(pool.records_still_wanted(None, false), REPLAY);
    let narrow = taken(
        pool.take_replay(&mut device, &card(800), (800, 800))
            .expect("mapped"),
    )
    .expect("taken");
    assert_eq!(pool.give_replay(&mut device, narrow), Ok(vec![]));
    assert_eq!(pool.wanted(None, false, false), REPLAY, "a narrower spare");
    assert_eq!(pool.spare_record_bytes(), 800);
    let wide = taken(
        pool.take_replay(&mut device, &card(REPLAY), (REPLAY, REPLAY))
            .expect("mapped"),
    )
    .expect("taken");
    assert_eq!(pool.wanted(None, false, false), 0, "held by a call");
    assert_eq!(pool.give_replay(&mut device, wide), Ok(vec![narrow]));
    assert_eq!(pool.wanted(None, true, true), 0, "the widest spare");
    assert_eq!(pool.spare_record_bytes(), REPLAY);
    let mut without = PoolRecords::new(
        2,
        RecordCaps::ONE_BUDGET,
        RecordRule {
            shadow: None,
            ..verifies
        },
    );
    without.promise(0, true);
    assert_eq!(
        without.wanted(None, true, true),
        0,
        "a model that does not verify"
    );
}

/// Shadows for seats 0 and 1 (slots 0 and 1), states for seats 0 and 1 (slots 2 and 3), a ring and
/// a replay record, every one given back: six spares.
fn every_kind_spare(order: GiveBackOrder) -> (PoolRecords, Scripted) {
    let mut device = Scripted {
        budget: 100_000,
        ..Scripted::default()
    };
    let mut pool = PoolRecords::new(2, RecordCaps::ONE_BUDGET, replay_rule()).give_back_in(order);
    for kind in [RecordKind::Shadow, RecordKind::State] {
        for seat in 0..2 {
            pool.take_mapped(&mut device, kind, seat, &card(STATE), (STATE, STATE))
                .expect("mapped");
        }
    }
    pool.take_mapped(&mut device, RecordKind::Ring, 0, &card(RING), (RING, RING))
        .expect("mapped");
    let replay = taken(
        pool.take_replay(&mut device, &card(REPLAY), (REPLAY, REPLAY))
            .expect("mapped"),
    )
    .expect("taken");
    for kind in [RecordKind::Shadow, RecordKind::State, RecordKind::Ring] {
        for seat in 0..2 {
            pool.give(kind, seat);
        }
    }
    assert_eq!(pool.give_replay(&mut device, replay), Ok(vec![]));
    device.log.clear();
    (pool, device)
}

/// **A give-back follows the order the device states** (step 4a-2): the Apple GPU's replay rows,
/// then checkpoints, then states, the ring (a kind its order does not name) last; the default is
/// step 4a's (rings, then the states table in slot order), the replay rows it does not name last.
///
/// **Mutation.** Let `spare_order` read `GiveBackOrder::DEFAULT` in place of the stated order: the
/// Apple's give-back starts with the ring.
#[test]
fn records_a_give_back_follows_the_order_the_device_states() {
    const APPLE: GiveBackOrder = GiveBackOrder(&[
        &[RecordKind::Replay],
        &[RecordKind::Shadow],
        &[RecordKind::State],
    ]);
    let (mut pool, mut device) = every_kind_spare(GiveBackOrder::default());
    assert_eq!(pool.give_back_order(), GiveBackOrder::DEFAULT);
    assert_eq!(
        pool.give_back_all_spares(&mut device),
        Ok(RING + 4 * STATE + REPLAY)
    );
    assert_eq!(
        device.log,
        [
            "unmap Rings 0",
            "unmap States 3",
            "unmap States 2",
            "unmap States 1",
            "unmap States 0",
            "unmap Replay 0"
        ]
    );
    let (mut pool, mut device) = every_kind_spare(APPLE);
    assert_eq!(
        pool.give_back_all_spares(&mut device),
        Ok(RING + 4 * STATE + REPLAY)
    );
    assert_eq!(
        device.log,
        [
            "unmap Replay 0",
            "unmap States 1",
            "unmap States 0",
            "unmap States 3",
            "unmap States 2",
            "unmap Rings 0"
        ]
    );
    // the C2 road in the same order: enough for one record gives the replay rows alone
    let (mut pool, mut device) = every_kind_spare(APPLE);
    let answer = pool
        .give_back_spare(&mut device, GiveAsk::Records, |freed| {
            freed.records >= STATE
        })
        .expect("given");
    assert!(matches!(answer, GiveBack::Enough(_)));
    assert_eq!(device.log, ["unmap Replay 0"]);
}

/// **A give-back keeps the floor of spare states** (step 4a-2, `keep_spare_states`): the floor's
/// spares (the first a take reaches, last held as a state) are never given back, by the give-back
/// of every spare, the C2 road (whose prediction counts only what lies past the floor) or a trim; a
/// shadow's spare is not one of them.
///
/// **Mutation.** Drop the floor from `spare_order`: the give-back of every spare unmaps slots 1 and 0.
/// Drop it from `spares_past_kept`: the trim answers `[4, 3, 2, 1]`.
#[test]
fn records_a_give_back_keeps_the_floor_of_spare_states() {
    let build = || {
        let mut device = Scripted {
            budget: 100_000,
            ..Scripted::default()
        };
        let mut pool = PoolRecords::new(4, RecordCaps::ONE_BUDGET, rule());
        for seat in 0..4 {
            pool.take_mapped(
                &mut device,
                RecordKind::State,
                seat,
                &card(STATE),
                (STATE, STATE),
            )
            .expect("mapped");
        }
        pool.take_mapped(
            &mut device,
            RecordKind::Shadow,
            0,
            &card(STATE),
            (STATE, STATE),
        )
        .expect("mapped");
        for seat in 0..4 {
            pool.give(RecordKind::State, seat);
        }
        pool.give(RecordKind::Shadow, 0);
        device.log.clear();
        (pool, device)
    };
    let (mut pool, _) = build();
    assert_eq!(pool.spares_past_kept(RecordTable::States), vec![4, 3, 2, 1]);
    pool.keep_spare_states(2);
    assert_eq!(pool.spares_past_kept(RecordTable::States), vec![4, 3, 2]);
    let (mut pool, mut device) = build();
    pool.keep_spare_states(2);
    assert_eq!(
        pool.give_back_spare(&mut device, GiveAsk::Records, |freed| freed.records
            >= 4 * STATE),
        Ok(GiveBack::Short(RecordGivers::default()))
    );
    assert!(device.log.is_empty(), "short past the floor: nothing given");
    assert_eq!(pool.give_back_all_spares(&mut device), Ok(3 * STATE));
    assert_eq!(
        device.log,
        ["unmap States 4", "unmap States 3", "unmap States 2"]
    );
    assert_eq!(pool.free_slots(RecordTable::States), vec![0, 1, 2, 3, 4]);
    assert_eq!(pool.spares(RecordTable::States), 2);
    assert!(
        taken(pool.take(RecordKind::State, 0)).is_some_and(|slot| slot < 2),
        "an import takes a floor spare as its own"
    );
}

/// **A drafter's rings lent to its target's table and taken back keep everything they were**
/// (ADR-0069 step 4, AMD's one table: `swap_rings`): the target's table answers the rings' holders,
/// free list, clock, pins, rides, known contexts and dry count while they are lent, its own states
/// untouched; taken back, the drafter's own table answers them again and the target holds no ring.
/// A table of another id bound lends nothing.
///
/// **Mutation.** Leave the clock, the pins or the contexts out of the swap: the reclaim or the ride
/// read after the lend differs.
#[test]
fn records_rings_lent_to_a_target_and_taken_back_keep_their_state() {
    let mut drafter = ring_pool(4, 3);
    assert!(taken(drafter.take(RecordKind::Ring, 1)).is_some());
    assert!(taken(drafter.take(RecordKind::Ring, 2)).is_some());
    drafter.pin(2, true);
    drafter.note_context(3, false);
    drafter.count_dry();
    for _ in 0..RING_RECLAIM_PASSES {
        drafter.appended([2]);
    }
    let mut target = state_pages(4, 4, 1, true);
    let states_before = target.slot(RecordKind::State, 0);
    let before = (drafter.free_slots(RecordTable::Rings), drafter.clock());
    assert!(target.swap_rings(&mut drafter));
    assert_eq!(ring(&target, 1), Some(0));
    assert_eq!(ring(&target, 2), Some(1));
    assert_eq!(
        (target.free_slots(RecordTable::Rings), target.clock()),
        before
    );
    assert_eq!(target.dry(), 1);
    assert!(!target.context_known(3));
    assert_eq!(
        target.slot(RecordKind::State, 0),
        states_before,
        "the states stay"
    );
    // seat 1 followed none of the last passes and seat 2 is pinned: the newcomer takes seat 1's
    target.promise(1, true);
    target.promise(2, true);
    assert_eq!(target.reclaim_ring_beside_unbacked(0, &[]), Some(1));
    assert_eq!(
        ring(&drafter, 1),
        None,
        "the drafter's own table holds nothing while lent"
    );
    let mut own = ring_pool(4, 0);
    assert!(own.swap_rings(&mut target));
    assert_eq!(ring(&own, 0), Some(0));
    assert_eq!(own.dry(), 1);
    assert_eq!(
        target.caps().ring,
        Some(0),
        "the target holds no ring again"
    );
    assert_eq!(ring(&target, 0), None);
    let mut other = ring_pool(5, 2);
    assert!(
        !other.swap_rings(&mut own),
        "another id bound lends nothing"
    );
    assert_eq!(ring(&own, 0), Some(0));
}

/// **The pass scratch is one region, taken "at least this size" and kept as the one spare** (the coordinator's design of
/// 2026-12-08): the first take maps the region at the word's bytes; a take while it stands and holds the word maps
/// nothing; a wider word resizes the one region (never a second); a give keeps it the spare, counted among the spare
/// record bytes, and a spare taken again is zeroed; a give that does not keep it unmaps it; a take short of room takes
/// nothing and leaves a narrower region as it stood.
///
/// **Mutation.** Map a new slot for a wider word in place of the resize (`take_pass_scratch` past its region): the wide
/// take answers slot 1 and two regions are mapped. Unmap on a kept give: the spare's bytes read zero. Drop the pass
/// scratch from `spare_record_bytes`: the kept spare is not counted.
#[test]
fn records_the_pass_scratch_is_one_region_taken_at_least_its_word_and_kept_as_the_spare() {
    let mut device = Scripted {
        budget: 10_000,
        ..Scripted::default()
    };
    let mut pool = PoolRecords::new(4, RecordCaps::ONE_BUDGET, rule());
    let take = |pool: &mut PoolRecords, device: &mut Scripted, bytes: u64| {
        pool.take_pass_scratch(device, &card(bytes), (bytes, bytes))
            .expect("no device error")
    };
    let reserve = |pool: &PoolRecords| pool.pass_scratch().map(|(_, backing, _)| backing.reserve);
    assert_eq!(taken(take(&mut pool, &mut device, 400)), Some(0));
    assert_eq!(pool.held(RecordKind::PassScratch), 1);
    assert_eq!(
        pool.slot(RecordKind::PassScratch, 0),
        None,
        "no seat owns it"
    );
    // held and holding the word: nothing mapped
    assert_eq!(taken(take(&mut pool, &mut device, 300)), Some(0));
    // a wider word: the one region resized
    assert_eq!(taken(take(&mut pool, &mut device, 1_200)), Some(0));
    assert_eq!(reserve(&pool), Some(1_200));
    assert_eq!(pool.table_slots(RecordTable::PassScratch), 1);
    assert_eq!(device.budget, 10_000 - 1_200);
    // given back and kept: the spare, counted, zeroed when it is taken again
    assert_eq!(pool.give_pass_scratch(&mut device, true), Ok(0));
    assert_eq!(pool.held(RecordKind::PassScratch), 0);
    assert_eq!(pool.spare_record_bytes(), 1_200);
    assert_eq!(taken(take(&mut pool, &mut device, 400)), Some(0));
    assert_eq!(
        device.log,
        ["map PassScratch 0", "resize 0", "zero PassScratch 0"]
    );
    // given back for good: unmapped
    assert_eq!(pool.give_pass_scratch(&mut device, false), Ok(1_200));
    assert_eq!(reserve(&pool), None);
    assert_eq!(device.budget, 10_000);
    assert_eq!(
        pool.give_pass_scratch(&mut device, false),
        Ok(0),
        "nothing stands"
    );
    // short of room: nothing taken, a narrower spare left as it stood
    assert_eq!(taken(take(&mut pool, &mut device, 400)), Some(0));
    assert_eq!(pool.give_pass_scratch(&mut device, true), Ok(0));
    device.budget = 100;
    assert_eq!(
        take(&mut pool, &mut device, 1_200),
        TakeOutcome::Dry {
            short: Short::Device
        }
    );
    assert_eq!(pool.held(RecordKind::PassScratch), 0);
    assert_eq!(reserve(&pool), Some(400));
}
