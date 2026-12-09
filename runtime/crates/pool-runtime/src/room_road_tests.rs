// =============================================================================
// File: room_road_tests.rs
// Description: Host tests of the room road (ADR-0069 slice 2b-3b, commits 3b-3a and 3b-3b, and slice 2b-5's one order) over the spill roads' scripted host: a step's room on the road without jobs and with them in the one spill order, a pinned asker, the wait beside a host move, the refusal's sentence, the synchronous spill's copies and rows, the host's spill word's gates, the give rule on a re-cut device (the spill's size, the peak, leaving held until a cut), the import's room and lead, and the store's cut.
// Example: cargo test -p tenta-pool-runtime room_road
// =============================================================================

use crate::spill_roads_tests::{Host, host, host_over, land};
use crate::*;
use std::sync::Arc;
use tenta_cache::device_ledger::{DeviceLedger, RoomRule};
use tenta_cache::kv_extents::KvExtents;
use tenta_cache::kv_table::KvTable;
use tenta_cache::one_budget::Shortfall;
use tenta_cache::{BlockTable, CacheGeometry};

impl RoomHost for Host {
    fn settle_ahead(&mut self) {
        self.compute.log.push("settle_ahead".to_owned());
    }

    fn whole_on_one_card(&self) -> bool {
        true
    }

    fn hold_promised_records(&self) -> Result<(), Shortfall> {
        Ok(())
    }

    fn store_registered_bytes(&self) -> u64 {
        7
    }

    fn seats_rewind(&self) -> bool {
        self.rewinds
    }

    fn store_refused(detail: String) -> String {
        format!("store: {detail}")
    }
}

/// The blocks of `seat` in the store now.
fn stored(host: &Host, seat: usize) -> usize {
    let table = &host.pool.table;
    let held = table.held(seat).expect("held");
    let base = table.store_base();
    table
        .region_blocks(seat, held)
        .expect("blocks")
        .iter()
        .filter(|block| **block as usize >= base)
        .count()
}

/// Seat `seat` holds a promise.
fn promise(host: &mut Host, seat: usize) {
    host.pool.granted[seat] = 64;
}

/// **A step's room on the road without jobs takes the one spill order** (slice 2b-5, decided
/// change a; AMD's road before took the asker's own blocks first and merged the idle and live
/// seats): a full card of four seats, seat 0 asking one block, seat 1 live, seat 2 idle, seat 3
/// pinned: the idle seat gives exactly the shortfall, and neither the asker, the live seat nor the
/// pinned one moves. Then with no idle seat left to give, the asker's own blocks (at least a
/// spill's, here all four below the block its step writes) before the live seat's. **Mutation
/// caught:** the asker first, the idle and live seats merged by recency, the pinned seat before the
/// live one, or the idle seat moved past the shortfall.
#[test]
fn room_road_a_step_without_jobs_spills_in_the_one_order() {
    let mut host = host([4, 4, 4, 4], Some(SpillRoad::Compute));
    promise(&mut host, 0);
    promise(&mut host, 1);
    host.pool.pin_seat(3, true);
    // recency: the live seat least recently mapped, then the idle one, then the pinned
    for seat in [1, 2, 3] {
        host.pool.kv_use.stamp(seat);
    }
    assert_eq!(host.pool.table.free_blocks(), 0);
    SeatPool::card_room_for(&mut host, 0, 64, 80, &[]).expect("room");
    assert_eq!(
        [0, 1, 2, 3].map(|seat| stored(&host, seat)),
        [0, 0, 1, 0],
        "the idle seat alone, exactly the shortfall"
    );
    assert_eq!(host.pool.table.free_blocks(), 1);
    // the idle seat now holds its tail alone: the asker's own blocks come before the live seat's
    let mut host = crate::spill_roads_tests::host([4, 4, 2, 4], Some(SpillRoad::Compute));
    promise(&mut host, 0);
    promise(&mut host, 1);
    host.pool.pin_seat(3, true);
    let free = host.pool.table.free_blocks();
    SeatPool::card_room_for(&mut host, 0, 64, 80 + free * 16, &[]).expect("room");
    assert_eq!(
        [0, 1, 2, 3].map(|seat| stored(&host, seat)),
        [4, 0, 0, 0],
        "the asker's own, at least a spill's blocks below the block it writes"
    );
    // the spill drained the compute order, copied once and sent the rows
    assert!(host.compute.log.contains(&"quiesce".to_owned()));
    assert_eq!(host.compute.copies.len(), 1);
    assert!(!host.compute.rows.is_empty());
}

/// **Where the store is reached only through the copy queue, a room road's synchronous spill is a
/// spill job waited inside the word** ([`CopyQueue::store_only_behind_the_queue`]: a disk tier
/// behind a host copy thread, the CPU's and the Apple GPU's): the case of the one order's test
/// where no idle seat can give, so the asker's own blocks go, at least a spill's below the block
/// it writes. They leave as a job that landed and committed in the word, and the compute order is
/// asked no copy; on the same device with its store the compute order's, the copy is its own.
///
/// **Mutation caught:** the device's word not read (the compute order asked to copy to a store it
/// cannot name), the job started and not waited (nothing free when the word answers), the job
/// taken where the store is the compute order's, the landing blocks not counted (a second job
/// for the same room), or a wait beside a chained pass.
#[test]
fn room_road_a_store_behind_the_queue_spills_by_a_job_waited_in_the_word() {
    for store_behind in [true, false] {
        let mut host = host([4, 4, 2, 4], Some(SpillRoad::CopyQueueJobs));
        host.queue.store_behind = store_behind;
        host.queue.lands_on_wait = true;
        promise(&mut host, 0);
        promise(&mut host, 1);
        host.pool.pin_seat(3, true);
        let free = host.pool.table.free_blocks();
        SeatPool::card_room_for(&mut host, 0, 64, 80 + free * 16, &[]).expect("room");
        assert_eq!(
            [0, 1, 2, 3].map(|seat| stored(&host, seat)),
            [4, 0, 0, 0],
            "store_behind={store_behind}: the asker's own, in the one order"
        );
        assert!(host.pool.spill_jobs.is_empty(), "nothing left in flight");
        assert_eq!(host.pool.landing_blocks(), 0);
        assert!(host.pool.table.free_blocks() > free);
        assert_eq!(
            host.compute.copies.len(),
            usize::from(!store_behind),
            "store_behind={store_behind}: the compute order's copies"
        );
        assert!(!host.compute.rows.is_empty(), "the moved rows sent");
    }
    // a job that has not landed when the wait ends leaves its blocks landing: the step is short,
    // by name, and nothing was copied by the compute order
    let mut host = host([4, 4, 2, 4], Some(SpillRoad::CopyQueueJobs));
    host.queue.store_behind = true;
    promise(&mut host, 0);
    promise(&mut host, 1);
    host.pool.pin_seat(3, true);
    let free = host.pool.table.free_blocks();
    let short =
        SeatPool::card_room_for(&mut host, 0, 64, 80 + free * 16, &[]).expect_err("still landing");
    assert!(short.contains("pool_room_short"), "{short}");
    let landing = host.pool.landing_blocks();
    assert!(landing > 0);
    assert!(host.compute.copies.is_empty());
    // asked again while they land, the step plans nothing more for the same room; beside a chained
    // pass it does not wait either (a landed job commits only at rest), though the queue would land
    host.queue.lands_on_wait = true;
    host.compute.chained = 1;
    let waits = host.queue.waits;
    let short = SeatPool::card_room_for(&mut host, 0, 64, 80 + free * 16, &[])
        .expect_err("landing beside a chained pass");
    assert!(short.contains("pool_room_short"), "{short}");
    assert_eq!(host.pool.landing_blocks(), landing, "nothing planned twice");
    assert_eq!(host.pool.spill_jobs.ids().len(), 1);
    assert_eq!(host.queue.waits, waits, "no wait beside a chained pass");
    // at rest the same word waits the job, commits it and has its room
    host.compute.chained = 0;
    SeatPool::card_room_for(&mut host, 0, 64, 80 + free * 16, &[]).expect("room at rest");
    assert!(host.queue.waits > waits, "the job waited at rest");
    assert_eq!(host.pool.landing_blocks(), 0);
    assert_eq!(stored(&host, 0), landing);
}

/// **No member of the step's batch gives a block its own step writes** (ADR-0069 section 3's keep tail generalised from
/// the asker's next block to every batch member's write range): a full card of four seats, seat 0 asking one block,
/// seat 2 idle, as in the one order's test, but seat 2 a member of the batch writing from position 0 (a run started
/// again at zero beside the blocks it holds): it gives nothing, and the room comes from the next class, the asker's
/// own below the block it writes. Without the batch's writes seat 2 gives exactly the shortfall. **Mutation caught:**
/// the writes ignored, or a member capped above the block it writes from.
#[test]
fn room_road_a_batchs_room_never_spills_a_block_one_of_its_seats_is_about_to_write() {
    for (writes, idle_gives) in [(Vec::new(), 1), (vec![(2, 0)], 0)] {
        let mut host = host([4, 4, 4, 4], Some(SpillRoad::Compute));
        promise(&mut host, 0);
        promise(&mut host, 1);
        host.pool.pin_seat(3, true);
        for seat in [1, 2, 3] {
            host.pool.kv_use.stamp(seat);
        }
        SeatPool::card_room_for(&mut host, 0, 64, 80, &writes).expect("room");
        assert_eq!(stored(&host, 2), idle_gives, "writes {writes:?}");
        assert!(host.pool.table.free_blocks() >= 1, "the shortfall made");
        if idle_gives == 0 {
            // at least a spill's blocks of the asker's own, below the block it writes
            assert!(
                stored(&host, 0) >= 1,
                "the asker's own below its write block"
            );
            assert_eq!([stored(&host, 1), stored(&host, 3)], [0, 0]);
        }
    }
}

/// **A pinned asker's own blocks spill second, before the live seats'** (ADR-0069 section 3: "the
/// asking seat's own, pinned or not"; AMD's roads before 2b-5 sent them after every unpinned
/// seat's), on the jobs road and without it. **Mutation caught:** the pinned-asker swap kept on
/// either road.
#[test]
fn room_road_a_pinned_asker_spills_before_the_live_seats() {
    for road in [SpillRoad::Compute, SpillRoad::CopyQueueJobs] {
        let mut host = host([4, 4, 4, 4], Some(road));
        for seat in 0..4 {
            promise(&mut host, seat);
        }
        host.pool.pin_seat(0, true);
        SeatPool::card_room_for(&mut host, 0, 64, 80, &[]).expect("room");
        assert_eq!(
            [0, 1, 2, 3].map(|seat| stored(&host, seat)),
            [4, 0, 0, 0],
            "{road:?}"
        );
    }
}

/// **A card-only request's room comes from the tiered request's blocks above its floor before its
/// own** (decision 9 of the amendment of 2026-11-23: the tiered request gives way), on the jobs
/// road and without it: on a table whose store is the tier, seat 3 is promised past the card and
/// holds six card blocks over a floor of three (a block more than the keep tail); seat 0, live and promised from the card alone, asks
/// one block on a full card with no idle seat that can give. The tiered seat gives exactly the
/// shortfall and the asker keeps every block; asked for more than the tiered seat holds above its
/// floor, the tiered seat stops at its floor (above the keep tail) and the asker's own go next.
///
/// **Mutation caught:** the tiered request read as a live seat (the asker spills its own first),
/// its floor read as the keep tail (it gives below its floor), the floor kept by every seat of a
/// table that tiers one, or its gives taken past the shortfall.
#[test]
fn room_road_the_tiered_request_gives_before_the_askers_own() {
    for road in [SpillRoad::Compute, SpillRoad::CopyQueueJobs] {
        let tiered_host = || {
            let mut host = host([4, 4, 2, 6], Some(road));
            let KvTable::Whole(table) = &mut host.pool.table else {
                panic!("a whole table");
            };
            table
                .hold_the_store_for_one_region(8, 3)
                .expect("the store is the tier");
            // seat 3's own need passes the card the tier's rule counts: it is the tiered region
            table.reserve(3, 12 * 16).expect("the tiered promise");
            assert_eq!(table.tiered_region(), Some(3));
            host.pool.granted[3] = 12 * 16;
            promise(&mut host, 0);
            promise(&mut host, 1);
            host
        };
        let mut host = tiered_host();
        assert_eq!(host.pool.table.free_blocks(), 0);
        // the floor is the tiered seat's alone: every other seat keeps its keep tail, no more
        let holds = host.pool.seat_holds(2, |_| false).expect("holds");
        assert_eq!(
            holds
                .iter()
                .map(|hold| (hold.before, hold.tiered))
                .collect::<Vec<_>>(),
            [(2, false), (2, false), (0, false), (3, true)]
        );
        SeatPool::card_room_for(&mut host, 0, 64, 80, &[]).expect("room");
        assert_eq!(
            [0, 1, 2, 3].map(|seat| stored(&host, seat)),
            [0, 0, 0, 1],
            "{road:?}: the tiered seat alone, exactly the shortfall"
        );
        // six blocks asked: the tiered seat gives its three above the floor, the asker the rest
        let mut host = tiered_host();
        SeatPool::card_room_for(&mut host, 0, 64, 64 + 6 * 16, &[]).expect("room");
        let moved = [0, 1, 2, 3].map(|seat| stored(&host, seat));
        assert_eq!(moved[3], 3, "{road:?}: never below its floor");
        assert_eq!((moved[1], moved[2]), (0, 0), "{road:?}");
        assert!(moved[0] >= 3, "{road:?}: then the asker's own: {moved:?}");
    }
}

/// **On a table whose store is the tier an idle seat's keep tail goes last** (decision 9's one depth: the table counts
/// every block an unpromised row holds alone in the room it promises, `BlockTable::tier_reach`): a full card of 16
/// blocks, seat 0 promised from the card alone with nine blocks and asking one more from position zero (nothing of its
/// own below the block it writes), seat 1 live and seat 2 idle each at the keep tail of two, seat 3 the tiered request
/// at its floor of three. No class of the order gives; the idle seat's tail gives exactly the block, and the live
/// seat's and the tiered request's stay. Off the tier a card of seats at their tails keeps the idle one's and the step
/// is short. (Kept on the tier, an idle Gemma 4 E2B seat's rings and its full lane's tail stayed on the card and the
/// tiered seat's step waited for ever three blocks short: the Apple GPU, 2026-12-09.)
///
/// **Mutation caught:** the tails' class taken out (the step is short on the tier), taken off the tier too (the step
/// is answered off it), or a live seat's tail in it (seat 1 gives).
#[test]
fn room_road_an_idle_tail_goes_last_under_the_tier() {
    for road in [SpillRoad::Compute, SpillRoad::CopyQueueJobs] {
        let mut host = host_over(256, 16, 12, [9, 2, 2, 3], Some(road));
        let KvTable::Whole(table) = &mut host.pool.table else {
            panic!("a whole table");
        };
        table
            .hold_the_store_for_one_region(8, 3)
            .expect("the store is the tier");
        table.reserve(3, 11 * 16).expect("the tiered promise");
        assert_eq!(table.tiered_region(), Some(3));
        table.reserve(0, 10 * 16).expect("the card's promise");
        host.pool.granted[3] = 11 * 16;
        host.pool.granted[0] = 10 * 16;
        promise(&mut host, 1);
        host.queue.lands_on_wait = true;
        if SeatPool::card_room_for(&mut host, 0, 0, 10 * 16, &[]).is_err() {
            // (the jobs road's spill lands and the step asks again)
            land(&mut host);
            SeatPool::card_room_for(&mut host, 0, 0, 10 * 16, &[]).expect("room");
        }
        assert_eq!(
            [0, 1, 2, 3].map(|seat| stored(&host, seat)),
            [0, 0, 1, 0],
            "{road:?}: the idle tail, exactly the block"
        );
        // off the tier: every other seat at its keep tail, seat 2 idle, and the step is short
        let mut host = host_over(256, 16, 12, [10, 2, 2, 2], Some(road));
        host.pool.granted[0] = 11 * 16;
        promise(&mut host, 1);
        promise(&mut host, 3);
        host.queue.lands_on_wait = true;
        assert!(
            SeatPool::card_room_for(&mut host, 0, 0, 11 * 16, &[]).is_err(),
            "{road:?}: off the tier the idle tail stays"
        );
        assert_eq!(stored(&host, 2), 0, "{road:?}");
    }
}

/// **On the jobs road the idle seats give by a job and the step waits for it**, the synchronous
/// spill only for what the job leaves short; beside a host move's copies the step does not wait,
/// so the asker spills its own. **Mutation caught:** the wait beside a host move, no wait, or the
/// idle seat spilled synchronously.
#[test]
fn room_road_the_jobs_road_waits_its_idle_job_unless_a_host_move_is_ahead() {
    for host_pending in [false, true] {
        let mut host = host([4, 4, 4, 4], Some(SpillRoad::CopyQueueJobs));
        promise(&mut host, 0);
        host.queue.lands_on_wait = true;
        host.queue.host_pending = host_pending;
        SeatPool::card_room_for(&mut host, 0, 64, 80, &[]).expect("room");
        if host_pending {
            assert_eq!(stored(&host, 0), 4, "the asker's own, no wait");
            assert_eq!(
                host.pool.spill_jobs.len(),
                1,
                "the idle job still in flight"
            );
        } else {
            assert_eq!(
                stored(&host, 0),
                0,
                "the job landed: the asker keeps its blocks"
            );
            assert!(host.pool.spill_jobs.is_empty());
            assert!(host.compute.copies.is_empty(), "no synchronous spill");
        }
    }
}

/// **A mapping the card still cannot hold answers the room short by its sentence**, nothing
/// mapped: every other seat a move holds, the asker writing from its first block. **Mutation
/// caught:** a reworded sentence, the landing left out, or an answer of `Ok`.
#[test]
fn room_road_a_step_still_short_answers_its_sentence() {
    let mut host = host([4, 4, 4, 4], Some(SpillRoad::Compute));
    host.holds.extend([1, 2, 3]);
    assert_eq!(
        SeatPool::card_room_for(&mut host, 0, 0, 80, &[]),
        Err(
            "pool_room_short: seat 0's step needs 1 blocks and the card and its store give 0 now \
             landing=0 bytes_short=0"
                .to_owned()
        )
    );
    // a pool without a store answers at once
    let mut bare = host;
    bare.pool.table.cut_store(0).expect("no store");
    assert_eq!(SeatPool::card_room_for(&mut bare, 0, 0, 80, &[]), Ok(()));
}

/// **The synchronous spill copies each run once and orders behind the copies that touch the
/// moved card blocks**: one drain, an order of nothing then of every moved block in every arena,
/// one copy call of the crate's expansion, every moved row sent, and the store's first blocks
/// named. **Mutation caught:** no drain, the order after the copies, the touched ranges coalesced
/// away or of the store's side, the copies not the expansion, or no row.
#[test]
fn room_road_the_synchronous_spill_copies_once_behind_the_touching_copies() {
    let mut host = host([4, 0, 0, 0], Some(SpillRoad::Compute));
    SeatPool::spill_seats(&mut host, &[(0, 2)], 2).expect("spilled");
    assert_eq!(host.compute.log, ["quiesce", "copy_now"]);
    // `&[]`, then one range a moved block an arena
    assert_eq!(host.queue.ordered, [0, 2 * 2]);
    let expansion = expand_moves(
        &[(0, 16), (1, 17)],
        &[ArenaId(0), ArenaId(1)],
        &host.compute,
        u64::MAX,
    )
    .expect("expanded");
    assert_eq!(host.compute.copies, [expansion.copies]);
    assert_eq!(stored(&host, 0), 2);
    assert_eq!(host.compute.rows.len(), 1);
    assert_eq!(host.stored, [0]);
    assert_eq!(host.pool.kv_use.spilled, 2);
}

/// **The host's spill word moves nothing where its gates say so**: no extents, a pinned seat, a
/// seat a move holds. **Mutation caught:** a gate dropped.
#[test]
fn room_road_the_spill_word_keeps_its_gates() {
    let mut host = host([8, 0, 0, 0], Some(SpillRoad::Compute));
    assert_eq!(
        SeatPool::spill_seat_on_word(&mut host, 0, 4),
        Ok(0),
        "no extents"
    );
    let mut host = with_extents(host);
    host.pool.pin_seat(0, true);
    assert_eq!(
        SeatPool::spill_seat_on_word(&mut host, 0, 4),
        Ok(0),
        "pinned"
    );
    host.pool.pin_seat(0, false);
    host.holds.insert(0);
    assert_eq!(
        SeatPool::spill_seat_on_word(&mut host, 0, 4),
        Ok(0),
        "moving"
    );
    host.holds.clear();
    host.compute.chained = 1;
    assert_eq!(
        SeatPool::spill_seat_on_word(&mut host, 0, 4),
        Ok(0),
        "chained"
    );
    assert!(host.compute.copies.is_empty());
    host.compute.chained = 0;
    // alone on its card it answers the blocks moved, below its keep tail
    assert_eq!(SeatPool::spill_seat_on_word(&mut host, 0, 4), Ok(4));
    assert!(host.compute.log.contains(&"settle_ahead".to_owned()));
}

/// **A spill on the host's word refused after the table moved is torn**: the row of the renamed
/// blocks refused is the device's fencing error, while a refusal before anything moved (the drain)
/// is answered as it is. **Mutation caught:** the refusal answered plain after the rename.
#[test]
fn room_road_the_spill_word_refused_after_the_rename_is_torn() {
    let mut host = with_extents(host([8, 0, 0, 0], Some(SpillRoad::Compute)));
    host.compute.refuse_drain = true;
    let before = SeatPool::spill_seat_on_word(&mut host, 0, 4).expect_err("the drain");
    assert_eq!(before, "the drain failed", "nothing moved: no fence");
    host.compute.refuse_drain = false;
    host.compute.refuse_rows = true;
    let after = SeatPool::spill_seat_on_word(&mut host, 0, 4).expect_err("the row");
    assert_eq!(after, "torn: the row was refused");
}

/// **A pair of views relocates by its arenas' own rule** ([`PoolArena::relocates_by`]), so the roads
/// that pair the spill views (the give-back after a spill, an import's room) use the device's
/// rule. **Mutation caught:** the pair answering the trait's default whatever its arenas say.
#[test]
fn room_road_a_pair_relocates_by_its_arenas_rule() {
    let mut host = host([4, 0, 0, 0], Some(SpillRoad::Compute));
    let mut renumbering = host.arenas;
    renumbering.arenas_move = true;
    let mut plain = host.arenas;
    plain.arenas_move = false;
    assert_eq!(
        Paired::new(&mut plain, &mut host.compute).relocation_rule(),
        RelocationRule::LowestFreeBelow
    );
    assert_eq!(
        Paired::new(&mut renumbering, &mut host.compute).relocation_rule(),
        RelocationRule::RenumberBelow
    );
}

/// Arenas that move and state their own cut ([`PoolArena::cut_whole`]): every cut and every
/// extent unmapped one at a time counted.
struct WholeCutArenas {
    inner: crate::spill_roads_tests::Arenas,
    cuts: Vec<(u32, u32, usize)>,
    unmaps: u32,
}

impl DeviceErrors for WholeCutArenas {
    type Error = String;

    fn pool_refusal(refusal: PoolRefusal) -> String {
        refusal.to_string()
    }

    fn is_ordinary_busy(error: &String) -> bool {
        error.starts_with("busy")
    }

    fn torn(error: String) -> String {
        error
    }
}

impl PoolArena for WholeCutArenas {
    fn caps(&self) -> DeviceCaps {
        self.inner.caps()
    }

    fn geometry(&self) -> Vec<ArenaGeometry> {
        self.inner.geometry()
    }

    fn account(&self) -> Option<&tenta_cache::device_ledger::Account> {
        None
    }

    fn map_extent(&mut self, index: u32) -> Result<MapOutcome, String> {
        self.inner.map_extent(index)
    }

    fn unmap_extent(&mut self, _index: u32) -> Result<bool, String> {
        self.unmaps += 1;
        Ok(true)
    }

    fn map_host_extent(&mut self, index: u32) -> Result<bool, String> {
        self.inner.map_host_extent(index)
    }

    fn retired(&mut self) -> u64 {
        0
    }

    fn free_now(&mut self) -> u64 {
        0
    }

    fn relocates_by(&self) -> RelocationRule {
        self.inner.relocates_by()
    }

    fn cuts_whole(&self) -> bool {
        true
    }

    fn cut_whole(&mut self, cut: Cut<'_>) -> Option<Result<CutDone, CutError<String>>> {
        self.cuts.push((cut.backed, cut.keep, cut.moves.len()));
        Some(Ok(CutDone {
            backed: cut.keep.min(cut.backed),
            given: cut.backed.saturating_sub(cut.keep),
        }))
    }
}

/// **A pair cuts by its arenas' own cut where they state one** ([`PoolArena::cut_whole`]): one
/// call for the whole range after the re-cut's wait over the pair's compute order, no extent
/// unmapped one at a time and no copy of the in-place road (on the Apple GPU each of those is a
/// re-cut of every live byte: the give-back after a spill was quadratic); a wait refused leaves
/// the cut unasked; arenas that state none are cut in place.
///
/// **Mutation caught:** the pair taking the in-place default whatever its arenas state, the
/// arenas' cut asked before the wait or after a refused one, or a cut of nothing waiting.
#[test]
fn room_road_a_pair_cuts_by_its_arenas_own_cut() {
    let host = host([4, 0, 0, 0], Some(SpillRoad::Compute));
    let mut inner = host.arenas;
    inner.arenas_move = true;
    let mut arenas = WholeCutArenas {
        inner,
        cuts: Vec::new(),
        unmaps: 0,
    };
    let mut compute = crate::spill_roads_tests::Compute::default();
    let moves = [BlockMove { from: 9, to: 2 }];
    let cut = Cut {
        backed: 4,
        keep: 1,
        moves: &moves,
    };
    assert_eq!(
        Paired::new(&mut arenas, &mut compute).cut_to(cut),
        Ok(CutDone {
            backed: 1,
            given: 3
        })
    );
    assert_eq!(arenas.cuts, [(4, 1, 1)]);
    assert_eq!(arenas.unmaps, 0);
    assert!(compute.copies.is_empty());
    assert_eq!(compute.log, ["quiesce"]);
    // a cut of nothing waits for nothing
    let nothing = Cut {
        backed: 4,
        keep: 4,
        moves: &[],
    };
    assert!(
        Paired::new(&mut arenas, &mut compute)
            .cut_to(nothing)
            .is_ok()
    );
    assert_eq!(compute.log, ["quiesce"]);
    // a refused wait leaves the cut unasked: torn where the table had moved, the device's own otherwise
    compute.refuse_drain = true;
    assert_eq!(
        Paired::new(&mut arenas, &mut compute).cut_to(cut),
        Err(CutError::Torn("the drain failed".to_owned()))
    );
    let gives = Cut {
        backed: 4,
        keep: 1,
        moves: &[],
    };
    assert_eq!(
        Paired::new(&mut arenas, &mut compute).cut_to(gives),
        Err(CutError::Device("the drain failed".to_owned()))
    );
    assert_eq!(arenas.cuts.len(), 2);
    // arenas that state no cut of their own are cut in place: the extents one at a time
    let mut plain = host.arenas;
    plain.arenas_move = false;
    let mut compute = crate::spill_roads_tests::Compute::default();
    assert_eq!(
        Paired::new(&mut plain, &mut compute).cut_to(gives),
        Err(CutError::Device("no extents".to_owned()))
    );
}

/// The host with its pool backed in extents of 4 blocks (all 16 card blocks backed, the store's
/// 16 slots past them), no account.
fn with_extents(mut host: Host) -> Host {
    host.pool.extents = Some(KvExtents {
        extent_blocks: 4,
        slack_blocks: 0,
        extents: 4,
        pool_blocks: 16,
        backed: 4,
        host_extents: 4,
    });
    host
}

/// **The give rule on a device that gives by a re-cut** (the design's section 8 point 2): a spill
/// made for room moves at least one extent's blocks, the give is asked only where the re-cut's
/// peak fits the room (the ledger's `request_transient`), and on a device that gives in place
/// nothing of this moves a figure. **Mutation caught:** the extent's floor on an in-place device,
/// none on a re-cut one, a peak not asked or asked against the wrong room, or a grant kept.
#[test]
fn room_road_the_give_rule_on_a_re_cut_device() {
    let geometry = CacheGeometry::new(256, 4, 8, 16).expect("a geometry");
    let mut table = BlockTable::pooled(geometry, 31).expect("a pool");
    table.map_through(0, 9 * 16).expect("blocks in use");
    let extents = KvExtents {
        extent_blocks: 8,
        slack_blocks: 1,
        extents: 4,
        pool_blocks: 31,
        backed: 4,
        host_extents: 0,
    };
    let arenas = [ArenaGeometry {
        kind: ArenaKind::Key { layer: 0 },
        base: DeviceAddr(0),
        block_bytes: 1 << 20,
        extent_bytes: 8 << 20,
        extents: 4,
        host_extents: 0,
        scratch_block: None,
    }];
    let pool = SeatPool::cut(KvTable::Whole(table), Some(extents), 2, None, &arenas);
    assert_eq!(pool.room_spill_blocks(3, GiveRule::InPlace), 3);
    assert_eq!(pool.room_spill_blocks(3, GiveRule::ReCut), 8);
    assert_eq!(pool.room_spill_blocks(12, GiveRule::ReCut), 12);
    // two extents' new buffers (16 MiB) beside the old: the room holds them, then does not
    for (free, fits) in [(64 << 20, true), (8 << 20, false)] {
        let ledger = DeviceLedger::with_room(RoomRule::BeforeMap, Arc::new(move || free));
        let account = ledger.account(1 << 30, 1 << 20).expect("an account");
        assert!(pool.give_peak_fits(Some(&account), GiveRule::InPlace));
        assert_eq!(pool.give_peak_fits(Some(&account), GiveRule::ReCut), fits);
        assert_eq!(account.promised(), 0, "the transient's grant is not kept");
    }
}

/// **On a re-cut device a host-asked job's blocks stay leaving until a cut gives them** (the 3b-2
/// review's note: `leaving` must not read zero as room given there); on a device that gives in
/// place they leave at the commit. **Mutation caught:** the owed blocks not added on a re-cut
/// device, added on an in-place one, or never paid by a cut.
#[test]
fn room_road_leaving_holds_until_a_re_cut_gives_the_blocks() {
    for arenas_move in [false, true] {
        let mut host = host([6, 0, 0, 0], Some(SpillRoad::CopyQueueJobs));
        host.arenas.arenas_move = arenas_move;
        let planned = {
            let (pool, mut device) = host.spill_parts();
            pool.start_spill_job(&mut device, &[(0, 4)], 4, SpillCause::Prefix)
                .expect("a job")
        };
        assert_eq!(planned, 4);
        assert_eq!(host.pool.leaving_blocks(), 4);
        land(&mut host);
        SeatPool::advance_spill_jobs(&mut host).expect("committed");
        assert!(host.pool.spill_jobs.is_empty());
        assert_eq!(
            host.pool.leaving_blocks(),
            if arenas_move { 4 } else { 0 },
            "arenas_move={arenas_move}"
        );
    }
    // a cut that gives two extents of four blocks pays what the re-cut owed
    let mut host = with_extents(host([0, 0, 0, 0], Some(SpillRoad::Compute)));
    host.pool.owe_a_recut(6);
    host.pool.set_backed(CutDone {
        backed: 2,
        given: 2,
    });
    assert_eq!(host.pool.recut_owed(), 0);
}

/// **An import's room takes the idle seats first, then any unpinned seat's for the keep tail,
/// the importing seat never**, and answers the card's share; a store's lead goes straight to store
/// slots and the store's cut gives its chunks past the least back on every arena, named. **Mutation
/// caught:** the importing seat spilled, the live seat before the idle one, a share past the free
/// blocks, a lead row not sent, or the cut's chunks left mapped.
#[test]
fn room_road_an_imports_room_and_lead() {
    let mut host = host([0, 4, 4, 4], Some(SpillRoad::Compute));
    promise(&mut host, 2);
    // seat 0 imports 8 blocks: the card has 4 free; the idle seats give 4 below their tails
    let room = SeatPool::prepare_import_room(&mut host, 0, 8, true).expect("room");
    assert_eq!(room, ImportRoom::Card(8));
    assert_eq!([1, 2, 3].map(|seat| stored(&host, seat)), [2, 0, 2]);
    assert_eq!(host.pool.import_store_room(), 12);
    // the model's share over its cards
    assert_eq!(
        ImportRoom::of_the_cards(&[ImportRoom::Card(6), ImportRoom::Card(4)], 8),
        ImportRoom::Card(4)
    );
    assert_eq!(
        ImportRoom::of_the_cards(
            &[
                ImportRoom::Landing {
                    blocks: 3,
                    bytes_short: 9
                },
                ImportRoom::Short(5),
                ImportRoom::Short(7)
            ],
            8
        ),
        ImportRoom::Short(7)
    );
    host.pool.import_card_cap = Some(5);
    assert_eq!(SeatPool::import_card_blocks(&mut host, 0, 8), Ok(5));
    // the lead of 3 blocks goes to store slots, its rows sent
    let rows = host.compute.rows.len();
    SeatPool::place_import_lead(&mut host, 0, 3).expect("placed");
    assert_eq!(stored(&host, 0), 3);
    assert!(host.compute.rows.len() > rows);
    assert_eq!(
        SeatPool::place_import_lead(&mut host, 0, 99),
        Err("store: the host store cannot take an import's 99 leading blocks".to_owned())
    );
    assert_eq!(
        host.pool.host_tier(7),
        Some((
            host.pool.table.store_held(),
            16,
            7,
            host.pool.kv_use.spilled,
            0
        ))
    );
}

/// **An import's room takes the live tiered request's blocks above its floor after the idle
/// seats'** (decision 9: the tiered request gives way to an image as to a step): seat 0 imports
/// five blocks on a card with two free, seat 1 idle, seat 2 live, seat 3 the tiered request with
/// six card blocks over a floor of three. The idle seat gives its two below its tail, the tiered
/// one the block still short, the live seat nothing.
///
/// **Mutation caught:** the image's first spill reading the idle seats alone, or the tiered
/// request before them.
#[test]
fn room_road_an_imports_room_takes_the_tiered_requests_gives() {
    for road in [SpillRoad::Compute, SpillRoad::CopyQueueJobs] {
        let mut host = host([0, 4, 4, 6], Some(road));
        let KvTable::Whole(table) = &mut host.pool.table else {
            panic!("a whole table");
        };
        table
            .hold_the_store_for_one_region(8, 3)
            .expect("the store is the tier");
        table.reserve(3, 12 * 16).expect("the tiered promise");
        assert_eq!(table.tiered_region(), Some(3));
        host.pool.granted[3] = 12 * 16;
        promise(&mut host, 2);
        // the idle seat is the least recently used, so it gives first
        for seat in [2, 3] {
            host.pool.kv_use.stamp(seat);
        }
        let mut room = SeatPool::prepare_import_room(&mut host, 0, 5, true).expect("room");
        if road == SpillRoad::CopyQueueJobs {
            // the image's spill is a job there: it lands and the next word commits it
            land(&mut host);
            room = SeatPool::prepare_import_room(&mut host, 0, 5, true).expect("room");
        }
        assert_eq!(room, ImportRoom::Card(5), "{road:?}");
        assert_eq!(
            [1, 2, 3].map(|seat| stored(&host, seat)),
            [2, 0, 1],
            "{road:?}"
        );
    }
}

/// **An import's room never spills the importing seat itself**: the seat stamped as used comes last
/// in recency, so with one idle seat short of the image a road that took the importing seat would
/// spill its blocks next. **Mutation caught:** the importing seat left among the holds.
#[test]
fn room_road_an_import_never_spills_its_own_seat() {
    let mut host = host([4, 4, 4, 4], Some(SpillRoad::Compute));
    promise(&mut host, 2);
    promise(&mut host, 3);
    let room = SeatPool::prepare_import_room(&mut host, 0, 4, true).expect("room");
    assert_eq!(stored(&host, 0), 0, "the importing seat keeps its blocks");
    assert_eq!(
        stored(&host, 1),
        2,
        "the idle seat gives what it holds below its tail"
    );
    assert_eq!(room, ImportRoom::Card(2));
}

/// Seat 0's mapping through `positions`, as the table answers it.
fn map_whole(host: &mut Host, positions: usize) -> Result<bool, tenta_cache::CapacityRefusal> {
    let KvTable::Whole(table) = &mut host.pool.table else {
        panic!("a whole table");
    };
    table.map_through(0, positions)
}

/// A host whose store is the tier (16 card blocks, a floor of three), seat 0 promised `blocks`
/// blocks from the card alone.
fn card_seat_under_the_tier(held: [usize; 4], blocks: usize, road: SpillRoad) -> Host {
    let mut host = host_over(256, 16, 8, held, Some(road));
    let KvTable::Whole(table) = &mut host.pool.table else {
        panic!("a whole table");
    };
    table
        .hold_the_store_for_one_region(16, 3)
        .expect("the store is the tier");
    table.reserve(0, blocks * 16).expect("the card's promise");
    assert_eq!(table.tiered_region(), None, "promised from the card alone");
    host.pool.granted[0] = blocks * 16;
    assert!(host.pool.card_alone_under_the_tier(0));
    host
}

/// **Under the tier a seat promised from the card alone waits for the idle seats' blocks landing
/// and spills none of its own for them** (the GB10's stall of 2026-11-27: a sealed tier's
/// watermark job had not landed in the step's wait at each boundary, so the seat spilled 46 blocks
/// of its own each time; the table takes each such block off the seat's room, and the chunk
/// through 4,864 was then refused "the pool lets it map 0" with 60 card blocks free for the two
/// minutes of the test's bound). A full card, seat 0 live and two blocks short, the watermark's
/// job of the idle seats' blocks in flight: the step is answered the room short with that
/// landing named, plans nothing beside it and moves no block of its own, on either copy road;
/// once the job landed the same step has its room and maps, and the table's room for the seat is
/// what it was. No backing past the optional rings is asked for a room on its way.
///
/// **Mutation caught:** the wait taken out (the asker's own blocks are planned or spilled beside
/// the job), the backing past the rings asked while the blocks land, or the wait read for every
/// seat (`room_road_the_jobs_road_waits_its_idle_job_unless_a_host_move_is_ahead` fails: a host
/// store's seat no longer gives its own beside a host move).
#[test]
fn room_road_a_card_seat_under_the_tier_waits_for_the_blocks_landing() {
    for store_behind in [true, false] {
        let mut host = card_seat_under_the_tier([6, 5, 5, 0], 8, SpillRoad::CopyQueueJobs);
        host.queue.store_behind = store_behind;
        // (a pool backed in extents, every one backed: a backing asks the records' want)
        host.pool.extents = Some(KvExtents {
            extent_blocks: 4,
            slack_blocks: 0,
            extents: 4,
            pool_blocks: 16,
            backed: 4,
            host_extents: 2,
        });
        let room = host.pool.table.room_for(0).expect("the seat's room");
        SeatPool::spill_ahead(&mut host).expect("the watermark's job");
        let landing = host.pool.landing_blocks();
        assert!(landing >= 2, "the idle seats' blocks in flight: {landing}");
        let short = SeatPool::card_room_for(&mut host, 0, 96, 128, &[]).expect_err("landing");
        assert!(
            short.contains(&format!("needs 2 blocks and the card and its store give 0 now landing={landing} bytes_short=0")),
            "store_behind={store_behind}: {short}"
        );
        assert_eq!(
            (host.pool.landing_blocks(), host.pool.spill_jobs.len()),
            (landing, 1),
            "store_behind={store_behind}: nothing planned beside the job"
        );
        assert_eq!(stored(&host, 0), 0, "store_behind={store_behind}");
        assert!(host.compute.copies.is_empty(), "no synchronous spill");
        assert_eq!(
            host.asked_past_rings.get(),
            0,
            "store_behind={store_behind}: no ring's bytes asked for a room on its way"
        );
        land(&mut host);
        SeatPool::card_room_for(&mut host, 0, 96, 128, &[]).expect("room once it landed");
        assert_eq!(stored(&host, 0), 0, "the seat keeps its blocks");
        assert_eq!(
            host.pool.table.room_for(0),
            Ok(room),
            "its room is what it was"
        );
        map_whole(&mut host, 128).expect("the step maps its blocks");
    }
}

/// **Under the tier a seat promised from the card alone gives of its own exactly the shortfall**,
/// never a spill's blocks: a full card whose idle seats hold only their keep tails, so the order's
/// first classes give nothing and the asker's own class is asked. One block short, one block of
/// its own goes to the tier, and the step maps (the table's room for the seat is what it was).
/// With a spill's blocks moved, as every other asker moves them, the tier's slots fill with the
/// seat's own blocks, the table's room for it falls to nothing and the mapping is refused with
/// card blocks free: the stall above in one step.
///
/// **The tiered request itself is not held to this**: its own older blocks leave for the tier a
/// spill's blocks at a time, as every other asker's (its promise is the card and the tier
/// together, and the table takes nothing off its room for them).
///
/// **Mutation caught:** the asker's least a spill's blocks under the tier, or the tiered request
/// read as a seat promised from the card alone.
#[test]
fn room_road_a_card_seat_under_the_tier_gives_exactly_the_shortfall() {
    for road in [SpillRoad::Compute, SpillRoad::CopyQueueJobs] {
        let mut host = card_seat_under_the_tier([10, 2, 2, 2], 12, road);
        host.queue.lands_on_wait = true;
        let room = host.pool.table.room_for(0).expect("the seat's room");
        assert!(room >= 2, "{room}");
        SeatPool::card_room_for(&mut host, 0, 160, 176, &[]).expect("room");
        assert_eq!(
            [0, 1, 2, 3].map(|seat| stored(&host, seat)),
            [1, 0, 0, 0],
            "{road:?}: exactly the shortfall"
        );
        assert_eq!(host.pool.table.room_for(0), Ok(room), "{road:?}");
        map_whole(&mut host, 176).expect("the step maps its block");
        // the same card, the rule's card of eight blocks: seat 0's twelve pass it, so it is the
        // tiered request and gives a spill's blocks of its own (here every free slot)
        let mut host = host_over(256, 16, 8, [10, 2, 2, 2], Some(road));
        host.queue.lands_on_wait = true;
        let KvTable::Whole(table) = &mut host.pool.table else {
            panic!("a whole table");
        };
        table
            .hold_the_store_for_one_region(8, 3)
            .expect("the store is the tier");
        table.reserve(0, 12 * 16).expect("the tiered promise");
        assert_eq!(table.tiered_region(), Some(0));
        host.pool.granted[0] = 12 * 16;
        assert!(!host.pool.card_alone_under_the_tier(0));
        SeatPool::card_room_for(&mut host, 0, 160, 176, &[]).expect("room");
        assert!(
            stored(&host, 0) > 1,
            "{road:?}: the tiered request gives a spill's blocks: {}",
            stored(&host, 0)
        );
        map_whole(&mut host, 176).expect("the tiered step maps its block");
    }
}

/// **The host's spill word beside another account keeps a seat that cannot rewind's tail on the card and still empties
/// the extent it lies in** (the coordinator's next step after the review of `3f8f6feb0`): an idle seat holds blocks 0 to
/// 12 of a card of four extents of four blocks, all of them backed, its tail (blocks 11 and 12) reaching into the top
/// extent, no free block below it. Where its seats cannot rewind, the word spills its oldest block (position 0) to make
/// room below, relocates the tail's block 12 into it, and gives the top extent back: one block in the store, the tail
/// on the card. Where its seats rewind, the tail's block 12 itself spills. Both give the top extent.
///
/// **Mutation caught:** the tail dropped whatever the seats' rewind (the call site passing no host flag), no spill below
/// the boundary (the word falls back to the oldest blocks, four of them stored), or the tail spilled by the aim.
#[test]
fn room_road_the_spill_word_moves_a_tail_that_cannot_rewind_into_a_lower_extent() {
    let ledger = DeviceLedger::with_room(RoomRule::BeforeMap, Arc::new(|| 1 << 40));
    let account: &'static tenta_cache::device_ledger::Account = Box::leak(Box::new(
        ledger.account(1 << 30, 1 << 20).expect("an account"),
    ));
    let other = ledger.account(1 << 30, 1 << 20).expect("another account");
    assert!(account.shared() && other.shared());
    for (rewinds, stored_at) in [(false, 0), (true, 12)] {
        let mut host = with_extents(host([13, 0, 0, 0], Some(SpillRoad::Compute)));
        host.arenas.account = Some(account);
        host.rewinds = rewinds;
        let answer = SeatPool::spill_seat_on_word(&mut host, 0, 4).expect("the word");
        let base = host.pool.table.store_base();
        let row = host.pool.table.region_blocks(0, 13).expect("the row");
        let in_store: Vec<usize> = (0..13)
            .filter(|&block| row[block] as usize >= base)
            .collect();
        assert_eq!(
            in_store,
            [stored_at],
            "rewinds={rewinds}: the one block stored"
        );
        assert!(
            row[11..].iter().all(|&block| (block as usize) < 12) || rewinds,
            "rewinds={rewinds}: the tail on the card below the top extent ({row:?})"
        );
        assert_eq!(
            host.pool.extents.map(|extents| extents.backed),
            Some(3),
            "rewinds={rewinds}: the top extent given"
        );
        assert!(answer > 0, "rewinds={rewinds}: room answered");
    }
}

/// **The host's spill word beside another account moves nothing where its plan empties no extent** (the coordinator's
/// word of 2026-12-08: a 972-block spill answered 0 on the card): an idle seat holds blocks 0 to 11 and another seat's
/// published block 12 sits in the top extent, so no aim stands; then the seat holds blocks 0 to 12 and an import's
/// chain has planned block 12, which the give-back cannot move. Each word answers 0 with no block in the store and
/// every extent still backed. **Mutation caught:** the oldest blocks spilled where no aim stands (the road before), or
/// an aim over a chain block spilled.
#[test]
fn room_road_the_spill_word_moves_nothing_where_no_extent_empties() {
    let ledger = DeviceLedger::with_room(RoomRule::BeforeMap, Arc::new(|| 1 << 40));
    let account: &'static tenta_cache::device_ledger::Account = Box::leak(Box::new(
        ledger.account(1 << 30, 1 << 20).expect("an account"),
    ));
    let _other = ledger.account(1 << 30, 1 << 20).expect("another account");
    let mut shared = with_extents(host([12, 1, 0, 0], Some(SpillRoad::Compute)));
    shared.arenas.account = Some(account);
    let _handle = shared
        .pool
        .table
        .share(1, 1)
        .expect("seat 1's block published");
    let mut chained = with_extents(host([13, 0, 0, 0], Some(SpillRoad::Compute)));
    chained.arenas.account = Some(account);
    chained.chain.insert(12);
    for (case, mut host) in [("a published block", shared), ("a chain block", chained)] {
        assert_eq!(
            SeatPool::spill_seat_on_word(&mut host, 0, 4),
            Ok(0),
            "{case}: nothing answered"
        );
        assert_eq!(stored(&host, 0), 0, "{case}: nothing moved");
        assert!(host.compute.copies.is_empty(), "{case}: no copy");
        assert_eq!(
            host.pool.extents.map(|extents| extents.backed),
            Some(4),
            "{case}: every extent kept"
        );
    }
}

/// The closed Gemma 4 31B shape's lanes for four seats at a `word`-row prompt word, a table of `total` positions a
/// region whose card holds four seats' rings and a quarter of one full lane (a seat of `total` positions passes it),
/// the store three full lanes, promising from the card.
fn gemma_past_the_card(word: usize, total: usize) -> (SeatLanes, BlockTable) {
    let (shape, _) = tenta_execution_artifact::gemma4_text_shapes()
        .expect("the closed shapes")
        .remove(3);
    let rows = crate::KvRows::of(&shape).expect("rows").lanes();
    let block = 16;
    let lanes = SeatLanes::of(&rows, block, 4, word).expect("lanes");
    let full = (0..lanes.lanes())
        .filter(|&lane| lanes.window(lane).is_none())
        .count();
    let geometry = CacheGeometry::new(total, lanes.regions(), 8, block).expect("a geometry");
    let full_blocks = total / block;
    // (one seat's rings, as its promise counts them)
    let rings: usize = {
        let mut probe = BlockTable::pooled(geometry, 60_000).expect("a pool");
        lanes.hold_rings(&mut probe).expect("rings");
        lanes.reserve(&mut probe, 0, total).expect("promised");
        (0..lanes.lanes())
            .filter(|&lane| lanes.window(lane).is_some())
            .map(|lane| probe.promised(lanes.region(0, lane)).expect("promised"))
            .sum()
    };
    let mut table =
        BlockTable::pooled(geometry, 4 * rings + full * full_blocks / 4).expect("a pool");
    table.add_store(3 * full * full_blocks).expect("a store");
    lanes.hold_rings(&mut table).expect("rings");
    table.promise_the_store_past_the_card();
    (lanes, table)
}

/// The region of `seat`'s full lane.
fn full_lane(lanes: &SeatLanes, seat: usize) -> usize {
    let lane = (0..lanes.lanes())
        .find(|&lane| lanes.window(lane).is_none())
        .expect("a full lane");
    lanes.region(seat, lane)
}

/// **One seat past the card at a time** (the four 121K Gemma 4 31B requests of 2026-12-09: three seats past the card
/// together decoded over the link at 0.7 to 1.4 tokens a second, and the four took 1,705 s where one after another
/// takes about 840): a seat whose need passes the card is promised the store, a second one is refused while the first
/// holds its promise (the host's queue waits on it) and promised once the first is released; a seat the card holds is
/// promised beside the one past it.
///
/// **Mutation caught:** no bound on the seats past the card (the second promised at once), the bound read off a released
/// seat's stale mark, or the bound taken against a seat within the card.
#[test]
fn room_road_one_seat_past_the_card_at_a_time() {
    let total = 65_536;
    let (mut lanes, mut table) = gemma_past_the_card(256, total);
    lanes
        .reserve(&mut table, 0, total)
        .expect("the first seat past the card");
    assert!(table.promised_past_the_card(full_lane(&lanes, 0)));
    assert!(
        matches!(
            lanes.reserve(&mut table, 1, total),
            Err(tenta_cache::CapacityRefusal::PoolExhausted { .. })
        ),
        "a second seat past the card waits"
    );
    assert!(!table.promised_past_the_card(full_lane(&lanes, 1)));
    assert_eq!(table.promised(full_lane(&lanes, 1)).expect("promised"), 0);
    lanes
        .reserve(&mut table, 2, total / 16)
        .expect("a seat the card holds, beside it");
    assert!(!table.promised_past_the_card(full_lane(&lanes, 2)));
    lanes.release(&mut table, 0).expect("released");
    lanes
        .reserve(&mut table, 1, total)
        .expect("the second seat past the card, once the first is released");
    assert!(table.promised_past_the_card(full_lane(&lanes, 1)));
}

/// **A seat past the card prefills beside seats the card holds, their card blocks left to them** (the four 121K
/// Gemma 4 31B requests of 2026-12-08): on a table that promises from the card, a seat whose full lane passes the card
/// and two the card holds each ask the room of a 256-row word and map every lane, the batch's members named; every
/// seat writes its whole window, the step of the seat past the card spilling its oldest full-lane blocks into the
/// store, and no other seat's map is refused.
///
/// **Mutation caught:** a step of a seat past the card that asks beside its own blocks alone (its full lane maps the
/// card blocks the other seats were promised, nothing spills, their map is refused with the store empty).
#[test]
fn room_road_a_seat_past_the_card_leaves_the_others_their_card_blocks() {
    let (word, total) = (256_usize, 65_536_usize);
    let ends = [total, total / 16, total / 16];
    for road in [Some(SpillRoad::Compute), None] {
        let (lanes, mut table) = gemma_past_the_card(word, total);
        for (seat, &end) in ends.iter().enumerate() {
            lanes.reserve(&mut table, seat, end).expect("promised");
        }
        assert!(table.promised_past_the_card(full_lane(&lanes, 0)));
        let regions = lanes.regions();
        let mut host = host([0, 0, 0, 0], road);
        host.pool = SeatPool::cut(
            KvTable::Whole(table),
            None,
            regions,
            None,
            &host.arenas.geometry(),
        );
        host.pool.lanes = lanes;
        for seat in 0..3 {
            for (region, _) in host.pool.lanes.lane_regions(seat) {
                host.pool.granted[region] = 64;
            }
        }
        let mut base = 0;
        while base < total {
            let reach = base + word;
            let seats: Vec<usize> = (0..3).filter(|&seat| reach <= ends[seat]).collect();
            let writes: Vec<(usize, usize)> = seats.iter().map(|&seat| (seat, base)).collect();
            for &seat in &seats {
                SeatPool::card_room_for(&mut host, seat, base, reach, &writes).unwrap_or_else(
                    |error| panic!("{road:?}: seat {seat}'s room at {base}: {error}"),
                );
                let pool = &mut host.pool;
                let KvTable::Whole(table) = &mut pool.table else {
                    unreachable!("a whole pool")
                };
                pool.lanes
                    .map_and_rows(table, seat, reach)
                    .unwrap_or_else(|error| {
                        panic!("{road:?}: seat {seat}'s map at {base}: {error:?}")
                    });
                let mark = pool.lanes.mark(seat, reach, reach);
                pool.lanes.commit(table, mark).expect("committed");
            }
            land(&mut host);
            SeatPool::advance_spill_jobs(&mut host).expect("committed");
            base = reach;
        }
        assert!(
            host.pool.table.store_held() > 0,
            "{road:?}: the full lane spilled"
        );
    }
}

/// **A ring's step asks the room its sibling rings' promises leave** (the 3090's 64K second turn of 2026-12-09: its
/// ten rings, whose blocks the first turn's prefix held, each grew into new card blocks; its step asked 77 blocks of the
/// card's 153 free, nothing spilled, and each ring's map, which leaves its sibling rings their unmapped promises, was
/// refused until the request's patience ended, `429`): on a table that promises from the card and spills frozen blocks, a
/// seat past the card steps a word at a time to 16K, a handle shares every lane there, and it steps on a block at a time
/// for two words (past them the handle's ring blocks hold the card, which the host's room road gives). Every lane of
/// every step maps, the seat's own full-lane blocks spilling for its rings.
///
/// **Mutation caught:** the step asking beside the other seats' promises alone (a ring's map after the share is refused
/// with the store's slots free).
#[test]
fn room_road_a_ring_maps_beside_its_own_seats_other_rings() {
    let (word, total, shared) = (256_usize, 65_536_usize, 16_384_usize);
    for road in [Some(SpillRoad::Compute), None] {
        let (shape, _) = tenta_execution_artifact::gemma4_text_shapes()
            .expect("the closed shapes")
            .remove(3);
        let rows = crate::KvRows::of(&shape).expect("rows").lanes();
        let lanes = SeatLanes::of(&rows, 16, 1, word).expect("lanes");
        let geometry = CacheGeometry::new(total, lanes.regions(), 8, 16).expect("a geometry");
        let rings: usize = {
            let mut probe = BlockTable::pooled(geometry, 40_000).expect("a pool");
            lanes.hold_rings(&mut probe).expect("rings");
            lanes.reserve(&mut probe, 0, total).expect("promised");
            (0..lanes.lanes())
                .filter(|&lane| lanes.window(lane).is_some())
                .map(|lane| probe.promised(lanes.region(0, lane)).expect("promised"))
                .sum()
        };
        let mut table = BlockTable::pooled(geometry, rings + 512).expect("a pool");
        table.add_store(2 * total / 16).expect("a store");
        lanes.hold_rings(&mut table).expect("rings");
        table.promise_the_store_past_the_card();
        table.spill_frozen_blocks();
        lanes.reserve(&mut table, 0, total).expect("past the card");
        let regions = lanes.regions();
        let mut host = host([0, 0, 0, 0], road);
        host.pool = SeatPool::cut(
            KvTable::Whole(table),
            None,
            regions,
            None,
            &host.arenas.geometry(),
        );
        host.pool.lanes = lanes;
        for (region, _) in host.pool.lanes.lane_regions(0) {
            host.pool.granted[region] = 64;
        }
        let mut base = 0;
        while base < shared + 2 * word {
            if base == shared {
                let pool = &mut host.pool;
                let KvTable::Whole(table) = &mut pool.table else {
                    unreachable!("a whole pool")
                };
                pool.lanes
                    .share_lanes(table, 0, shared)
                    .expect("a handle over every lane");
            }
            // (a word a step to the share, a block a step after it: a step that asks less than its rings' promises)
            let reach = base + if base < shared { word } else { 16 };
            SeatPool::card_room_for(&mut host, 0, base, reach, &[(0, base)])
                .unwrap_or_else(|error| panic!("{road:?}: the room at {base}: {error}"));
            let pool = &mut host.pool;
            let KvTable::Whole(table) = &mut pool.table else {
                unreachable!("a whole pool")
            };
            pool.lanes
                .map_and_rows(table, 0, reach)
                .unwrap_or_else(|error| panic!("{road:?}: the map at {base}: {error:?}"));
            let mark = pool.lanes.mark(0, reach, reach);
            pool.lanes.commit(table, mark).expect("committed");
            land(&mut host);
            SeatPool::advance_spill_jobs(&mut host).expect("committed");
            base = reach;
        }
    }
}

/// **A pass's room is read lane by lane** (`SeatLanes::pass_takes_room`; AMD's Gemma 4 31B of 2026-12-09: the chain's
/// check read a seat's first lane, a sliding ring of its window alone, as the seat from position zero, so beside a
/// cached prefix every one-row step of a 63K request was refused its chain). A Gemma 4 seat written to 60,000 positions
/// over a card whose free blocks are far fewer than its blocks: its next step takes no room, read lane by lane, where
/// its ring region read from position zero lacks every block; a step a lane cannot map is still one that takes room. One
/// lane reads as the seat from zero.
///
/// **Mutation caught:** a row read as its seat's first region from position zero (the step after 60,000 takes room).
#[test]
fn room_road_a_pass_reads_its_room_lane_by_lane() {
    let (shape, _) = tenta_execution_artifact::gemma4_text_shapes()
        .expect("the closed shapes")
        .remove(3);
    let rows = crate::KvRows::of(&shape).expect("rows").lanes();
    let (block, total, written) = (16, 65_536, 60_000);
    let mut lanes = SeatLanes::of(&rows, block, 2, 256).expect("lanes");
    let full = (0..lanes.lanes())
        .filter(|&lane| lanes.window(lane).is_none())
        .count();
    let geometry = CacheGeometry::new(total, lanes.regions(), 8, block).expect("a geometry");
    // the seat's full lanes through `total` and its rings, and 64 blocks to spare
    let rings: usize = {
        let mut probe = BlockTable::pooled(geometry, 60_000).expect("a pool");
        lanes.hold_rings(&mut probe).expect("rings");
        lanes.reserve(&mut probe, 0, total).expect("promised");
        (0..lanes.lanes())
            .filter(|&lane| lanes.window(lane).is_some())
            .map(|lane| probe.promised(lanes.region(0, lane)).expect("promised"))
            .sum()
    };
    let mut table =
        BlockTable::pooled(geometry, 2 * rings + full * (total / block) + 64).expect("a pool");
    table.add_store(full * total / block).expect("a store");
    lanes.hold_rings(&mut table).expect("rings");
    lanes.reserve(&mut table, 0, total).expect("promised");
    let mut at = 0;
    while at < written {
        let reach = (at + 256).min(written);
        lanes.map_and_rows(&mut table, 0, reach).expect("mapped");
        let mark = lanes.mark(0, reach, reach);
        lanes.commit(&mut table, mark).expect("committed");
        at = reach;
    }
    let ring = lanes.region(0, 0);
    assert!(lanes.window(0).is_some(), "the first lane is a ring");
    let table = KvTable::Whole(table);
    let (held, free) = (
        table.held(ring).expect("held"),
        table.mapping_room(ring).expect("room"),
    );
    assert!(
        (written + 1).div_ceil(block) - held > free,
        "the ring read from position zero lacks more blocks ({held} held) than the card has free ({free})"
    );
    assert!(
        !lanes.pass_takes_room(&table, &[(0, written, written + 1)]),
        "the next step of a seat its card holds takes no room"
    );
    assert!(
        lanes.pass_takes_room(&table, &[(1, 0, total)]),
        "a seat whose full lanes the card cannot map takes room"
    );
    // one lane: the seat from zero
    let one = SeatLanes::one(1, block);
    let geometry = CacheGeometry::new(4_096, 1, 8, block).expect("a geometry");
    let mut table = BlockTable::pooled(geometry, 128).expect("a pool");
    table.add_store(256).expect("a store");
    one.reserve(&mut table, 0, 4_096).expect("promised");
    one.map_and_rows(&mut table, 0, 1_024).expect("mapped");
    let table = KvTable::Whole(table);
    assert!(!one.pass_takes_room(&table, &[(0, 1_024, 1_025)]));
    assert!(!one.pass_takes_room(&table, &[(0, 1_024, 2_048)]));
    assert!(one.pass_takes_room(&table, &[(0, 1_024, 4_096)]));
}
