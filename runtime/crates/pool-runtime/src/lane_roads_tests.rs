// =============================================================================
// File: lane_roads_tests.rs
// Description: Host tests of the shared roads over a seat of several lanes (ADR-0069 amendment of 2026-12-05, road 3b): each road reads a seat as its lane regions through `SeatLanes::lane_regions`, each region from its own first position: the room before a step, the rise, the write's cut and fill, the host's spill word, the pin and the pass's note. One lane is each road's own tests, unchanged.
// Example: cargo test -p tenta-pool-runtime lane_roads
// =============================================================================

use crate::spill_roads_tests::{Host, host as fresh, land};
use crate::*;
use tenta_cache::kv_extents::KvExtents;
use tenta_cache::kv_table::KvTable;

/// The host's whole table.
fn table(host: &mut Host) -> &mut tenta_cache::BlockTable {
    match &mut host.pool.table {
        KvTable::Whole(table) => table,
        KvTable::Sliced { .. } => unreachable!("a whole pool"),
    }
}

/// `host`'s four regions read as two seats of two lanes (`windows`), region `r`'s origin `origins[r]` blocks: seat 0
/// is regions 0 and 1, seat 1 regions 2 and 3.
fn two_lanes(mut host: Host, windows: [Option<usize>; 2], origins: &[usize]) -> Host {
    host.pool.lanes = SeatLanes::for_tests(&windows, 16, 2, 64, origins);
    host
}

/// The blocks of `region` in the store now.
fn stored(host: &Host, region: usize) -> usize {
    let table = &host.pool.table;
    let held = table.held(region).expect("held");
    let base = table.store_base();
    table
        .region_blocks(region, held)
        .expect("blocks")
        .iter()
        .filter(|block| **block as usize >= base)
        .count()
}

/// Up to `count` blocks of `region` below block `before` spilled into the store and committed.
fn spill(host: &mut Host, region: usize, before: usize, count: usize) {
    {
        let (pool, mut device) = host.spill_parts();
        assert_eq!(
            pool.start_spill_job(&mut device, &[(region, before)], count, SpillCause::Step),
            Ok(count)
        );
    }
    land(host);
    SeatPool::advance_spill_jobs(host).expect("committed");
}

/// Up to `count` store slots of `region` sunk and committed by a settle.
fn sink(host: &mut Host, region: usize, count: usize) {
    {
        let (pool, mut device) = host.spill_parts();
        assert_eq!(
            pool.start_sink_job(&mut device, &[(region, usize::MAX)], count),
            Ok(count)
        );
    }
    land(host);
    SeatPool::settle(host, false).expect("committed");
}

/// **A step's room is every lane's shortfall, each lane from its own first position, and the seat's lanes are its
/// own**: a full card of two seats of two lanes, seat 0 asking a fifth block in each lane: the idle seat 1 gives the two
/// blocks the two lanes miss and seat 0's lanes give nothing. With lane 1 two blocks past its origin, its reach is two
/// blocks shorter and it misses none: the idle seat gives one. The spill order's asker is both of seat 0's regions, and a
/// move that holds seat 1 holds both of its regions.
///
/// **Mutation caught:** the asker read as its seat's first region alone (one block asked, lane 1 spilled as another
/// seat's), a lane's reach not taken from its origin, or a move read by region instead of seat.
#[test]
fn lane_roads_a_steps_room_is_every_lanes_shortfall_from_its_own_head() {
    let mut host = two_lanes(
        fresh([4, 4, 4, 4], Some(SpillRoad::Compute)),
        [None, None],
        &[],
    );
    host.pool.granted[0] = 64;
    host.pool.granted[1] = 64;
    assert_eq!(host.pool.table.free_blocks(), 0);
    SeatPool::card_room_for(&mut host, 0, 64, 80, &[]).expect("room");
    assert_eq!(
        (
            stored(&host, 0) + stored(&host, 1),
            stored(&host, 2) + stored(&host, 3)
        ),
        (0, 2),
        "the idle seat gives both lanes' blocks"
    );
    assert_eq!(host.pool.table.free_blocks(), 2);

    // lane 1 of seat 0 begins two blocks in: positions 32 to 96 are its four blocks, a reach of 80 asks none more
    let mut host = two_lanes(
        fresh([4, 4, 4, 4], Some(SpillRoad::Compute)),
        [None, Some(48)],
        &[0, 2],
    );
    host.pool.granted[0] = 64;
    host.pool.granted[1] = 64;
    SeatPool::card_room_for(&mut host, 0, 64, 80, &[]).expect("room");
    assert_eq!(
        (
            stored(&host, 0) + stored(&host, 1),
            stored(&host, 2) + stored(&host, 3)
        ),
        (0, 1)
    );

    // the order's asker is seat 0's two regions; a move holding seat 1 holds regions 2 and 3
    let mut host = two_lanes(
        fresh([4, 4, 4, 4], Some(SpillRoad::Compute)),
        [None, None],
        &[],
    );
    host.holds.insert(1);
    let keep = host.constants.keep_tail_blocks();
    let holds = SeatPool::holds_of(&mut host, keep, &[0, 1]).expect("holds");
    assert_eq!(
        holds.iter().map(|hold| hold.moving).collect::<Vec<_>>(),
        [false, false, true, true]
    );
}

/// **Every lane of a seat rises before its step, and a pass's note names every lane**: seat 0's two lanes each hold two
/// deep blocks; the rise plans both (four rising), the pass's note of seat 0 marks both regions stepped, and once landed
/// the seat is whole.
///
/// **Mutation caught:** the rise asked of the seat's first region alone (`Whole` answered with lane 1 deep), or the note
/// marking region 0 alone.
#[test]
fn lane_roads_every_lane_rises_before_the_step() {
    let mut host = two_lanes(
        fresh([4, 4, 0, 0], Some(SpillRoad::CopyQueueJobs)),
        [None, None],
        &[],
    );
    spill(&mut host, 0, 2, 2);
    spill(&mut host, 1, 2, 2);
    table(&mut host).add_deep_store(8).expect("deep slots");
    sink(&mut host, 0, 2);
    sink(&mut host, 1, 2);
    assert_eq!(
        SeatPool::rise_before_step(&mut host, 0, &[0]),
        Ok(StepRise::InFlight {
            rising: 4,
            waiting: 0
        })
    );
    host.pool.note_stepped(&[0]);
    assert_eq!(host.pool.stepped_seats, [0, 1]);
    land(&mut host);
    assert_eq!(
        SeatPool::rise_before_step(&mut host, 0, &[0]),
        Ok(StepRise::Whole)
    );
    assert_eq!(
        (
            host.pool.table.deep_held(0).expect("a region"),
            host.pool.table.deep_held(1).expect("a region")
        ),
        (0, 0)
    );
}

/// **A write below what a seat holds cuts the seat where any lane holds a block below the card past its base, then fills
/// every lane's block**: lane 1 of seat 0 spilled its four oldest blocks; a step at 40 is cut (lane 1's block 3 lies past
/// it) though lane 0 holds nothing below the card, then, both lanes cut by the device, it waits for lane 1's block 2 and
/// is ready once it landed.
///
/// **Mutation caught:** the seat read as lane 0 alone (`Ready` with lane 1's block in the store), or a lane filled before
/// the seat was cut.
#[test]
fn lane_roads_a_write_below_the_seat_cuts_and_fills_every_lane() {
    let mut host = two_lanes(
        fresh([6, 6, 0, 0], Some(SpillRoad::CopyQueueJobs)),
        [None, None],
        &[],
    );
    spill(&mut host, 1, 4, 4);
    assert_eq!(
        SeatPool::write_ready_before_step(&mut host, 0, 40),
        Ok(StepWrite::Cut { to: 40, past: 1 })
    );
    assert!(host.pool.spill_jobs.is_empty(), "a fill before the cut");
    table(&mut host).truncate(0, 40).expect("the device's cut");
    table(&mut host).truncate(1, 40).expect("the device's cut");
    assert_eq!(
        SeatPool::write_ready_before_step(&mut host, 0, 40),
        Ok(StepWrite::InFlight)
    );
    land(&mut host);
    assert_eq!(
        SeatPool::write_ready_before_step(&mut host, 0, 40),
        Ok(StepWrite::Ready)
    );
    assert!(
        table(&mut host)
            .mapped(1, 2)
            .expect("a row")
            .is_some_and(|entry| entry < 16),
        "lane 1's block the step writes"
    );
}

/// **The host's spill word and the pin read a seat as all its lanes**: a pin of seat 0 pins both its regions and the
/// word moves nothing; a pin on lane 1 alone keeps the word off the seat; unpinned, the word moves blocks of both of
/// seat 0's lanes below their keep tails (lane 0 has two to give), and seat 1, holding none, gives none.
///
/// **Mutation caught:** the pin or the word reading region 0 alone.
#[test]
fn lane_roads_the_spill_word_and_the_pin_take_every_lane() {
    // lane 0 holds two blocks past its keep tail: four moved are both lanes'
    let keep = fresh([0, 0, 0, 0], None).constants.keep_tail_blocks();
    let mut host = two_lanes(
        fresh([keep + 2, 8, 0, 0], Some(SpillRoad::Compute)),
        [None, None],
        &[],
    );
    host.pool.extents = Some(KvExtents {
        extent_blocks: 4,
        slack_blocks: 0,
        extents: 4,
        pool_blocks: 16,
        backed: 4,
        host_extents: 4,
    });
    host.pool.pin_seat(0, true);
    assert!(host.pool.kv_use.is_pinned(0) && host.pool.kv_use.is_pinned(1));
    assert_eq!(SeatPool::spill_seat_on_word(&mut host, 0, 4), Ok(0));
    host.pool.pin_seat(0, false);
    host.pool.kv_use.pin(1, true);
    assert_eq!(SeatPool::spill_seat_on_word(&mut host, 0, 4), Ok(0));
    host.pool.kv_use.pin(1, false);
    let moved = SeatPool::spill_seat_on_word(&mut host, 0, 4).expect("the word");
    assert_eq!(moved, 4);
    assert_eq!((stored(&host, 0), stored(&host, 1)), (2, 2));
    assert_eq!(SeatPool::spill_seat_on_word(&mut host, 1, 4), Ok(0));
}

/// **The host's spill word on ring lanes spills a seat's full lane and keeps its ring on the card** (ADR-0069 amendment of
/// 2026-12-08, the spill word on ring lanes): seat 0 is a ring (region 0) and a full lane (region 1), each holding four
/// blocks past its keep tail, on a table that promises from the card. Promised within the card the seat gives nothing
/// (its promise counted no store slot); promised past the card its full lane gives two of the two asked; idle, its full
/// lane gives its last two and its ring none, whatever is asked.
///
/// **Mutation caught:** the word visiting the ring (an idle seat's ring spilled), or a seat promised from the card alone
/// spilled (its blocks then fill back from room its promise never counted).
#[test]
fn lane_roads_the_spill_word_keeps_the_rings_and_a_card_promise() {
    let keep = fresh([0, 0, 0, 0], None).constants.keep_tail_blocks();
    let mut host = two_lanes(
        fresh([keep + 4, keep + 4, 0, 0], Some(SpillRoad::Compute)),
        [Some(64), None],
        &[],
    );
    host.pool.extents = Some(KvExtents {
        extent_blocks: 4,
        slack_blocks: 0,
        extents: 4,
        pool_blocks: 16,
        backed: 4,
        host_extents: 4,
    });
    table(&mut host).hold_ring_on_card(0).expect("a ring");
    table(&mut host).hold_ring_on_card(2).expect("a ring");
    table(&mut host).promise_the_store_past_the_card();
    // within the card: nothing
    table(&mut host)
        .reserve_together(&[(0, 64), (1, 64)])
        .expect("within the card");
    assert!(table(&mut host).promised_from_the_card_alone(1));
    assert_eq!(SeatPool::spill_seat_on_word(&mut host, 0, 8), Ok(0));
    assert_eq!((stored(&host, 0), stored(&host, 1)), (0, 0));
    // past the card: its full lane gives
    table(&mut host)
        .reserve_together(&[(0, 64), (1, 256)])
        .expect("past the card");
    assert!(table(&mut host).promised_past_the_card(1));
    assert_eq!(SeatPool::spill_seat_on_word(&mut host, 0, 2), Ok(2));
    assert_eq!((stored(&host, 0), stored(&host, 1)), (0, 2));
    // idle: the rest of its full lane, never its ring
    table(&mut host)
        .reserve_together(&[(0, 0), (1, 0)])
        .expect("released");
    assert_eq!(SeatPool::spill_seat_on_word(&mut host, 0, 8), Ok(2));
    assert_eq!((stored(&host, 0), stored(&host, 1)), (0, 4));
}

/// **On a pool without the card's rule the spill word spills an idle seat's ring with it** (the review of 5720d14ef:
/// NVIDIA's ring pools spilled an idle seat's rings on the word before, and a shared change takes no behaviour away from
/// them): the seat of the test above on a table that does not promise from the card gives its ring's blocks and its
/// full lane's while idle; promised, its live ring is skipped and its full lane gives.
///
/// **Mutation caught:** the ring left out of the word on every pool of several lanes (the idle ring keeps its blocks).
#[test]
fn lane_roads_the_spill_word_spills_an_idle_ring_off_the_cards_rule() {
    let keep = fresh([0, 0, 0, 0], None).constants.keep_tail_blocks();
    let mut host = two_lanes(
        fresh([keep + 4, keep + 4, 0, 0], Some(SpillRoad::Compute)),
        [Some(64), None],
        &[],
    );
    host.pool.extents = Some(KvExtents {
        extent_blocks: 4,
        slack_blocks: 0,
        extents: 4,
        pool_blocks: 16,
        backed: 4,
        host_extents: 4,
    });
    table(&mut host).hold_ring_on_card(0).expect("a ring");
    table(&mut host).hold_ring_on_card(2).expect("a ring");
    // promised: the live ring is skipped, the full lane gives
    table(&mut host)
        .reserve_together(&[(0, 64), (1, 256)])
        .expect("promised");
    assert_eq!(SeatPool::spill_seat_on_word(&mut host, 0, 2), Ok(2));
    assert_eq!((stored(&host, 0), stored(&host, 1)), (0, 2));
    // idle: the ring gives too
    table(&mut host)
        .reserve_together(&[(0, 0), (1, 0)])
        .expect("released");
    assert_eq!(SeatPool::spill_seat_on_word(&mut host, 0, 8), Ok(6));
    assert_eq!((stored(&host, 0), stored(&host, 1)), (4, 4));
}

/// **A move holds a seat, every lane of it, on every road that reads a table region** (the review of 99fcb9fe8): with
/// seat 1 (regions 2 and 3) held by a move, the watermark spills only seat 0's lanes, a spill of seat 1's lane planned
/// before the move commits nothing, and a write into that lane waits for the move.
///
/// **Mutation caught:** a road asking `holds_seat` with a region (region 1 kept and regions 2 and 3 moved), on the
/// watermark, the job's commit or the write.
#[test]
fn lane_roads_a_move_holds_every_lane_of_its_seat() {
    // the watermark: four idle regions, 15 of 16 card blocks held
    let mut host = two_lanes(
        fresh([4, 4, 4, 3], Some(SpillRoad::CopyQueueJobs)),
        [None, None],
        &[],
    );
    host.holds.insert(1);
    // seat 0's lanes mapped last: the held seat's lanes are the least recently used
    host.pool.kv_use.stamp(0);
    host.pool.kv_use.stamp(1);
    SeatPool::spill_ahead(&mut host).expect("spilled");
    land(&mut host);
    SeatPool::advance_spill_jobs(&mut host).expect("committed");
    assert_eq!(
        stored(&host, 2) + stored(&host, 3),
        0,
        "a lane of the held seat"
    );
    assert!(stored(&host, 0) + stored(&host, 1) > 0, "seat 0's lanes");

    // a spill of lane 1 of seat 1 planned, then a move holds seat 1: the commit moves nothing
    let mut host = two_lanes(
        fresh([4, 4, 4, 4], Some(SpillRoad::CopyQueueJobs)),
        [None, None],
        &[],
    );
    {
        let (pool, mut device) = host.spill_parts();
        assert_eq!(
            pool.start_spill_job(&mut device, &[(3, 2)], 2, SpillCause::Step),
            Ok(2)
        );
    }
    host.holds.insert(1);
    land(&mut host);
    SeatPool::advance_spill_jobs(&mut host).expect("settled");
    assert_eq!(stored(&host, 3), 0, "committed under the move");

    // a write into lane 1 of seat 1 while a move holds the seat: the job's fill commits nothing under the move
    host.holds.clear();
    spill(&mut host, 3, 2, 2);
    host.holds.insert(1);
    assert_eq!(
        SeatPool::write_ready_before_step(&mut host, 1, 24),
        Ok(StepWrite::InFlight)
    );
    land(&mut host);
    SeatPool::advance_spill_jobs(&mut host).expect("settled");
    assert_eq!(stored(&host, 3), 2, "filled under the move");

    // and on a pool whose spills are not jobs the fill inside the word waits for the move, nothing copied
    let mut host = two_lanes(
        fresh([4, 4, 4, 4], Some(SpillRoad::CopyQueueJobs)),
        [None, None],
        &[],
    );
    spill(&mut host, 3, 2, 2);
    host.arenas.road = None;
    host.holds.insert(1);
    let copies = host.compute.copies.len();
    assert_eq!(
        SeatPool::write_ready_before_step(&mut host, 1, 24),
        Ok(StepWrite::InFlight)
    );
    assert_eq!(
        (host.compute.copies.len(), stored(&host, 3)),
        (copies, 2),
        "filled under the move"
    );
}

/// **A restore's room is the image's blocks, each lane from its head** (road 4 of ADR-0069's amendment of 2026-12-05,
/// the review of 52a604af0): the empty seat 0, a full lane and a ring of a 48-position window, is to take back an image
/// of 128 positions on a full card. Its full lane takes 8 blocks and its ring the 3 from the image's head
/// (`SeatLanes::image_room`, together `SeatLanes::image_blocks`): the idle seat 1 gives exactly those 11, not the 16 two
/// lanes from position zero would ask.
///
/// **Mutation caught:** the room asked over every lane from position zero (`card_room_for` of the seat at 0 to 128), or
/// a ring's room counted from block zero in `image_room`.
#[test]
fn lane_roads_a_restores_room_is_the_images_blocks_from_each_lanes_head() {
    let mut host = two_lanes(
        fresh([0, 0, 8, 8], Some(SpillRoad::Compute)),
        [None, Some(48)],
        &[],
    );
    host.pool.granted[0] = 128;
    host.pool.granted[1] = 48;
    assert_eq!(host.pool.table.free_blocks(), 0);
    let lanes = &host.pool.lanes;
    assert_eq!(lanes.image_room(0, 128), [(0, 128), (1, 48)]);
    assert_eq!(lanes.image_blocks(128), 11);
    SeatPool::card_room_for_image(&mut host, 0, 128).expect("room");
    assert_eq!(
        stored(&host, 2) + stored(&host, 3),
        11,
        "the idle seat gives the image's blocks"
    );
    assert_eq!(host.pool.table.free_blocks(), 11);
    // one lane: the seat from zero, its end on the block grid
    let one = SeatLanes::one(4, 16);
    assert_eq!(one.image_room(2, 100), [(2, 112)]);
}

/// **An import's room reads its seat as all its lanes**: seat 1 (regions 2 and 3) imports four blocks on a full card of
/// two seats of two lanes. Both of seat 1's regions are stamped as used and region 1 is not; the idle seat 0 gives its two
/// blocks below each lane's tail, and seat 1's own lanes, the least recently used before the import, give nothing.
///
/// **Mutation caught:** the import stamping region `seat` (region 1, a lane of seat 0), or its order leaving out region
/// `seat` alone (seat 1's lanes spilled as another seat's).
#[test]
fn lane_roads_an_imports_room_reads_its_seat_as_every_lane() {
    let mut host = two_lanes(
        fresh([4, 4, 4, 4], Some(SpillRoad::Compute)),
        [None, None],
        &[],
    );
    // seat 0's lanes mapped last: seat 1's are the least recently used before the import
    host.pool.kv_use.stamp(0);
    host.pool.kv_use.stamp(1);
    let before = host.pool.kv_use.last_mapped.clone();
    let room = SeatPool::prepare_import_room(&mut host, 1, 4, true).expect("room");
    let used = &host.pool.kv_use.last_mapped;
    assert_eq!(used[1], before[1], "region 1 is a lane of seat 0");
    assert!(
        used[2] > before[1] && used[3] > before[1],
        "both of seat 1's lanes are stamped"
    );
    assert_eq!(
        [0, 1, 2, 3].map(|region| stored(&host, region)),
        [2, 2, 0, 0]
    );
    assert_eq!(room, ImportRoom::Card(4));
}

/// **Every lane region of every seat counts its keep tail** (`SeatPool::keep_tails_against_the_card` read by seat; the
/// review of `e23185347`, High: NVIDIA's and AMD's Gemma 4 ring pools pass a seat and the seat count, and the regions
/// `0..S` were counted, so seat 1's lanes and the asker's second lane went uncounted and promises were granted whose keep
/// tails passed the card). Two seats of two lanes over a 16-block card, nothing mapped: seat 1 live with both lanes
/// promised eight blocks (the card's and the store's 32 between the four lanes) and seat 0 asking the same, four tails
/// of five blocks, 20 wanted against 16. Seat 1 then holds its eight blocks in each lane: its tails are on the card and the three blocks below each are the room, unless a move holds
/// seat 1, which holds both of its lanes.
///
/// **Mutation caught:** the asker or the bound read as regions (five wanted: seat 0's first lane alone).
#[test]
fn lane_roads_every_lane_of_every_seat_counts_its_keep_tail() {
    let mut host = two_lanes(
        fresh([0, 0, 0, 0], Some(SpillRoad::CopyQueueJobs)),
        [None, None],
        &[],
    );
    for region in 0..4 {
        table(&mut host).reserve(region, 128).expect("half a row");
    }
    host.pool.granted[2] = 128;
    host.pool.granted[3] = 128;
    assert_eq!(
        host.pool.keep_tails_against_the_card(Some(0), 5, 2, &host),
        (20, 16),
        "both lanes of both seats"
    );
    assert_eq!(
        host.pool.keep_tails_against_the_card(None, 5, 2, &host),
        (10, 16),
        "no asker: the live seat's two lanes"
    );
    for region in [2, 3] {
        table(&mut host)
            .map_through(region, 8 * 16)
            .expect("the lane's blocks");
    }
    assert_eq!(host.pool.table.free_blocks(), 0);
    assert_eq!(
        host.pool.keep_tails_against_the_card(Some(0), 5, 2, &host),
        (10, 6),
        "seat 1's tails on the card, three blocks below each spillable"
    );
    host.holds.insert(1);
    assert_eq!(
        host.pool.keep_tails_against_the_card(Some(0), 5, 2, &host),
        (10, 0),
        "a move holding seat 1 holds both of its lanes"
    );
}
