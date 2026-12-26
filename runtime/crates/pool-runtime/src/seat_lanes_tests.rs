// =============================================================================
// File: seat_lanes_tests.rs
// Description: Tests of a seat's lanes: a seat is seated at the widest offered prompt word its promise fits, else the floor, and keeps it; one lane is the table's own calls byte for byte on every registered shape of one kind; a seat is promised, mapped and released over all its lanes at once and counted once, a refusal at any lane changing no lane; a commit hands back every moved row and a stale mark drops nothing; a ring drops its head only at a commit, never past what the seat committed, and a fence, a no-effect BUSY, a discarded chained pass and a release with a mark pending leak nothing; no seat stands at a position whose window its ring dropped; a ring of a long decode stays within its bound.
// Example: cargo test -p tenta-pool-runtime seat_lanes
// =============================================================================

use super::{
    RequestBlocks, Rewound, RunKind, SeatLanes, promise_backed, ring_blocks,
    seat_at_the_widest_word, tiled_entries,
};
use crate::KvRows;
use tenta_cache::capacity::UNMAPPED;
use tenta_cache::{BlockTable, CacheGeometry, CapacityRefusal};

const LANE_BLOCK: usize = 16;

/// The lanes of the closed Gemma 4 shape `index` (0 E2B, 1 E4B, 2 the 12B, 3 the 31B).
fn gemma(index: usize, seats: usize, rows: usize) -> SeatLanes {
    let (shape, _) = tenta_execution_artifact::gemma4_text_shapes()
        .expect("the closed shapes")
        .remove(index);
    let lanes = KvRows::of(&shape).expect("rows").lanes();
    SeatLanes::of(&lanes, LANE_BLOCK, seats, rows).expect("lanes")
}

/// A pooled table of `blocks` blocks for `lanes`' regions, a region `positions` long.
fn table(lanes: &SeatLanes, positions: usize, blocks: usize) -> BlockTable {
    let geometry =
        CacheGeometry::new(positions, lanes.regions(), 8, LANE_BLOCK).expect("a geometry");
    BlockTable::pooled(geometry, blocks).expect("a pool")
}

/// **One lane is the table's own calls, byte for byte, on every registered shape of one kind** (condition of the
/// series): the same promises, mappings, cuts and releases through the seat's lanes and straight on the table leave
/// the same entries, the same free blocks and the same promises, and a seat is its region.
///
/// **Mutation caught:** a one-kind shape given a second lane or a ring, a seat mapped to another region, or a lane call
/// that moves a position (an origin read where there is none).
#[test]
fn one_lane_is_the_tables_own_calls_on_every_registered_shape() {
    let mut one_kind = 0;
    for (name, shape) in tenta_execution_artifact::registered_shapes().expect("the registry") {
        let lanes = KvRows::of(&shape).expect(name).lanes();
        if lanes.lanes().len() != 1 {
            assert!(name.starts_with("gemma4-"), "{name}");
            continue;
        }
        one_kind += 1;
        let mut seat_lanes = SeatLanes::of(&lanes, LANE_BLOCK, 3, 256).expect(name);
        assert_eq!((seat_lanes.lanes(), seat_lanes.regions()), (1, 3), "{name}");
        assert_eq!(seat_lanes, SeatLanes::one(3, LANE_BLOCK), "{name}");
        let mut through = table(&seat_lanes, 512, 40);
        let mut direct = table(&seat_lanes, 512, 40);
        for seat in 0..3 {
            assert_eq!(seat_lanes.region(seat, 0), seat);
        }
        seat_lanes.reserve(&mut through, 1, 300).expect(name);
        direct.reserve(1, 300).expect(name);
        let rows = seat_lanes.map_and_rows(&mut through, 1, 200).expect(name);
        let row = direct.map_and_row(1, 200).expect(name);
        assert_eq!(rows, vec![row], "{name}");
        seat_lanes.map_and_rows(&mut through, 2, 64).expect(name);
        direct.map_and_row(2, 64).expect(name);
        let mark = seat_lanes.mark(1, 190, 200);
        assert_eq!(
            seat_lanes.commit(&mut through, mark).expect(name),
            (Vec::new(), 0),
            "{name}"
        );
        let cut = direct.truncate_and_row(1, 100).expect(name);
        assert_eq!(
            seat_lanes.rewind(&mut through, 1, 100).expect(name),
            (Rewound::Kept, vec![cut.0], cut.1),
            "{name}"
        );
        direct.reserve(2, 0).expect(name);
        let released = direct.truncate_and_row(2, 0).expect(name);
        assert_eq!(
            seat_lanes.release(&mut through, 2).expect(name),
            (vec![released.0], released.1),
            "{name}"
        );
        assert_eq!(through.to_le_bytes(), direct.to_le_bytes(), "{name}");
        assert_eq!(through.free_blocks(), direct.free_blocks(), "{name}");
        for region in 0..3 {
            assert_eq!(
                through.promised(region).expect(name),
                direct.promised(region).expect(name),
                "{name}"
            );
        }
        assert_eq!(seat_lanes.held_end(&through, 1).expect(name), 7, "{name}");
    }
    assert!(one_kind > 10, "{one_kind} shapes of one kind");
}

/// **A seat is promised as one, and a refusal changes no lane**: on the 12B's 21 lanes a promise the pool cannot give
/// is refused by the lane that runs out, and every lane before it keeps the promise it had; a seat that holds a
/// promise counts once.
///
/// **Mutation caught:** a refused lane's earlier lanes left promised (half a seat), or a seat counted once a lane.
#[test]
fn a_seat_is_promised_as_one_and_a_refusal_changes_no_lane() {
    let lanes = gemma(2, 2, 256);
    assert_eq!(lanes.lanes(), 21);
    let ring = ring_blocks(1_024, 256, LANE_BLOCK);
    assert_eq!(ring, 81);
    // room for one seat's rings and its full lane at 4K, not for a second seat of 8K beside a first
    let mut table = table(&lanes, 8_192, 20 * ring + 300);
    let mut lanes = lanes;
    lanes.reserve(&mut table, 0, 512).expect("a short seat");
    let before: Vec<usize> = (0..lanes.regions())
        .map(|region| table.promised(region).expect("promised"))
        .collect();
    assert!(matches!(
        lanes.reserve(&mut table, 1, 8_192),
        Err(CapacityRefusal::PoolExhausted { .. })
    ));
    let after: Vec<usize> = (0..lanes.regions())
        .map(|region| table.promised(region).expect("promised"))
        .collect();
    assert_eq!(before, after, "no lane of either seat changed");
    assert_eq!(lanes.promised_seats(&table), 1);
    lanes
        .reserve(&mut table, 1, 256)
        .expect("a short second seat");
    assert_eq!(lanes.promised_seats(&table), 2);
    lanes.release(&mut table, 1).expect("released");
    // a windowed lane is promised its ring at most, a full lane its whole reach
    lanes
        .reserve(&mut table, 0, 4_096)
        .expect("a longer first seat");
    let full = lanes.region(
        0,
        (0..21)
            .find(|lane| lanes.window(*lane).is_none())
            .expect("a full lane"),
    );
    let windowed = lanes.region(
        0,
        (0..21)
            .find(|lane| lanes.window(*lane).is_some())
            .expect("a ring"),
    );
    assert_eq!(table.promised(full).expect("full"), 256);
    assert_eq!(table.promised(windowed).expect("ring"), ring);
}

/// The 12B's lanes for one seat over a table that holds one seat's 120K positions; the seat promised `reach`.
fn twelve_b_seat(reach: usize) -> (SeatLanes, BlockTable) {
    let lanes = gemma(2, 1, 256);
    let mut table = table(
        &lanes,
        131_072,
        20 * ring_blocks(1_024, 256, LANE_BLOCK) + 8_200,
    );
    lanes.reserve(&mut table, 0, reach).expect("promised");
    (lanes, table)
}

/// **A ring drops its head only at a commit, never past what the seat committed; a pass that commits nothing drops
/// nothing; a release with a mark pending gives back every block.** The 12B's seat writes a 2,048-position prompt in
/// 256-row chunks: at each chunk's commit the mark of the next pass (the oldest still to read the seat) is committed,
/// and the rings hold only the window that pass reads;
/// a fenced pass, a no-effect `BUSY` and a discarded chained pass leave the heads where the last commit put them; a
/// mark taken for a pass past the committed position is held to it; a release with a mark pending frees the pool whole.
///
/// **Mutation caught:** a mark that moves blocks, a head moved by a pass that never committed, a mark past the committed
/// position, or a release that leaves a marked block off the free list.
#[test]
fn a_ring_drops_its_head_only_at_a_commit_and_leaks_nothing() {
    let (mut lanes, mut table) = twelve_b_seat(4_096);
    let pool = table.free_blocks();
    let ring = (0..21)
        .find(|lane| lanes.window(*lane).is_some())
        .expect("a ring");
    let full = (0..21)
        .find(|lane| lanes.window(*lane).is_none())
        .expect("a full lane");
    let mut committed = 0;
    for chunk in 0..8 {
        let first = chunk * 256;
        lanes
            .map_and_rows(&mut table, 0, first + 256)
            .expect("mapped");
        committed = first + 256;
        // committed: the next pass begins where this one ended, and nothing else is in flight
        let mark = lanes.mark(0, committed, committed);
        lanes.commit(&mut table, mark).expect("committed");
    }
    // the next pass begins at 2,048: its walk reads from the tile of 1,025, block 64
    assert_eq!(lanes.origin(0, ring), 64);
    assert_eq!(lanes.origin(0, full), 0);
    assert_eq!(table.held(lanes.region(0, ring)).expect("held"), 128 - 64);
    assert_eq!(table.held(lanes.region(0, full)).expect("held"), 128);
    assert_eq!(lanes.held_end(&table, 0).expect("end"), 128);
    let rows = |table: &BlockTable| table.to_le_bytes();
    // a fenced pass, an ordinary BUSY that moved nothing and a discarded chained pass: their marks never commit
    for _ in 0..3 {
        let mark = lanes.mark(0, 2_048, committed);
        let before = rows(&table);
        drop(mark);
        assert_eq!(rows(&table), before);
        assert_eq!(lanes.origin(0, ring), 64);
    }
    // a mark for a pass past the committed position is held to the committed one
    let ahead = lanes.mark(0, 4_000, committed);
    lanes.commit(&mut table, ahead).expect("committed");
    assert_eq!(lanes.origin(0, ring), 64);
    // a release with a mark pending gives back every block of every lane
    let pending = lanes.mark(0, 2_048, committed);
    lanes.release(&mut table, 0).expect("released");
    assert_eq!(table.free_blocks(), pool);
    assert_eq!(lanes.origin(0, ring), 0);
    assert_eq!(lanes.promised_seats(&table), 0);
    drop(pending);
}

/// **Each ring says the head blocks it still drops under its seat's promise** (`BlockTable::note_ring_advance`, what a
/// ring block held beside a published prefix costs the card): the 12B's seat promised 4,096 positions says 256 blocks
/// before it writes anything; after a 2,048-position prompt whose commits dropped the ring's head to block 64, promised
/// again, it says 128 (the reach's 256 blocks past the 128 its row ends at), and a full lane says nothing.
///
/// **Mutation caught:** the advance read from the row alone, without its origin (256 - 64 = 192 at the second promise),
/// or not said at all.
#[test]
fn a_ring_says_the_head_blocks_it_still_drops() {
    let (mut lanes, mut table) = twelve_b_seat(4_096);
    let ring = (0..21)
        .find(|lane| lanes.window(*lane).is_some())
        .expect("a ring");
    let full = (0..21)
        .find(|lane| lanes.window(*lane).is_none())
        .expect("a full lane");
    assert_eq!(table.ring_advance(lanes.region(0, ring)), Some(256));
    assert_eq!(table.ring_advance(lanes.region(0, full)), None);
    for chunk in 0..8 {
        let first = chunk * 256;
        lanes
            .map_and_rows(&mut table, 0, first + 256)
            .expect("mapped");
        let committed = first + 256;
        let mark = lanes.mark(0, committed, committed);
        lanes.commit(&mut table, mark).expect("committed");
    }
    assert_eq!(lanes.origin(0, ring), 64);
    lanes.reserve(&mut table, 0, 4_096).expect("promised again");
    assert_eq!(table.ring_advance(lanes.region(0, ring)), Some(128));
}

/// **No seat stands at a position whose window its ring dropped** (decision 6): a cut inside the window the rings hold
/// keeps the seat; a cut below it releases the seat whole, every lane; a cut to the committed position (where a
/// speculative rejection lands) stands.
///
/// **Mutation caught:** a cut below a ring's head that keeps the seat (a step would read released entries), one that
/// releases only the rings, or one that drops its request's promise (the request then maps against no promise).
#[test]
fn no_seat_stands_where_its_ring_dropped_the_window() {
    let (mut lanes, mut table) = twelve_b_seat(4_096);
    let pool = table.free_blocks();
    for chunk in 0..8 {
        let first = chunk * 256;
        lanes
            .map_and_rows(&mut table, 0, first + 256)
            .expect("mapped");
        let committed = first + 256;
        // committed: the next pass begins where this one ended, and nothing else is in flight
        let mark = lanes.mark(0, committed, committed);
        lanes.commit(&mut table, mark).expect("committed");
    }
    // the committed position's window is held: a cut back to it (a speculative rejection's) stands
    assert!(lanes.stands_at(0, 2_048));
    assert_eq!(
        lanes.rewind(&mut table, 0, 2_048).expect("cut").0,
        Rewound::Kept
    );
    assert_eq!(lanes.held_end(&table, 0).expect("end"), 128);
    // a next turn that shares only 1,000 positions: its window starts below the rings' head; the request's promise
    // stays (the seat's request goes on from position zero against it)
    assert!(!lanes.stands_at(0, 1_000));
    // (the seat's request reached 4,096 positions: from heads at zero, a ring is promised its whole ring again and the
    // full lane the reach)
    let mut fresh = table.clone();
    let mut fresh_lanes = lanes.clone();
    fresh_lanes.release(&mut fresh, 0).expect("released");
    fresh_lanes
        .reserve(&mut fresh, 0, 4_096)
        .expect("promised from zero");
    let promised: Vec<usize> = (0..lanes.lanes())
        .map(|lane| fresh.promised(lanes.region(0, lane)).expect("promised"))
        .collect();
    assert!(promised.iter().all(|blocks| *blocks > 0));
    assert_eq!(
        lanes.rewind(&mut table, 0, 1_000).expect("released").0,
        Rewound::Released
    );
    assert_eq!(table.free_blocks(), pool);
    for (lane, owed) in promised.iter().enumerate() {
        assert_eq!(table.held(lanes.region(0, lane)).expect("held"), 0);
        assert_eq!(lanes.origin(0, lane), 0);
        assert_eq!(
            table.promised(lanes.region(0, lane)).expect("promised"),
            *owed,
            "a rewind keeps its request's promise"
        );
    }
    assert_eq!(lanes.promised_seats(&table), 1);
}

/// **A ring of a long decode stays within its bound** (decision 4): the 12B's seat decodes 3,000 positions past a
/// 1,024-position prompt, a mark before each row and a commit after, and no ring ever holds more than its bound while
/// the full lane holds every block; the pool cut for the rings and the full lane alone never runs short.
///
/// **Mutation caught:** a commit that does not put the ring's promise back (the ring runs out of room), or a head that
/// lags the window (a ring past its bound).
#[test]
fn a_rings_long_decode_stays_within_its_bound() {
    let lanes = gemma(2, 1, 256);
    let ring = ring_blocks(1_024, 256, LANE_BLOCK);
    let total: usize = 1_024 + 3_000;
    let mut table = table(&lanes, 8_192, 20 * ring + total.div_ceil(LANE_BLOCK));
    let mut lanes = lanes;
    lanes.reserve(&mut table, 0, total).expect("promised");
    let windowed = (0..21)
        .find(|lane| lanes.window(*lane).is_some())
        .expect("a ring");
    let mut committed = 0;
    let mut step = |first: usize, rows: usize, committed: &mut usize| {
        lanes
            .map_and_rows(&mut table, 0, first + rows)
            .expect("mapped");
        // a pass in flight holds at most its bound
        let held = table.held(lanes.region(0, windowed)).expect("held");
        assert!(
            held <= ring,
            "{held} blocks past the bound {ring} at {first}"
        );
        *committed = first + rows;
        let mark = lanes.mark(0, *committed, *committed);
        lanes.commit(&mut table, mark).expect("committed");
    };
    for chunk in 0..4 {
        step(chunk * 256, 256, &mut committed);
    }
    for position in 1_024..total {
        step(position, 1, &mut committed);
    }
    assert_eq!(
        lanes.held_end(&table, 0).expect("end"),
        total.div_ceil(LANE_BLOCK)
    );
}

/// **A refusal at a later lane changes no lane, and a refused promise puts back a nonzero one**: on the 12B's 21 lanes a
/// map that runs out at lane 3 cuts lanes 0 to 2 back (rows, tails, holders, high-water mark; the free list the same
/// blocks), so the next map takes what a table that never saw it takes; a seat promised 512 positions and refused 8K
/// keeps its 512 on every lane, the table equal to what it was.
///
/// **Mutation caught:** a refusal that leaves the earlier lanes mapped or the high-water mark raised, or a put-back
/// that restores a zero promise where the seat held one.
#[test]
fn a_refusal_at_a_later_lane_changes_no_lane() {
    let lanes = gemma(2, 1, 256);
    let mut table = table(&lanes, 8_192, 30);
    lanes
        .map_and_rows(&mut table, 0, 16)
        .expect("a block a lane"); // 21 of 30
    let before = table.clone();
    assert!(matches!(
        lanes.map_and_rows(&mut table, 0, 64),
        Err(CapacityRefusal::PoolExhausted { .. })
    ));
    assert_eq!(table.to_le_bytes(), before.to_le_bytes());
    for region in 0..lanes.regions() {
        assert_eq!(table.held(region), before.held(region));
        assert_eq!(
            table.frozen_positions(region),
            before.frozen_positions(region)
        );
    }
    assert_eq!(table.free_blocks(), before.free_blocks());
    assert_eq!(table.high_water(), before.high_water());
    let mut never = before;
    let lane = lanes.region(0, 5);
    assert_eq!(
        table
            .map_and_row(lane, 64)
            .expect("three blocks of the nine free"),
        never
            .map_and_row(lane, 64)
            .expect("three blocks of the nine free"),
        "the same blocks taken"
    );
    assert_eq!(table.to_le_bytes(), never.to_le_bytes());

    let lanes = gemma(2, 1, 256);
    let mut table = table_of(&lanes);
    lanes.reserve(&mut table, 0, 512).expect("a short seat");
    let before = table.clone();
    assert!(matches!(
        lanes.reserve(&mut table, 0, 8_192),
        Err(CapacityRefusal::PoolExhausted { .. })
    ));
    assert_eq!(table, before, "every lane keeps its 512 positions");
    assert!(table.promised(0).expect("promised") != 0);
}

/// A table of the 12B's lanes with room for one seat's rings and 300 full-lane blocks.
fn table_of(lanes: &SeatLanes) -> BlockTable {
    table(lanes, 8_192, 20 * ring_blocks(1_024, 256, LANE_BLOCK) + 300)
}

/// **A commit hands back every row it moved** (the review's High): the 12B's seat decodes past its window, and at a
/// commit whose head drops the next map maps no new block (it answers no row) while the commit answers each moved
/// ring's row, the table's own; read at the new origin, that row names the block the old row named at the old origin
/// for every position the next pass reads.
///
/// **Mutation caught:** a commit that answers a count alone (the card keeps the old row while the origin moved), or a
/// row read at the old origin.
#[test]
fn a_commit_hands_back_every_row_it_moved() {
    let (mut lanes, mut table) = twelve_b_seat(4_096);
    let ring = (0..21)
        .find(|lane| lanes.window(*lane).is_some())
        .expect("a ring");
    let region = lanes.region(0, ring);
    let entries = |table: &BlockTable| -> Vec<u32> {
        table
            .row_le_bytes(region)
            .expect("a row")
            .chunks(4)
            .map(|word| u32::from_le_bytes(word.try_into().expect("a word")))
            .collect()
    };
    lanes.map_and_rows(&mut table, 0, 1_024).expect("a prompt");
    let mut moved = 0;
    for position in 1_024..1_200 {
        lanes
            .map_and_rows(&mut table, 0, position + 1)
            .expect("a row");
        let (old_origin, old) = (lanes.origin(0, ring), entries(&table));
        let mark = lanes.mark(0, position + 1, position + 1);
        let (rows, _) = lanes.commit(&mut table, mark).expect("committed");
        let origin = lanes.origin(0, ring);
        if origin == old_origin {
            assert!(rows.is_empty(), "no head moved at {position}");
            continue;
        }
        moved += 1;
        let sent = rows
            .iter()
            .find(|row| row.region() == region)
            .expect("the ring's row");
        // the row from its start through its old end (the head dropped, the row moved down): every entry past is
        // `UNMAPPED` on the card already
        let bytes = sent.to_send().expect("the ring's moved row");
        assert_eq!(
            bytes,
            &table.row_le_bytes(region).expect("a row")[..bytes.len()]
        );
        assert!(bytes.len() >= 4 * (old.iter().filter(|entry| **entry != UNMAPPED).count()));
        let new = entries(&table);
        // every block the next pass reads, at its new entry
        for block in origin..=(position + 1) / LANE_BLOCK {
            assert_eq!(
                new[block - origin],
                old[block - old_origin],
                "block {block}"
            );
        }
        // the next row maps inside a held block: no row of its own to send, so the commit's is the only word
        if (position + 2).div_ceil(LANE_BLOCK) == (position + 1).div_ceil(LANE_BLOCK) {
            let next = lanes
                .map_and_rows(&mut table, 0, position + 2)
                .expect("a row");
            assert!(next.iter().all(|row| row.to_send().is_none()));
        }
    }
    assert!(moved > 5, "{moved} heads moved");
}

/// **A mark taken before a release drops nothing of the next request** (the review's Medium): the seat is released and
/// seated again; the earlier request's mark is refused by name and the new request's rows stay whole.
///
/// **Mutation caught:** a stale mark committed over the new request (its blocks dropped).
#[test]
fn a_stale_mark_drops_nothing_of_the_next_request() {
    let (mut lanes, mut table) = twelve_b_seat(4_096);
    lanes.map_and_rows(&mut table, 0, 2_048).expect("a prompt");
    let stale = lanes.mark(0, 2_048, 2_048);
    lanes.release(&mut table, 0).expect("released");
    lanes
        .reserve(&mut table, 0, 4_096)
        .expect("the next request");
    lanes
        .map_and_rows(&mut table, 0, 2_048)
        .expect("its prompt");
    let before = table.clone();
    assert_eq!(
        lanes.commit(&mut table, stale),
        Err(CapacityRefusal::StaleMark { seat: 0 })
    );
    assert_eq!(table, before);
    let fresh = lanes.mark(0, 2_048, 2_048);
    assert!(
        !lanes
            .commit(&mut table, fresh)
            .expect("committed")
            .0
            .is_empty()
    );
}

/// **A cut below a pending mark's head makes the mark stale** (the review's Medium on a kept rewind): a mark taken for a
/// pass at 2,048 names the tile of 1,025; a cut to 1,600 that the seat still stands at reads from the tile of 577, so the
/// mark's commit is refused by name and the rings keep the window the cut seat reads. A cut at or past what the mark
/// names keeps it.
///
/// **Mutation caught:** a kept rewind that leaves the mark live (its commit then drops blocks the cut seat reads).
#[test]
fn a_cut_below_a_pending_marks_head_makes_it_stale() {
    let (mut lanes, mut table) = twelve_b_seat(4_096);
    let ring = (0..21)
        .find(|lane| lanes.window(*lane).is_some())
        .expect("a ring");
    lanes.map_and_rows(&mut table, 0, 2_048).expect("a prompt");
    let kept = lanes.mark(0, 2_048, 2_048);
    assert_eq!(
        lanes.rewind(&mut table, 0, 2_048).expect("cut").0,
        Rewound::Kept
    );
    assert!(
        lanes.commit(&mut table, kept).is_ok(),
        "a cut at the mark keeps it"
    );
    assert_eq!(lanes.origin(0, ring), 64);
    let (mut lanes, mut table) = twelve_b_seat(4_096);
    lanes.map_and_rows(&mut table, 0, 2_048).expect("a prompt");
    let pending = lanes.mark(0, 2_048, 2_048);
    assert_eq!(
        lanes.rewind(&mut table, 0, 1_600).expect("cut").0,
        Rewound::Kept
    );
    let before = table.clone();
    assert_eq!(
        lanes.commit(&mut table, pending),
        Err(CapacityRefusal::StaleMark { seat: 0 })
    );
    assert_eq!(table, before);
    assert_eq!(lanes.origin(0, ring), 0);
    assert!(lanes.stands_at(0, 1_600));
}

/// **A new generation forgets the marked heads** (the review's Low): after a release, the earlier request's mark at
/// 2,048 names no head of the next request, so a cut of the next request to 1,600 at its own mark's tile keeps that
/// mark live.
///
/// **Mutation caught:** a release that raises the generation but keeps the marked heads (every later cut below them
/// then makes the new request's own marks stale, and its rings stop dropping).
#[test]
fn a_new_generation_forgets_the_marked_heads() {
    let (mut lanes, mut table) = twelve_b_seat(4_096);
    lanes.map_and_rows(&mut table, 0, 2_048).expect("a prompt");
    let _old = lanes.mark(0, 2_048, 2_048);
    lanes.release(&mut table, 0).expect("released");
    assert!(lanes.marked.iter().all(|head| *head == 0));
    lanes
        .reserve(&mut table, 0, 4_096)
        .expect("the next request");
    lanes
        .map_and_rows(&mut table, 0, 2_048)
        .expect("its prompt");
    let own = lanes.mark(0, 1_600, 1_600);
    assert_eq!(
        lanes.rewind(&mut table, 0, 1_600).expect("cut").0,
        Rewound::Kept
    );
    assert!(
        lanes.commit(&mut table, own).is_ok(),
        "its own mark stays live"
    );
}

/// **A seat of several lanes on a pool backed on demand is promised at one backing of its whole lack** (the dense
/// engines' rule at a promise, `promise_backed`): the table names the seat's whole lack, every lane's, so one backing and
/// one more ask promise it (named by its first lane short alone, the 12B's first request with rings on was refused: 47
/// blocks wanted, 15 of room, 4,159 free, and a lane was backed an ask), and a backing that adds no block stops the asks.
///
/// **Mutation caught:** the lack named by the refused lane alone, the backing sized to the whole shortfall's room twice,
/// or the asks going on past a backing that grew nothing.
#[test]
fn a_seat_of_lanes_backed_on_demand_is_promised_at_one_backing() {
    let lanes = gemma(2, 2, 256);
    assert!(lanes.lanes() >= 2);
    let pool = 2_000;
    let fresh = || {
        let mut table = table(&lanes, 4_096, pool);
        table.limit_blocks(0).expect("an unbacked pool");
        (table, 0_usize)
    };
    let ask = |engine: &mut (BlockTable, usize)| -> Result<Option<(usize, usize)>, String> {
        match lanes.reserve(&mut engine.0, 1, 741) {
            Ok(()) => Ok(None),
            Err(CapacityRefusal::PoolExhausted { wanted, free }) => Ok(Some((wanted, free))),
            Err(other) => Err(other.to_string()),
        }
    };
    let back = |engine: &mut (BlockTable, usize), blocks: usize| -> Result<bool, String> {
        let before = engine.0.block_limit();
        let limit = (before + blocks).min(pool);
        engine
            .0
            .limit_blocks(limit)
            .map_err(|refusal| refusal.to_string())?;
        engine.1 += 1;
        Ok(limit > before)
    };
    let mut once = fresh();
    assert_eq!(promise_backed(&mut once, 1, ask, back), Ok(None));
    assert_eq!(once.1, 1, "one backing");
    assert_eq!(lanes.promised_seats(&once.0), 1);
    // a backing that grows nothing ends the asks: a pool at its whole size is asked once more and answers short
    let mut whole = fresh();
    whole.0.limit_blocks(pool).expect("the whole pool");
    let mut full = (whole.0, 0);
    // (the other seat promised the whole window takes the room the asking seat needs)
    let mut other = 4_096;
    while lanes.reserve(&mut full.0, 0, other).is_err() {
        other -= LANE_BLOCK;
    }
    let mut room = full.0.clone();
    assert!(
        lanes.reserve(&mut room, 1, 741).is_err(),
        "the pool left the asker room"
    );
    let answer = promise_backed(&mut full, 5, ask, back).expect("an answer");
    assert!(answer.is_some());
    assert_eq!(full.1, 1, "the asks stop at the backing that grew nothing");
}

/// **A seat of rings refused beside a cached prefix is promised once the prefix spills the lack it was answered**
/// (Gemma 4 31B on a 3090, 2026-12-09: a 2K after an 8K was short of its seventh ring by 7 blocks, the prefix spilled 7
/// and the eighth ring's 129 then had no room the spilled prefix could still give, so the request was refused as one that
/// never fits). The 31B's lanes on a table promising from the card, with a store and frozen spills: a seat's published
/// prefix outlives it, the next seat is refused, the prefix's blocks spill for exactly the lack answered, and the seat
/// is promised.
///
/// **Mutation caught:** the lack named by the refused lane alone (the second ask is refused), or the growth of a lane
/// promised from another room counted in it.
#[test]
fn a_seat_refused_beside_a_cached_prefix_is_promised_once_its_lack_spills() {
    let mut lanes = gemma(3, 2, 256);
    assert!(lanes.lanes() > 2);
    let mut table = table(&lanes, 4_096, 1_300);
    table.add_store(2_000).expect("a store");
    table.spill_frozen_blocks();
    table.promise_the_store_past_the_card();
    lanes.hold_rings(&mut table).expect("rings");
    lanes
        .reserve(&mut table, 0, 1_024)
        .expect("the first request");
    lanes
        .map_and_rows(&mut table, 0, 1_024)
        .expect("its blocks");
    let handle = lanes.share_lanes(&mut table, 0, 1_024).expect("a prefix");
    lanes
        .release(&mut table, 0)
        .expect("the first request ended");
    let (wanted, free) = match lanes.reserve(&mut table, 1, 2_048) {
        Err(CapacityRefusal::PoolExhausted { wanted, free }) => (wanted, free),
        other => panic!("the second request is short: {other:?}"),
    };
    let card = table.free_blocks();
    assert!(wanted - free <= handle.len(), "{wanted} {free}");
    let plan = table
        .plan_handle_spill(&handle, wanted - free)
        .expect("a plan");
    assert_eq!(plan.moves().len(), wanted - free);
    let (_, committed) = table.commit_spill(plan).expect("landed");
    assert_eq!(committed.len(), wanted - free);
    assert_eq!(
        table.free_blocks(),
        card + wanted - free,
        "the lack spilled"
    );
    assert_eq!(lanes.reserve(&mut table, 1, 2_048), Ok(()));
}

/// **Marks of passes that ran commit oldest first, a stale one dropping nothing and refusing nothing** (the review's
/// Medium on the engine: a chained pass's mark is taken at its submit and kept with it; a seat released while the pass
/// ran commits nothing of the next request's blocks, and the marks after it still commit). The engine's drop runs after
/// the pass's effect, so a stale mark there must be no error that loses the pass's answers.
///
/// **Mutation caught:** a stale mark answered as a refusal (the step's answers lost), a stale mark committed (the next
/// request's head dropped under it), or the marks after a stale one skipped.
#[test]
fn marks_commit_oldest_first_and_a_stale_one_drops_nothing() {
    let mut lanes = gemma(2, 2, 256);
    let mut table = table(
        &lanes,
        131_072,
        40 * ring_blocks(1_024, 256, LANE_BLOCK) + 16_400,
    );
    let origins = |lanes: &SeatLanes| -> Vec<usize> {
        (0..lanes.lanes())
            .map(|lane| lanes.origin(0, lane))
            .collect()
    };
    for seat in 0..2 {
        lanes.reserve(&mut table, seat, 4_096).expect("promised");
        lanes
            .map_and_rows(&mut table, seat, 2_048)
            .expect("a prompt");
    }
    let stale = lanes.mark(0, 2_048, 2_048);
    let live = lanes.mark(1, 2_048, 2_048);
    lanes
        .release(&mut table, 0)
        .expect("released while the pass ran");
    lanes
        .reserve(&mut table, 0, 4_096)
        .expect("the next request");
    lanes
        .map_and_rows(&mut table, 0, 2_048)
        .expect("its prompt");
    let mut alone = table.clone();
    let mut alone_lanes = lanes.clone();
    let seat_one = alone_lanes.mark(1, 2_048, 2_048);
    let want = alone_lanes
        .commit(&mut alone, seat_one)
        .expect("seat 1 alone");
    assert!(!want.0.is_empty());
    let next_request = origins(&lanes);
    assert_eq!(
        lanes.commit_marks(&mut table, [stale, live]),
        Ok(want),
        "the stale mark drops nothing and the live one commits"
    );
    assert_eq!(origins(&lanes), next_request);
    assert_eq!(table, alone);
}

/// **A reused seat promised before its cut to zero is promised its reach from zero** (the 32-client probe of
/// 2026-12-05): the host promises a new 2,310-position request on a seat whose rings had dropped 1,264 positions, so
/// each ring is promised from its old head; the cut to zero releases the seat and promises the request again from heads
/// at zero, its whole ring and the full lane its reach. A ring kept at its old promise refused the request's next prompt
/// piece for room it was owed.
///
/// **Mutation caught:** the release keeping each lane's old promise, or clearing it.
#[test]
fn a_reused_seat_cut_to_zero_is_promised_its_reach_from_zero() {
    let (mut lanes, mut table) = twelve_b_seat(4_096);
    // the request before: a 2,053-token prompt in pieces of 256 and 256 decoded rows, its rings dropping as it went
    for piece in 0..9 {
        let end = ((piece + 1) * 256).min(2_053);
        lanes.map_and_rows(&mut table, 0, end).expect("mapped");
        let mark = lanes.mark(0, end, end);
        lanes.commit(&mut table, mark).expect("committed");
    }
    for row in 2_053..2_309 {
        lanes.map_and_rows(&mut table, 0, row + 1).expect("mapped");
        let mark = lanes.mark(0, row, row + 1);
        lanes.commit(&mut table, mark).expect("committed");
    }
    let ring = (0..lanes.lanes())
        .find(|lane| lanes.window(*lane).is_some())
        .expect("a ring");
    assert!(lanes.origin(0, ring) > 0);
    // the next request's promise, asked before the seat is cut
    lanes
        .reserve(&mut table, 0, 2_310)
        .expect("the next request");
    let short = table.promised(lanes.region(0, ring)).expect("promised");
    let mut want = table.clone();
    let mut want_lanes = lanes.clone();
    want_lanes.release(&mut want, 0).expect("released");
    want_lanes
        .reserve(&mut want, 0, 2_310)
        .expect("promised from zero");
    let owed = want.promised(lanes.region(0, ring)).expect("owed");
    assert!(short < owed, "{short} {owed}");
    assert_eq!(
        lanes.rewind(&mut table, 0, 0).expect("cut").0,
        Rewound::Released
    );
    assert_eq!(table.promised(lanes.region(0, ring)), Ok(owed));
    assert_eq!(table, want);
}

/// **A cut to zero whose promise from zero the pool cannot give now still cuts, keeping each lane's promise** (the review
/// of the 32-client fix: a truncate's refusal is the request's error at a seat's reuse, never the host's wait): the
/// seat's old request dropped its rings, its next request was promised from the old heads, and another seat took every
/// block left. The rewind releases the seat's blocks and heads, answers every lane's row to send, and keeps each lane's
/// promise as it stood; the reach from zero the pool cannot give is asked again by the steps (the ordinary `BUSY` while
/// the pool drains). Once the other seat's request is over, the request's next promise is its reach from zero.
///
/// **Mutation caught:** a cut that refuses for room (the request's error), or one that clears the promise (a seated
/// request mapping against room no promise holds).
#[test]
fn a_cut_to_zero_the_pool_cannot_promise_keeps_each_lanes_promise() {
    let mut lanes = gemma(2, 2, 256);
    let mut table = table(
        &lanes,
        131_072,
        20 * ring_blocks(1_024, 256, LANE_BLOCK) + 8_200,
    );
    lanes.reserve(&mut table, 0, 4_096).expect("promised");
    for piece in 0..9 {
        let end = ((piece + 1) * 256).min(2_053);
        lanes.map_and_rows(&mut table, 0, end).expect("mapped");
        let mark = lanes.mark(0, end, end);
        lanes.commit(&mut table, mark).expect("committed");
    }
    for row in 2_053..2_309 {
        lanes.map_and_rows(&mut table, 0, row + 1).expect("mapped");
        let mark = lanes.mark(0, row, row + 1);
        lanes.commit(&mut table, mark).expect("committed");
    }
    lanes
        .reserve(&mut table, 0, 2_310)
        .expect("the next request");
    // the other seat takes the most the pool still promises
    let (mut low, mut high) = (0_usize, 131_072_usize);
    while low < high {
        let ask = (low + high).div_ceil(2);
        let mut trial = table.clone();
        if lanes.reserve(&mut trial, 1, ask).is_ok() {
            low = ask;
        } else {
            high = ask - 1;
        }
    }
    lanes.reserve(&mut table, 1, low).expect("the other seat");
    let promised = |lanes: &SeatLanes, table: &BlockTable| -> Vec<usize> {
        (0..lanes.lanes())
            .map(|lane| table.promised(lanes.region(0, lane)).expect("promised"))
            .collect()
    };
    let before = promised(&lanes, &table);
    let held: usize = (0..lanes.lanes())
        .map(|lane| table.held(lanes.region(0, lane)).expect("held"))
        .sum();
    let (rewound, rows, returned) = lanes.rewind(&mut table, 0, 0).expect("cut, never refused");
    assert_eq!(rewound, Rewound::Released);
    assert_eq!(rows.len(), lanes.lanes());
    assert_eq!(returned, held);
    assert_eq!(promised(&lanes, &table), before, "each lane's promise kept");
    assert!((0..lanes.lanes()).all(|lane| lanes.origin(0, lane) == 0));
    // a ring mapped past its kept promise on a pool the other seat holds whole is refused, with nothing mapped
    let ring = (0..lanes.lanes())
        .find(|lane| lanes.window(*lane).is_some())
        .expect("a ring");
    let past = (before[ring] + 4) * LANE_BLOCK;
    let (lanes_before, table_before) = (lanes.clone(), table.clone());
    assert!(matches!(
        lanes.map_and_rows(&mut table, 0, past),
        Err(CapacityRefusal::PoolExhausted { .. })
    ));
    assert_eq!((&lanes, &table), (&lanes_before, &table_before));
    // the other request over, the ring maps past its kept promise into the free room
    let mut freed = table.clone();
    let mut freed_lanes = lanes.clone();
    freed_lanes.release(&mut freed, 1).expect("released");
    freed_lanes
        .map_and_rows(&mut freed, 0, past)
        .expect("mapped into free room");
    assert!(freed.held(lanes.region(0, ring)).expect("held") > before[ring]);
    // and the request's next promise (the host's top-up) is its reach from zero
    lanes
        .release(&mut table, 1)
        .expect("the other request over");
    lanes
        .reserve(&mut table, 0, 2_310)
        .expect("promised from zero");
    assert!(promised(&lanes, &table)[ring] > before[ring]);
}

/// **An image of a seat holds each lane from its head, and a seat restored from it stands at its end** (ADR-0013
/// amendment of 2026-12-05, ring images): the 12B's seat written to 2,048 positions in 256-row chunks gives the full
/// lanes' blocks of `[0, 2,048)` and each ring's from the tile of 1,025 (block 64, past its origin 48: the last pass
/// not yet committed), lane by lane; claimed into an empty
/// seat, every ring's origin is its head, the seat stands at 2,048 and holds that many blocks; a ring that dropped past
/// the image's head refuses it, and a seat holding a block refuses a claim, each with nothing moved. One lane is the
/// region's own blocks from zero.
///
/// **Mutation caught:** a ring's image taken from its origin instead of its head (blocks below the window travel), a
/// claimed ring left at origin zero (its row would name the window at the wrong entries), lanes walked out of order, a
/// read that maps, or a refused claim that leaves a head.
#[test]
fn an_image_holds_each_lane_from_its_head_and_restores_standing_at_its_end() {
    let mut lanes = gemma(2, 2, 256);
    let mut pool = table(&lanes, 131_072, 6_000);
    lanes.reserve(&mut pool, 0, 4_096).expect("promised");
    lanes.reserve(&mut pool, 1, 4_096).expect("promised");
    // the last chunk's pass not yet committed: the rings hold blocks below the image's head (origin 48, head 64)
    for chunk in 0..8 {
        let end = (chunk + 1) * 256;
        lanes.map_and_rows(&mut pool, 0, end).expect("mapped");
        if chunk < 7 {
            let mark = lanes.mark(0, end, end);
            lanes.commit(&mut pool, mark).expect("committed");
        }
    }
    let heads = lanes.image_heads(2_048);
    let ring = (0..lanes.lanes())
        .find(|lane| lanes.window(*lane).is_some())
        .expect("a ring");
    assert_eq!(heads[ring], 64);
    assert_eq!(lanes.origin(0, ring), 48);
    let expected: usize = heads.iter().map(|head| 128 - head).sum();
    assert_eq!(lanes.image_blocks(2_048), expected);
    // the read: lane by lane, each from its head, nothing mapped
    let before = pool.to_le_bytes();
    let (rows, runs) = lanes.image_runs(&mut pool, 0, 2_048, false).expect("read");
    assert!(rows.is_empty());
    assert_eq!(pool.to_le_bytes(), before);
    let flat: Vec<u32> = runs
        .iter()
        .flat_map(|(first, count)| (*first..*first + *count as u32).collect::<Vec<_>>())
        .collect();
    let mut lane_order = Vec::new();
    for (lane, head) in heads.iter().enumerate() {
        let region = lanes.region(0, lane);
        let origin = lanes.origin(0, lane);
        for block in *head..128 {
            lane_order.push(
                pool.mapped(region, block - origin)
                    .expect("in the row")
                    .expect("mapped"),
            );
        }
    }
    assert_eq!(flat, lane_order);
    // the claim: every ring's origin is its head, the seat stands at the image's end
    let (rows, claimed) = lanes
        .image_runs(&mut pool, 1, 2_048, true)
        .expect("claimed");
    assert_eq!(rows.len(), lanes.lanes());
    assert_eq!(
        claimed.iter().map(|(_, count)| count).sum::<usize>(),
        expected
    );
    for (lane, head) in heads.iter().enumerate() {
        assert_eq!(lanes.origin(1, lane), *head);
    }
    assert!(lanes.stands_at(1, 2_048));
    assert_eq!(lanes.held_end(&pool, 1).expect("end"), 128);
    // a seat holding a block refuses a claim, with nothing moved
    let before = pool.to_le_bytes();
    assert!(matches!(
        lanes.image_runs(&mut pool, 1, 2_048, true),
        Err(CapacityRefusal::RegionHoldsBlocks { .. })
    ));
    assert_eq!(pool.to_le_bytes(), before);
    // a ring that dropped past the image's head refuses the image of that range
    for chunk in 8..12 {
        let end = (chunk + 1) * 256;
        lanes.map_and_rows(&mut pool, 0, end).expect("mapped");
        let mark = lanes.mark(0, end, end);
        lanes.commit(&mut pool, mark).expect("committed");
    }
    assert!(matches!(
        lanes.image_runs(&mut pool, 0, 2_048, false),
        Err(CapacityRefusal::WindowDropped { head: 64, .. })
    ));
    // a claim the pool cannot place maps nothing and leaves no head
    let mut small = gemma(2, 1, 256);
    let mut short = table(&small, 131_072, 100);
    let before = short.to_le_bytes();
    assert!(small.image_runs(&mut short, 0, 2_048, true).is_err());
    assert_eq!(short.to_le_bytes(), before);
    assert!((0..small.lanes()).all(|lane| small.origin(0, lane) == 0));
    // one lane: the region's own blocks from zero
    let mut one = SeatLanes::one(1, LANE_BLOCK);
    let mut plain = table(&one, 4_096, 64);
    assert_eq!(one.image_heads(1_000), vec![0]);
    assert_eq!(one.image_blocks(1_000), 63);
    plain.map_and_row(0, 1_000).expect("mapped");
    let (_, read) = one.image_runs(&mut plain, 0, 1_000, false).expect("read");
    let (_, direct) = plain.claim_runs(0, 0..63, false).expect("runs");
    assert_eq!(read, direct);
}

/// **A handle over a ring seat holds each lane from its head, and a seat attached from it stands at its end with every
/// block frozen** (ADR-0069 amendment of 2026-12-05, decision 7; ABI 73): the 12B's seat at 2,048 positions (its last
/// pass not committed, so a ring's origin 48 lies below its head 64) shares the blocks an image of the range holds, in
/// lane order, each held twice; the seat may write nothing below 2,048. Adopted into an empty seat, every ring's origin
/// is its head, the seat stands at 2,048, its lanes name the handle's blocks and its frozen end is 2,048. A seat holding
/// a block and a list of the wrong count refuse it, and a ring that dropped past the handle's head refuses a share, each
/// with nothing changed.
///
/// **Mutation caught:** a ring shared from its origin (blocks below the window held), or an adopted ring left at origin
/// zero (its row names the window at the wrong entries).
#[test]
fn a_handle_holds_each_lane_from_its_head_and_an_attached_seat_stands_at_its_end() {
    let mut lanes = gemma(2, 2, 256);
    let mut pool = table(&lanes, 131_072, 6_000);
    lanes.reserve(&mut pool, 0, 4_096).expect("promised");
    lanes.reserve(&mut pool, 1, 4_096).expect("promised");
    for chunk in 0..8 {
        let end = (chunk + 1) * 256;
        lanes.map_and_rows(&mut pool, 0, end).expect("mapped");
        if chunk < 7 {
            let mark = lanes.mark(0, end, end);
            lanes.commit(&mut pool, mark).expect("committed");
        }
    }
    let heads = lanes.image_heads(2_048);
    let ring = (0..lanes.lanes())
        .find(|lane| lanes.window(*lane).is_some())
        .expect("a ring");
    assert_eq!((heads[ring], lanes.origin(0, ring)), (64, 48));
    let (_, runs) = lanes.image_runs(&mut pool, 0, 2_048, false).expect("read");
    let image: Vec<u32> = runs
        .iter()
        .flat_map(|(first, count)| (*first..*first + *count as u32).collect::<Vec<_>>())
        .collect();
    let handle = lanes.share_lanes(&mut pool, 0, 2_048).expect("shared");
    assert_eq!(
        handle, image,
        "the handle holds what an image of its range holds"
    );
    assert_eq!(handle.len(), lanes.image_blocks(2_048));
    assert!(handle.iter().all(|block| pool.holders(*block) == 2));
    assert_eq!(lanes.frozen_end(&pool, 0).expect("frozen"), 2_048);
    // attached: every ring's origin is its head, the seat stands at the handle's end, frozen through it
    let rows = lanes
        .adopt_lanes(&mut pool, 1, 2_048, &handle)
        .expect("adopted");
    assert_eq!(rows.len(), lanes.lanes());
    for (lane, head) in heads.iter().enumerate() {
        assert_eq!(lanes.origin(1, lane), *head);
    }
    assert!(lanes.stands_at(1, 2_048));
    assert_eq!(lanes.held_end(&pool, 1).expect("end"), 128);
    assert_eq!(lanes.frozen_end(&pool, 1).expect("frozen"), 2_048);
    let mut attached = Vec::new();
    for (lane, head) in heads.iter().enumerate() {
        for block in 0..128 - head {
            attached.push(
                pool.mapped(lanes.region(1, lane), block)
                    .expect("in the row")
                    .expect("mapped"),
            );
        }
    }
    assert_eq!(attached, handle);
    assert!(handle.iter().all(|block| pool.holders(*block) == 3));
    // a seat holding a block, and a list of another count, refuse it with nothing changed
    let before = pool.to_le_bytes();
    assert!(matches!(
        lanes.adopt_lanes(&mut pool, 1, 2_048, &handle),
        Err(CapacityRefusal::RegionHoldsBlocks { .. })
    ));
    assert_eq!(pool.to_le_bytes(), before);
    let mut fresh = gemma(2, 2, 256);
    let mut other = table(&fresh, 131_072, 6_000);
    let before = other.to_le_bytes();
    assert!(matches!(
        fresh.adopt_lanes(&mut other, 0, 2_048, &handle[1..]),
        Err(CapacityRefusal::PositionOutsideCache { .. })
    ));
    assert_eq!(other.to_le_bytes(), before);
    assert!((0..fresh.lanes()).all(|lane| fresh.origin(0, lane) == 0));
    // a ring that dropped past the handle's head refuses a share of that range, holding no reference
    for chunk in 8..12 {
        let end = (chunk + 1) * 256;
        lanes.map_and_rows(&mut pool, 0, end).expect("mapped");
        let mark = lanes.mark(0, end, end);
        lanes.commit(&mut pool, mark).expect("committed");
    }
    let before = pool.to_le_bytes();
    assert!(matches!(
        lanes.share_lanes(&mut pool, 0, 2_048),
        Err(CapacityRefusal::WindowDropped { head: 64, .. })
    ));
    assert_eq!(pool.to_le_bytes(), before);
}

/// **A later lane's refused share gives the earlier lanes' references back** (ABI 73): a seat whose last lane was cut
/// short of the handle's end refuses a share of that range, and every block of its earlier lanes is held by the seat
/// alone again.
///
/// **Mutation caught:** the earlier lanes' references kept on the refusal (`unshare` dropped).
#[test]
fn a_later_lanes_refused_share_gives_the_earlier_references_back() {
    let mut lanes = gemma(2, 1, 256);
    let mut pool = table(&lanes, 131_072, 6_000);
    lanes.reserve(&mut pool, 0, 4_096).expect("promised");
    for chunk in 0..4 {
        let end = (chunk + 1) * 256;
        lanes.map_and_rows(&mut pool, 0, end).expect("mapped");
        let mark = lanes.mark(0, end, end);
        lanes.commit(&mut pool, mark).expect("committed");
    }
    let last = lanes.lanes() - 1;
    assert!(last > 0, "a pool of several lanes");
    let region = lanes.region(0, last);
    let origin = lanes.origin(0, last);
    let blocks = 1_024 / LANE_BLOCK;
    let _gone = pool
        .truncate(region, (blocks - origin - 1) * LANE_BLOCK)
        .expect("the last lane cut one block short");
    let mut earlier = Vec::new();
    for lane in 0..last {
        let held = pool.held(lanes.region(0, lane)).expect("held");
        for block in 0..held {
            earlier.push(
                pool.mapped(lanes.region(0, lane), block)
                    .expect("in the row")
                    .expect("mapped"),
            );
        }
    }
    assert!(earlier.iter().all(|block| pool.holders(*block) == 1));
    assert!(matches!(
        lanes.share_lanes(&mut pool, 0, 1_024),
        Err(CapacityRefusal::FrozenBlock { .. })
    ));
    assert!(
        earlier.iter().all(|block| pool.holders(*block) == 1),
        "a refused share kept a reference"
    );
}

/// **A seat's last-held blocks are every lane's, its own** (the review of e6e935721): seat 1 of the 12B pool holds its
/// lanes' blocks alone and answers their sum, not seat 0's lane 1 or one lane; a handle over its window leaves the seat
/// the last holder of the rings' blocks below the heads alone.
///
/// **Mutation caught:** a seat read as its index's region (seat 1 answers seat 0's lane 1), or one lane counted.
#[test]
fn a_seats_last_held_blocks_are_every_lanes_own() {
    let lanes = gemma(2, 2, 256);
    let mut pool = table(&lanes, 131_072, 6_000);
    lanes.reserve(&mut pool, 0, 512).expect("promised");
    lanes.reserve(&mut pool, 1, 2_048).expect("promised");
    lanes.map_and_rows(&mut pool, 0, 512).expect("mapped");
    lanes.map_and_rows(&mut pool, 1, 2_048).expect("mapped");
    let expected: usize = (0..lanes.lanes())
        .map(|lane| pool.held(lanes.region(1, lane)).expect("held"))
        .sum();
    assert!(expected > 128, "several lanes");
    assert_eq!(lanes.last_held(&pool, 1).expect("held"), expected);
    assert_eq!(
        lanes.last_held(&pool, 0).expect("held"),
        lanes.lanes() * 32,
        "seat 0: 32 blocks a lane"
    );
    // a handle holds each lane from its head: the seat stays the last holder of the rings' blocks below the heads
    let handle = lanes.share_lanes(&mut pool, 1, 2_048).expect("shared");
    assert!(handle.len() < expected);
    assert_eq!(
        lanes.last_held(&pool, 1).expect("held"),
        expected - handle.len()
    );
}

/// **A later lane's refused adopt releases the earlier lanes and puts every origin back** (the review's Low): a handle
/// whose last lane's part names a free block is refused after the earlier lanes adopted theirs, and the seat ends empty
/// at origin zero with the handle's blocks held as before.
///
/// **Mutation caught:** the earlier lanes kept mapped, or their origins left at the heads.
#[test]
fn a_later_lanes_refused_adopt_releases_the_earlier_lanes() {
    let mut lanes = gemma(2, 2, 256);
    let mut pool = table(&lanes, 131_072, 6_000);
    lanes.reserve(&mut pool, 0, 4_096).expect("promised");
    for chunk in 0..8 {
        let end = (chunk + 1) * 256;
        lanes.map_and_rows(&mut pool, 0, end).expect("mapped");
        let mark = lanes.mark(0, end, end);
        lanes.commit(&mut pool, mark).expect("committed");
    }
    let mut handle = lanes.share_lanes(&mut pool, 0, 2_048).expect("shared");
    let holders: Vec<u32> = handle.iter().map(|block| pool.holders(*block)).collect();
    // the last block names a block nobody holds: the last lane's adopt is refused
    let free = (0..6_000_u32)
        .find(|block| pool.holders(*block) == 0)
        .expect("a free block");
    if let Some(last) = handle.last_mut() {
        *last = free;
    }
    assert!(matches!(
        lanes.adopt_lanes(&mut pool, 1, 2_048, &handle),
        Err(CapacityRefusal::FrozenBlock { .. })
    ));
    for lane in 0..lanes.lanes() {
        assert_eq!(
            pool.held(lanes.region(1, lane)).expect("held"),
            0,
            "lane {lane}"
        );
        assert_eq!(lanes.origin(1, lane), 0, "lane {lane}");
    }
    let after: Vec<u32> = handle[..handle.len() - 1]
        .iter()
        .map(|block| pool.holders(*block))
        .collect();
    assert_eq!(after, holders[..holders.len() - 1]);
}

/// **The host's figure of a request is what the device promises** (road (3) of the ring's roads, the coordinator's
/// conditions 1 and 3): on every registered Gemma 4 shape and a request below the window, at it, at 32K and at 131K,
/// `KvLanes::request_blocks` over `W` = 256 answers the blocks `SeatLanes::reserve` promises a fresh seat, the rings'
/// apart from the full lanes'; one lane of every row answers `ceil(P / 16)` that may go below and none on the card alone,
/// on every registered shape.
///
/// **Mutation caught:** a ring's bound left out of the figure (a ring counted at its whole reach), a ring counted as a
/// block that may go below, or a one-lane figure that is not `ceil(P / 16)`.
#[test]
fn the_hosts_request_figure_is_the_devices_promise() {
    const W: usize = 256;
    let mut checked = 0;
    for (name, shape) in tenta_execution_artifact::registered_shapes().expect("the registry") {
        let rows = KvRows::of(&shape).expect(name);
        for positions in [300, 1_024, 32_768, 131_072] {
            assert_eq!(
                rows.one_lane().request_blocks(positions, W, LANE_BLOCK),
                RequestBlocks::one_lane(positions, LANE_BLOCK),
                "{name} at {positions}: one lane"
            );
            assert_eq!(
                RequestBlocks::one_lane(positions, LANE_BLOCK),
                RequestBlocks {
                    card_only: 0,
                    may_go_below: positions.div_ceil(LANE_BLOCK)
                }
            );
        }
        if !name.starts_with("gemma4") {
            continue;
        }
        let kv_lanes = rows.lanes();
        let lanes = SeatLanes::of(&kv_lanes, LANE_BLOCK, 1, W).expect("lanes");
        for positions in [300, 1_024, 32_768, 131_072] {
            let mut pool = table(&lanes, 131_072, (8_192 * lanes.lanes()).min(1 << 17));
            lanes.reserve(&mut pool, 0, positions).expect("promised");
            let mut promised = RequestBlocks::default();
            for lane in 0..lanes.lanes() {
                let blocks = pool.promised(lanes.region(0, lane)).expect("promised");
                if lanes.window(lane).is_some() {
                    promised.card_only += blocks;
                } else {
                    promised.may_go_below += blocks;
                }
            }
            assert_eq!(
                kv_lanes.request_blocks(positions, W, LANE_BLOCK),
                promised,
                "{name} at {positions}"
            );
            // the rings' figure by hand: each ring its bound past it, its reach below
            let rings: usize = kv_lanes
                .lanes()
                .iter()
                .filter_map(|lane| lane.window)
                .map(|window| {
                    ring_blocks(window, W, LANE_BLOCK).min(positions.div_ceil(LANE_BLOCK))
                })
                .sum();
            assert_eq!(promised.card_only, rings, "{name} at {positions}");
            checked += 1;
        }
    }
    assert!(
        checked >= 16,
        "every Gemma 4 shape at every length: {checked}"
    );
}

/// **The host's figure is the device's promise at a ring's bound exactly, and at `W` = 16 and 64** (the review of
/// a97083981): on every Gemma 4 shape, for `P` one position below a ring's bound, at it and one past it, the figure of
/// `KvLanes::request_blocks` is what `SeatLanes::reserve` promises a fresh seat, and with no `W` it never falls below it.
///
/// **Mutation caught:** a ring's bound off by a block at its edge, a ring counted by another `W` than the seat's, or no
/// `W` counted by a ring's bound over no rows.
#[test]
fn the_hosts_request_figure_is_the_devices_promise_at_a_rings_bound() {
    let mut checked = 0;
    for (index, (shape, _)) in tenta_execution_artifact::gemma4_text_shapes()
        .expect("the closed shapes")
        .into_iter()
        .enumerate()
    {
        let kv_lanes = KvRows::of(&shape).expect("rows").lanes();
        for word_rows in [16, 64] {
            let lanes = SeatLanes::of(&kv_lanes, LANE_BLOCK, 1, word_rows).expect("lanes");
            let bounds: Vec<usize> = kv_lanes
                .lanes()
                .iter()
                .filter_map(|lane| lane.window)
                .map(|window| ring_blocks(window, word_rows, LANE_BLOCK) * LANE_BLOCK)
                .collect();
            assert!(!bounds.is_empty(), "shape {index}: a ring");
            for bound in bounds {
                for positions in [bound - 1, bound, bound + 1] {
                    let mut pool = table(&lanes, 131_072, (8_192 * lanes.lanes()).min(1 << 17));
                    lanes.reserve(&mut pool, 0, positions).expect("promised");
                    let mut promised = RequestBlocks::default();
                    for lane in 0..lanes.lanes() {
                        let blocks = pool.promised(lanes.region(0, lane)).expect("promised");
                        if lanes.window(lane).is_some() {
                            promised.card_only += blocks;
                        } else {
                            promised.may_go_below += blocks;
                        }
                    }
                    assert_eq!(
                        kv_lanes.request_blocks(positions, word_rows, LANE_BLOCK),
                        promised,
                        "shape {index} W={word_rows} at {positions}"
                    );
                    let unset = kv_lanes.request_blocks(positions, 0, LANE_BLOCK);
                    assert!(
                        unset.card_only >= promised.card_only
                            && unset.may_go_below == promised.may_go_below,
                        "shape {index} W={word_rows} at {positions}: no W below the promise"
                    );
                    checked += 1;
                }
            }
        }
    }
    assert!(checked >= 24, "every shape, both W, each edge: {checked}");
}

/// **A decoding seat's rings are promised at the decode bound once their heads dropped there** (2026-12-07): the 12B's
/// seat writes a 1,536-position prompt in 256-row chunks, promised the prompt word's bound (81 blocks a ring); a decode
/// run whose rings still hold more than the decode bound (67: two decode words past the window, a prompt piece mapped and
/// not committed) keeps the promise, and once the piece committed a decode run lowers every ring's promise to 67, the
/// full lanes' promise unchanged. Decode rows, verify blocks of sixteen and runs of a chain, each marked at its own first
/// row as the engine marks them (`next_pass_first`), never hold a ring past its promise; a prompt run raises it back to
/// 81, a cut that keeps the seat keeps its word with its promise, and a release or a cut to nothing forgets it.
///
/// **Mutation caught:** a lowering taken before the head dropped, a decode bound of one decode word (a verify after a
/// verify asks a block past it), a full lane's promise lowered, a prompt run left at the decode word, a word reset by a
/// cut that keeps positions, or a word kept by a cut to nothing.
#[test]
fn a_decoding_seats_rings_are_promised_at_the_decode_bound() {
    let lanes = gemma(2, 1, 256);
    let prompt_ring = ring_blocks(1_024, 256, LANE_BLOCK);
    let decode_ring = ring_blocks(1_024, 2 * crate::RING_CHAIN, LANE_BLOCK);
    assert_eq!((prompt_ring, decode_ring), (81, 67));
    let total: usize = 4_096;
    let mut table = table(&lanes, 8_192, 20 * prompt_ring + total.div_ceil(LANE_BLOCK));
    let mut lanes = lanes;
    lanes.reserve(&mut table, 0, total).expect("promised");
    let ring = (0..21)
        .find(|lane| lanes.window(*lane).is_some())
        .expect("a ring");
    let full = (0..21)
        .find(|lane| lanes.window(*lane).is_none())
        .expect("a full lane");
    let promised = |lanes: &SeatLanes, table: &BlockTable, lane: usize| {
        table.promised(lanes.region(0, lane)).expect("promised")
    };
    let full_promise = promised(&lanes, &table, full);
    assert_eq!(promised(&lanes, &table, ring), prompt_ring);
    // a run as the engine runs it: its word, its rows mapped, its mark at the next pass's first row, its commit; every
    // ring within its promise once mapped
    let step =
        |lanes: &mut SeatLanes, table: &mut BlockTable, first: usize, rows: usize, every: bool| {
            let kind = if rows <= crate::RING_CHAIN {
                RunKind::Decode
            } else {
                RunKind::Prompt
            };
            lanes.word_of_run(table, 0, rows, kind).expect("the word");
            lanes.map_and_rows(table, 0, first + rows).expect("mapped");
            for lane in 0..21 {
                let region = lanes.region(0, lane);
                assert!(
                    table.held(region).expect("held") <= table.promised(region).expect("promised"),
                    "lane {lane} past its promise at {first} + {rows}"
                );
            }
            let mark = lanes.mark(0, crate::next_pass_first(first, rows, every), first + rows);
            lanes.commit(table, mark).expect("committed");
        };
    for chunk in 0..5 {
        step(&mut lanes, &mut table, chunk * 256, 256, false);
    }
    // a prompt piece mapped and not yet committed holds its ring past the decode bound: a decode run keeps the promise
    lanes.map_and_rows(&mut table, 0, 1_536).expect("mapped");
    assert!(table.held(lanes.region(0, ring)).expect("held") > decode_ring);
    lanes
        .word_of_run(&mut table, 0, 1, RunKind::Decode)
        .expect("the word");
    assert_eq!(promised(&lanes, &table, ring), prompt_ring);
    let mark = lanes.mark(0, 1_536, 1_536);
    lanes.commit(&mut table, mark).expect("committed");
    // committed, the ring holds the window: the decode run lowers every ring's promise, never a full lane's
    step(&mut lanes, &mut table, 1_536, 1, false);
    assert_eq!(promised(&lanes, &table, ring), decode_ring);
    assert_eq!(promised(&lanes, &table, full), full_promise);
    // decode rows, verify blocks of sixteen after one another at every alignment, and single rows again
    let mut position = 1_537;
    for round in 0..40 {
        let rows = if round % 3 == 0 { 1 } else { crate::RING_CHAIN };
        step(&mut lanes, &mut table, position, rows, true);
        position += if rows == 1 { 1 } else { 1 + round % rows };
    }
    assert_eq!(promised(&lanes, &table, ring), decode_ring);
    // a cut that keeps the seat below a pending mark (a pass mapped and marked two blocks on, not committed: the mark
    // goes stale) keeps the word with the promise
    lanes
        .map_and_rows(&mut table, 0, position + 32)
        .expect("mapped");
    let _pending = lanes.mark(0, position + 32, position + 32);
    let (rewound, ..) = lanes.rewind(&mut table, 0, position).expect("cut");
    assert_eq!(rewound, Rewound::Kept);
    assert_eq!(promised(&lanes, &table, ring), decode_ring);
    step(&mut lanes, &mut table, position, crate::RING_CHAIN, true);
    assert_eq!(promised(&lanes, &table, ring), decode_ring);
    // a prompt run asks the prompt word's promise back
    lanes
        .word_of_run(&mut table, 0, 256, RunKind::Prompt)
        .expect("raised");
    assert_eq!(promised(&lanes, &table, ring), prompt_ring);
    // a release forgets the decode word: the next request is promised for its prompt
    lanes
        .word_of_run(&mut table, 0, 1, RunKind::Decode)
        .expect("the word");
    assert_eq!(promised(&lanes, &table, ring), decode_ring);
    lanes.release(&mut table, 0).expect("released");
    lanes.reserve(&mut table, 0, total).expect("promised");
    assert_eq!(promised(&lanes, &table, ring), prompt_ring);
    // and so does a cut to nothing that keeps the seat (a short request's idle seat, whose rings never dropped a head, cut
    // to position zero): the next request's promise is measured at the prompt word, so one whose prompt never fits is
    // refused at its promise, not seated
    for chunk in 0..2 {
        step(&mut lanes, &mut table, chunk * 256, 256, false);
    }
    step(&mut lanes, &mut table, 512, 1, false);
    assert_eq!(promised(&lanes, &table, ring), decode_ring);
    let (rewound, ..) = lanes.rewind(&mut table, 0, 0).expect("cut");
    assert_eq!(rewound, Rewound::Kept);
    assert_eq!(promised(&lanes, &table, ring), prompt_ring);
    assert_eq!(promised(&lanes, &table, full), full_promise);
}

/// **A prompt that starts off its chunk grid keeps the ring room it was promised**, on a full pool with a request waiting:
/// the 12B's seat takes a cached prefix that ends 1, 9 or 16 rows below the grid, so its first run is that short. A run that
/// short reads as a decode run by its rows alone; it is a prompt's, so the waiting request finds no room before the prompt is
/// written, and every later chunk has its rings. The first decode run gives the room away.
///
/// **Mutation (run).** Take the kind out of `SeatLanes::word_of_run` (a run of at most 16 rows is a decode run, as before
/// 2026-12-25): the waiting request takes the room behind the first run and the next chunk is refused.
#[test]
fn a_prompt_that_starts_off_its_grid_keeps_its_ring_room() {
    const PROMPT: usize = 2_304;
    for short in [1, 9, crate::RING_CHAIN] {
        let prefix = 1_280 - short;
        let mut lanes = gemma(2, 3, 256);
        let mut table = table(&lanes, 8_192, 4_096);
        // the prefix as a request before wrote it, its handle attached to the prompt's seat
        lanes.reserve(&mut table, 0, prefix).expect("promised");
        for end in [256, 512, 768, 1_024, prefix] {
            lanes.map_and_rows(&mut table, 0, end).expect("mapped");
            let mark = lanes.mark(0, end, end);
            lanes.commit(&mut table, mark).expect("committed");
        }
        let handle = lanes.share_lanes(&mut table, 0, prefix).expect("shared");
        lanes.release(&mut table, 0).expect("released");
        lanes.reserve(&mut table, 1, PROMPT).expect("promised");
        lanes
            .adopt_lanes(&mut table, 1, prefix, &handle)
            .expect("adopted");
        // (a full pool's cache lets the prefix go: the seat alone holds it)
        table.unshare(&handle).expect("let go");
        let waiting = |lanes: &SeatLanes, table: &BlockTable| {
            lanes.reserve(&mut table.clone(), 2, 128).is_ok()
        };
        // the widest pool the waiting request does not fit
        let full = (table.held_extent()..=table.pool_blocks())
            .take_while(|&blocks| {
                let mut table = table.clone();
                table.limit_blocks(blocks).is_err() || !waiting(&lanes, &table)
            })
            .last()
            .expect("a full pool");
        table.limit_blocks(full).expect("limited");
        let mut first = prefix;
        while first < PROMPT {
            let rows = 256 - first % 256;
            lanes
                .word_of_run(&mut table, 1, rows, RunKind::Prompt)
                .unwrap_or_else(|refusal| panic!("{rows} rows at {first}: {refusal}"));
            assert!(
                !waiting(&lanes, &table),
                "the queue took a half-written prompt's room behind {rows} rows at {first}"
            );
            first += rows;
            lanes.map_and_rows(&mut table, 1, first).expect("mapped");
            let mark = lanes.mark(1, first, first);
            lanes.commit(&mut table, mark).expect("committed");
        }
        lanes
            .word_of_run(&mut table, 1, 1, RunKind::Decode)
            .expect("lowered");
        assert!(waiting(&lanes, &table), "a decoder's rings leave the room");
    }
}

/// **The oldest half-written prompt always wins**: six prompts wait in line for a pool that holds one of them and at
/// most a block less than two, each behind a cached prefix that ends 1 to 16 rows below its chunk grid, and the line is
/// asked again behind every run, as the server asks it. No run of a seated prompt is ever refused, whoever else is
/// seated, and the prompts are written in the order they came: a promise once made covers the whole prompt, so no prompt
/// waits for room another half-written one holds.
///
/// **Mutation (run).** Take the kind out of `SeatLanes::word_of_run`: the second prompt is seated in the room the first gives
/// away behind its short run, and the first is refused its next chunk.
#[test]
fn the_oldest_half_written_prompt_always_wins() {
    const PROMPTS: usize = 6;
    const PROMPT: usize = 2_304;
    const DECODED: usize = 48;
    let short = [16, 1, 9, 16, 4, 12];
    let lanes = gemma(2, PROMPTS, 256);
    let mut one = table(&lanes, 8_192, 8_192);
    lanes
        .reserve(&mut one, 0, PROMPT + DECODED)
        .expect("promised");
    let alone = one.promised_unmapped();
    // (from a pool of exactly one prompt to one a block short of two)
    for pool in [alone, alone + alone / 2, 2 * alone - 1] {
        let mut lanes = gemma(2, PROMPTS, 256);
        let mut table = table(&lanes, 8_192, pool);
        let mut written: Vec<Option<usize>> = vec![None; PROMPTS];
        let (mut seated, mut finished) = (0, Vec::new());
        while finished.len() < PROMPTS {
            // the line: the first in it is seated as soon as the pool promises it, and nobody passes it
            while seated < PROMPTS && lanes.reserve(&mut table, seated, PROMPT + DECODED).is_ok() {
                let prefix = 1_280 - short[seated];
                for end in [256, 512, 768, 1_024, prefix] {
                    lanes.map_and_rows(&mut table, seated, end).expect("mapped");
                    let mark = lanes.mark(seated, end, end);
                    lanes.commit(&mut table, mark).expect("committed");
                }
                written[seated] = Some(prefix);
                seated += 1;
            }
            // a round: every seated request makes its next run
            for (seat, at) in written.iter_mut().enumerate().take(seated) {
                let Some(first) = *at else {
                    continue;
                };
                let (rows, kind) = if first < PROMPT {
                    (256 - first % 256, RunKind::Prompt)
                } else {
                    (1, RunKind::Decode)
                };
                lanes
                    .word_of_run(&mut table, seat, rows, kind)
                    .unwrap_or_else(|refusal| {
                        panic!("prompt {seat} waits at {first} of {seated} seated: {refusal}")
                    });
                lanes
                    .map_and_rows(&mut table, seat, first + rows)
                    .unwrap_or_else(|refusal| {
                        panic!("prompt {seat} finds no block at {first}: {refusal}")
                    });
                let mark = lanes.mark(seat, first + rows, first + rows);
                lanes.commit(&mut table, mark).expect("committed");
                *at = Some(first + rows);
                if first + rows == PROMPT + DECODED {
                    lanes.release(&mut table, seat).expect("released");
                    *at = None;
                    finished.push(seat);
                }
            }
        }
        assert_eq!(
            finished,
            (0..PROMPTS).collect::<Vec<_>>(),
            "of {pool} blocks"
        );
    }
}

/// **One pass's words are asked as one** (`SeatLanes::words_of_runs`): where two decoding seats both start a prompt run
/// and the table holds the raise of one alone, the pass is refused and neither seat's word nor any promise changed.
///
/// **Mutation caught:** a refused raise that leaves the seats raised before it in the pass raised, or raises asked
/// after the lowerings.
#[test]
fn a_passs_words_are_asked_as_one() {
    let lanes = gemma(2, 2, 256);
    let total: usize = 4_096;
    let prompt_ring = ring_blocks(1_024, 256, LANE_BLOCK);
    let mut table = table(
        &lanes,
        8_192,
        2 * (20 * prompt_ring + total.div_ceil(LANE_BLOCK)),
    );
    let mut lanes = lanes;
    for seat in 0..2 {
        lanes.reserve(&mut table, seat, total).expect("promised");
        for chunk in 0..6 {
            lanes
                .word_of_run(&mut table, seat, 256, RunKind::Prompt)
                .expect("the word");
            lanes
                .map_and_rows(&mut table, seat, (chunk + 1) * 256)
                .expect("mapped");
            let mark = lanes.mark(seat, (chunk + 1) * 256, (chunk + 1) * 256);
            lanes.commit(&mut table, mark).expect("committed");
        }
        lanes
            .word_of_run(&mut table, seat, 1, RunKind::Decode)
            .expect("lowered");
    }
    // the least pool that holds one seat's raise
    let extent = table.held_extent();
    let limit = (extent..=table.pool_blocks())
        .find(|&limit| {
            let (mut table, mut lanes) = (table.clone(), lanes.clone());
            table.limit_blocks(limit).is_ok()
                && lanes
                    .words_of_runs(&mut table, &[(0, 256, RunKind::Prompt)])
                    .is_ok()
        })
        .expect("one raise fits");
    table.limit_blocks(limit).expect("limited");
    let (before_table, before_lanes) = (table.clone(), lanes.clone());
    let row = |seat| (seat, 1, RunKind::Decode);
    let chunk = |seat| (seat, 256, RunKind::Prompt);
    for runs in [[row(1), chunk(0), chunk(1)], [chunk(1), row(0), chunk(0)]] {
        let both = lanes.words_of_runs(&mut table, &runs);
        assert!(both.is_err(), "two raises past the pool");
        assert_eq!((&table, &lanes), (&before_table, &before_lanes), "{runs:?}");
    }
    lanes
        .words_of_runs(
            &mut table,
            &[(1, 1, RunKind::Decode), (0, 256, RunKind::Prompt)],
        )
        .expect("one raise beside a decode row");
}

/// **A verify run past the decode word finds its rings on a pool backed on demand** (Gemma 4 12B on one R9700, 2026-12-26: a
/// copy of more than 16 rows was refused on a card with 60,000 free blocks, 233 rounds in a row, since the raise asked the
/// blocks backed so far and nothing backed more): two seats decode past the window with their rings lowered, the table is
/// backed for what they were promised and no more, and one pass verifies a long run of each. Asked alone the raise is
/// refused; asked as a promise is ([`promise_backed`], once a run) it is given, and both runs map.
///
/// A pool that ends between the two raises refuses the pass with both seats' words and promises as they were.
///
/// **Mutation caught.** No ask behind the backing, or one for the whole pass where each refusal names one seat's lack.
#[test]
fn a_long_verify_run_finds_its_rings_on_a_pool_backed_on_demand() {
    let mut lanes = gemma(2, 2, 256);
    let total: usize = 4_096;
    let pool = 8_000;
    let mut table = table(&lanes, 8_192, pool);
    for seat in 0..2 {
        lanes.reserve(&mut table, seat, total).expect("promised");
        for end in (256..=1_536).step_by(256) {
            lanes.map_and_rows(&mut table, seat, end).expect("mapped");
            let mark = lanes.mark(seat, end, end);
            lanes.commit(&mut table, mark).expect("committed");
        }
        lanes
            .word_of_run(&mut table, seat, 1, RunKind::Decode)
            .expect("lowered");
    }
    let backed = (table.held_extent()..=pool)
        .find(|&blocks| {
            let mut table = table.clone();
            table.limit_blocks(blocks).is_ok() && lanes.reserve(&mut table, 0, total).is_ok()
        })
        .expect("the blocks the promises stand on");
    table.limit_blocks(backed).expect("limited");
    let rows = crate::RING_CHAIN + 9;
    let runs = [(0, rows, RunKind::Decode), (1, rows, RunKind::Decode)];
    assert!(
        lanes
            .clone()
            .words_of_runs(&mut table.clone(), &runs)
            .is_err(),
        "the raise asks more than the promises"
    );
    // **a pool that ends between the two raises refuses the pass with nothing changed**: one block short of both, the first
    // seat's raise is granted behind the backing and put back with the second's refusal
    let both = (backed..=pool)
        .find(|&blocks| {
            let mut table = table.clone();
            table.limit_blocks(blocks).is_ok()
                && lanes.clone().words_of_runs(&mut table, &runs).is_ok()
        })
        .expect("both raises fit");
    let one = |table: &BlockTable| {
        lanes
            .clone()
            .words_of_runs(&mut table.clone(), &runs[..1])
            .is_ok()
    };
    let mut short = table.clone();
    short.limit_blocks(both - 1).expect("limited");
    assert!(one(&short) && !one(&table), "one raise fits, two do not");
    let mut refused = (table.clone(), lanes.clone());
    let answer = promise_backed(
        &mut refused,
        runs.len(),
        |engine| match engine.1.words_of_runs(&mut engine.0, &runs) {
            Ok(()) => Ok(None),
            Err(CapacityRefusal::PoolExhausted { wanted, free }) => Ok(Some((wanted, free))),
            Err(other) => Err(other.to_string()),
        },
        |engine, _| {
            let limit = engine.0.block_limit();
            engine
                .0
                .limit_blocks(both - 1)
                .map_err(|refusal| refusal.to_string())?;
            Ok(both - 1 > limit)
        },
    );
    assert!(matches!(answer, Ok(Some(_))), "{answer:?}");
    assert_eq!((&refused.0, &refused.1), (&short, &lanes));
    let mut engine = (table, lanes, 0_usize);
    let answer = promise_backed(
        &mut engine,
        runs.len(),
        |engine| match engine.1.words_of_runs(&mut engine.0, &runs) {
            Ok(()) => Ok(None),
            Err(CapacityRefusal::PoolExhausted { wanted, free }) => Ok(Some((wanted, free))),
            Err(other) => Err(other.to_string()),
        },
        |engine, blocks| {
            engine.2 += 1;
            let limit = (engine.0.block_limit() + blocks).min(pool);
            engine
                .0
                .limit_blocks(limit)
                .map_err(|refusal| refusal.to_string())?;
            Ok(true)
        },
    );
    assert_eq!(answer, Ok(None));
    assert!((1..=2).contains(&engine.2), "{} backings", engine.2);
    for seat in 0..2 {
        engine
            .1
            .map_and_rows(&mut engine.0, seat, 1_536 + rows)
            .expect("the run maps");
    }
}

/// **A seat the card could hold whole is promised from the card, a seat past it the store**
/// (`BlockTable::promise_the_store_past_the_card`, ADR-0069 amendment of 2026-12-08): beside a store, a second seat of
/// 4,096 positions is refused where the card holds two seats but a block (the 32-client cell's rule of 2026-12-07), and
/// a seat whose own need passes the card is promised its full lane from the card and the store, maps its rings beside
/// that promise, and maps past the card's free blocks once its full lane's oldest blocks went to the store; released, a
/// seat within the card is promised from the card alone again.
///
/// **Mutation caught:** the rule that leaves the store in a full lane's room for a seat the card holds, a seat read
/// past the card against the backed limit, a seat past the card refused the store, or its rings' room taking its full
/// lane's whole promise off the card.
#[test]
fn a_seat_past_the_card_is_promised_the_store_and_one_within_it_the_card() {
    let lanes = gemma(2, 2, 256);
    let total: usize = 4_096;
    let prompt_ring = ring_blocks(1_024, 256, LANE_BLOCK);
    let rings = (0..lanes.lanes())
        .filter(|&lane| lanes.window(lane).is_some())
        .count();
    let full = lanes.lanes() - rings;
    let full_lane = (0..lanes.lanes())
        .find(|&lane| lanes.window(lane).is_none())
        .expect("a full lane");
    let seat = rings * prompt_ring + full * total.div_ceil(LANE_BLOCK);
    let promised = |card_only: bool| {
        let mut table = table(&lanes, 8_192, 2 * seat - 1);
        table.add_store(4 * seat).expect("a store");
        lanes.hold_rings(&mut table).expect("rings");
        if card_only {
            table.promise_the_store_past_the_card();
            // (a pool backed on demand: its limit starts at nothing and grows as its seats are backed, so the limit is
            // never the card's measure of a seat past it: backed for its rings alone, a seat within the card is
            // refused, not promised the store)
            table
                .limit_blocks(rings * prompt_ring + 1)
                .expect("the rings backed");
            assert!(lanes.reserve(&mut table, 0, total).is_err(), "unbacked");
            table.limit_blocks(2 * seat - 1).expect("backed");
        }
        lanes.reserve(&mut table, 0, total).expect("the first seat");
        lanes.reserve(&mut table, 1, total).is_ok()
    };
    assert!(promised(false), "counted against the store");
    assert!(!promised(true), "the card holds two seats but a block");
    // **one seat past the card**: a card that holds its rings and half its full lane, a store that holds the rest
    let long: usize = 8_192;
    let full_blocks = long.div_ceil(LANE_BLOCK);
    let card = rings * prompt_ring + full_blocks / 2;
    let mut table = table(&lanes, long, card);
    table.add_store(full_blocks).expect("a store");
    let mut lanes = lanes;
    lanes.hold_rings(&mut table).expect("rings");
    table.promise_the_store_past_the_card();
    lanes
        .reserve(&mut table, 0, long)
        .expect("a seat past the card");
    let region = lanes.region(0, full_lane);
    assert_eq!(table.promised(region).expect("promised"), full_blocks);
    // its first word maps every lane: its rings find their blocks beside its full lane's promise, which the store holds
    lanes
        .map_and_rows(&mut table, 0, 256)
        .expect("the rings beside the full lane's promise");
    // its full lane maps the card's free blocks past its rings, its oldest blocks go to the store, and it maps on past
    // the card's blocks
    let half = (full_blocks / 2) * LANE_BLOCK;
    table
        .map_and_rows(&[(region, half)])
        .expect("the card's half");
    let moved: usize = table
        .spill_in_order(&[(region, full_blocks / 2)], full_blocks / 2)
        .expect("spilled")
        .iter()
        .map(|(_, blocks)| blocks.len())
        .sum();
    assert_eq!(moved, full_blocks / 2);
    table
        .map_and_rows(&[(region, long)])
        .expect("past the card");
    // released, a seat within the card is the card's alone again: beside another seat's blocks it waits, the store's
    // free slots counting nothing
    lanes.release(&mut table, 0).expect("released");
    lanes
        .reserve(&mut table, 0, long / 4)
        .expect("a short seat");
    table
        .map_and_rows(&[(region, long / 4)])
        .expect("its full lane");
    let within = (card - 1 - rings * prompt_ring) * LANE_BLOCK;
    assert!(
        lanes.reserve(&mut table, 1, within).is_err(),
        "a seat within the card promised against the store"
    );
}

/// **A lone prompt's wide word promises its rings for that run alone** (`SeatLanes::widen`, the ADR-0013 amendment of
/// 2026-12-08): the 12B's seat widened to 512 rows is promised the prompt word's bound (81 blocks a ring) for a run of
/// 256, the wide bound (97) for a run of 512 whose rings stay within it, and back the prompt word's bound for the next
/// run of 256 once its heads dropped there; a run wider than `W` is promised nothing past `W` on a seat never widened.
///
/// **Mutation caught:** a wide run promised the prompt word's bound (its rings past their promise), a wide word kept for
/// the next word's run, or `widen` taking a word no wider than `W`.
#[test]
fn a_wide_word_promises_its_rings_for_its_run_alone() {
    let mut lanes = gemma(2, 1, 256);
    let narrow = lanes.clone();
    lanes.widen(256);
    assert_eq!(
        lanes.widest_word(),
        256,
        "a word no wider than W widens nothing"
    );
    lanes.widen(512);
    assert_eq!((lanes.widest_word(), narrow.widest_word()), (512, 256));
    let prompt_ring = ring_blocks(1_024, 256, LANE_BLOCK);
    let wide_ring = ring_blocks(1_024, 512, LANE_BLOCK);
    assert_eq!((prompt_ring, wide_ring), (81, 97));
    let total: usize = 4_096;
    let mut table = table(&lanes, 8_192, 20 * wide_ring + total.div_ceil(LANE_BLOCK));
    lanes.reserve(&mut table, 0, total).expect("promised");
    let ring = (0..21)
        .find(|lane| lanes.window(*lane).is_some())
        .expect("a ring");
    let promised = |lanes: &SeatLanes, table: &BlockTable| {
        table.promised(lanes.region(0, ring)).expect("promised")
    };
    let mut first = 0;
    for rows in [256, 512, 512, 256, 256] {
        lanes
            .word_of_run(&mut table, 0, rows, RunKind::Prompt)
            .expect("the word");
        let bound = if rows == 512 { wide_ring } else { prompt_ring };
        assert_eq!(
            promised(&lanes, &table),
            bound,
            "a run of {rows} at {first}"
        );
        lanes
            .map_and_rows(&mut table, 0, first + rows)
            .expect("mapped");
        for lane in 0..21 {
            let region = lanes.region(0, lane);
            assert!(
                table.held(region).expect("held") <= table.promised(region).expect("promised"),
                "lane {lane} past its promise at {first} + {rows}"
            );
        }
        let mark = lanes.mark(0, first + rows, first + rows);
        lanes.commit(&mut table, mark).expect("committed");
        first += rows;
    }
}

/// **A wide run and a seat's own word compose** (`SeatLanes::widen` beside `SeatLanes::offering`): on lanes offering 512
/// down to a floor of 256 and widened to 1,024, a seat at the floor is promised the wide bound (129 blocks a ring) for a
/// run of 1,024 and keeps its prompt word (256), and its next run of 256 lowers its rings back to the floor's bound (81)
/// once their heads dropped there; a run between the floor and `W` raises the seat's own word as before.
///
/// **Mutation caught:** a wide run that raises the seat's prompt word, a wide run promised the seat's own word's bound, or
/// a wide word kept past its run.
#[test]
fn a_wide_run_raises_a_seats_rings_past_its_own_word_for_that_run_alone() {
    let mut lanes = gemma(2, 1, 512).offering(256).expect("a floor");
    lanes.widen(1_024);
    assert_eq!((lanes.widest_word(), lanes.prompt_word(0)), (1_024, 256));
    let (floor_ring, wide_ring) = (
        ring_blocks(1_024, 256, LANE_BLOCK),
        ring_blocks(1_024, 1_024, LANE_BLOCK),
    );
    assert_eq!((floor_ring, wide_ring), (81, 129));
    let total: usize = 4_096;
    let mut table = table(&lanes, 8_192, 20 * wide_ring + total.div_ceil(LANE_BLOCK));
    lanes.reserve(&mut table, 0, total).expect("promised");
    let ring = (0..lanes.lanes())
        .find(|lane| lanes.window(*lane).is_some())
        .expect("a ring");
    let mut first = 0;
    for (rows, bound, prompt) in [(1_024, wide_ring, 256), (256, floor_ring, 256)] {
        lanes
            .word_of_run(&mut table, 0, rows, RunKind::Prompt)
            .expect("the word");
        assert_eq!(
            (
                table.promised(lanes.region(0, ring)).expect("promised"),
                lanes.prompt_word(0)
            ),
            (bound, prompt),
            "a run of {rows} at {first}"
        );
        lanes
            .map_and_rows(&mut table, 0, first + rows)
            .expect("mapped");
        let mark = lanes.mark(0, first + rows, first + rows);
        lanes.commit(&mut table, mark).expect("committed");
        first += rows;
    }
    lanes
        .word_of_run(&mut table, 0, 512, RunKind::Prompt)
        .expect("raised");
    assert_eq!(
        lanes.prompt_word(0),
        512,
        "a run within W raises the seat's own word"
    );
}

/// **A seat is seated at the widest offered word its promise fits now, else the floor, and keeps it** (the coordinator's
/// ruling of 2026-12-08): on the 31B's lanes offering 1,024 down to a floor of 256, a lone 2K request is seated at 1,024
/// (its rings promised 129 blocks), a second request beside it whose wide promises the table cannot give takes the floor
/// (81 blocks a ring) with nothing promised by the refused tries, and each keeps its word through its prompt runs; a
/// warm seat (blocks held, no promise) is seated at the floor alone; a release puts the floor back; a run wider than its
/// seat's word raises the word through the table (refused with nothing changed where the pool is short).
///
/// **Mutation caught:** a seat seated by the batch or the seat count instead of its own promise, a refused try that
/// leaves a promise behind, a word that changes between a request's prompt runs, a warm seat offered a wide word, a
/// release that keeps a wide word, a ring promised at the widest word whatever the seat's.
#[test]
fn a_seat_takes_the_widest_word_its_promise_fits_and_keeps_it() {
    let lanes = gemma(3, 3, 1_024).offering(256).expect("a floor");
    assert_eq!(lanes.offered_words(), vec![1_024, 512, 256]);
    assert_eq!((lanes.word_rows(), lanes.floor_rows()), (1_024, 256));
    assert_eq!(gemma(3, 1, 256).offered_words(), vec![256]);
    assert!(
        gemma(3, 1, 256).offering(512).is_none(),
        "a floor past the widest"
    );
    let rings = (0..lanes.lanes())
        .filter(|lane| lanes.window(*lane).is_some())
        .count();
    let prompt: usize = 2_048;
    let reach = prompt + 256;
    let full_blocks = (lanes.lanes() - rings) * reach.div_ceil(LANE_BLOCK);
    let wide = full_blocks + rings * ring_blocks(1_024, 1_024, LANE_BLOCK);
    let floor = full_blocks + rings * ring_blocks(1_024, 256, LANE_BLOCK);
    // a pool that gives one wide request and, beside it, a request at the floor alone
    let mut table = table(&lanes, 8_192, wide + floor);
    let mut lanes = lanes;
    let seat_one = |lanes: &mut SeatLanes, table: &mut BlockTable, seat: usize| {
        let words = lanes.seating_words(table, seat).expect("words");
        let wide = seat_at_the_widest_word(
            &mut (&mut *lanes, &mut *table),
            &words,
            |(lanes, table), word| lanes.seat_word(table, seat, word).map(|_| ()),
            |(lanes, table)| Ok::<_, CapacityRefusal>(lanes.reserve(table, seat, reach).is_ok()),
        )
        .expect("seated");
        if wide.is_none() {
            lanes
                .reserve(table, seat, reach)
                .expect("the floor's promise");
        }
        lanes.prompt_word(seat)
    };
    assert_eq!(seat_one(&mut lanes, &mut table, 0), 1_024);
    let ring = (0..lanes.lanes())
        .find(|lane| lanes.window(*lane).is_some())
        .expect("a ring");
    assert_eq!(
        table.promised(lanes.region(0, ring)).expect("promised"),
        129
    );
    let before = table.clone();
    assert_eq!(seat_one(&mut lanes, &mut table, 1), 256);
    assert_eq!(table.promised(lanes.region(1, ring)).expect("promised"), 81);
    assert_eq!(
        table.promised(lanes.region(0, ring)),
        before.promised(lanes.region(0, ring)),
        "the first seat's promise untouched by the second's tries"
    );
    // a run wider than its seat's word raises the word through the table: refused where the pool is short, nothing
    // changed
    let refused = (table.clone(), lanes.clone());
    assert!(
        lanes
            .words_of_runs(&mut table, &[(1, 1_024, RunKind::Prompt)])
            .is_err()
    );
    assert_eq!((&table, &lanes), (&refused.0, &refused.1));
    // the words hold through their prompt runs, each run within its seat's word
    for (seat, word) in [(0, 1_024), (1, 256)] {
        let mut first = 0;
        while first < prompt {
            lanes
                .words_of_runs(&mut table, &[(seat, word, RunKind::Prompt)])
                .expect("the word");
            assert_eq!(lanes.prompt_word(seat), word);
            lanes
                .map_and_rows(&mut table, seat, first + word)
                .expect("mapped");
            let mark = lanes.mark(seat, first + word, first + word);
            lanes.commit(&mut table, mark).expect("committed");
            first += word;
        }
    }
    // a seat promised keeps its word: no seating word is offered it
    assert!(lanes.seating_words(&table, 0).expect("words").is_empty());
    // a warm seat (its promise given back, its blocks kept) is seated at the floor alone
    lanes.reserve(&mut table, 0, 0).expect("promise given back");
    assert_eq!(lanes.seating_words(&table, 0).expect("words"), vec![256]);
    assert!(
        !lanes.seat_word(&table, 0, 1_024).expect("asked"),
        "no wide word for a warm seat"
    );
    // a release puts the floor back, and an empty seat is offered every word
    lanes.release(&mut table, 0).expect("released");
    assert_eq!(lanes.prompt_word(0), 256);
    assert_eq!(
        lanes.seating_words(&table, 0).expect("words"),
        vec![1_024, 512, 256]
    );
    // and with the first seat's room back, the raise is given
    lanes
        .words_of_runs(&mut table, &[(1, 1_024, RunKind::Prompt)])
        .expect("raised");
    assert_eq!(lanes.prompt_word(1), 1_024);
}

/// **A seat leans on the pass scratch from a seating past the floor until its first decode run or its release** (the
/// coordinator's design of 2026-12-08): on the 31B's lanes offering 1,024 down to 256, a seat seated at 1,024 leans and
/// one at the floor does not; the region is held for the widest word a leaning seat was seated at; a prompt run keeps the
/// lean, a decode run ends it; a release ends it; a room road's take ends every lean and leaves the words standing.
///
/// **Mutation caught:** a lean taken at the floor, a lean a decode run keeps, a lean a release keeps, a held word that is
/// not the widest leaning seat's, or words a room road's take moves.
#[test]
fn a_seat_leans_on_the_pass_scratch_from_a_wide_seating_to_its_first_decode_run() {
    let mut lanes = gemma(3, 3, 1_024).offering(256).expect("a floor");
    let mut table = table(&lanes, 8_192, 4_096);
    assert_eq!(lanes.wide_scratch_word(), None);
    for (seat, word) in [(0, 1_024), (1, 512), (2, 256)] {
        assert!(lanes.seat_word(&table, seat, word).expect("seated"));
    }
    assert_eq!(
        (lanes.leans(0), lanes.leans(1), lanes.leans(2)),
        (true, true, false)
    );
    assert_eq!(lanes.wide_scratch_word(), Some(1_024));
    for seat in 0..3 {
        lanes.reserve(&mut table, seat, 2_304).expect("promised");
    }
    lanes
        .word_of_run(&mut table, 0, 1_024, RunKind::Prompt)
        .expect("a prompt run");
    assert!(lanes.leans(0), "a prompt run keeps the lean");
    lanes
        .word_of_run(&mut table, 0, 1, RunKind::Decode)
        .expect("a decode run");
    assert!(!lanes.leans(0), "a decode run ends it");
    assert_eq!(lanes.wide_scratch_word(), Some(512));
    lanes.release(&mut table, 1).expect("released");
    assert_eq!(lanes.wide_scratch_word(), None);
    assert!(lanes.seat_word(&table, 1, 1_024).expect("seated again"));
    assert_eq!(lanes.wide_scratch_word(), Some(1_024));
    lanes.end_leans();
    assert_eq!(lanes.wide_scratch_word(), None);
    assert_eq!(lanes.prompt_word(1), 1_024, "the words stand");
}

/// **A sliced group's table of 32-position blocks is the host's and the device's alike** (ADR-0049 amendment of
/// 2026-12-12, decision 1: a Gemma 4 pair of E2B or the 12B lays its table in blocks of 16 · 2 positions, each rank its
/// own sixteen rows of a block): on every Gemma 4 shape, below a ring's window, at 32K and at 131K, the host's figure
/// (`KvLanes::request_blocks` at 32) is what `SeatLanes::reserve` promises a fresh seat over a table of 32-position
/// blocks, each ring its bound in 32-position blocks; and the 12B's seat decoding 3,000 positions past a 1,024-position
/// prompt keeps every ring within that bound, the full lane holding `ceil(P / 32)` blocks, its window held throughout.
///
/// **Mutation caught:** a consumer of the table that counts 16 positions a block where the table's block is 32 (a ring's
/// bound, a request's figure, the full lane's end), or a ring's head dropped past its window at a wider block.
#[test]
fn a_sliced_groups_table_of_32_positions_is_counted_alike_by_the_host_and_the_device() {
    const BLOCK: usize = 32;
    const W: usize = 256;
    let shapes = tenta_execution_artifact::gemma4_text_shapes().expect("the closed shapes");
    let table_of = |lanes: &SeatLanes, positions: usize, blocks: usize| {
        let geometry =
            CacheGeometry::new(positions, lanes.regions(), 8, BLOCK).expect("a geometry");
        BlockTable::pooled(geometry, blocks).expect("a pool")
    };
    for (index, (shape, _)) in shapes.iter().enumerate() {
        let kv_lanes = KvRows::of(shape).expect("rows").lanes();
        let lanes = SeatLanes::of(&kv_lanes, BLOCK, 1, W).expect("lanes");
        for positions in [300, 1_024, 32_768, 131_072] {
            let mut pool = table_of(&lanes, 131_072, (4_096 * lanes.lanes()).min(1 << 17));
            lanes.reserve(&mut pool, 0, positions).expect("promised");
            let mut promised = RequestBlocks::default();
            for lane in 0..lanes.lanes() {
                let blocks = pool.promised(lanes.region(0, lane)).expect("promised");
                if lanes.window(lane).is_some() {
                    promised.card_only += blocks;
                } else {
                    promised.may_go_below += blocks;
                }
            }
            assert_eq!(
                kv_lanes.request_blocks(positions, W, BLOCK),
                promised,
                "shape {index} at {positions}"
            );
            let rings: usize = kv_lanes
                .lanes()
                .iter()
                .filter_map(|lane| lane.window)
                .map(|window| ring_blocks(window, W, BLOCK).min(positions.div_ceil(BLOCK)))
                .sum();
            assert_eq!(promised.card_only, rings, "shape {index} at {positions}");
        }
    }
    // the 12B's long decode over 32-position blocks
    let kv_lanes = KvRows::of(&shapes[2].0).expect("rows").lanes();
    let mut lanes = SeatLanes::of(&kv_lanes, BLOCK, 1, W).expect("lanes");
    let ring = ring_blocks(1_024, W, BLOCK);
    let total: usize = 1_024 + 3_000;
    let mut table = table_of(&lanes, 8_192, 20 * ring + total.div_ceil(BLOCK));
    lanes.reserve(&mut table, 0, total).expect("promised");
    let windowed = (0..lanes.lanes())
        .find(|lane| lanes.window(*lane).is_some())
        .expect("a ring");
    let mut step = |first: usize, rows: usize| {
        lanes
            .map_and_rows(&mut table, 0, first + rows)
            .expect("mapped");
        let held = table.held(lanes.region(0, windowed)).expect("held");
        assert!(
            held <= ring,
            "{held} blocks past the bound {ring} at {first}"
        );
        let committed = first + rows;
        let mark = lanes.mark(0, committed, committed);
        lanes.commit(&mut table, mark).expect("committed");
        assert!(
            lanes.stands_at(0, committed),
            "the window held at {committed}"
        );
    };
    for chunk in 0..4 {
        step(chunk * W, W);
    }
    for position in 1_024..total {
        step(position, 1);
    }
    assert_eq!(
        lanes.held_end(&table, 0).expect("end"),
        total.div_ceil(BLOCK)
    );
}

/// **A ring's bounds stay in table blocks, and a lane cut by key heads reads each of its positions at its tiled
/// entry** (ADR-0049 amendment of 2026-12-12, each kind by its own rule): the table holds `16 · s` positions a
/// block, a ring drops and bounds whole table blocks, and a tiled lane's program reads position `p` of a row whose
/// first entry is ring origin `o` at entry `p / 16 − o · s` of the tiled row, the block `16 · s` positions named by
/// the table's entry `p / (16 · s) − o`, tile `(p / 16) mod s`. Every position a sliding window of 1,024 reads
/// behind a row the ring still holds lies on such an entry, and an unmapped entry stays unmapped in every tile.
///
/// **Mutation caught:** a tiled entry that does not scale by `s` or does not add the tile, an origin not scaled by
/// `s`, or a ring counted in sixteen-position tiles where the table counts blocks of `16 · s`.
#[test]
fn a_tiled_lane_reads_every_window_position_at_its_ring_entry() {
    let window = 1024;
    for slices in [2_usize, 4] {
        let block = 16 * slices;
        for last in [window - 1, window, 3 * window + 7, 9 * window + block - 1] {
            let first = (last + 1).saturating_sub(window);
            let origin = first / block;
            let held = last / block - origin + 1;
            assert!(
                held <= ring_blocks(window, 1, block),
                "a ring of {slices} slices holds {held} table blocks past its bound"
            );
            // (the ring's row: its blocks from the origin, then one unmapped entry)
            let row: Vec<u32> = (0..held as u32)
                .map(|index| 1000 + 7 * index)
                .chain([u32::MAX])
                .collect();
            let raw: Vec<u8> = row.iter().flat_map(|entry| entry.to_le_bytes()).collect();
            let tiled: Vec<u32> = tiled_entries(&raw, slices)
                .as_chunks::<4>()
                .0
                .iter()
                .map(|word| u32::from_le_bytes(*word))
                .collect();
            assert_eq!(tiled.len(), row.len() * slices);
            for position in first..=last {
                let at = position / 16 - origin * slices;
                let table = row[position / block - origin];
                assert_eq!(
                    tiled[at],
                    table * slices as u32 + ((position / 16) % slices) as u32,
                    "position {position} of a ring at block {origin}, {slices} slices"
                );
            }
            assert!(
                tiled[held * slices..]
                    .iter()
                    .all(|entry| *entry == u32::MAX),
                "an unmapped entry mapped in a tile"
            );
        }
    }
}
