// =============================================================================
// File: lane_rings_tests.rs
// Description: Tests of an engine's side of the ring: the prompt word a ring is cut for, where a run's mark stands, a pool asked in positions as lane positions, an image's lanes, and the marks of ring passes (taken only over rings, a chained pass's kept with it until the chain drains, none of a failed pass committed, the chain broken once a block, a released seat's chain count forgotten, the first fault kept).
// Example: cargo test -p tenta-pool-runtime lane_rings
// =============================================================================

use super::{
    RING_CHAIN, RING_WORD_REFUSED, RingMarks, block_table_bytes, image_blocks_of, image_lanes_of,
    lane_pool, next_pass_first, ring_word_rows,
};
use crate::{KvRows, SeatLanes, ring_blocks};
use tenta_cache::{BlockTable, CacheGeometry};
use tenta_placement_host::KvPoolSize;

const LANE_BLOCK: usize = 16;

/// The lanes of the closed Gemma 4 shape `index` (0 E2B, 1 E4B, 2 the 12B, 3 the 31B) for `seats` seats.
fn gemma(index: usize, seats: usize) -> SeatLanes {
    let (shape, _) = tenta_execution_artifact::gemma4_text_shapes()
        .expect("the closed shapes")
        .remove(index);
    let lanes = KvRows::of(&shape).expect("rows").lanes();
    SeatLanes::of(&lanes, LANE_BLOCK, seats, 256).expect("lanes")
}

/// **A ring pool's `W` is the host's prompt word, from a chain's rows to the widest pass** (decision 4; road (3) of
/// the ring's roads): the policy's chunk is taken as it is, one past either bound is refused by name, and one lane
/// takes any.
///
/// **Mutation caught:** a `W` of the engine's own (not the word's), or a bound dropped.
#[test]
fn a_ring_pools_w_is_the_hosts_prompt_word() {
    assert_eq!(ring_word_rows(21, 256, 256).expect("a pass"), 256);
    assert_eq!(ring_word_rows(21, 64, 256).expect("a word"), 64);
    assert_eq!(
        ring_word_rows(21, RING_CHAIN, 256).expect("a chain"),
        RING_CHAIN
    );
    for refused in [RING_CHAIN - 1, 257, 2_048, 0] {
        let error = ring_word_rows(21, refused, 256).expect_err("past a bound");
        assert!(error.to_string().contains(RING_WORD_REFUSED), "{refused}");
    }
    assert_eq!(ring_word_rows(1, 2_048, 256).expect("one lane"), 2_048);
}

/// **A prompt piece's mark is its end; a decode row's and a verify's their own first row** (the 32-client probe of
/// 2026-12-05: a prompt piece marked at its own first row held its ring a piece past `R`, and every later piece waited
/// for room; a decode row marked at its end fenced the model at 8 clients, a settled round given up and its position
/// stepped again reading a tile its ring had dropped).
///
/// **Mutation caught:** a prompt piece marked at its own first row, a decode row or a verify marked past it.
#[test]
fn a_runs_mark_is_the_first_row_of_the_pass_after_it() {
    assert_eq!(next_pass_first(512, 256, false), 768);
    assert_eq!(next_pass_first(2_048, 1, false), 2_048);
    assert_eq!(next_pass_first(2_048, 5, true), 2_048);
    assert_eq!(next_pass_first(2_048, 1, true), 2_048);
}

/// **A pool asked in positions is the same bytes in lane positions** (the probe of 2026-12-05: the 12B with rings on
/// cut 4,223 blocks of a lane, a twenty-first of the bytes the host priced, and refused 8 clients of 2K by 429):
/// `lanes` times the positions, a fit and a whole pool as asked, one lane unchanged, at most `most`; and the lanes of
/// every closed Gemma 4 shape are equally wide, so a whole position is that many lane positions.
///
/// **Mutation caught:** the positions passed through (the probe's pool), scaled for one lane, or past the blocks the
/// table addresses.
#[test]
fn a_pool_asked_in_positions_is_the_same_bytes_in_lane_positions() {
    assert_eq!(
        lane_pool(KvPoolSize::Positions(67_568), 21, usize::MAX).expect("scaled"),
        KvPoolSize::Positions(67_568 * 21)
    );
    assert_eq!(
        lane_pool(KvPoolSize::Positions(67_568), 1, usize::MAX).expect("one lane"),
        KvPoolSize::Positions(67_568)
    );
    assert_eq!(
        lane_pool(KvPoolSize::FitDevice, 21, usize::MAX).expect("a fit"),
        KvPoolSize::FitDevice
    );
    assert_eq!(
        lane_pool(KvPoolSize::Whole, 21, usize::MAX).expect("whole"),
        KvPoolSize::Whole
    );
    // at most the blocks the table addresses: a default E2B start's 26 GB priced at one lane's position was 270,333
    // lane blocks against 131,072, and the load was refused
    let most = BlockTable::MOST_ADDRESSABLE_BLOCKS * LANE_BLOCK;
    assert_eq!(
        lane_pool(KvPoolSize::Positions(1_441_776), 3, most).expect("capped"),
        KvPoolSize::Positions(most)
    );
    for (shape, _) in tenta_execution_artifact::gemma4_text_shapes().expect("the closed shapes") {
        let rows = KvRows::of(&shape).expect("rows");
        let lanes = rows.lanes();
        assert!(
            lanes
                .lanes()
                .iter()
                .all(|lane| lane.rows.len() == lanes.width())
        );
        assert_eq!(lanes.width() * lanes.lanes().len(), rows.rows());
    }
}

/// **An image names its lanes only over rings, and holds a ring seat's blocks at any position**: one a lane (its
/// window, its first row, its rows) for the 12B, none for one lane; a ring seat's image at 2,300 counts every lane's
/// blocks, one lane refuses a position off its grid, and no image holds no position.
///
/// **Mutation caught:** lanes named for one lane, a lane's figures out of order, or one lane's grid not held.
#[test]
fn an_images_lanes_and_blocks_follow_its_pool() {
    let (shape, _) = tenta_execution_artifact::gemma4_text_shapes()
        .expect("the closed shapes")
        .remove(2);
    let lanes = KvRows::of(&shape).expect("rows").lanes();
    let named = image_lanes_of(&lanes).expect("named");
    assert_eq!(named.len(), lanes.lanes().len());
    for (lane, (window, first, rows)) in lanes.lanes().iter().zip(&named) {
        assert_eq!(*window as usize, lane.window.unwrap_or(0));
        assert_eq!(*first as usize, lane.rows.first().copied().unwrap_or(0));
        assert_eq!(*rows as usize, lane.rows.len());
    }
    let one = SeatLanes::one(1, LANE_BLOCK);
    assert!(image_blocks_of(&one, 2_300).is_err());
    assert_eq!(image_blocks_of(&one, 2_304).expect("whole blocks"), 144);
    assert!(image_blocks_of(&one, 0).is_err());
    let rings = gemma(2, 1);
    assert_eq!(
        image_blocks_of(&rings, 2_300).expect("off the grid"),
        rings.image_blocks(2_300)
    );
    assert!(image_blocks_of(&rings, 0).is_err());
}

/// **The marks of ring passes**: none taken on a pool of one lane; a chained pass's marks kept with it and committed
/// only once the chain has drained, none of a pass that did not complete; a commit drops the ring and answers the rows it
/// moved, and starts the seat's chain count again; a seat breaks its chain at [`RING_CHAIN`] passes; the first fault is
/// kept.
///
/// **Mutation caught:** marks committed before the chain drains, a failed pass's marks committed, a chain count never
/// reset or never refused, or a later fault taking the first's place.
#[test]
fn a_rings_marks_wait_for_their_chain_and_a_failed_pass_commits_none() {
    let mut one = SeatLanes::one(2, LANE_BLOCK);
    assert!(RingMarks::take(&mut one, [(0, 16), (1, 32)].into_iter()).is_empty());
    let mut lanes = gemma(2, 1);
    let geometry = CacheGeometry::new(131_072, lanes.regions(), 8, LANE_BLOCK).expect("a geometry");
    let mut table = BlockTable::pooled(geometry, 20 * ring_blocks(1_024, 256, LANE_BLOCK) + 8_200)
        .expect("a pool");
    lanes.reserve(&mut table, 0, 4_096).expect("promised");
    let ring = (0..lanes.lanes())
        .find(|lane| lanes.window(*lane).is_some())
        .expect("a ring");
    lanes.map_and_rows(&mut table, 0, 2_048).expect("mapped");
    let mut rings = RingMarks::new(1);
    assert!(!rings.chain_refused(&lanes, [0].into_iter()));
    // a chained pass whose completion failed: nothing commits, though the chain has drained
    let marks = RingMarks::take(&mut lanes, [(0, 2_048)].into_iter());
    assert_eq!(marks.len(), 1);
    rings.submitted(marks, [0].into_iter());
    assert!(rings.completed(false, true).is_empty());
    assert_eq!(rings.chained(), 0);
    // two chained passes, the first completed and the last not: the chain's marks go with it
    for _ in 0..2 {
        let marks = RingMarks::take(&mut lanes, [(0, 2_048)].into_iter());
        rings.submitted(marks, [0].into_iter());
    }
    assert!(rings.completed(true, false).is_empty());
    assert!(rings.completed(false, true).is_empty());
    assert_eq!(rings.chained(), 0);
    // two chained passes: none commits while one is in flight, both once the chain drains
    for _ in 0..2 {
        let marks = RingMarks::take(&mut lanes, [(0, 2_048)].into_iter());
        rings.submitted(marks, [0].into_iter());
    }
    assert!(rings.completed(true, false).is_empty());
    let marks = rings.completed(true, true);
    assert_eq!(marks.len(), 2);
    assert_eq!(lanes.origin(0, ring), 0);
    let rows = rings
        .commit(&mut lanes, &mut table, marks)
        .expect("committed");
    assert_eq!(lanes.origin(0, ring), 64);
    assert!(rows.iter().any(|row| row.region() == lanes.region(0, ring)));
    // the chain breaks once a block, and a commit starts it again
    for _ in 0..RING_CHAIN {
        assert!(!rings.chain_refused(&lanes, [0].into_iter()));
        rings.submitted(Vec::new(), [0].into_iter());
    }
    assert!(rings.chain_refused(&lanes, [0].into_iter()));
    let _ = rings.completed(true, true);
    let marks = RingMarks::take(&mut lanes, [(0, 2_048)].into_iter());
    let _ = rings
        .commit(&mut lanes, &mut table, marks)
        .expect("committed");
    assert!(!rings.chain_refused(&lanes, [0].into_iter()));
    // never on one lane, however long the chain
    let mut plain = RingMarks::new(2);
    for _ in 0..RING_CHAIN {
        plain.submitted(Vec::new(), [0].into_iter());
    }
    assert!(!plain.chain_refused(&one, [0].into_iter()));
    // the first fault is kept
    assert!(rings.fault().is_none());
    rings.fault_with(&std::io::Error::other("first"));
    rings.fault_with(&std::io::Error::other("second"));
    assert_eq!(rings.fault(), Some("first"));
}

/// **A lane-laid pool's block table is priced at the bytes its table writes** (decision 8): on every closed Gemma 4
/// shape and one lane, over windows on and off the block grid, the figure is `BlockTable::to_le_bytes` of a pooled table
/// over the seats' lane regions; a block of no positions is refused.
///
/// **Mutation caught:** a table priced for the seats alone, the slack entry left out, or the window rounded down.
#[test]
fn a_lane_tables_bytes_are_what_its_table_writes() {
    let mut widths: Vec<usize> = tenta_execution_artifact::gemma4_text_shapes()
        .expect("the closed shapes")
        .into_iter()
        .map(|(shape, _)| KvRows::of(&shape).expect("rows").lanes().lanes().len())
        .collect();
    widths.push(1);
    for lanes in widths {
        for (seats, window) in [
            (1, 4_096_usize),
            (8, 32_768),
            (32, 131_072),
            (3, 1_000),
            (0, 17),
        ] {
            let geometry = CacheGeometry::new(
                window.div_ceil(LANE_BLOCK) * LANE_BLOCK,
                seats.max(1) * lanes,
                1,
                LANE_BLOCK,
            )
            .expect("a geometry");
            let table = BlockTable::pooled(geometry, 1).expect("a table");
            assert_eq!(
                block_table_bytes(seats, lanes, window, LANE_BLOCK).expect("priced"),
                table.to_le_bytes().len() as u64,
                "{lanes} lanes, {seats} seats, {window} positions"
            );
        }
    }
    assert!(block_table_bytes(1, 1, 4_096, 0).is_err());
}

/// **A released seat forgets its chain count, and only its own**: a request whose [`RING_CHAIN`] chained passes failed
/// before the chain drained left the seat refused a chain; once the seat is released and its count forgotten, its next
/// request chains again while another seat's count stands. The pass still on the card keeps its marks: committed beside
/// the next request, the released request's stale mark drops nothing of it and refuses nothing, and the other seat's mark
/// drops its ring.
///
/// **Mutation caught:** a count kept across the release, every seat's count forgotten, or the chain's marks dropped with the
/// count.
#[test]
fn a_released_seat_forgets_its_chain_count() {
    let mut lanes = gemma(2, 2);
    let geometry = CacheGeometry::new(131_072, lanes.regions(), 8, LANE_BLOCK).expect("a geometry");
    let mut table = BlockTable::pooled(
        geometry,
        2 * (20 * ring_blocks(1_024, 256, LANE_BLOCK) + 8_200),
    )
    .expect("a pool");
    let ring = (0..lanes.lanes())
        .find(|lane| lanes.window(*lane).is_some())
        .expect("a ring");
    for seat in 0..2 {
        lanes.reserve(&mut table, seat, 4_096).expect("promised");
        lanes.map_and_rows(&mut table, seat, 2_048).expect("mapped");
    }
    let mut rings = RingMarks::new(2);
    for _ in 1..RING_CHAIN {
        rings.submitted(Vec::new(), [0, 1].into_iter());
    }
    let marks = RingMarks::take(&mut lanes, [(0, 2_048), (1, 2_048)].into_iter());
    rings.submitted(marks, [0, 1].into_iter());
    // every round but the last failed before the chain drained: no commit, so no count was reset
    for _ in 1..RING_CHAIN {
        assert!(rings.completed(false, false).is_empty());
    }
    assert_eq!(rings.chained(), 1);
    assert!(rings.chain_refused(&lanes, [0].into_iter()));
    assert!(rings.chain_refused(&lanes, [1].into_iter()));
    let _released = lanes.release(&mut table, 0).expect("released");
    rings.forget(0);
    assert!(
        !rings.chain_refused(&lanes, [0].into_iter()),
        "seat 0 chains again"
    );
    assert!(
        rings.chain_refused(&lanes, [1].into_iter()),
        "seat 1's count stands"
    );
    // seat 0's next request, then the last round lands and the chain drains
    lanes.reserve(&mut table, 0, 4_096).expect("promised again");
    lanes
        .map_and_rows(&mut table, 0, 2_048)
        .expect("mapped again");
    let marks = rings.completed(true, true);
    assert_eq!(marks.len(), 2, "the chain's marks stayed with it");
    let _rows = rings
        .commit(&mut lanes, &mut table, marks)
        .expect("a stale mark refuses nothing");
    assert_eq!(lanes.origin(0, ring), 0, "the stale mark dropped nothing");
    assert_eq!(lanes.origin(1, ring), 64, "seat 1's mark dropped its ring");
    assert!(!rings.chain_refused(&lanes, [0, 1].into_iter()));
}
