// =============================================================================
// File: park_store_tests.rs
// Description: Host tests of a parked-seat store's ranges: first fit, a give-back joined to its neighbours and reused,
//              a fragmented store answering the miss, and the store's bytes never passed.
// Example: cargo test -p tenta-pool-runtime park_store_tests
// =============================================================================

#![allow(clippy::unwrap_used)]

use crate::park_store::{ParkRange, ParkRanges};

/// Whether `held` lie inside `[0, store)` and overlap no other.
fn disjoint_inside(held: &[&ParkRange], store: u64) -> bool {
    held.iter()
        .all(|range| range.offset() + range.bytes() <= store)
        && held.iter().enumerate().all(|(index, range)| {
            held.iter().skip(index + 1).all(|other| {
                range.offset() + range.bytes() <= other.offset()
                    || other.offset() + other.bytes() <= range.offset()
            })
        })
}

/// **Parked seats of any size take free ranges first fit, a range given back is joined and reused, and a store whose
/// free bytes lie in no range long enough is a miss**: a store of 100 bytes takes 30, 20 and 40 at 0, 30 and 50 (10
/// free at the end); 41 is a miss; the 20 at 30 given back is reused by 15 at 30, which leaves 5 there and 10 at the
/// end, so 12 is a miss with 15 free (fragmented); the 30 at 0 given back joins nothing (15 at 30 is held), then the 15
/// at 30 joins both its sides, and 50 fits at 0 again. Every range held lies inside the store and overlaps no other,
/// and the free bytes are the store less what is held. No byte and a store of none are misses.
///
/// **Mutations (run).** Take the free range's end instead of its start, keep the free list unjoined, or answer a range
/// that passes the store: the offsets, the 50 that fits again or the bounds fail.
#[test]
fn parked_ranges_are_taken_first_fit_given_back_joined_and_a_fragmented_store_misses() {
    let mut store = ParkRanges::new(100);
    let first = store.take(30).unwrap();
    let second = store.take(20).unwrap();
    let third = store.take(40).unwrap();
    assert_eq!(
        [first.offset(), second.offset(), third.offset()],
        [0, 30, 50]
    );
    assert_eq!(store.free_bytes(), 10);
    assert_eq!(store.take(41), None, "no free range is that long");
    assert_eq!(store.take(11), None);

    store.give(second);
    assert_eq!(store.free_bytes(), 30);
    let reused = store.take(15).unwrap();
    assert_eq!(reused.offset(), 30, "the freed range, first fit");
    assert_eq!(store.free_bytes(), 15);
    assert_eq!(
        store.take(12),
        None,
        "15 bytes free in a range of 5 and one of 10"
    );
    assert!(disjoint_inside(&[&first, &reused, &third], store.bytes()));

    store.give(first);
    assert_eq!(store.free_bytes(), 45);
    let low = store.take(30).unwrap();
    assert_eq!(low.offset(), 0);
    store.give(low);
    store.give(reused);
    assert_eq!(store.free_bytes(), 60);
    let joined = store.take(50).unwrap();
    assert_eq!(
        joined.offset(),
        0,
        "0..30, 30..45 and 45..50 joined into one range"
    );
    assert!(disjoint_inside(&[&joined, &third], store.bytes()));
    assert_eq!(store.free_bytes(), 10, "the end's 10 alone");

    store.give(third);
    store.give(joined);
    assert_eq!(store.free_bytes(), 100);
    let whole = store.take(100).unwrap();
    assert_eq!((whole.offset(), whole.bytes()), (0, 100), "one range again");
    assert_eq!(store.take(0), None, "no byte");
    assert_eq!(ParkRanges::new(0).take(1), None, "a store of nothing");
}

/// **The store's bytes are never passed and nothing is lost over many parks and drops**: parks of sizes 1 to 37 into
/// a store of 1,000, every fourth one dropped as it goes and the rest dropped oldest first at the end, hold disjoint
/// ranges inside the store at every step, the free bytes always the store less what is held, and the store is one
/// free range of 1,000 at the end.
///
/// **Mutation (run).** Give a range back without joining it to the range after it: the last take of 1,000 misses.
#[test]
fn a_store_parked_and_dropped_many_times_never_passes_its_bytes() {
    const STORE: u64 = 1_000;
    let mut store = ParkRanges::new(STORE);
    let mut held: Vec<ParkRange> = Vec::new();
    for round in 0_u64..200 {
        let bytes = round % 37 + 1;
        if let Some(range) = store.take(bytes) {
            held.push(range);
        }
        if round % 4 == 3 && !held.is_empty() {
            let at = (round as usize * 7) % held.len();
            store.give(held.swap_remove(at));
        }
        let refs: Vec<&ParkRange> = held.iter().collect();
        assert!(disjoint_inside(&refs, STORE), "round {round}");
        assert_eq!(
            store.free_bytes() + held.iter().map(ParkRange::bytes).sum::<u64>(),
            STORE,
            "round {round}"
        );
    }
    for range in held.drain(..) {
        store.give(range);
    }
    assert_eq!(store.take(STORE).map(|range| range.bytes()), Some(STORE));
}
