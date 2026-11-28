// =============================================================================
// File: spill_order_tests.rs
// Description: Host tests of the one spill order (ADR-0069 section 3, slice 2b-5): the four classes and their order, the keep tails and a moving seat left out, a pinned asker, and the import's road with no asker.
// Example: cargo test -p tenta-pool-runtime spill_order
// =============================================================================

use crate::spill_order::{SeatHold, spill_order};

/// A seat holding `before` blocks below its tail, last mapped at `last_mapped`.
fn hold(seat: usize, before: usize, promised: bool, pinned: bool, last_mapped: u64) -> SeatHold {
    SeatHold {
        seat,
        before,
        promised,
        pinned,
        tiered: false,
        moving: false,
        last_mapped,
    }
}

/// **The four classes in their order** (ADR-0069 section 3): idle unpinned seats, the asker's own
/// blocks below the block its step writes, the live unpinned seats, the pinned seats idle or live,
/// each class least recently mapped first (ties by seat). **Mutation caught:** the idle and live
/// seats merged into one list, the asker first, a pinned idle seat among the idle ones, a class
/// ordered by seat or most recent first, or the asker counted in another class.
#[test]
fn spill_order_the_four_classes_in_their_order() {
    let holds = [
        hold(0, 5, true, false, 40),  // the asker: never a class but its own
        hold(1, 3, false, false, 30), // idle, mapped late
        hold(2, 4, true, false, 10),  // live
        hold(3, 2, false, true, 5),   // pinned idle
        hold(4, 6, false, false, 20), // idle, mapped early
        hold(5, 1, true, true, 1),    // pinned live, the least recent of all
        hold(6, 7, true, false, 10),  // live, ties seat 2 by recency
    ];
    let order = spill_order(Some((0, 9)), &holds);
    assert_eq!(order.idle, [(4, 6), (1, 3)]);
    assert_eq!(order.own, [(0, 9)]);
    assert_eq!(order.live, [(2, 4), (6, 7)]);
    assert_eq!(order.pinned, [(5, 1), (3, 2)]);
    assert!(order.gives.is_empty(), "no table tiers a request");
    assert_eq!(
        order.classes(),
        [
            &order.idle[..],
            &order.gives[..],
            &order.own[..],
            &order.live[..],
            &order.pinned[..]
        ]
    );
}

/// **The tiered request gives way before the asker's own blocks** (decision 9 of the amendment
/// of 2026-11-23): live, its blocks above its floor are a class of their own between the idle
/// seats and the asker, pinned or not (the table counts them in every other request's room);
/// idle, it is an idle seat as any; asking itself, it is the asker and gives its own. The import's
/// one list reads it among the unpinned seats.
///
/// **Mutation caught:** the tiered request left among the live seats (a card-only asker spills
/// its own blocks first), a pinned one put behind every seat, an idle one given a class, or the
/// tiered asker listed twice.
#[test]
fn spill_order_the_tiered_request_gives_before_the_askers_own() {
    let tiered = |seat, before, promised, pinned, last_mapped| SeatHold {
        tiered: true,
        ..hold(seat, before, promised, pinned, last_mapped)
    };
    let others = [
        hold(0, 5, true, false, 40),  // the asker
        hold(1, 3, false, false, 30), // idle
        hold(2, 4, true, false, 10),  // live
    ];
    for pinned in [false, true] {
        let mut holds = others.to_vec();
        holds.push(tiered(3, 9, true, pinned, 1));
        let order = spill_order(Some((0, 2)), &holds);
        assert_eq!(order.idle, [(1, 3)]);
        assert_eq!(order.gives, [(3, 9)], "pinned={pinned}");
        assert_eq!(order.unpinned(), [(3, 9), (2, 4), (1, 3)]);
        assert!(order.pinned.is_empty());
        assert_eq!((order.own, order.live), (vec![(0, 2)], vec![(2, 4)]));
    }
    // idle, it is an idle seat; asking, it is the asker
    let mut holds = others.to_vec();
    holds.push(tiered(3, 9, false, false, 1));
    let order = spill_order(Some((0, 2)), &holds);
    assert_eq!((order.idle, order.gives), (vec![(3, 9), (1, 3)], vec![]));
    let mut holds = others.to_vec();
    holds.push(tiered(3, 9, true, false, 1));
    let order = spill_order(Some((3, 7)), &holds);
    assert_eq!((order.gives, order.own), (vec![], vec![(3, 7)]));
    assert_eq!(order.live, [(2, 4), (0, 5)]);
}

/// **A keep tail and a moving seat are never spilled**: a seat with nothing below its tail
/// (`before` zero) and a seat a move holds are in no class. **Mutation caught:** either kept.
#[test]
fn spill_order_leaves_the_keep_tails_and_a_moving_seat_out() {
    let mut moving = hold(2, 8, false, false, 1);
    moving.moving = true;
    let holds = [
        hold(1, 0, false, false, 2),
        moving,
        hold(3, 0, true, true, 3),
        hold(4, 2, true, false, 4),
    ];
    let order = spill_order(None, &holds);
    assert!(order.idle.is_empty());
    assert!(order.own.is_empty(), "no asker, no own class");
    assert_eq!(order.live, [(4, 2)]);
    assert!(order.pinned.is_empty());
}

/// **A pinned asker's own blocks are its own class, pinned or not** (ADR-0069 section 3's second
/// class): before the live seats and after the idle ones; AMD's roads before 2b-5 sent them after
/// every unpinned seat. **Mutation caught:** a pinned asker moved behind the live seats or into the
/// pinned class, or left out.
#[test]
fn spill_order_a_pinned_asker_spills_its_own_second() {
    let holds = [
        hold(0, 5, true, true, 1),
        hold(1, 3, false, false, 2),
        hold(2, 4, true, false, 3),
    ];
    let order = spill_order(Some((0, 4)), &holds);
    assert_eq!(order.idle, [(1, 3)]);
    assert_eq!(order.own, [(0, 4)]);
    assert_eq!(order.live, [(2, 4)]);
    assert!(
        order.pinned.is_empty(),
        "the asker is never in the pinned class"
    );
}

/// **The import's road has no asker** and takes the keep tail from every unpinned seat least
/// recently mapped first, idle and live as one list ([`crate::SpillOrder::unpinned`]), then the
/// pinned ones: what AMD's import road read before the order existed. **Mutation caught:** the
/// list idle then live instead of by recency, or a pinned seat in it.
#[test]
fn spill_order_the_imports_road_reads_every_unpinned_seat_by_recency() {
    let holds = [
        hold(0, 1, true, false, 3),
        hold(1, 2, false, false, 4),
        hold(2, 3, true, true, 1),
        hold(3, 4, false, false, 2),
    ];
    let order = spill_order(None, &holds);
    assert_eq!(order.idle, [(3, 4), (1, 2)]);
    assert_eq!(order.live, [(0, 1)]);
    assert_eq!(order.unpinned(), [(3, 4), (0, 1), (1, 2)]);
    assert_eq!(order.pinned, [(2, 3)]);
}
