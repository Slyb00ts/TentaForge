// =============================================================================
// File: deep_roads_tests.rs
// Description: Host tests of the roads between a host store and its deep slots (ADR-0069 amendment of 2026-11-23, step 2) over the spill roads' scripted host: the rise before a step, the sink for a rise or a spill with no store slot, the sink ahead of need.
// Example: cargo test -p tenta-pool-runtime deep_roads
// =============================================================================

use crate::spill_roads_tests::{Host, host, host_over, land};
use crate::*;
use tenta_cache::kv_table::KvTable;

/// The host's whole table.
fn table(host: &mut Host) -> &mut tenta_cache::BlockTable {
    match &mut host.pool.table {
        KvTable::Whole(table) => table,
        KvTable::Sliced { .. } => unreachable!("a whole pool"),
    }
}

/// Seat `seat` maps `blocks` blocks in all.
fn map(host: &mut Host, seat: usize, blocks: usize) {
    table(host)
        .map_through(seat, blocks * 16)
        .expect("the seat's blocks");
}

/// Up to `count` blocks of `seat` below block `before` spilled into the store and committed.
fn spill(host: &mut Host, seat: usize, before: usize, count: usize) {
    {
        let (pool, mut device) = host.spill_parts();
        assert_eq!(
            pool.start_spill_job(&mut device, &[(seat, before)], count, SpillCause::Step),
            Ok(count)
        );
    }
    land(host);
    SeatPool::advance_spill_jobs(host).expect("committed");
}

/// Up to `count` store slots of `seat` sunk and committed (by a settle: a sink is committed at a
/// word's start only).
fn sink(host: &mut Host, seat: usize, count: usize) {
    {
        let (pool, mut device) = host.spill_parts();
        assert_eq!(
            pool.start_sink_job(&mut device, &[(seat, usize::MAX)], count),
            Ok(count)
        );
    }
    land(host);
    SeatPool::settle(host, false).expect("committed");
}

/// `seat`'s blocks in deep slots.
fn deep(host: &Host, seat: usize) -> usize {
    host.pool.table.deep_held(seat).expect("a seat")
}

/// **A host whose store is full of three seats' blocks while seat 0's six oldest blocks are deep**:
/// seats 0 to 3 hold 8 blocks each, the two newest of seats 0, 1 and 2 and the four newest of seat
/// 3 on the card (6 of 16 card blocks free), the store's 16 slots hold seat 1's six, seat 2's six
/// and seat 3's four, and `deep_slots` deep slots hold seat 0's six.
fn full_store(deep_slots: usize) -> Host {
    let mut host = host([8, 0, 0, 0], Some(SpillRoad::CopyQueueJobs));
    spill(&mut host, 0, 6, 6);
    table(&mut host)
        .add_deep_store(deep_slots)
        .expect("deep slots");
    sink(&mut host, 0, 6);
    for (seat, spilled) in [(1, 6), (2, 6), (3, 4)] {
        map(&mut host, seat, 8);
        spill(&mut host, seat, 6, spilled);
    }
    assert_eq!(
        (
            host.pool.store_room(),
            deep(&host, 0),
            host.pool.table.deep_free()
        ),
        (0, 6, deep_slots - 6)
    );
    host
}

/// **A seat's deep blocks rise before its step, and a step that skipped the rise maps nothing**
/// (decision 3): the road plans one rise for the seat's deep blocks and answers `InFlight`; asked
/// again while the job copies it plans nothing more; once the job landed it commits it and answers
/// `Whole`. A room asked for a seat still holding a deep block answers the manager's fault. A
/// table without deep slots answers `Whole` at its first read.
///
/// **Mutation caught:** a second rise planned for blocks already rising, `Whole` answered while a
/// block is deep, the landed rise not committed by the road, the room given to a seat with a deep
/// block, or a job advanced on a table without deep slots.
#[test]
fn deep_roads_a_seats_deep_blocks_rise_before_its_step() {
    let mut bare = host([4, 4, 0, 0], Some(SpillRoad::CopyQueueJobs));
    spill(&mut bare, 0, 2, 2);
    let log = bare.compute.log.len();
    assert_eq!(
        SeatPool::rise_before_step(&mut bare, 0, &[0]),
        Ok(StepRise::Whole)
    );
    assert_eq!(bare.compute.log.len(), log);

    let mut host = host([4, 4, 0, 0], Some(SpillRoad::CopyQueueJobs));
    spill(&mut host, 0, 2, 2);
    table(&mut host).add_deep_store(8).expect("deep slots");
    assert_eq!(
        SeatPool::rise_before_step(&mut host, 0, &[0]),
        Ok(StepRise::Whole)
    );
    sink(&mut host, 0, 2);
    assert_eq!(
        SeatPool::card_room_for(&mut host, 0, 64, 80, &[]),
        Err(
            "seat 0's step asked its card room with 2 of its blocks below the host store: the \
             device raises them before the step"
                .to_owned()
        )
    );
    assert_eq!(
        SeatPool::rise_before_step(&mut host, 0, &[0]),
        Ok(StepRise::InFlight {
            rising: 2,
            waiting: 0
        })
    );
    assert_eq!(
        SeatPool::rise_before_step(&mut host, 0, &[0]),
        Ok(StepRise::InFlight {
            rising: 2,
            waiting: 0
        })
    );
    assert_eq!(
        (host.pool.spill_jobs.len(), host.pool.spill_jobs.started),
        (1, 3),
        "one rise, after the spill and the sink"
    );
    assert_eq!(host.pool.rising_slots(0), 2);
    assert_eq!(host.pool.rising_slots(1), 0);
    land(&mut host);
    assert_eq!(
        SeatPool::rise_before_step(&mut host, 0, &[0]),
        Ok(StepRise::Whole)
    );
    assert_eq!((deep(&host, 0), host.pool.table.store_held()), (0, 2));
    // seat 0 holds four blocks; a fifth is free on the card
    assert_eq!(SeatPool::card_room_for(&mut host, 0, 64, 80, &[]), Ok(()));
}

/// **A rise that finds no store slot sinks other seats' slots, idle seats first and never the
/// asker's** (decision 4): seat 0's six deep blocks come back through two free deep slots, two at
/// a time, each round sinking an idle seat's store slots while the live seat keeps its own, until
/// the seat is whole.
///
/// **Mutation caught:** the asker's own slots or a step member's sunk, a live seat's slots sunk
/// before an idle seat's, slots sunk for blocks a sink in flight already frees a slot for, or the
/// road stalled with deep room free.
#[test]
fn deep_roads_a_rise_with_no_store_slot_sinks_other_seats_never_the_askers() {
    // deep room for all six: one sink of six, and the seat asked again asks no second
    let mut roomy = full_store(20);
    for _ in 0..2 {
        assert_eq!(
            SeatPool::rise_before_step(&mut roomy, 0, &[0]),
            Ok(StepRise::InFlight {
                rising: 0,
                waiting: 6
            })
        );
        assert_eq!(
            (roomy.pool.spill_jobs.len(), roomy.pool.sinking_slots()),
            (1, 6)
        );
    }
    // a seat of the same step never sinks for it: with seats 1, 2 and 3 all in seat 0's step
    // nothing can give, and the road answers the room short
    let mut batch = full_store(20);
    assert!(SeatPool::rise_before_step(&mut batch, 0, &[0, 1, 2, 3]).is_err());
    assert!(batch.pool.spill_jobs.is_empty());
    let mut host = full_store(8);
    // seat 1 is in a request: the idle seats 2 and 3 give first
    host.pool.granted[1] = 64;
    assert_eq!(
        SeatPool::rise_before_step(&mut host, 0, &[0]),
        Ok(StepRise::InFlight {
            rising: 0,
            waiting: 6
        })
    );
    assert_eq!(
        (host.pool.sinking_slots(), host.pool.rising_slots(0)),
        (2, 0),
        "two deep slots are free: two store slots sink"
    );
    // asked again before it landed: the two sinking slots are not asked twice
    assert_eq!(
        SeatPool::rise_before_step(&mut host, 0, &[0]),
        Ok(StepRise::InFlight {
            rising: 0,
            waiting: 6
        })
    );
    assert_eq!(host.pool.spill_jobs.len(), 1);
    let mut rounds = 0;
    loop {
        // the next word: what landed is settled, then the seat asks again
        land(&mut host);
        SeatPool::settle(&mut host, false).expect("settled");
        // (the seat itself is of its step whether listed or not)
        let answer = SeatPool::rise_before_step(&mut host, 0, &[]).expect("a rise");
        assert_eq!(deep(&host, 1), 0, "the live seat keeps its store slots");
        if answer == StepRise::Whole {
            break;
        }
        rounds += 1;
        assert!(rounds < 16, "the swap makes progress: {answer:?}");
    }
    assert_eq!(
        (
            deep(&host, 0),
            deep(&host, 2) + deep(&host, 3),
            host.pool.store_room()
        ),
        (0, 6, 0),
        "seat 0 is whole in the store and the idle seats gave six slots"
    );
    assert_eq!(
        deep(&host, 2),
        6,
        "the least recently used idle seat gave first"
    );
}

/// **The sink's order is idle, then live, then pinned, and a seat's own step never sinks it**: with
/// seat 1 in a request, seat 2 idle and seat 3 pinned, three sinks of six take the idle seat's
/// slots, then the live seat's, then the pinned seat's as far as deep slots are free. And a seat
/// whose own store slots are the only ones that could give never sinks them, listed in its step or
/// not: they go up, onto the card's two free blocks past the low mark (the exchange's fill), two of
/// its deep blocks rise into the slots they left, and with the card at its mark and every other
/// seat a move's, the two that rose take the mark's own two blocks (nothing else moves, so the
/// road's last fill) and the last two rise: the seat is whole with no slot of its own sunk.
///
/// **Mutation caught:** a live or pinned seat's slots sunk before an idle seat's, a pinned seat's
/// before a live seat's, the rising seat's own store slots sunk for its own rise, or no last fill
/// (the road refusing a seat the card's mark would hold).
#[test]
fn deep_roads_the_sink_order_is_idle_then_live_then_pinned_and_never_the_steps_own() {
    let mut host = full_store(20);
    host.pool.granted[1] = 64;
    host.pool.pin_seat(3, true);
    for (planned, sunk) in [(6, [0, 6, 0]), (6, [6, 6, 0]), (2, [6, 6, 2])] {
        assert_eq!(SeatPool::sink_for_room(&mut host, &[0], 6), Ok(planned));
        land(&mut host);
        SeatPool::settle(&mut host, false).expect("settled");
        assert_eq!([deep(&host, 1), deep(&host, 2), deep(&host, 3)], sunk);
    }

    // seat 0 holds two store slots and four deep blocks; every other seat a move holds
    let mut own = host_of_one();
    own.holds.extend([1, 2, 3]);
    assert_eq!(
        SeatPool::rise_before_step(&mut own, 0, &[]),
        Ok(StepRise::InFlight {
            rising: 0,
            waiting: 4
        })
    );
    assert_eq!(
        (
            own.pool.spill_jobs.len(),
            own.pool.filling_slots(0),
            own.pool.sinking_slots(),
            deep(&own, 0)
        ),
        (1, 2, 0, 4),
        "its own two store slots go up, never down"
    );
    let mut answers = Vec::new();
    for _ in 0..8 {
        land(&mut own);
        SeatPool::settle(&mut own, false).expect("settled");
        assert!(deep(&own, 0) <= 4);
        let answer = SeatPool::rise_before_step(&mut own, 0, &[]).expect("no room short");
        answers.push((deep(&own, 0), own.pool.table.free_blocks()));
        if answer == StepRise::Whole {
            break;
        }
    }
    assert_eq!(
        answers,
        [(4, 2), (2, 0), (2, 0), (0, 0)],
        "two rise into the slots the fill left; with nothing else moving the mark's two blocks \
         take them in the same ask; the last two rise"
    );
}

/// The blocks of `seat` on the card.
fn on_card(host: &Host, seat: usize) -> usize {
    let held = host.pool.table.held(seat).expect("a seat");
    let from = host.pool.table.store_base();
    host.pool
        .table
        .region_blocks(seat, held)
        .expect("its blocks")
        .iter()
        .filter(|&&block| (block as usize) < from)
        .count()
}

/// **A host whose seat 0 is larger than the store can take**: seat 0 holds 16 blocks, two on the
/// card and 14 deep; seat 1, a member of its step, holds six store slots (no step sinks its own
/// members); the idle seat 2 holds two store slots and six card blocks, the idle seat 3 four card
/// blocks. The card has two blocks free (its low mark), the store eight slots, the tier `deep`
/// slots.
fn larger_than_the_store(deep_slots: usize) -> Host {
    let mut host = host([16, 0, 0, 0], Some(SpillRoad::CopyQueueJobs));
    spill(&mut host, 0, 14, 14);
    table(&mut host)
        .add_deep_store(deep_slots)
        .expect("deep slots");
    sink(&mut host, 0, 14);
    map(&mut host, 1, 8);
    spill(&mut host, 1, 6, 6);
    map(&mut host, 2, 8);
    spill(&mut host, 2, 6, 2);
    map(&mut host, 3, 4);
    assert_eq!(
        (
            host.pool.table.free_blocks(),
            host.pool.store_room(),
            deep(&host, 0),
            on_card(&host, 0)
        ),
        (2, 8, 14, 2)
    );
    host
}

/// **A seat larger than the store rises by the exchange** (the amendment's open limit of
/// 2026-11-23, AMD's card run: `seat 1's step needs 464 of its blocks raised ... the store has no
/// slot`): seat 0's 14 deep blocks pass the store's eight free slots and the two another idle
/// seat's sink frees, and a member of its step holds the other six. The first ask sinks the idle
/// seat's two slots, spills four of the idle seats' card blocks into the store **before** the rise
/// takes the four slots left, and asked again in flight it starts nothing more. Word after word
/// the spilled blocks sink, the seat's own store blocks are filled onto the card blocks they left,
/// and the seat ends whole on the card and in the store, with the member's slots untouched and the
/// card's low mark free.
///
/// **Mutation caught:** no exchange (the road answers the room short for ever, the limit as it
/// was), the rise taking the free slots before the exchange's spill (the store fills with the
/// seat's own blocks and nothing leaves the card), the blocks on their way not counted (a second
/// spill asked in flight), a spill past the free deep slots (blocks that can never sink hold the
/// store), or a member of the step spilled or sunk.
#[test]
fn deep_roads_a_seat_larger_than_the_store_rises_by_an_exchange_over_the_card() {
    let mut host = larger_than_the_store(32);
    let exchanges = |host: &Host| {
        host.pool
            .spill_jobs
            .iter()
            .filter(|job| job.cause() == SpillCause::Exchange)
            .count()
    };
    for _ in 0..2 {
        assert_eq!(
            SeatPool::rise_before_step(&mut host, 0, &[0, 1]),
            Ok(StepRise::InFlight {
                rising: 4,
                waiting: 10
            })
        );
        assert_eq!(
            (
                host.pool.sinking_slots(),
                host.pool.exchanging_blocks(),
                host.pool.rising_slots(0),
                exchanges(&host),
                host.pool.store_room()
            ),
            (2, 4, 4, 1, 0),
            "one sink of two, one spill of four before the rise of four"
        );
    }
    let mut rounds = 0;
    let mut filled = false;
    loop {
        land(&mut host);
        SeatPool::settle(&mut host, false).expect("settled");
        let answer = SeatPool::rise_before_step(&mut host, 0, &[0, 1]).expect("no room short");
        filled |= host.pool.filling_slots(0) > 0;
        assert_eq!(
            (deep(&host, 1), on_card(&host, 1)),
            (0, 2),
            "the member of the step neither sinks nor spills"
        );
        if answer == StepRise::Whole {
            break;
        }
        rounds += 1;
        assert!(rounds < 16, "the exchange makes progress: {answer:?}");
    }
    assert!(filled, "the seat's own store blocks went up onto the card");
    assert_eq!(
        (deep(&host, 0), on_card(&host, 0), host.pool.table.held(0)),
        (0, 6, Ok(16)),
        "whole: six blocks on the card, ten in the store"
    );
    assert_eq!(
        (
            deep(&host, 2) + deep(&host, 3),
            on_card(&host, 2) + on_card(&host, 3),
            host.pool.table.free_blocks(),
            host.pool.store_room()
        ),
        (6, 6, 2, 0),
        "the idle seats gave two store slots and four card blocks, and the low mark is free"
    );

    // **the blocks on their way are counted**: the sink lands and is settled while the spill still
    // copies, so two store slots are free; they are the rise's (the four blocks leaving the card
    // already cover what the card owes), and no second spill is asked
    let mut slow = larger_than_the_store(32);
    let before = slow.queue.copy.submitted;
    SeatPool::rise_before_step(&mut slow, 0, &[0, 1]).expect("in flight");
    slow.queue.copy.completed = before + 1;
    SeatPool::settle(&mut slow, false).expect("settled");
    assert_eq!(
        (slow.pool.store_room(), slow.pool.exchanging_blocks()),
        (2, 4),
        "the sink landed alone"
    );
    assert_eq!(
        SeatPool::rise_before_step(&mut slow, 0, &[0, 1]),
        Ok(StepRise::InFlight {
            rising: 6,
            waiting: 8
        })
    );
    assert_eq!(
        (slow.pool.exchanging_blocks(), exchanges(&slow)),
        (4, 1),
        "no second spill beside the one in flight"
    );

    // the deep slots bound the spill: with one deep slot free past the seat's own 14 and the
    // other seat's two, one block leaves the card at a time
    let mut tight = larger_than_the_store(17);
    SeatPool::rise_before_step(&mut tight, 0, &[0, 1]).expect("in flight");
    assert_eq!(
        (tight.pool.sinking_slots(), tight.pool.exchanging_blocks()),
        (2, 1),
        "one deep slot is free after the sink's two: one block is spilled for it"
    );
}

/// **A host whose seat 0 holds two store slots and four deep blocks beside a full store**: seat
/// 0's six oldest blocks spilled and four of them sunk into six deep slots (two free), then seats
/// 1 and 2 spill six each and seat 3 two, so the store's 16 slots are held.
fn host_of_one() -> Host {
    let mut host = host([8, 0, 0, 0], Some(SpillRoad::CopyQueueJobs));
    spill(&mut host, 0, 6, 6);
    table(&mut host).add_deep_store(6).expect("deep slots");
    sink(&mut host, 0, 4);
    for (seat, spilled) in [(1, 6), (2, 6), (3, 2)] {
        map(&mut host, seat, 8);
        spill(&mut host, seat, 6, spilled);
    }
    assert_eq!(
        (
            host.pool.store_room(),
            deep(&host, 0),
            host.pool.table.deep_free()
        ),
        (0, 4, 2)
    );
    host
}

/// **A rise that can neither start nor be made room for answers the pool's room refusal**: every
/// deep slot holds the asker's own blocks and every store slot another seat's, so nothing swaps
/// (the module's known limit) and the host's room road is asked, by the pool's sentence.
///
/// **Mutation caught:** `InFlight` answered with nothing in flight (a step that would wait for
/// ever), or a reworded sentence.
#[test]
fn deep_roads_a_rise_nothing_can_make_room_for_answers_the_room_short() {
    let mut host = full_store(6);
    assert_eq!(
        SeatPool::rise_before_step(&mut host, 0, &[0]),
        Err(
            "pool_room_short: seat 0's step needs 6 of its blocks raised from below the host \
             store and the store has no slot for them now landing=0 bytes_short=0"
                .to_owned()
        )
    );
    assert!(host.pool.spill_jobs.is_empty());
    assert!(
        host.pool.rise_owed(0),
        "a rise refused for room is still owed its step"
    );
}

/// **A seat refused for room keeps its slots against the sink ahead until it steps or is
/// released** (AMD's card run of 2026-12-03 with a 256-slot store: a seat taken off the list at its
/// room refusal had 34 of its store slots sunk ahead at the next settle, rose them again, was
/// refused again, 34,000 times in 120 s). Seat 0, unpromised, holds two card blocks and 12 deep
/// blocks behind a six-slot store, the card held whole by promised seats: its first rise fills the
/// store, its next ask is refused for room, and the settles after it sink nothing of it while it
/// waits; released, it is forgotten.
///
/// **Mutation caught:** the seat taken off the list at its room refusal (its slots sink ahead), or
/// kept past its release.
#[test]
fn deep_roads_a_seat_refused_for_room_keeps_its_slots_until_it_steps() {
    let mut host = host_over(256, 16, 6, [14, 0, 0, 0], Some(SpillRoad::CopyQueueJobs));
    table(&mut host).add_deep_store(16).expect("deep slots");
    spill(&mut host, 0, 6, 6);
    sink(&mut host, 0, 6);
    spill(&mut host, 0, 12, 6);
    sink(&mut host, 0, 6);
    for (seat, blocks) in [(1, 5), (2, 5), (3, 4)] {
        map(&mut host, seat, blocks);
        host.pool.granted[seat] = 64;
    }
    assert_eq!(
        (
            host.pool.table.free_blocks(),
            host.pool.store_room(),
            deep(&host, 0)
        ),
        (0, 6, 12)
    );
    SeatPool::settle(&mut host, true).expect("settled");
    assert_eq!(
        SeatPool::rise_before_step(&mut host, 0, &[0]),
        Ok(StepRise::InFlight {
            rising: 6,
            waiting: 6
        })
    );
    land(&mut host);
    SeatPool::settle(&mut host, true).expect("settled");
    assert!(
        SeatPool::rise_before_step(&mut host, 0, &[0])
            .is_err_and(|refusal| refusal.starts_with("pool_room_short: seat 0's step needs 6")),
        "the store full of its own blocks and the card of promised seats"
    );
    for word in 0..4 {
        SeatPool::settle(&mut host, true).expect("settled");
        assert_eq!(
            (
                host.pool.sinking_slots(),
                deep(&host, 0),
                host.pool.rise_owed(0)
            ),
            (0, 6, true),
            "word {word}: nothing of the waiting seat sinks ahead"
        );
    }
    table(&mut host).release(0).expect("released");
    SeatPool::settle(&mut host, true).expect("settled");
    assert!(!host.pool.rise_owed(0), "released, it is forgotten");
}

/// **A step whose spill finds no store slot sinks other seats' slots and names them in its
/// sentence**: seat 3 needs two card blocks, the card is full, the idle seat 2 has blocks to spill
/// and the store no slot. The road starts one sink of the other seats' slots (never seat 3's own),
/// answers the room short with `sinking=` and no bytes short, and the step asked again after the
/// sink landed spills and maps.
///
/// **Mutation caught:** no sink started (the step short for ever beside a free disk), the asker's
/// own slots or a batch member's sunk, a second sink for slots already sinking, a landed sink
/// committed by the room road inside the word, or `sinking=` written on a table without deep slots (`room_road_a_step_still_short_answers_its_sentence` holds that sentence).
/// The bytes short are zero on this host (a pool cut at its size prices no block), so the figure
/// is not held here.
#[test]
fn deep_roads_a_step_whose_spill_finds_no_store_slot_sinks_and_asks_again() {
    let mut host = full_store(14);
    // seat 2 maps six more blocks, so the card is full and seat 2 has six blocks below its tail
    // the store has no slot for
    map(&mut host, 2, 14);
    host.pool.granted[3] = 64;
    host.queue.lands_on_wait = false;
    if let Some(spill) = host.constants.spill.as_mut() {
        spill.spill_blocks = 2;
    }
    assert_eq!(host.pool.table.free_blocks(), 0);
    // seat 2 a move holds and seat 1 a member of seat 3's batch: nothing sinks, neither the
    // asker's own four slots nor the member's six (their pass reads them)
    host.holds.insert(2);
    assert_eq!(
        SeatPool::card_room_for(&mut host, 3, 128, 160, &[(3, 128), (1, 128)]),
        Err(
            "pool_room_short: seat 3's step needs 2 blocks and the card and its store give 0 \
             now sinking=0 landing=0 bytes_short=0"
                .to_owned()
        )
    );
    assert!(host.pool.spill_jobs.is_empty());
    host.holds.clear();
    let short = "pool_room_short: seat 3's step needs 2 blocks and the card and its store give 0 \
                 now sinking=2 landing=0 bytes_short=0";
    assert_eq!(
        SeatPool::card_room_for(&mut host, 3, 128, 160, &[]),
        Err(short.to_owned())
    );
    assert_eq!(
        (
            host.pool.spill_jobs.len(),
            host.pool.sinking_slots(),
            deep(&host, 3)
        ),
        (1, 2, 0)
    );
    // asked again while the sink copies: the same sentence and no second sink
    assert_eq!(
        SeatPool::card_room_for(&mut host, 3, 128, 160, &[]),
        Err(short.to_owned())
    );
    assert_eq!(host.pool.spill_jobs.len(), 1);
    // the sink landed: asked inside the same word, the step is still short (a landed sink is the
    // next settle's); in the next word it spills into the freed slots and maps
    land(&mut host);
    assert_eq!(
        SeatPool::card_room_for(&mut host, 3, 128, 160, &[]),
        Err(short.to_owned())
    );
    SeatPool::settle(&mut host, false).expect("settled");
    host.queue.lands_on_wait = true;
    assert_eq!(SeatPool::card_room_for(&mut host, 3, 128, 160, &[]), Ok(()));
    assert_eq!(deep(&host, 3), 0, "the asker's own slots never sank");
    assert!(host.pool.table.free_blocks() >= 2);
}

/// **The settle sinks idle seats' store slots ahead of need, and the spill ahead takes the room**
/// (the store's watermark): with the store's free slots below the low mark (2) and no job in
/// flight, the idle unpinned seats' slots sink up to the high mark (4) and no further; a promised
/// or pinned seat's stay, a seat a move holds gives none, and nothing is drained where the idle
/// seats hold no store slot. Once the sink committed, the same settle's spill ahead (the card is
/// full) starts into the slots it freed.
///
/// **Mutation caught:** no sink below the low mark, a sink past the high mark, a promised, pinned
/// or held seat's slots sunk, a second sink started beside the one in flight, or the compute
/// order drained for a sink of nothing.
#[test]
fn deep_roads_the_settle_sinks_idle_seats_store_slots_ahead_of_need() {
    let mut host = full_store(14);
    // the card full (seat 0 maps six more; its only blocks below the card are deep), seat 1 in a
    // request, seat 3 pinned, seat 2 held by a move: no idle seat has a store slot to give
    map(&mut host, 0, 14);
    host.pool.granted[1] = 64;
    host.pool.pin_seat(3, true);
    host.holds.insert(2);
    let log = host.compute.log.len();
    SeatPool::settle(&mut host, true).expect("settled");
    assert!(host.pool.spill_jobs.is_empty());
    assert_eq!(host.compute.log.len(), log, "nothing sinks: no drain");
    // seat 2's move ended: four of its six store slots sink, the high mark
    host.holds.clear();
    SeatPool::settle(&mut host, true).expect("settled");
    assert_eq!(
        (host.pool.spill_jobs.len(), host.pool.sinking_slots()),
        (1, 4)
    );
    // a job in flight: the next settle starts no second one for seat 2's other two
    SeatPool::settle(&mut host, true).expect("settled");
    assert_eq!(
        (host.pool.spill_jobs.len(), host.pool.sinking_slots()),
        (1, 4)
    );
    land(&mut host);
    SeatPool::settle(&mut host, true).expect("settled");
    assert_eq!(
        (
            deep(&host, 2),
            deep(&host, 1),
            deep(&host, 3),
            deep(&host, 0)
        ),
        (4, 0, 0, 6),
        "only the idle seat's slots sank"
    );
    // the same settle's spill ahead: the idle seat 0's card blocks below its tail, into the four
    // slots the sink freed
    assert_eq!(
        (
            host.pool.spill_jobs.len(),
            host.pool.landing_blocks(),
            host.pool.sinking_slots(),
            host.pool.store_room()
        ),
        (1, 4, 0, 0)
    );
}

/// **No road sinks a seat a rise was asked for since the word's settle** (decision 4, for a device
/// that asks its members' rises one by one or tells its room road fewer members than its pass
/// has): a seat named to the rise road, as the asker or in its step, keeps its store slots when
/// another member's room sinks, whatever list that room names; the next word's settle forgets it.
///
/// **Mutation caught:** the named seats not kept, kept only for the asker and not its listed
/// members, or kept past the settle.
#[test]
fn deep_roads_no_road_sinks_a_seat_named_for_the_words_step() {
    // seat 1 asked its rise (it holds no deep block): a room that names seat 0 alone sinks the
    // other two seats' ten store slots and none of seat 1's six
    let mut host = full_store(20);
    assert_eq!(
        SeatPool::rise_before_step(&mut host, 1, &[]),
        Ok(StepRise::Whole)
    );
    assert_eq!(SeatPool::sink_for_room(&mut host, &[0], 16), Ok(10));
    land(&mut host);
    SeatPool::settle(&mut host, false).expect("settled");
    assert_eq!(
        [deep(&host, 1), deep(&host, 2), deep(&host, 3)],
        [0, 6, 4],
        "the stepping seat kept its slots"
    );
    // the settle began another word: seat 1 is no step's now, and the four deep slots left take
    // four of its store slots
    assert_eq!(SeatPool::sink_for_room(&mut host, &[0], 16), Ok(4));
    land(&mut host);
    SeatPool::settle(&mut host, false).expect("settled");
    assert_eq!(deep(&host, 1), 4);

    // a member listed in another seat's step is kept as the asker is
    let mut listed = full_store(20);
    assert_eq!(
        SeatPool::rise_before_step(&mut listed, 2, &[1]),
        Ok(StepRise::Whole)
    );
    assert_eq!(SeatPool::sink_for_room(&mut listed, &[0], 16), Ok(4));
    land(&mut listed);
    SeatPool::settle(&mut listed, false).expect("settled");
    assert_eq!(
        [deep(&listed, 1), deep(&listed, 2), deep(&listed, 3)],
        [0, 0, 4]
    );
}

/// **The staged seat never rises and sinks its own slots for its own room** (decision 8): a seat
/// promised past the card and the store fills the card, spills its own oldest blocks into the
/// store inside its word, and where the store is full its own store slots sink, as one job (the
/// step is refused its room, retryable, and asks again), within its stage
/// window, committed by a settle and not by a road inside a word. With blocks below the store its
/// rise answers `Staged` and plans nothing, and its room is asked without the manager's fault; it
/// ends holding the card, the store and its window.
///
/// **Mutation caught:** the staged seat sent to the rise road, its room refused for its deep
/// blocks, or its own slots left where the store is full (each fails, run 2026-11-23).
#[test]
fn deep_roads_the_staged_seat_never_rises_and_sinks_its_own_slots() {
    let mut host = host_over(512, 8, 8, [0, 0, 0, 0], Some(SpillRoad::CopyQueueJobs));
    table(&mut host).add_deep_store(16).expect("deep slots");
    table(&mut host).set_stage_window(8).expect("a window");
    table(&mut host)
        .reserve(0, 24 * 16)
        .expect("a promise past the card and the store");
    host.pool.granted[0] = 24 * 16;
    assert_eq!(host.pool.table.staged_regions(), [0]);
    /// Asks the room for `seat 0`'s blocks through `through`, written from block `from`, until
    /// it is given, landing every job between two asks; answers the refusals met.
    fn grow(host: &mut Host, from: usize, through: usize) -> Vec<String> {
        let mut refusals = Vec::new();
        for _ in 0..8 {
            match SeatPool::card_room_for(host, 0, from * 16, through * 16, &[]) {
                Ok(()) => {
                    map(host, 0, through);
                    return refusals;
                }
                Err(refusal) => refusals.push(refusal),
            }
            land(host);
            SeatPool::settle(host, false).expect("settled");
        }
        panic!("no room after eight words: {refusals:?}");
    }
    assert_eq!(grow(&mut host, 0, 8), Vec::<String>::new(), "the card");
    // its own oldest blocks spill into the store, inside its word (the asker's own class)
    assert_eq!(grow(&mut host, 8, 14), Vec::<String>::new());
    assert_eq!(grow(&mut host, 14, 16), Vec::<String>::new());
    assert_eq!((host.pool.store_room(), deep(&host, 0)), (0, 0));
    assert_eq!(
        SeatPool::rise_before_step(&mut host, 0, &[]),
        Ok(StepRise::Whole),
        "nothing of it is deep yet"
    );
    // the store is full: its own store slots sink, the eight of its window, as one job
    let refusal = SeatPool::card_room_for(&mut host, 0, 16 * 16, 17 * 16, &[]).unwrap_err();
    assert!(refusal.contains("sinking=8"), "{refusal}");
    assert_eq!(
        (host.pool.sinking_slots(), host.pool.spill_jobs.len()),
        (8, 1)
    );
    // a road inside the word leaves the landed sink: the row is renamed by the settle alone
    land(&mut host);
    SeatPool::advance_spill_jobs(&mut host).expect("advanced");
    assert_eq!((deep(&host, 0), host.pool.spill_jobs.len()), (0, 1));
    SeatPool::settle(&mut host, false).expect("settled");
    assert_eq!((deep(&host, 0), host.pool.store_room()), (8, 8));
    // it never rises, and its room is asked with its blocks below the store
    let jobs = host.pool.spill_jobs.len();
    // (a seat whose rise was owed before it became the staged one)
    host.pool.rising_seats.push(0);
    assert_eq!(
        SeatPool::rise_before_step(&mut host, 0, &[]),
        Ok(StepRise::Staged { deep: 8 })
    );
    assert_eq!(host.pool.spill_jobs.len(), jobs, "no rise planned");
    assert!(
        !host.pool.rise_owed(0),
        "the staged seat is owed no rise's step"
    );
    assert_eq!(grow(&mut host, 16, 22), Vec::<String>::new());
    assert_eq!(grow(&mut host, 22, 24), Vec::<String>::new());
    assert_eq!(
        (
            host.pool.table.held(0),
            deep(&host, 0),
            host.pool.store_room(),
            host.pool.table.free_blocks()
        ),
        (Ok(24), 8, 0, 0),
        "the card, the store and its window"
    );
    // its window is full: nothing more sinks
    let refusal = SeatPool::card_room_for(&mut host, 0, 24 * 16, 25 * 16, &[]).unwrap_err();
    assert!(refusal.contains("sinking=0"), "{refusal}");
}

/// **A packed pass of a staged seat and a member promised before the stage maps both** (the switch's card set of
/// 2026-12-05: such a pass refused the member's mapping after it began to run): seat 1 holds 2 blocks and is promised
/// 6; seat 0, promised past the card and the store, is staged and has written 6 blocks. One pass writes seat 0's
/// seventh block and seat 1's blocks 2 to 5: each seat's room is asked and its row mapped at once, as a device's pass
/// does, again after every refusal (a word's spills and sinks landed and settled) until both map, within three words.
/// The member's room (`BlockTable::room_for`) counts of the staged promise only what does not go below the store; the
/// staged seat's blocks below its write spill before the member's own (the staged seat gives as the tiered one does)
/// and its store slots sink for the member's room. A new request still waits.
///
/// **Mutation caught:** the member's room counting the staged promise's deep part against it, the member's own blocks
/// spilled before the staged seat's (they fill the store and the pass waits for ever), or a staged member's store
/// slots kept back from the pass's room: each pass finds no room in eight words.
#[test]
fn deep_roads_a_packed_pass_of_a_staged_seat_and_a_member_maps_both() {
    let mut host = host_over(512, 16, 2, [0, 2, 0, 0], Some(SpillRoad::CopyQueueJobs));
    table(&mut host).add_deep_store(32).expect("deep slots");
    table(&mut host).set_stage_window(16).expect("a window");
    table(&mut host)
        .reserve(1, 6 * 16)
        .expect("seat 1's promise");
    host.pool.granted[1] = 6 * 16;
    table(&mut host)
        .reserve(0, 19 * 16)
        .expect("a promise past the card and the store");
    host.pool.granted[0] = 19 * 16;
    assert_eq!(host.pool.table.staged_regions(), [0]);
    /// One pass's rooms and rows, `rows` each `(seat, from, through)` in blocks, asked again until both map.
    fn pass(host: &mut Host, rows: &[(usize, usize, usize)]) -> usize {
        let writes: Vec<(usize, usize)> = rows
            .iter()
            .map(|&(seat, from, _)| (seat, from * 16))
            .collect();
        for words in 1..=8 {
            // (a mapping refused after its room was given fails the pass after it began: the device abandons its seats)
            let mapped = rows.iter().all(|&(seat, from, through)| {
                SeatPool::card_room_for(host, seat, from * 16, through * 16, &writes).is_ok() && {
                    let mapped = table(host).map_through(seat, through * 16);
                    assert!(
                        mapped.is_ok(),
                        "seat {seat}'s mapping refused after its room: {mapped:?}"
                    );
                    true
                }
            });
            if mapped {
                return words;
            }
            land(host);
            SeatPool::settle(host, false).expect("settled");
        }
        panic!("the pass found no room in eight words");
    }
    for from in (0..16).step_by(2) {
        pass(&mut host, &[(0, from, from + 2)]);
    }
    assert!(pass(&mut host, &[(0, 16, 17), (1, 2, 6)]) <= 3);
    assert_eq!(
        (table(&mut host).held(0), table(&mut host).held(1)),
        (Ok(17), Ok(6))
    );
    // a request that would pass the card and the store beside the staged one still waits
    assert!(table(&mut host).reserve(2, 16).is_err());
}

/// **A staged seat's admission reads its ask again after its own spills** (the 3090's staged prompt, bisected to
/// c96b64cc5): the 3090's figures, a card of 128 blocks and a store of 20 slots; seat 1 is promised 23 blocks and holds
/// 19, so 4 of its promise are unmapped; seat 0 is promised past the card and the store (staged) and writes its prompt in
/// chunks of 16 blocks. A chunk's admission asks its room ([`SeatPool::card_room_for`] with the chunk's write), and the
/// pass asks it again before it maps (with no write, as NVIDIA's `prepare` does); a refused admission is the ordinary
/// wait: its seat holds what it held, and the word asks again once the spills and sinks landed. Once the staged seat's
/// own spills fill the store, seat 1's unmapped blocks are the card's and its ask rises: the admission must answer that
/// short, never pass on the room its spills left.
///
/// **Mutation caught:** the ask read once, before the spills (the second reading in `card_room_for_timed` removed): an
/// admission passes 16 blocks asked against 17 free after its spills filled the store, and the pass's own room road,
/// asking 20, refuses after the admission.
#[test]
fn deep_roads_a_staged_admission_reads_its_ask_again_after_its_spills() {
    let mut host = host_over(4096, 128, 20, [0, 0, 0, 0], Some(SpillRoad::CopyQueueJobs));
    // the 3090s spill quantum: a spill of 16 blocks, then the stores last 4 slots
    if let Some(spill) = host.constants.spill.as_mut() {
        spill.spill_blocks = 16;
    }
    table(&mut host).add_deep_store(512).expect("deep slots");
    table(&mut host).set_stage_window(256).expect("a window");
    table(&mut host)
        .reserve(1, 23 * 16)
        .expect("seat 1's promise");
    host.pool.granted[1] = 23 * 16;
    map(&mut host, 1, 19);
    table(&mut host)
        .reserve(0, 167 * 16)
        .expect("a promise past the card and the store");
    host.pool.granted[0] = 167 * 16;
    assert_eq!(host.pool.table.staged_regions(), [0]);
    let mut refused_beside_a_full_store = 0;
    for from in (0..160).step_by(16) {
        let through = from + 16;
        let mut words = 0;
        loop {
            words += 1;
            assert!(
                words <= 8,
                "the chunk from block {from} found no room in eight words"
            );
            let held = table(&mut host).held(0).expect("seat 0");
            match SeatPool::card_room_for(&mut host, 0, from * 16, through * 16, &[(0, from * 16)])
            {
                Ok(()) => {
                    // the pass's own room road, asked again before it maps, finds the room the admission promised
                    let again = SeatPool::card_room_for(&mut host, 0, from * 16, through * 16, &[]);
                    assert_eq!(
                        again,
                        Ok(()),
                        "the chunk from block {from} was admitted and its pass found no room"
                    );
                    table(&mut host)
                        .map_through(0, through * 16)
                        .expect("the chunk's blocks");
                    break;
                }
                Err(refusal) => {
                    assert!(refusal.contains("pool_room_short"), "{refusal}");
                    assert_eq!(
                        table(&mut host).held(0),
                        Ok(held),
                        "a refused admission moves none of its seat's blocks"
                    );
                    if host.pool.table.store_held() == host.pool.table.store_slots() {
                        refused_beside_a_full_store += 1;
                    }
                    land(&mut host);
                    SeatPool::settle(&mut host, false).expect("settled");
                }
            }
        }
    }
    assert!(
        refused_beside_a_full_store > 0,
        "the walk met an admission whose spills filled the store"
    );
}

/// **A staged seat's sinks count the store's free slots once** (the series review's High on the re-read): 8 card
/// blocks, 10 store slots, 16 deep slots and a stage window of 16; seat 1 is promised 10 blocks and maps none, seat 0
/// is promised 20 (staged) and holds the 8 card blocks. Its ninth block asks 1; its spills leave 8 card blocks free and
/// 2 store slots, so the ask read again is 1 and seat 1's 10 past those 2 slots, 9. The 2 slots are counted against
/// seat 1's promise in that ask, so they free nothing for the step: a sink must start, and the block maps within a
/// bounded number of words.
///
/// **Mutation caught:** the sink count subtracting the store's free slots the ask already counted (8bfc89adc): no sink
/// starts, every word answers the same `BUSY`, and the block never maps.
#[test]
fn deep_roads_a_staged_seats_sinks_count_the_stores_free_slots_once() {
    let mut host = host_over(512, 8, 10, [0, 0, 0, 0], Some(SpillRoad::CopyQueueJobs));
    table(&mut host).add_deep_store(16).expect("deep slots");
    table(&mut host).set_stage_window(16).expect("a window");
    table(&mut host)
        .reserve(1, 10 * 16)
        .expect("seat 1's promise");
    host.pool.granted[1] = 10 * 16;
    table(&mut host)
        .reserve(0, 20 * 16)
        .expect("a promise past the card and the store");
    host.pool.granted[0] = 20 * 16;
    assert_eq!(host.pool.table.staged_regions(), [0]);
    map(&mut host, 0, 8);
    assert_eq!(host.pool.table.free_blocks(), 0, "seat 0 holds the card");
    for words in 1..=8 {
        match SeatPool::card_room_for(&mut host, 0, 8 * 16, 9 * 16, &[(0, 8 * 16)]) {
            Ok(()) => {
                table(&mut host)
                    .map_through(0, 9 * 16)
                    .expect("the ninth block");
                assert_eq!(table(&mut host).held(0), Ok(9));
                return;
            }
            Err(refusal) => {
                assert!(
                    refusal.contains("pool_room_short"),
                    "word {words}: {refusal}"
                );
                land(&mut host);
                SeatPool::settle(&mut host, false).expect("settled");
            }
        }
    }
    panic!(
        "the ninth block found no room in eight words: {} card blocks free, {} store slots free, {} sinking",
        host.pool.table.free_blocks(),
        host.pool.store_room(),
        host.pool.sinking_slots()
    );
}

/// **A staged member of a packed pass gives down to the block it writes from** (the fresh review of 2026-12-05, High):
/// AMD's keep tail of 17 blocks (a 256-row prompt pass over 16-position blocks), a card of 24 and a store of 10; seat 1
/// is promised 8 blocks and holds none, seat 0 is staged past the card and the store and has written 21 blocks (3 free,
/// nothing below the card) or 30 (its oldest in the store and the tier). One pass decodes seat 0's next block and
/// writes seat 1's first prompt of 8 blocks: both map within two words.
///
/// **Mutation caught:** a staged member that keeps its keep tail on the card as a giver gives seat 1 at most 4 blocks,
/// and while the store has free slots nothing sinks: the pass finds no room in eight words.
#[test]
fn deep_roads_a_staged_member_gives_down_to_its_write_block() {
    fn pass(host: &mut Host, rows: &[(usize, usize, usize)]) -> usize {
        let writes: Vec<(usize, usize)> = rows
            .iter()
            .map(|&(seat, from, _)| (seat, from * 16))
            .collect();
        for words in 1..=8 {
            // (a mapping refused after its room was given fails the pass after it began)
            let mapped = rows.iter().all(|&(seat, from, through)| {
                SeatPool::card_room_for(host, seat, from * 16, through * 16, &writes).is_ok() && {
                    let mapped = table(host).map_through(seat, through * 16);
                    assert!(
                        mapped.is_ok(),
                        "seat {seat}'s mapping refused after its room: {mapped:?}"
                    );
                    true
                }
            });
            if mapped {
                return words;
            }
            land(host);
            SeatPool::settle(host, false).expect("settled");
        }
        panic!("the pass found no room in eight words");
    }
    for written in [21, 30] {
        let mut host = host_over(2048, 24, 10, [0, 0, 0, 0], Some(SpillRoad::CopyQueueJobs));
        host.constants.prompt_pass = 256;
        assert_eq!(host.constants.keep_tail_blocks(), 17, "AMD's keep tail");
        table(&mut host).add_deep_store(64).expect("deep slots");
        table(&mut host).set_stage_window(40).expect("a window");
        table(&mut host)
            .reserve(1, 8 * 16)
            .expect("seat 1's promise");
        host.pool.granted[1] = 8 * 16;
        table(&mut host)
            .reserve(0, 60 * 16)
            .expect("a promise past the card and the store");
        host.pool.granted[0] = 60 * 16;
        assert_eq!(host.pool.table.staged_regions(), [0]);
        for from in 0..written {
            pass(&mut host, &[(0, from, from + 1)]);
        }
        if written == 21 {
            assert_eq!(
                (host.pool.table.free_blocks(), host.pool.store_room()),
                (3, 10),
                "the review's walk: three blocks free, the store's slots free"
            );
        } else {
            assert!(deep(&host, 0) > 0, "seat 0's oldest blocks lie in the tier");
        }
        assert!(pass(&mut host, &[(0, written, written + 1), (1, 0, 8)]) <= 2);
        assert_eq!(
            (table(&mut host).held(0), table(&mut host).held(1)),
            (Ok(written + 1), Ok(8))
        );
    }
}

/// **A tier whose queue was given up takes no sink** (`SpillQueue::deep_lost`; the review of AMD's
/// device queue, High: a sink enqueued on a lost queue is the card table's queue failure): the
/// sink on need and the sink ahead of need plan nothing, drain nothing and change no row, where
/// the same host with a whole queue plans the sink.
///
/// **Mutation caught:** a sink planned onto a lost tier, or the compute order drained for one.
#[test]
fn deep_roads_a_tier_whose_queue_was_given_up_takes_no_sink() {
    let mut whole = full_store(20);
    assert_eq!(SeatPool::sink_for_room(&mut whole, &[0], 6), Ok(6));
    let mut lost = full_store(20);
    lost.queue.deep_lost = true;
    let drained = lost.compute.log.len();
    assert_eq!(SeatPool::sink_for_room(&mut lost, &[0], 6), Ok(0));
    SeatPool::settle(&mut lost, true).expect("settled");
    assert_eq!(
        (
            lost.pool.spill_jobs.len(),
            lost.pool.sinking_slots(),
            lost.compute.log.len()
        ),
        (0, 0, drained),
        "nothing planned and nothing drained"
    );
    assert_eq!([deep(&lost, 1), deep(&lost, 2), deep(&lost, 3)], [0, 0, 0]);
}

/// **A promise's keep tails count the store slots a sink frees** (`SeatPool::
/// keep_tails_against_the_card`; the R9700's FP8 card test of 2026-11-23: a third long context
/// was refused its promise, `129 blocks wanted, 0 available`, with the store full of idle seats'
/// blocks and 7,645 deep slots free): with the store full and six card blocks spillable below the
/// keep tails, the card gives its six free blocks and six more where deep slots are free, and
/// only its free blocks where none is.
///
/// **Mutation caught:** the sinkable slots left out of the store's room.
#[test]
fn deep_roads_a_promises_keep_tails_count_the_slots_a_sink_frees() {
    let with_room = full_store(20);
    assert_eq!(
        with_room
            .pool
            .keep_tails_against_the_card(Some(0), 1, 4, &with_room),
        (0, 12),
        "six free and six spillable into slots the idle seats' sinks free"
    );
    let full = full_store(6);
    assert_eq!(
        full.pool.keep_tails_against_the_card(Some(0), 1, 4, &full),
        (0, 6),
        "no deep slot free: the card's free blocks alone"
    );
}

/// **The exchange never spills a promised seat's card block, and the fill-back does not undo it**
/// (the review of c79bf8b1d, High): seat 0, promised, holds two card blocks and 14 deep; seat 1,
/// promised and outside its step, six card blocks; seat 2, promised and a member of the step, six
/// store slots and two card blocks; the idle seat 3 four card blocks. The card has its low mark
/// free and the store ten slots, four short of seat 0's 14. Every word settles as a model's word
/// does (the watermark's spill, the fill-back and the sink ahead all run). The exchange spills the
/// idle seat's two blocks below its keep tail and none of seat 1's; seat 0's own store blocks go
/// up onto the card's free blocks past the mark while a job still moves, onto the mark's own two
/// once nothing else does, and the seat is whole.
///
/// **Mutation caught:** a promised seat's card blocks spilled for the exchange (the fill-back
/// fills them back at the next settle, word after word), or the fill taking the low mark's blocks
/// while a job of the seat's is still in flight.
#[test]
fn deep_roads_the_exchange_never_spills_a_promised_seat_and_the_fill_back_does_not_undo_it() {
    let mut host = host([16, 0, 0, 0], Some(SpillRoad::CopyQueueJobs));
    spill(&mut host, 0, 14, 14);
    table(&mut host).add_deep_store(32).expect("deep slots");
    sink(&mut host, 0, 14);
    map(&mut host, 2, 8);
    spill(&mut host, 2, 6, 6);
    map(&mut host, 1, 6);
    map(&mut host, 3, 4);
    for (seat, positions) in [(0, 256), (1, 96), (2, 128)] {
        host.pool.granted[seat] = positions;
    }
    assert_eq!(
        (host.pool.table.free_blocks(), host.pool.store_room()),
        (2, 10)
    );
    let mut trace = Vec::new();
    loop {
        let answer = SeatPool::rise_before_step(&mut host, 0, &[0, 2]).expect("no room short");
        trace.push((
            deep(&host, 0),
            host.pool.rising_slots(0),
            host.pool.filling_slots(0),
            host.pool.exchanging_blocks(),
        ));
        assert_eq!(
            (on_card(&host, 1), on_card(&host, 2), deep(&host, 2)),
            (6, 2, 0),
            "the promised seats' blocks stay where they are: {trace:?}"
        );
        if answer == StepRise::Whole {
            break;
        }
        assert!(trace.len() < 16, "the exchange makes progress: {trace:?}");
        land(&mut host);
        SeatPool::settle(&mut host, true).expect("settled");
    }
    assert_eq!(
        trace,
        [
            (14, 8, 0, 2),
            (6, 0, 2, 0),
            (6, 4, 0, 0),
            (2, 0, 2, 0),
            (2, 2, 0, 0),
            (0, 0, 0, 0)
        ],
        "(deep, rising, filling, leaving the card): the idle seat's two and a rise of eight; a \
         fill of the two blocks past the mark; a rise of four; the mark's two blocks once \
         nothing else moves; the last rise"
    );
    assert_eq!(
        (
            deep(&host, 0),
            on_card(&host, 0),
            on_card(&host, 3),
            deep(&host, 3)
        ),
        (0, 6, 2, 2),
        "whole, and the idle seat gave the two blocks below its keep tail"
    );
}

/// **A seat whose rise landed is not sunk by the next settle's sink ahead of need** (AMD's card run
/// of 2026-12-03: a Gemma 4 seat of 313 blocks over a 256-slot store waited `a-transfer-in-flight`
/// for 120 s, the log one rise of 34 blocks and one sink of 34 blocks, word after word, 5,000
/// times). Seat 0, unpromised, holds two card blocks and 12 deep blocks behind a six-slot store; the
/// other seats fill the card. Its first ask rises six; the settle that commits that rise finds the
/// store below its low mark with seat 0 the only seat holding a slot, and the sink ahead took the
/// slots just raised, so the seat never stood whole. The seat a rise was asked for keeps its store
/// slots against the sink ahead until a pass of it ran (`note_stepped`): found whole and not yet
/// stepped it is still kept, and the settle after its pass forgets it.
///
/// **Mutation caught:** the sink ahead free to take the seat a rise was asked for (the seat never
/// stands whole within the words a rise needs), the seat forgotten at the ask that found it whole,
/// or kept past its pass (an idle seat's slots never sink ahead again).
#[test]
fn deep_roads_the_sink_ahead_never_takes_the_slots_a_rise_just_raised() {
    let mut host = host_over(256, 16, 6, [14, 0, 0, 0], Some(SpillRoad::CopyQueueJobs));
    table(&mut host).add_deep_store(16).expect("deep slots");
    spill(&mut host, 0, 6, 6);
    sink(&mut host, 0, 6);
    spill(&mut host, 0, 12, 6);
    sink(&mut host, 0, 6);
    for (seat, blocks) in [(1, 5), (2, 5), (3, 4)] {
        map(&mut host, seat, blocks);
    }
    assert_eq!(
        (
            host.pool.table.free_blocks(),
            host.pool.store_room(),
            deep(&host, 0),
            on_card(&host, 0)
        ),
        (0, 6, 12, 2)
    );
    let mut words = 0;
    loop {
        SeatPool::settle(&mut host, true).expect("settled");
        let rise = SeatPool::rise_before_step(&mut host, 0, &[0]).expect("a rise");
        if rise == StepRise::Whole {
            break;
        }
        land(&mut host);
        words += 1;
        assert!(words < 16, "seat 0 never stands whole: {rise:?}");
    }
    assert_eq!(deep(&host, 0), 0);
    assert_eq!(
        host.pool.store_room(),
        0,
        "the store full of seat 0's slots"
    );
    // found whole, its pass not yet run (refused, say): the settle keeps its slots
    land(&mut host);
    SeatPool::settle(&mut host, true).expect("settled");
    assert!(host.pool.rise_owed(0));
    assert_eq!(
        host.pool.sinking_slots(),
        0,
        "a whole seat not yet stepped keeps its slots"
    );
    // its pass ran: the next settle's sink ahead takes its slots as any idle seat's
    assert_eq!(
        SeatPool::rise_before_step(&mut host, 0, &[0]),
        Ok(StepRise::Whole)
    );
    host.pool.note_stepped(&[0]);
    SeatPool::settle(&mut host, true).expect("settled");
    assert!(!host.pool.rise_owed(0));
    assert!(host.pool.sinking_slots() > 0, "seat 0's slots sink ahead");
}

/// **A seat found whole keeps its slots while another member of its pass still rises** (the review
/// of 9a4cb0a92: AMD's `rise_for_pass` and NVIDIA's refuse the whole pass with `BUSY` while any
/// member rises, so a seat taken off at the ask that found it whole was sunk ahead by the next
/// settle and rose again, the same rise and sink over two seats). Seat 0 holds three deep blocks,
/// seat 1 twelve behind a six-slot store: seat 0 stands whole after its first rise, seat 1 rises
/// over several words by the exchange over the card. Every word asks both seats' rises with the
/// pass of both and runs the pass only when both are whole: until then no settle sinks seat 0's
/// slots, and the settle after the pass ran forgets both.
///
/// **Mutation caught:** a seat taken off the list at the ask that found it whole (seat 0's slots
/// sink while seat 1 still rises), or the pass's seats kept after it ran.
#[test]
fn deep_roads_a_seat_whole_before_its_pass_keeps_its_slots_while_a_member_rises() {
    let mut host = host_over(256, 32, 6, [5, 14, 0, 0], Some(SpillRoad::CopyQueueJobs));
    table(&mut host).add_deep_store(32).expect("deep slots");
    spill(&mut host, 0, 3, 3);
    sink(&mut host, 0, 3);
    spill(&mut host, 1, 6, 6);
    sink(&mut host, 1, 6);
    spill(&mut host, 1, 12, 6);
    sink(&mut host, 1, 6);
    assert_eq!(
        (host.pool.store_room(), deep(&host, 0), deep(&host, 1)),
        (6, 3, 12)
    );
    let pass = [0, 1];
    let (mut words, mut whole_first) = (0, None);
    loop {
        SeatPool::settle(&mut host, true).expect("settled");
        if whole_first.is_some() {
            assert_eq!(
                (deep(&host, 0), host.pool.rise_owed(0)),
                (0, true),
                "word {words}: seat 0 whole and kept while seat 1 rises"
            );
        }
        let first = SeatPool::rise_before_step(&mut host, 0, &pass).expect("seat 0's rise");
        let second = SeatPool::rise_before_step(&mut host, 1, &pass).expect("seat 1's rise");
        if first == StepRise::Whole && whole_first.is_none() {
            whole_first = Some(words);
        }
        if first == StepRise::Whole && second == StepRise::Whole {
            break;
        }
        // the pass is refused whole: nothing says it ran
        land(&mut host);
        words += 1;
        assert!(words < 32, "the pass never runs: {first:?} {second:?}");
    }
    assert!(
        whole_first.is_some_and(|first| first < words),
        "seat 0 stood whole while seat 1 still rose: {whole_first:?} of {words} words"
    );
    host.pool.note_stepped(&pass);
    SeatPool::settle(&mut host, true).expect("settled");
    assert!(!host.pool.rise_owed(0) && !host.pool.rise_owed(1));
}

/// **A seat that holds no block any more is owed no rise's step** (released, cancelled, swapped or
/// preempted out: each leaves the seat's region empty): the settle after it forgets the seat, with
/// no pass said, so the sink ahead takes its slots again once a new context fills it; a seat that
/// still holds blocks stays listed.
///
/// **Mutation caught:** an emptied seat kept, or a seat holding blocks forgotten.
#[test]
fn deep_roads_a_released_seat_is_owed_no_rise() {
    for release in [true, false] {
        let mut host = host_over(256, 32, 6, [5, 5, 0, 0], Some(SpillRoad::CopyQueueJobs));
        table(&mut host).add_deep_store(32).expect("deep slots");
        for seat in [0, 1] {
            spill(&mut host, seat, 3, 3);
            sink(&mut host, seat, 3);
        }
        for seat in [0, 1] {
            assert!(matches!(
                SeatPool::rise_before_step(&mut host, seat, &[seat]),
                Ok(StepRise::InFlight { .. })
            ));
        }
        land(&mut host);
        SeatPool::settle(&mut host, true).expect("settled");
        assert!(host.pool.rise_owed(0) && host.pool.rise_owed(1));
        // seat 0 released (the host's release, a cancel) or cut to nothing (a swap's or a
        // preemption's export)
        if release {
            table(&mut host).release(0).expect("released");
        } else {
            table(&mut host).truncate(0, 0).expect("cut");
        }
        assert_eq!(host.pool.table.held(0), Ok(0));
        SeatPool::settle(&mut host, true).expect("settled");
        assert!(
            !host.pool.rise_owed(0),
            "release {release}: the empty seat forgotten"
        );
        assert!(
            host.pool.rise_owed(1),
            "release {release}: the seat holding blocks kept"
        );
    }
}

/// **A region's keep tail is no longer than its promise** (`SeatPool::keep_tails_against_the_card`;
/// NVIDIA's Gemma 4 31B on one 3090, 2026-12-08: a 133-token decode request was promised
/// 2,145 blocks of keep tails beside a 1,792-block card, eleven lanes of 65 each, and eight clients
/// decoded two at a time): a seat promised two blocks wants two of an eight-block keep tail, a seat
/// promised a whole row wants its keep tail whole, and a seat holding its promise on the card wants
/// nothing.
///
/// **Mutation caught:** the keep tail counted whole for a short promise.
#[test]
fn deep_roads_a_keep_tail_is_no_longer_than_the_promise() {
    let mut host = host([0, 0, 0, 0], Some(SpillRoad::CopyQueueJobs));
    table(&mut host)
        .reserve(0, 2 * 16)
        .expect("a short promise");
    assert_eq!(
        host.pool.keep_tails_against_the_card(Some(0), 8, 4, &host),
        (2, 16),
        "two blocks promised, two wanted"
    );
    table(&mut host).reserve(1, 16 * 16).expect("a whole row");
    host.pool.granted[1] = 16 * 16;
    assert_eq!(
        host.pool.keep_tails_against_the_card(Some(0), 8, 4, &host),
        (2 + 8, 16),
        "a whole row's promise wants its keep tail whole"
    );
    map(&mut host, 0, 2);
    assert_eq!(
        host.pool.keep_tails_against_the_card(Some(0), 8, 4, &host),
        (8, 14),
        "a seat holding its promise on the card wants nothing more"
    );
}
