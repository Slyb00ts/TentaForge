// =============================================================================
// File: tests/cached_room.rs
// Description: A request the pool cannot hold while cached prefixes and the idle seats that wrote
//              them share their blocks gets that room back instead of a 429 (TF-P02-120b).
// Example: cargo test -p tenta-serving cached_room
// =============================================================================

//! A published prefix shares its blocks with the seat that wrote it: while that seat is idle and
//! still maps them, the backend counts those blocks as the last holder of neither — dropping the
//! handle frees none of them, cutting the seat back frees none of them either — so a request that
//! needs them was refused although giving back both would have made the room.

use super::{
    ConcurrentWorld, SCRIPT_END_OF_SEQUENCE, ScriptedSteps, long_generation, share_words,
    unrelated_generation,
};
use crate::concurrent::Turn;
use crate::entry::ServingAnswer;

/// One seat's script: a few tokens and the end of the sequence.
fn script() -> Vec<u32> {
    vec![1, 2, 3, 4, 5, 1, 2, 3, SCRIPT_END_OF_SEQUENCE]
}

/// Runs every seated request to its answer.
fn run(world: &mut ConcurrentWorld) -> Vec<ServingAnswer> {
    let mut answers = Vec::new();
    for _ in 0..2_000 {
        let turn = world.advance().expect("a turn");
        answers.extend(world.serving.take_answers());
        if turn == Turn::Idle || world.serving.in_flight() == 0 {
            break;
        }
    }
    answers
}

/// A long prompt sharing nothing with [`long_generation`] or [`unrelated_generation`].
fn third_generation() -> crate::request::ServingRequest {
    let content = "Hej! ".repeat(200);
    crate::request::ServingRequest::generation(
        super::credential(),
        crate::fixture::MODEL,
        vec![crate::ports::PromptTurn::of("user", &content)],
    )
}

/// The scenario over `steps`: two requests are answered at once on the two seats and publish
/// their prompts, each seat idle and still mapping its published blocks; a third request needs more
/// than the free room and the room the seat it lands on and its own cached prefix give back.
/// Answers the third request's outcome and the prefix drops the backend was asked for.
fn third_request_after_two_cached_prefixes(
    steps: ScriptedSteps,
) -> (crate::error::ServingResult<()>, usize) {
    let mut world = ConcurrentWorld::over(steps).expect("a two-seat world");
    // Each prompt arrives twice (its copy queued), so a tree of snapshots publishes it too
    // (TF-P02-133); a tree of blocks alone notes nothing.
    for _ in 0..2 {
        world.note(&long_generation());
        world.note(&unrelated_generation());
    }
    world.seat(&long_generation()).expect("the first request");
    world
        .seat(&unrelated_generation())
        .expect("the second request");
    let answered = run(&mut world);
    assert_eq!(answered.len(), 2, "both requests are answered");
    assert_eq!(
        share_words(&world, "publish").len(),
        2,
        "both prompts were published"
    );
    let seated = world.seat(&third_generation()).map(|_| ());
    if seated.is_ok() {
        let third = run(&mut world);
        assert_eq!(third.len(), 1, "the third request is answered");
    }
    (seated, share_words(&world, "drop").len())
}

/// **A request the free room cannot hold, while a cached prefix and the idle seat that wrote it
/// share their blocks, gets the room both give back** instead of being refused: the idle seat is
/// cut back first, which leaves the handle the last holder of its blocks, and the handle is then
/// given back (to the tier below first) like any cached prefix.
///
/// **Mutation.** Drop the joint road from `ExecutorFlowRuntime::reserve_or_evict` (refuse where
/// `room_plan` refuses): the second request is refused `KvPoolExhausted` and this fails.
#[test]
fn a_cached_prefix_and_its_idle_seat_give_their_shared_blocks_back_together() {
    for steps in [
        ScriptedSteps::new(Vec::new())
            .holding(vec![script(); 2])
            .sharing_blocks()
            .budgeted(1350),
        ScriptedSteps::new(Vec::new())
            .holding(vec![script(); 2])
            .not_rewinding()
            .snapshotting(8)
            .budgeted(1350),
    ] {
        let (seated, drops) = third_request_after_two_cached_prefixes(steps);
        assert!(seated.is_ok(), "the second request was refused: {seated:?}");
        assert!(drops >= 1, "the cached prefix was not given back");
    }
}

/// **On the joint road an idle ring seat whose park the store refused is cut all the same** (ADR-0069 amendment of
/// 2026-12-06): the seats that wrote the cached prefixes stand only at their end; each is parked at its end first, the
/// store (full) refuses it, and the seat is cut, so its prefix gives its blocks back and the third request is seated.
///
/// **Mutation caught:** the joint road keeping a ring seat whose park did not land: the request is refused.
#[test]
fn the_joint_road_cuts_an_idle_ring_seat_whose_park_was_refused() {
    let mut steps = ScriptedSteps::new(Vec::new())
        .holding(vec![script(); 2])
        .sharing_blocks()
        .budgeted(1350)
        .standing_only_at_their_end()
        .parking();
    steps.park_room = Some(0);
    let (seated, drops) = third_request_after_two_cached_prefixes(steps);
    assert!(seated.is_ok(), "the third request was refused: {seated:?}");
    assert!(drops >= 1, "the cached prefix was not given back");
}

/// **The joint road is planned before anything is cut**: only where what frees alone and what the
/// candidate seats share close the gap, and then the least recently used seats (the order given) that close it.
///
/// **Mutation.** Drop the bound from `joint_victims`: the first row answers seats; take every
/// candidate instead of stopping once the gap is closed: the second row answers both; order by blocks
/// shared instead of by age: the last row answers the larger seat.
#[test]
fn the_joint_road_needs_the_room_and_takes_the_oldest_seats_first() {
    use crate::execute::joint_victims;
    use tenta_executor::slot::RequestSlotId as Slot;
    let idle = [(Slot::new(1), 3), (Slot::new(2), 2)];
    let shared = [(Slot::new(1), 40), (Slot::new(2), 30)];
    assert!(joint_victims(100, 10, &idle, &shared).is_empty());
    assert_eq!(joint_victims(50, 10, &idle, &shared), vec![Slot::new(1)]);
    assert_eq!(
        joint_victims(80, 10, &idle, &shared),
        vec![Slot::new(1), Slot::new(2)]
    );
    let swapped = [(Slot::new(1), 30), (Slot::new(2), 40)];
    assert_eq!(
        joint_victims(50, 10, &idle, &swapped),
        vec![Slot::new(1), Slot::new(2)],
        "the older seat goes first though the younger shares more"
    );
    // Nothing shared: no seat to cut back.
    assert!(joint_victims(1, 10, &idle, &[(Slot::new(1), 0), (Slot::new(2), 0)]).is_empty());
}
