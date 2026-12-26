//! **An answer swapped out comes back in bounded time** (ADR-0055, amendment of 2026-12-26), through the whole driver.

use super::speculation_policy::speculating_world;
use super::*;

/// The quantum of a promise here; a return asks two of them beside its promise.
const QUANTUM: usize = 128;

/// A world of `seats` seats over a pool of `budget` positions, plain steps in rounds, swaps on.
fn world_of(seats: usize, budget: Option<usize>) -> ConcurrentWorld {
    let script: Vec<u32> = (0..20_000).map(|index| (index % 4) as u32).collect();
    let mut steps = ScriptedSteps::new(Vec::new())
        .holding(vec![script; seats])
        .forming_rounds()
        .declaring_minimum_chunk(1)
        .parking()
        .strictly();
    steps.budget = budget;
    let mut world = speculating_world(steps, 1_000, 2_000, false);
    world.runtime = world.runtime.with_top_up(QUANTUM, 2);
    world
}

fn of_tokens(tokens: u64) -> ServingRequest {
    generation().overriding(ConfigKey::MaxTokens, tokens)
}

/// **An endless stream of short requests takes none of the room a swapped answer waits for**, however much is free beside what
/// its return asks: nobody is seated while it is out, it is back before the next of them, and at the latest once the answer
/// beside it has ended.
///
/// **Mutation (run).** Seat a newcomer that fits beside the swapped answers' promises, as before: with the free room between
/// that sum and what a return asks one is seated while the answer is out.
#[test]
fn no_free_room_seats_a_short_request_before_a_swapped_answer() {
    let mut in_the_gap = 0;
    for room in (0..800).step_by(40) {
        let mut world = world_of(4, Some(4_000));
        for _ in 0..2 {
            world.seat(&of_tokens(300)).expect("both open");
        }
        for _ in 0..200 {
            world.advance().expect("a turn");
        }
        // the older alone fits: its next growth puts the younger out
        world.steps.borrow_mut().withheld_records = 3_600;
        for _ in 0..200 {
            if world.serving.swapped_out() > 0 {
                break;
            }
            world.advance().expect("a turn");
        }
        assert_eq!(world.serving.swapped_out(), 1, "nothing went out");
        world.steps.borrow_mut().withheld_records = 3_600 - room;
        let (mut out_for, mut ended) = (0, 0);
        for _ in 0..8_000 {
            let out = world.serving.swapped_out();
            out_for += usize::from(out > 0);
            if ended < 2 {
                let seated = world.seat(&of_tokens(6)).is_ok();
                assert!(!seated || out == 0, "seated before it, {room} free");
            }
            world.advance().expect("a turn");
            let answers = world.serving.take_answers();
            ended += answers
                .iter()
                .filter(|answer| answer.generated_tokens() == 300)
                .count();
            if ended == 2 && world.serving.in_flight() == 0 {
                break;
            }
        }
        assert!(world.serving.take_failures().is_empty());
        assert_eq!((ended, world.serving.in_flight()), (2, 0), "{room} free");
        assert_eq!(world.serving.preemption_counts().resumed, 1);
        // (the older one alone writes its last 200 tokens)
        assert!(out_for < 300, "out for {out_for} turns, {room} free");
        in_the_gap += usize::from(out_for > 10);
    }
    assert!(in_the_gap > 0 && in_the_gap < 20, "{in_the_gap}");
}

/// **An endless stream of short requests holds no swapped answer out**: nobody is seated while an answer is out, so it is back
/// before the next of them, whole.
///
/// **Mutation (run).** Seat a newcomer that fits beside the swapped answers' promises, as before: in some pool one is seated while
/// an answer is out.
#[test]
fn a_stream_of_short_requests_holds_no_swapped_answer_out() {
    let (mut swaps, mut waited) = (0, 0);
    for budget in (650..1_100).step_by(90) {
        let mut world = world_of(8, Some(budget));
        let mut long = 0;
        for tokens in [600, 150, 350] {
            long += usize::from(world.seat(&of_tokens(tokens)).is_ok());
        }
        assert!(long > 0, "a pool of {budget} seats nobody");
        let (mut ended, mut short) = (0, 0);
        for _ in 0..20_000 {
            // the stream ends with the last long answer, so nothing but the rule lets a swapped one back
            if ended < long {
                let out = world.serving.swapped_out();
                let seated = world.seat(&of_tokens(6)).is_ok();
                assert!(
                    !seated || out == 0,
                    "seated beside a swapped answer, pool {budget}"
                );
                waited += usize::from(out > 0);
            }
            world.advance().expect("a round");
            for answer in world.serving.take_answers() {
                assert_eq!(answer.capacity_stop(), None, "pool {budget}");
                if answer.generated_tokens() == 6 {
                    short += 1;
                } else {
                    ended += 1;
                }
            }
            if ended == long && world.serving.in_flight() == 0 {
                break;
            }
        }
        assert!(world.serving.take_failures().is_empty());
        assert_eq!((ended, world.serving.in_flight()), (long, 0), "{budget}");
        assert!(short > 0, "no short request was answered, pool {budget}");
        let counts = world.serving.preemption_counts();
        assert_eq!(counts.resumed, counts.preempted, "{counts:?}");
        swaps += counts.preempted;
    }
    assert!(swaps > 0 && waited > 0, "{swaps} swaps, {waited} waits");
}

/// **An answer larger than any room that others leave comes back when they have ended**, whole, and those that ask meanwhile
/// are seated behind it.
#[test]
fn an_answer_larger_than_any_room_beside_others_comes_back_when_they_end() {
    // (two answers of 1,200 tokens, the pool a third more than one)
    let mut world = world_of(3, Some(1_700));
    for _ in 0..2 {
        world.seat(&of_tokens(1_200)).expect("both open");
    }
    let mut order = Vec::new();
    let (mut asked, mut late) = (false, false);
    for _ in 0..6_000 {
        asked |= world.serving.swapped_out() > 0;
        if asked && !late {
            late = world.seat(&of_tokens(6)).is_ok();
        }
        world.advance().expect("a round");
        for answer in world.serving.take_answers() {
            assert_eq!(answer.capacity_stop(), None);
            order.push(answer.generated_tokens());
        }
        if late && world.serving.in_flight() == 0 {
            break;
        }
    }
    order.sort_unstable();
    assert_eq!(order, [6, 1_200, 1_200]);
    let counts = world.serving.preemption_counts();
    assert!(
        counts.preempted >= 1 && counts.resumed == counts.preempted,
        "{counts:?}"
    );
}

/// **With nothing running the next one is tried, so the device never stands idle for the first**: the pool lost room
/// meanwhile (another model of the card took it) and holds only the smaller of two answers. The first comes back once the
/// room does, and nobody is ended for want of it.
///
/// **Mutation.** End the first where it does not fit beside nobody, as before: it stops at the capacity.
#[test]
fn the_smaller_of_two_runs_while_the_first_waits_for_room_nobody_else_holds() {
    let mut world = world_of(3, Some(4_000));
    let long = long_generation().overriding(ConfigKey::MaxTokens, 300);
    for request in [of_tokens(300), of_tokens(300), long] {
        world.seat(&request).expect("a seat");
    }
    let mut answers = Vec::new();
    let mut round = |world: &mut ConcurrentWorld| {
        world.advance().expect("a round");
        answers.extend(world.serving.take_answers());
    };
    for _ in 0..150 {
        round(&mut world);
    }
    // the oldest alone fits now: its next growth puts the longest out, then the other
    world.steps.borrow_mut().withheld_records = 3_400;
    for _ in 0..3_000 {
        round(&mut world);
        if world.serving.preemption_counts().resumed > 0 {
            break;
        }
    }
    let counts = world.serving.preemption_counts();
    assert_eq!((counts.preempted, counts.resumed), (2, 1), "{counts:?}");
    let back = |world: &ConcurrentWorld| -> Vec<(&'static str, u32)> {
        let steps = world.steps.borrow();
        let moves = steps.seat_log.iter();
        let moves = moves.filter(|(word, _, _)| matches!(*word, "park" | "unpark"));
        moves.map(|(word, slot, _)| (*word, *slot)).collect()
    };
    assert_eq!(back(&world), [("park", 2), ("park", 1), ("unpark", 1)]);
    world.steps.borrow_mut().withheld_records = 0;
    for _ in 0..3_000 {
        round(&mut world);
        if world.serving.in_flight() == 0 {
            break;
        }
    }
    assert_eq!(back(&world).last(), Some(&("unpark", 2)));
    assert_eq!(answers.len(), 3);
    for answer in &answers {
        assert_eq!(answer.capacity_stop(), None);
        assert_eq!(answer.generated_tokens(), 300);
    }
}
