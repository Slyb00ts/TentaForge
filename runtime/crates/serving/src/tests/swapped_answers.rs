//! **An answer swapped out comes back in bounded time** (ADR-0055, amendment of 2026-12-26), through the whole driver.

use super::speculation_policy::speculating_world;
use super::*;
use crate::concurrent::{BackendRules, MixedRounds};

/// The quantum of a promise here; a return asks two of them beside its promise.
const QUANTUM: usize = 128;

/// A world of `seats` seats over a pool of `budget` positions, plain steps in rounds, swaps on.
fn world_of(seats: usize, budget: Option<usize>) -> ConcurrentWorld {
    world_folding(seats, budget, false)
}

/// The same, for a model whose state folds (`folded`): its seats cannot rewind.
fn world_folding(seats: usize, budget: Option<usize>, folded: bool) -> ConcurrentWorld {
    let script: Vec<u32> = (0..20_000).map(|index| (index % 4) as u32).collect();
    let mut steps = ScriptedSteps::new(Vec::new())
        .holding(vec![script; seats])
        .forming_rounds()
        .declaring_minimum_chunk(1)
        .parking()
        .strictly();
    steps.budget = budget;
    steps.rewinds = !folded;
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

/// **The prompts that give way are those behind the short answer, the latest first**: none before it, none whose pass has not
/// ended, and nobody where only answers are seated.
///
/// **Mutation.** Begin at the short answer's own place or at zero, or take one in a pass: another list.
#[test]
fn the_prompts_that_give_way_are_those_behind_the_short_answer() {
    use crate::concurrent::{PromptBehind, prompts_behind};
    use PromptBehind::{Goes, InAPass, No};
    let seats = [Goes, No, Goes, InAPass, Goes, No];
    assert_eq!(prompts_behind(&seats, 1), [4, 2]);
    assert_eq!(prompts_behind(&seats, 2), [4]);
    assert_eq!(prompts_behind(&seats, 5), [0_usize; 0]);
    assert_eq!(prompts_behind(&[No; 4], 0), [0_usize; 0]);
}

/// A prompt long enough for several chunks, forty tokens to write.
fn a_late_prompt() -> ServingRequest {
    long_generation().overriding(ConfigKey::MaxTokens, 40)
}

/// Seat 0 writes `tokens` tokens, and behind it seat 1 stands at its prompt with a chunk written and every further one
/// refused.
fn an_answer_and_a_prompt(tokens: u64, folded: bool) -> ConcurrentWorld {
    let mut world = world_folding(3, Some(4_000), folded);
    world.serving.set_prefill_slice(std::time::Duration::ZERO);
    world.seat(&of_tokens(tokens)).expect("the answer");
    for _ in 0..20 {
        world.advance().expect("a turn");
    }
    let before = world.serving.prompt_positions_written();
    world.seat(&a_late_prompt()).expect("the late prompt");
    for _ in 0..50 {
        if world.serving.prompt_positions_written() > before {
            break;
        }
        world.advance().expect("a turn");
    }
    assert!(world.serving.seat_progress()[1].prefilling, "written whole");
    world.steps.borrow_mut().short_prefills_of.insert(1);
    world
}

/// Withholds every block nobody was promised, and turns until somebody goes out: its seat.
fn who_goes_out(world: &mut ConcurrentWorld) -> u32 {
    {
        let mut steps = world.steps.borrow_mut();
        let promised: usize = steps.promised.iter().sum();
        steps.withheld_records = 4_000 - promised;
    }
    for _ in 0..1_000 {
        world.advance().expect("a turn");
        let progress = world.serving.seat_progress();
        if let Some(out) = progress.iter().find(|seat| seat.swapped) {
            return out.slot.get();
        }
    }
    panic!("nobody went out");
}

/// Gives the withheld blocks back and turns until nobody is out.
fn all_come_back(world: &mut ConcurrentWorld) {
    world.steps.borrow_mut().withheld_records = 0;
    for _ in 0..1_000 {
        if world.serving.swapped_out() == 0 {
            return;
        }
        world.advance().expect("a turn");
    }
    panic!("somebody stayed out");
}

/// The answers of a world that runs to its end, by request.
fn the_texts(world: &mut ConcurrentWorld) -> Vec<(u64, String)> {
    world.steps.borrow_mut().short_prefills_of.clear();
    let mut texts = Vec::new();
    for _ in 0..5_000 {
        if world.serving.in_flight() == 0 {
            break;
        }
        world.advance().expect("a turn");
        for answer in world.serving.take_answers() {
            assert_eq!(answer.capacity_stop(), None);
            texts.push((answer.request().get(), answer.text().to_owned()));
        }
    }
    let failures = world.serving.take_failures();
    assert!(failures.is_empty(), "{failures:?}");
    texts.sort();
    texts
}

/// **A later request that is still at its prompt gives way before an answer stops** (two R9700s, 32 clients at 8K, 2026-12-28:
/// an answer of three tokens stood for 7.5 s while a prompt admitted behind it kept its blocks): the prompt goes out with
/// what it has written, nobody new is seated while it is out, the answer writes on, and both answer what they answer with
/// room to spare, on a model whose seats rewind and on one whose state folds.
///
/// **Mutation (run).** Ask the answers alone ([`crate::concurrent::prompts_behind`] left out): the answer itself goes out.
/// Seat a newcomer beside it (`held_for_swapped` left out): one is seated.
#[test]
fn a_prompt_behind_gives_way_before_an_answer_stops() {
    for folded in [false, true] {
        let mut world = an_answer_and_a_prompt(300, folded);
        assert_eq!(who_goes_out(&mut world), 1, "folded {folded}");
        let written = world.serving.seat_progress()[0].generated_tokens;
        for _ in 0..20 {
            assert!(world.seat(&of_tokens(6)).is_err(), "seated before it");
            world.advance().expect("a turn");
        }
        let progress = world.serving.seat_progress();
        assert!(progress[1].swapped, "back without room");
        assert!(progress[0].generated_tokens > written, "the answer stands");
        all_come_back(&mut world);
        let texts = the_texts(&mut world);
        let mut roomy = an_answer_and_a_prompt(300, folded);
        assert_eq!(texts, the_texts(&mut roomy), "folded {folded}");
        assert_eq!(texts.len(), 2);
        let counts = world.serving.preemption_counts();
        assert_eq!((counts.preempted, counts.resumed), (1, 1), "{counts:?}");
        let steps = world.steps.borrow();
        let parks = steps.seat_log.iter().filter(|(word, ..)| *word == "park");
        assert!(
            parks.clone().all(|(_, slot, held)| *slot == 1 && *held > 0),
            "{:?}",
            parks.collect::<Vec<_>>()
        );
    }
}

/// **A prompt gives way to growth twice; the third time an answer does as before**, and everything is answered.
///
/// **Mutation (run).** Leave the count out of `prompts_for_growth`: the prompt goes out a third time.
#[test]
fn a_prompt_gives_way_to_growth_twice() {
    let mut world = an_answer_and_a_prompt(900, false);
    let mut out = Vec::new();
    for _ in 0..3 {
        out.push(who_goes_out(&mut world));
        all_come_back(&mut world);
    }
    assert_eq!(out, [1, 1, 0]);
    assert_eq!(the_texts(&mut world).len(), 2);
}

/// **A prompt whose pass has begun and not ended is not chosen**: its call stopped at a layer (ABI 80), and going out would
/// give up what it has run. The answer grows on within its margin until that pass has ended.
///
/// **Mutation (run).** Take a prompt in a pass as any other: it goes out with its call held.
#[test]
fn a_prompt_gives_way_once_its_pass_has_ended() {
    use std::time::Duration;
    let steps = ScriptedSteps::new(Vec::new())
        .holding(vec![vec![0; 2_000]; 2])
        .pausing_prefill_per_token(Duration::from_micros(150))
        .pausing_decode(Duration::from_millis(2))
        .on_virtual_time()
        .packing_prefill()
        .declaring_minimum_chunk(1)
        .parking()
        .strictly()
        .budgeted(4_000)
        .cutting_passes(8);
    let mut world = speculating_world(steps, 1_000, 2_000, false);
    // (short of room, the answer has 64 tokens of its margin left, and the call ends within eight rounds)
    world.runtime = world.runtime.with_top_up(128, 64);
    world.serving.set_prefill_slice(Duration::from_millis(240));
    world.serving.set_rules(&crate::concurrent::BackendRules {
        decode_gap: Some(Duration::from_millis(250)),
        prefill_call_rows: 512,
        prompt_cut: Some(100),
        ..crate::concurrent::BackendRules::UNBATCHED
    });
    world.seat(&of_tokens(600)).expect("the answer");
    for _ in 0..4 {
        world.advance().expect("a turn");
    }
    world.seat(&a_late_prompt()).expect("the late prompt");
    for _ in 0..1_000 {
        if world.steps.borrow().held_cut.is_some() {
            break;
        }
        world.advance().expect("a turn");
    }
    assert!(world.steps.borrow().held_cut.is_some(), "no call was cut");
    assert_eq!(who_goes_out(&mut world), 1);
    {
        let steps = world.steps.borrow();
        assert!(steps.held_cut.is_none(), "it went out in a pass");
        assert!(steps.cuts_given_up.is_empty(), "a pass was given up");
    }
    all_come_back(&mut world);
    assert_eq!(the_texts(&mut world).len(), 2);
}

/// Two answers of 1,200 tokens over a pool a third larger than one, an answer staying out for `turn` before it takes a place.
fn two_long_answers(pool: usize, turn: std::time::Duration) -> ConcurrentWorld {
    let mut world = world_of(2, Some(pool));
    world.serving.set_turn(turn);
    for _ in 0..2 {
        world.seat(&of_tokens(1_200)).expect("both open");
    }
    world
}

/// The answers of a world that runs to its end, in the order they ended, and the most rounds in a row an answer stood out for.
fn run_out(world: &mut ConcurrentWorld) -> (Vec<(u64, String)>, usize) {
    let (mut texts, mut longest, mut out_for) = (Vec::new(), 0, 0);
    for _ in 0..20_000 {
        if world.serving.in_flight() == 0 {
            break;
        }
        world.advance().expect("a turn");
        out_for = if world.serving.swapped_out() > 0 {
            out_for + 1
        } else {
            0
        };
        longest = longest.max(out_for);
        for answer in world.serving.take_answers() {
            assert_eq!(answer.capacity_stop(), None);
            assert_eq!(answer.generated_tokens(), 1_200);
            texts.push((answer.request().get(), answer.text().to_owned()));
        }
    }
    assert!(world.serving.take_failures().is_empty());
    assert_eq!(world.serving.in_flight(), 0, "somebody never ended");
    texts.sort();
    (texts, longest)
}

/// **An answer that stands outside takes a place after a turn's time**, and both write the texts they write with room to spare;
/// within that time nobody gives a place.
///
/// **Mutation.** Leave the turn out of `resume_swapped`: no turn is counted. Take the place whatever the time: one is counted
/// where a turn takes an hour.
#[test]
fn an_answer_outside_takes_a_place_after_a_turns_time() {
    use std::time::Duration;
    let short = Duration::from_millis(1);
    let (whole, _) = run_out(&mut two_long_answers(4_000, short));
    assert_eq!(whole.len(), 2);

    let mut world = two_long_answers(1_700, short);
    let (texts, _) = run_out(&mut world);
    let turned = world.serving.preemption_counts();
    assert!(turned.turns > 0, "{turned:?}");
    assert_eq!(turned.resumed, turned.preempted, "{turned:?}");
    assert_eq!(texts, whole);

    let mut world = two_long_answers(1_700, Duration::from_secs(3_600));
    let (texts, _) = run_out(&mut world);
    let stood = world.serving.preemption_counts();
    assert_eq!((stood.turns, stood.preempted), (0, 1), "{stood:?}");
    assert_eq!(texts, whole);
}

/// Four answers of 1,200 tokens over a pool of `pool`, one that is out taking a place at every boundary.
fn four_answers_in_turns(pool: usize, folded: bool) -> ConcurrentWorld {
    let mut world = world_folding(4, Some(pool), folded);
    world.serving.set_turn(std::time::Duration::ZERO);
    for _ in 0..4 {
        world.seat(&of_tokens(1_200)).expect("all four open");
    }
    world
}

/// How often each seat was copied out.
fn times_out(world: &ConcurrentWorld) -> [usize; 4] {
    let steps = world.steps.borrow();
    let mut times = [0; 4];
    for (word, slot, _) in &steps.seat_log {
        if *word == "park" {
            times[*slot as usize] += 1;
        }
    }
    times
}

/// **Answers that go out and come back many times write what they write with room to spare**, on a model whose seats rewind and
/// on one whose state folds: every one of the four is out five times at the least, and each copy out has its copy back.
///
/// **Mutation (run).** Bring a seat back a position short (`record.positions - 1` in `swap_in`): another text or a refused step.
#[test]
fn answers_that_go_out_many_times_write_the_same_texts() {
    for folded in [false, true] {
        let mut roomy = four_answers_in_turns(8_000, folded);
        let (whole, _) = run_out(&mut roomy);
        assert_eq!((whole.len(), times_out(&roomy)), (4, [0; 4]));
        let mut world = four_answers_in_turns(3_600, folded);
        let (texts, _) = run_out(&mut world);
        let times = times_out(&world);
        assert!(times.iter().all(|times| *times >= 5), "{times:?}");
        let counts = world.serving.preemption_counts();
        let moved = times.iter().sum::<usize>() as u64;
        assert_eq!((counts.preempted, counts.resumed), (moved, moved));
        assert_eq!(counts.capacity_stops, 0);
        assert_eq!(texts, whole, "folded {folded}, {moved} moves");
    }
}

/// **A turn whose copies would end past the decode gap is not taken**: every answer waits for room as before.
///
/// **Mutation.** Leave the gap out of `takes_a_turn`: turns are counted.
#[test]
fn no_turn_is_taken_that_the_gap_does_not_hold() {
    let mut world = four_answers_in_turns(3_600, false);
    world.serving.set_rules(&crate::concurrent::BackendRules {
        decode_gap: Some(std::time::Duration::ZERO),
        ..crate::concurrent::BackendRules::UNBATCHED
    });
    let (texts, _) = run_out(&mut world);
    let counts = world.serving.preemption_counts();
    assert_eq!(texts.len(), 4);
    assert!(counts.preempted > 0 && counts.turns == 0, "{counts:?}");
}

/// **A store that holds no more than those already out has no turn**: nobody goes, nobody is ended for it, and all four are
/// answered.
///
/// **Mutation.** Bring the waiting one back before the copy of the other is taken: a turn is counted.
#[test]
fn a_full_store_has_no_turn() {
    let mut world = four_answers_in_turns(4_000, false);
    world.steps.borrow_mut().park_room = Some(1);
    let (texts, _) = run_out(&mut world);
    let counts = world.serving.preemption_counts();
    assert_eq!(texts.len(), 4);
    assert!(counts.preempted > 0 && counts.turns == 0, "{counts:?}");
}

/// **No prompt is written at the boundary of a turn**: its copies stand in the decoders' gap where a prompt's piece would.
///
/// **Mutation (run).** Leave `turned` out of the boundary: a prompt's positions grow there.
#[test]
fn no_prompt_is_written_beside_a_turn() {
    a_prompt_beside_turns(false);
}

/// **And no mixed round carries a piece of it there**, on a backend whose rounds do.
///
/// **Mutation (run).** Leave the mixed round open at the boundary of a turn: it writes the prompt there.
#[test]
fn no_mixed_round_carries_a_prompt_beside_a_turn() {
    a_prompt_beside_turns(true);
}

/// Two answers take turns beside a prompt whose positions must stand at every boundary of a turn, and the copies cost so little that
/// one is due at each: no two boundaries in a row have one; `mixing` on a backend whose decode rounds carry prompt pieces.
///
/// **Mutation (run).** Leave `turned_before` out of `takes_a_turn`: a turn follows a turn, and the prompt has no boundary.
fn a_prompt_beside_turns(mixing: bool) {
    let mut world = a_prompt_and_two_answers_in_turns();
    if mixing {
        {
            let mut steps = world.steps.borrow_mut();
            (steps.packs_prefill, steps.mixes_rows) = (true, true);
        }
        world.serving.set_rules(&BackendRules {
            mixed: Some(MixedRounds::whole(512)),
            ..BackendRules::UNBATCHED
        });
    }
    world.serving.set_turn_share(0);
    let (mut beside, mut behind) = (0, false);
    for _ in 0..200 {
        let before = world.serving.preemption_counts().turns;
        let written = world.steps.borrow().held[0];
        let prompt = world.serving.seat_progress();
        let prompt = prompt.first().is_some_and(|seat| seat.prefilling);
        world.advance().expect("a turn");
        let turned = world.serving.preemption_counts().turns > before;
        if prompt && turned {
            beside += 1;
            assert_eq!(world.steps.borrow().held[0], written);
            assert!(!behind, "a turn behind a turn, the prompt at {written}");
        }
        behind = turned;
    }
    assert!(beside > 0, "no turn beside the prompt");
    // (and it is written though the answers go on taking turns: none stands at the boundary behind another)
    let mut written = Vec::new();
    for _ in 0..20_000 {
        if world.serving.in_flight() == 0 {
            break;
        }
        world.advance().expect("a turn");
        let answers = world.serving.take_answers();
        written.extend(answers.iter().map(|answer| answer.generated_tokens()));
    }
    written.sort_unstable();
    assert_eq!(written, [40, 1_200, 1_200]);
    assert_eq!(world.serving.mixed_round_counts().rounds > 0, mixing);
}

/// A prompt whose chunks were refused so far, and two answers that take turns beside it at every boundary that lets them.
fn a_prompt_and_two_answers_in_turns() -> ConcurrentWorld {
    let mut world = world_of(3, Some(8_000));
    world.serving.set_turn(std::time::Duration::ZERO);
    world.serving.set_prefill_slice(std::time::Duration::ZERO);
    world.seat(&a_late_prompt()).expect("the prompt");
    world.steps.borrow_mut().short_prefills_of.insert(0);
    for _ in 0..2 {
        world.seat(&of_tokens(1_200)).expect("an answer");
    }
    for _ in 0..200 {
        world.advance().expect("a turn");
    }
    {
        let mut steps = world.steps.borrow_mut();
        // (beside the prompt there is room for one of the two answers to its end, not for both)
        steps.withheld_records = 8_000 - steps.promised[0] - 1_700;
    }
    for _ in 0..4_000 {
        if world.serving.preemption_counts().turns > 0 {
            break;
        }
        world.advance().expect("a turn");
    }
    world.steps.borrow_mut().short_prefills_of.clear();
    // (the prompt refused so far is asked again within half a second, so from here on only the turns hold it)
    std::thread::sleep(std::time::Duration::from_millis(510));
    world
}

/// **Nor is one written beside the copy of a turn that comes to nothing**: the gap is spent though nobody came back.
///
/// **Mutation (run).** Count the gap as spent only where the waiting one is restored: the prompt's positions grow there.
#[test]
fn no_prompt_is_written_beside_a_turn_that_fails() {
    let mut world = a_prompt_and_two_answers_in_turns();
    let mut beside = 0;
    for _ in 0..400 {
        let out = world.serving.swapped_out();
        let written = world.steps.borrow().held[0];
        let prompt = world.serving.seat_progress();
        let prompt = prompt.first().is_some_and(|seat| seat.prefilling);
        // (the copy of the one that waits finds no room for its record, behind the answer that went out for it)
        world.steps.borrow_mut().short_unparks = (usize::from(out == 1), false);
        world.advance().expect("a turn");
        if prompt && (out, world.serving.swapped_out()) == (1, 2) {
            beside += 1;
            assert_eq!(world.steps.borrow().held[0], written);
        }
    }
    assert!(beside > 0, "no turn failed beside the prompt");
}

/// Two answers of 1,200 tokens over a pool that holds one of them, the younger out: what the store then says of its copy is set
/// by the caller.
fn one_answer_outside() -> ConcurrentWorld {
    let mut world = two_long_answers(1_700, std::time::Duration::from_secs(3_600));
    for _ in 0..4_000 {
        if world.serving.swapped_out() > 0 {
            return world;
        }
        world.advance().expect("a turn");
    }
    panic!("nobody went out");
}

/// **A copy that the backend has no room for yet is asked for again** (a state record short behind a promise that held): as a
/// miss and as `BUSY`, the answer waits outside with its copy and writes the text it writes with room to spare.
///
/// **Mutation.** Leave `last_unpark_waits` out of `swap_in`: the answer is lost at the first of them and ends short.
#[test]
fn a_copy_without_room_is_asked_for_again() {
    let (whole, _) = run_out(&mut two_long_answers(
        4_000,
        std::time::Duration::from_secs(3_600),
    ));
    for busy in [false, true] {
        let mut world = one_answer_outside();
        // (room for both from here on, so each boundary promises it its blocks and finds the copy short)
        world.steps.borrow_mut().budget = Some(4_000);
        world.steps.borrow_mut().short_unparks = (7, busy);
        let (texts, _) = run_out(&mut world);
        assert_eq!(texts, whole, "busy {busy}");
        let swaps = world.runtime.swap_counts();
        assert_eq!((swaps.waited, swaps.lost), (7, 0), "busy {busy}");
        let counts = world.serving.preemption_counts();
        assert_eq!(
            (counts.resumed, counts.capacity_stops, counts.turns),
            (1, 0, 0)
        );
    }
}

/// **One that stays short ends once nobody holds a block beside it**, with what it wrote, and no answer goes out for it
/// meanwhile, however short a turn is.
///
/// **Mutation.** Answer the shortage as one block that the pool lacks: the other answer goes out for it again and again.
#[test]
fn a_copy_that_never_finds_room_ends_with_the_last_neighbour() {
    let mut world = one_answer_outside();
    world.serving.set_turn(std::time::Duration::ZERO);
    world.steps.borrow_mut().budget = Some(4_000);
    world.steps.borrow_mut().short_unparks = (usize::MAX, false);
    let mut ended = Vec::new();
    for _ in 0..8_000 {
        if world.serving.in_flight() == 0 {
            break;
        }
        world.advance().expect("a turn");
        let answers = world.serving.take_answers();
        ended.extend(
            answers
                .iter()
                .map(|answer| (answer.generated_tokens(), answer.capacity_stop().is_some())),
        );
    }
    assert_eq!(world.serving.in_flight(), 0, "it goes round without an end");
    assert_eq!(ended.len(), 2);
    assert_eq!(ended[0], (1_200, false), "the neighbour is written whole");
    assert!(ended[1].0 < 1_200 && ended[1].1, "{ended:?}");
    let counts = world.serving.preemption_counts();
    assert_eq!((counts.preempted, counts.turns), (1, 0), "{counts:?}");
}

/// **A copy that nobody holds any more ends its answer at once**, beside one that writes on.
///
/// **Mutation.** Wait for every miss: it stands until its neighbour has ended.
#[test]
fn a_copy_that_is_gone_ends_its_answer_at_once() {
    let mut world = one_answer_outside();
    {
        let mut steps = world.steps.borrow_mut();
        steps.budget = Some(4_000);
        steps.parked.clear();
        steps.parked_content.clear();
    }
    for _ in 0..3 {
        world.advance().expect("a turn");
    }
    let answers = world.serving.take_answers();
    assert_eq!(answers.len(), 1, "it stands");
    assert!(answers[0].capacity_stop().is_some());
    assert_eq!(world.runtime.swap_counts().lost, 1);
    assert_eq!(world.serving.in_flight(), 1);
}

/// **An answer whose copy a step of the device keeps out waits, and comes back once the step is over**, with the text it writes with
/// room to spare.
///
/// **Mutation (run).** Take the wait for a lost copy: the answer ends short.
#[test]
fn a_copy_that_a_step_keeps_out_is_asked_for_again() {
    let hour = std::time::Duration::from_secs(3_600);
    let (whole, _) = run_out(&mut two_long_answers(4_000, hour));
    let mut world = one_answer_outside();
    world.steps.borrow_mut().budget = Some(4_000);
    world.steps.borrow_mut().kept_unparks = 7;
    let (texts, _) = run_out(&mut world);
    assert_eq!(texts, whole);
    let swaps = world.runtime.swap_counts();
    assert_eq!((swaps.waited, swaps.lost), (7, 0));
}

/// **One whose step never ends waits for a bounded time** once nobody else is seated, five times the patience of a lone request:
/// it ends with what it wrote.
///
/// **Mutation (run).** Answer the wait as room on its way: it stands for ever.
#[test]
fn a_copy_that_a_step_always_keeps_out_ends_after_the_patience() {
    use std::time::{Duration, Instant};
    let patience = Duration::from_millis(60);
    let mut world = one_answer_outside();
    world.serving.set_lone_busy_patience(patience);
    world.steps.borrow_mut().budget = Some(4_000);
    world.steps.borrow_mut().kept_unparks = usize::MAX;
    let (mut ended, mut alone) = (Vec::new(), None);
    let began = Instant::now();
    while world.serving.in_flight() > 0 && began.elapsed() < Duration::from_secs(20) {
        world.advance().expect("a turn");
        for answer in world.serving.take_answers() {
            ended.push((answer.generated_tokens(), answer.capacity_stop().is_some()));
        }
        if world.serving.in_flight() == 1 {
            alone.get_or_insert_with(Instant::now);
        }
    }
    assert_eq!(world.serving.in_flight(), 0, "it stands for ever");
    assert_eq!(ended[0], (1_200, false), "its neighbour is written whole");
    assert!(ended[1].0 < 1_200 && ended[1].1, "{ended:?}");
    let alone = alone.expect("it stood alone").elapsed();
    assert!(alone >= patience * 4, "ended after {alone:?}");
}

/// **Nor does the loop of a one-shot command leave it outside** ([`ConcurrentServing::run_to_completion`]): with nobody else
/// seated its turns step nothing, and it is asked again after a sleep.
///
/// **Mutation (run).** Stop at a turn that stepped nothing: the answer is still seated.
#[test]
fn a_one_shot_run_waits_for_a_copy_that_a_step_keeps_out() {
    let mut world = one_answer_outside();
    world.steps.borrow_mut().budget = Some(4_000);
    world.steps.borrow_mut().kept_unparks = usize::MAX;
    while world.serving.in_flight() > 1 {
        world.advance().expect("a turn");
    }
    world.steps.borrow_mut().kept_unparks = 3;
    let (clock, audit) = (super::clock(), &mut world.audit);
    let turns = world
        .serving
        .run_to_completion(&world.runtime, &clock, audit);
    turns.expect("the run");
    assert_eq!(world.serving.in_flight(), 0, "it was left outside");
    let answers = world.serving.take_answers();
    let written = answers.iter().map(|answer| answer.generated_tokens());
    assert_eq!(written.collect::<Vec<_>>(), [1_200, 1_200]);
}

/// The four answers of [`four_answers_in_turns`] on a model whose state folds, in a pool of which `set` spoils the first turn that
/// needs two answers' blocks: the seats that went out in that turn, and those asked back behind it, in order.
fn a_spoiled_turn(set: impl Fn(&mut ScriptedSteps)) -> (Vec<u32>, Vec<u32>, ConcurrentWorld) {
    let mut world = four_answers_in_turns(3_600, true);
    for _ in 0..20_000 {
        if world.serving.swapped_out() == 1 && world.serving.preemption_counts().turns > 0 {
            break;
        }
        world.advance().expect("a turn");
    }
    let counts = world.serving.preemption_counts();
    assert_eq!(world.serving.swapped_out(), 1, "{counts:?}");
    {
        let mut steps = world.steps.borrow_mut();
        // (no room beside the promises: the one outside lacks its own promise and the headroom, more than any gives alone)
        let promised: usize = steps.promised.iter().sum();
        steps.withheld_records = 3_600 - promised;
        set(&mut steps);
    }
    let from = world.steps.borrow().seat_log.len();
    let mut out = Vec::new();
    for _ in 0..200 {
        let before = world.steps.borrow().seat_log.len();
        world.advance().expect("a turn");
        let steps = world.steps.borrow();
        let parks = steps.seat_log[before..].iter();
        out.extend(parks.filter(|(word, ..)| *word == "park").map(|own| own.1));
        if !out.is_empty() {
            break;
        }
    }
    for _ in 0..3 {
        world.advance().expect("a turn");
    }
    let asked = {
        let steps = world.steps.borrow();
        let log = steps.seat_log[from..].iter();
        let words = log.skip_while(|(word, ..)| *word != "park");
        let words = words.filter(|(word, ..)| *word == "unpark");
        words.map(|own| own.1).collect()
    };
    (out, asked, world)
}

/// Whether the rest of a spoiled world writes the four texts of a run with room to spare.
fn ends_whole(mut world: ConcurrentWorld) {
    {
        let mut steps = world.steps.borrow_mut();
        steps.withheld_records = 0;
        steps.park_room = None;
    }
    let (whole, _) = run_out(&mut four_answers_in_turns(8_000, true));
    let (texts, _) = run_out(&mut world);
    assert_eq!(texts, whole);
    assert_eq!(world.serving.preemption_counts().capacity_stops, 0);
}

/// **An answer that went out for a turn the store then refused is the first to return.**
///
/// **Mutations (run).** Leave the mark out (`out_for_nothing`): the one that was out before it is asked first and finds no room, and
/// the other stays out behind it. Ask the room of a top-up beside its promise (`beside`): the pool has only what it gave.
#[test]
fn an_answer_that_went_out_for_nothing_comes_back_first() {
    let (out, asked, world) = a_spoiled_turn(|steps| steps.park_room = Some(2));
    assert_eq!(out.len(), 1, "{out:?}");
    assert_eq!(asked.first(), out.first(), "{asked:?}");
    ends_whole(world);
}

/// **No second answer goes out for one that lacks something other than blocks**, and the first is back at the next boundary.
///
/// **Mutation (run).** Go on for every shortage: the next answer goes out as well.
#[test]
fn a_shortage_that_is_no_blocks_ends_a_turn() {
    let (out, _, world) = a_spoiled_turn(|steps| {
        // (two are to go: neither gives enough alone, and the first copy out finds the rest given back meanwhile)
        steps.park_frees = 1_024;
        steps.short_unparks = (1, false);
    });
    assert_eq!(out.len(), 1, "{out:?}");
    ends_whole(world);
}

/// **A turn waits for a round that runs ahead, and the round before it starts none**: no answer is copied for a turn beside a round
/// in flight, though every round but those told so has one behind it, and the texts are those of a run with room to spare.
///
/// **Mutations (run).** Leave `runs_ahead` out of `takes_a_turn`: answers go out beside a round. Leave the word out of `next_call`:
/// a round always runs ahead and no turn is taken.
#[test]
fn a_turn_waits_for_a_round_that_runs_ahead() {
    let short = std::time::Duration::from_millis(1);
    let (whole, _) = run_out(&mut two_long_answers(4_000, short));
    let mut world = two_long_answers(1_700, short);
    world.steps.borrow_mut().chains = true;
    let (texts, _) = run_out(&mut world);
    let counts = world.serving.preemption_counts();
    assert!(counts.turns > 3, "{counts:?}");
    let beside = world.steps.borrow().parked_beside_a_round;
    assert!(
        beside <= counts.preempted - counts.turns,
        "{beside} {counts:?}"
    );
    assert_eq!(texts, whole);
}

/// **The models of one device share the time between two turns**: beside a model that has just taken one the other takes none,
/// though it has an answer that has long been out.
///
/// **Mutation (run).** Leave the device out of `takes_a_turn` (`turns_rest`): the second model takes its turns as well.
#[test]
fn two_models_of_a_device_share_the_time_between_turns() {
    let short = std::time::Duration::from_millis(1);
    let turns_beside = |shared: bool| {
        let room = crate::device_room::DeviceRoom::new();
        let mut worlds = [1_700, 1_700].map(|pool| {
            let mut world = two_long_answers(pool, short);
            if shared {
                world.runtime.join_device_room(&room);
            }
            // (so many times the copies, a day goes by)
            world.serving.set_turn_share(u32::MAX);
            world
        });
        worlds.each_mut().map(|world| {
            for _ in 0..2_000 {
                world.advance().expect("a turn");
            }
            world.serving.preemption_counts().turns
        })
    };
    assert_eq!(turns_beside(false), [1, 1]);
    assert_eq!(turns_beside(true), [1, 0]);
}
