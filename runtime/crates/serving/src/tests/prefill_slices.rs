// =============================================================================
// File: tests/prefill_slices.rs
// Description: A long prompt is prefilled in bounded slices between decode rounds: a running seat
//              keeps stepping while it is written, a shorter prompt goes first, a long one is not
//              starved, and the chunks and the answers are those of a whole prefill.
// Example: cargo test -p tenta-serving prefill_slices
// =============================================================================

//! The scripted executor records every step it ran, in order, with its seat
//! ([`super::ScriptedSteps::order`]), and every prefill chunk's first position and length
//! ([`super::ScriptedSteps::prefilled`]). What these tests read is that record, not the driver's own
//! bookkeeping. A zero slice runs exactly one chunk per slice, so the interleaving is a function of
//! the driver's rules and not of the machine's speed.

use super::{
    ConcurrentWorld, SCRIPT_END_OF_SEQUENCE, ScriptedSteps, StepKind, credential, generation,
    long_generation, region_of,
};
use crate::concurrent::{PREFILL_STARVATION_SLICES, Turn};
use crate::fixture::MODEL;
use crate::ports::PromptTurn;
use crate::request::ServingRequest;
use std::time::Duration;

/// A prompt of `words` repetitions: the fixture encodes a byte a token and cuts chunks of 128.
fn prompt_of(words: usize) -> ServingRequest {
    let content = "Witaj ".repeat(words);
    ServingRequest::generation(credential(), MODEL, vec![PromptTurn::of("user", &content)])
}

/// Turns until every seat is answered.
fn drain(world: &mut ConcurrentWorld) {
    for _ in 0..10_000 {
        let turn = world.advance().expect("a turn");
        if turn == Turn::Idle || world.serving.in_flight() == 0 {
            return;
        }
    }
    panic!("the seats never drained");
}

/// One decoding seat, then a long prompt seated beside it, under `slice`; answers the executor's
/// step order from the long prompt's seating on, its prefill chunks, both answers' committed tokens
/// and both seats' written regions.
#[allow(clippy::type_complexity)]
fn decoding_then_long(
    slice: Option<Duration>,
) -> (
    Vec<(u32, StepKind)>,
    Vec<(u64, usize, bool)>,
    Vec<Vec<u32>>,
    Vec<Vec<u32>>,
) {
    let mut world = ConcurrentWorld::over(
        ScriptedSteps::new(Vec::new()).holding(vec![vec![0; 24], vec![1, 0, 1, 0, 1, 0]]),
    )
    .expect("a two-seat world");
    if let Some(slice) = slice {
        world.serving.set_prefill_slice(slice);
    }
    world
        .seat(&generation())
        .expect("the short request takes seat 0");
    world.advance().expect("seat 0 steps");
    world.advance().expect("seat 0 steps again");
    let from = world.steps.borrow().order.len();
    let chunks_from = world.steps.borrow().prefilled.len();
    world
        .seat(&long_generation())
        .expect("the long request takes seat 1");
    drain(&mut world);
    let mut answers: Vec<_> = world.serving.take_answers();
    answers.sort_by_key(|answer| answer.request().get());
    let steps = world.steps.borrow();
    (
        steps.order[from..].to_vec(),
        steps.prefilled[chunks_from..].to_vec(),
        answers
            .iter()
            .map(|answer| answer.committed_tokens().to_vec())
            .collect(),
        vec![region_of(&steps, 0), region_of(&steps, 1)],
    )
}

/// **A long prompt seated beside a decoding seat is written one slice at a time, and the decoding
/// seat steps between every two of its chunks**, from its first chunk on: seating writes none of
/// it. The chunks, the answers and what each seat's region holds are exactly those of the whole
/// prefill in one slice.
///
/// **Mutation.** Run a slice inside `seat` (the admission slice before phase 2), or the whole
/// prefill there, or grant a decode turn to a seat still prefilling: the order has two chunks of
/// seat 1 back to back, or the flow refuses the early step and the long request fails. (This fixture forms no batched rounds, so
/// slices inside a round are [`a_slice_never_runs_while_a_pass_is_being_claimed`]'s.)
#[test]
fn a_long_prompt_is_prefilled_between_the_turns_of_a_decoding_seat() {
    let (order, chunks, answers, regions) = decoding_then_long(Some(Duration::ZERO));
    let (_, whole_chunks, whole_answers, whole_regions) = decoding_then_long(None);

    let prefills: Vec<usize> = order
        .iter()
        .enumerate()
        .filter(|(_, step)| **step == (1, StepKind::Prefill))
        .map(|(index, _)| index)
        .collect();
    assert!(
        prefills.len() >= 3,
        "the long prompt was not long enough to slice: {chunks:?}"
    );
    // Every turn is one slice and one step of the decoding seat, the first chunk's included, for as
    // long as the decoding seat has steps left.
    let last_decode = order
        .iter()
        .rposition(|step| *step == (0, StepKind::Decode))
        .expect("the decoding seat steps beside the long prompt");
    let checked: Vec<&[usize]> = prefills
        .windows(2)
        .filter(|pair| pair[0] < last_decode)
        .collect();
    assert!(
        checked.len() >= 2,
        "the decoding seat finished before two of the long prompt's chunks: {order:?}"
    );
    for pair in checked {
        assert!(
            order[pair[0]..pair[1]].contains(&(0, StepKind::Decode)),
            "two chunks of the long prompt ran with no step of the decoding seat between them: \
             {order:?}"
        );
    }
    assert_eq!(
        chunks, whole_chunks,
        "slicing changed which chunks the long prompt was cut into"
    );
    assert_eq!(answers, whole_answers, "slicing changed an answer");
    assert_eq!(regions, whole_regions, "slicing changed what a seat holds");
    // And the control: under the default slice the whole prompt is written in one slice, with no
    // step between its chunks.
    let (whole_order, ..) = decoding_then_long(None);
    let first_decode = whole_order
        .iter()
        .position(|step| *step == (0, StepKind::Decode))
        .expect("seat 0 steps after the long prompt is seated");
    assert_eq!(
        whole_order[..first_decode]
            .iter()
            .filter(|step| **step == (1, StepKind::Prefill))
            .count(),
        whole_chunks.len(),
        "the control is not the whole prefill in one slice"
    );
}

/// **The seat with the fewest prompt tokens left takes the next slice**, so a shorter prompt
/// seated after a long one is written, and decodes, before the long one is finished.
///
/// **Mutation.** Choose the seat seated first (arrival order) instead of the fewest tokens left:
/// the next slice is the long prompt's and this fails.
#[test]
fn a_shorter_prompt_is_prefilled_before_the_rest_of_a_longer_one() {
    let mut world = ConcurrentWorld::over(
        ScriptedSteps::new(Vec::new())
            .holding(vec![vec![0; 6], vec![1, 0, SCRIPT_END_OF_SEQUENCE]]),
    )
    .expect("a two-seat world");
    world.serving.set_prefill_slice(Duration::ZERO);
    world
        .seat(&prompt_of(120))
        .expect("the long prompt, seat 0");
    world
        .seat(&prompt_of(40))
        .expect("the shorter prompt, seat 1");
    let from = world.steps.borrow().order.len();
    drain(&mut world);
    let order = world.steps.borrow().order[from..].to_vec();
    let short_decodes = order
        .iter()
        .position(|step| *step == (1, StepKind::Decode))
        .expect("the shorter prompt decodes");
    let long_done = order
        .iter()
        .rposition(|step| *step == (0, StepKind::Prefill))
        .expect("the long prompt has slices left");
    assert_eq!(
        order[0],
        (1, StepKind::Prefill),
        "the first slice did not go to the shorter prompt: {order:?}"
    );
    assert!(
        short_decodes < long_done,
        "the shorter prompt waited for the whole long prompt: {order:?}"
    );
    assert_eq!(
        world.serving.take_answers().len(),
        2,
        "both requests finish"
    );
}

/// **A long prompt is never passed over more than [`PREFILL_STARVATION_SLICES`] slices in a row**,
/// even while shorter prompts keep having fewer tokens left.
///
/// **Mutation.** Drop the starvation guard from `prefill_choice`: the three shorter prompts take
/// six slices in a row ahead of the long one and this fails.
#[test]
fn a_long_prompt_is_not_starved_by_shorter_ones() {
    long_prompt_not_starved(false);
}

/// **The starvation guard holds on the packed road too** (TF-P02-100): its calls take seats in the
/// guard's order.
///
/// **Mutation.** Order a packed call by prompt tokens left alone (drop the starved rank from
/// `prefill_order`): the three shorter prompts take six slices in a row and this fails.
#[test]
fn a_long_prompt_is_not_starved_by_shorter_ones_on_the_packed_road() {
    long_prompt_not_starved(true);
}

fn long_prompt_not_starved(packed: bool) {
    let mut steps = ScriptedSteps::new(Vec::new()).holding(vec![
        vec![0; 4],
        vec![0; 4],
        vec![0; 4],
        vec![0; 4],
    ]);
    if packed {
        steps = steps.packing_prefill();
    }
    let mut world = ConcurrentWorld::over(steps).expect("a four-seat world");
    world.serving.set_prefill_slice(Duration::ZERO);
    world
        .seat(&prompt_of(200))
        .expect("the long prompt, seat 0");
    for seat in 1..4 {
        world
            .seat(&prompt_of(60))
            .unwrap_or_else(|refusal| panic!("a shorter prompt, seat {seat}: {refusal:?}"));
    }
    let from = world.steps.borrow().order.len();
    drain(&mut world);
    let order = world.steps.borrow().order[from..].to_vec();
    let slices: Vec<u32> = order
        .iter()
        .filter(|(_, kind)| *kind == StepKind::Prefill)
        .map(|(seat, _)| *seat)
        .collect();
    let last_long = slices
        .iter()
        .rposition(|seat| *seat == 0)
        .expect("the long prompt has slices after seating");
    let mut run = 0;
    let mut longest = 0;
    for seat in &slices[..last_long] {
        run = if *seat == 0 { 0 } else { run + 1 };
        longest = longest.max(run);
    }
    assert!(
        longest <= PREFILL_STARVATION_SLICES,
        "the long prompt was passed over {longest} slices in a row: {slices:?}"
    );
    assert!(
        slices[..last_long].iter().any(|seat| *seat != 0),
        "no shorter prompt went ahead, so the guard was never tested: {slices:?}"
    );
    assert_eq!(
        world.serving.take_answers().len(),
        4,
        "every request finishes"
    );
}

/// The request [`super::concurrent_speculation`] seats on `seat`: a phrase of its own, twice, so
/// prompt lookup drafts.
fn drafting_request(seat: usize) -> ServingRequest {
    let spelled: String = (0..3)
        .map(|i| char::from(b'B' + ((i + seat) % 5) as u8))
        .collect();
    let content = format!("{spelled}\n{spelled}");
    ServingRequest::generation(credential(), MODEL, vec![PromptTurn::of("user", &content)])
}

/// **A seat that becomes ready while a verify pass still has unclaimed rows waits for the next
/// pass**: the pass's own seats claim their rows first.
///
/// Measured on the real pair before this rule: a newcomer, having committed the fewest tokens,
/// won every grant and stepped alone through its whole 300-token answer while seven seats of the
/// pass waited with their rows prepared.
///
/// **Mutation.** Let a seat outside the pass be a candidate while the pass has unclaimed rows: the
/// newcomer takes the next turn and this fails.
#[test]
fn a_newcomer_waits_for_the_pass_that_is_being_claimed() {
    let phrase = |seat: usize| -> Vec<u32> { (0..3).map(|i| ((i + seat) % 5) as u32).collect() };
    let scripts: Vec<Vec<u32>> = (0..3)
        .map(|seat| {
            let phrase = phrase(seat);
            vec![phrase[0], phrase[1], 5, 4, SCRIPT_END_OF_SEQUENCE]
        })
        .collect();
    let mut world = ConcurrentWorld::batching_speculating(
        ScriptedSteps::new(Vec::new())
            .holding(scripts)
            .not_rewinding()
            .verifying()
            .pricing_rows(0.0),
        true,
    )
    .expect("a batching world");
    world.seat(&drafting_request(0)).expect("seat 0");
    world.seat(&drafting_request(1)).expect("seat 1");
    // Turns until one opens a verify pass over both seats: its first claim is that turn's.
    let mut first = None;
    for _ in 0..16 {
        let before = world.steps.borrow().verify_passes.len();
        let turn = world.advance().expect("a turn");
        let passes = world.steps.borrow().verify_passes.clone();
        if passes.len() > before && passes.last().is_some_and(|pass| pass.len() == 2) {
            first = Some(turn);
            break;
        }
    }
    let first = first.expect("no verify pass over both seats formed");
    let claimed = first.slot().expect("a seat stepped").get();
    world
        .seat(&drafting_request(2))
        .expect("the newcomer, seated mid-pass");
    let second = world.advance().expect("the pass's second turn");
    assert_eq!(
        second.slot().map(|slot| slot.get()),
        Some(1 - claimed),
        "the newcomer was granted before the pass's other seat claimed its rows"
    );
    drain(&mut world);
    assert_eq!(
        world.serving.take_answers().len(),
        3,
        "every request finishes"
    );
}

/// **Prompts of one length that wait together are written one after another, in seating order**,
/// not round-robin: each first token comes as soon as its own prompt is written.
///
/// **Mutation.** Count a slice as passed over by every waiting seat, not only by earlier ones: the
/// guard then shares slices among the three, the first prompt is not finished first and this fails.
#[test]
fn prompts_of_one_length_are_written_in_seating_order() {
    let mut world = ConcurrentWorld::over(ScriptedSteps::new(Vec::new()).holding(vec![
        vec![0; 4],
        vec![0; 4],
        vec![0; 4],
    ]))
    .expect("a three-seat world");
    world.serving.set_prefill_slice(Duration::ZERO);
    for seat in 0..3 {
        world
            .seat(&prompt_of(200))
            .unwrap_or_else(|refusal| panic!("seat {seat}: {refusal:?}"));
    }
    let from = world.steps.borrow().order.len();
    drain(&mut world);
    let order = world.steps.borrow().order[from..].to_vec();
    let slices: Vec<u32> = order
        .iter()
        .filter(|(_, kind)| *kind == StepKind::Prefill)
        .map(|(seat, _)| *seat)
        .collect();
    assert!(
        slices.len() >= 6,
        "the prompts were not long enough to slice: {slices:?}"
    );
    assert!(
        slices.windows(2).all(|pair| pair[0] <= pair[1]),
        "the equal prompts' slices were shared instead of written one after another: {slices:?}"
    );
    let first_decode = order
        .iter()
        .position(|step| *step == (0, StepKind::Decode))
        .expect("seat 0 decodes");
    let second_done = order
        .iter()
        .rposition(|step| *step == (1, StepKind::Prefill))
        .expect("seat 1 has slices");
    assert!(
        first_decode < second_done,
        "the first prompt's first step waited for the second prompt: {order:?}"
    );
}

/// **No prefill slice runs while a verify pass still has rows to claim.** A multi-chunk prompt
/// seated mid-pass gets no chunk (seating writes none) until every seat of the pass has claimed
/// its rows.
///
/// **Mutation.** Take the advance slice whatever the round state (move `prefill_turn` out of the
/// round-boundary condition in `advance`): the turn that claims the pass's second row first runs a
/// chunk of the newcomer and this fails.
#[test]
fn a_slice_never_runs_while_a_pass_is_being_claimed() {
    let phrase = |seat: usize| -> Vec<u32> { (0..3).map(|i| ((i + seat) % 5) as u32).collect() };
    let scripts: Vec<Vec<u32>> = (0..3)
        .map(|seat| {
            let phrase = phrase(seat);
            vec![phrase[0], phrase[1], 5, 4, SCRIPT_END_OF_SEQUENCE]
        })
        .collect();
    let mut world = ConcurrentWorld::batching_speculating(
        ScriptedSteps::new(Vec::new())
            .holding(scripts)
            .not_rewinding()
            .verifying()
            .pricing_rows(0.0),
        true,
    )
    .expect("a batching world");
    world.serving.set_prefill_slice(Duration::ZERO);
    world.seat(&drafting_request(0)).expect("seat 0");
    world.seat(&drafting_request(1)).expect("seat 1");
    let mut first = None;
    for _ in 0..16 {
        let before = world.steps.borrow().verify_passes.len();
        let turn = world.advance().expect("a turn");
        let passes = world.steps.borrow().verify_passes.clone();
        if passes.len() > before && passes.last().is_some_and(|pass| pass.len() == 2) {
            first = Some(turn);
            break;
        }
    }
    let claimed = first
        .expect("no verify pass over both seats formed")
        .slot()
        .expect("a seat stepped")
        .get();
    world
        .seat(&prompt_of(120))
        .expect("a multi-chunk prompt, seated mid-pass");
    assert!(
        world
            .serving
            .seat_progress()
            .iter()
            .any(|seat| seat.prompt_tokens > 128),
        "the newcomer's prompt is not longer than one chunk"
    );
    let from = world.steps.borrow().order.len();
    let second = world.advance().expect("the pass's second claim");
    assert_eq!(
        second.slot().map(|slot| slot.get()),
        Some(1 - claimed),
        "the turn after the newcomer was not the pass's other claim"
    );
    let during = world.steps.borrow().order[from..].to_vec();
    assert!(
        !during.contains(&(2, StepKind::Prefill)),
        "a slice of the newcomer ran while the pass was being claimed: {during:?}"
    );
    drain(&mut world);
    assert_eq!(
        world.serving.take_answers().len(),
        3,
        "every request finishes"
    );
}

/// **Seating writes none of the prompt** (TF-P02-026, dynamic pool phase 2): the request is
/// admitted and its blocks promised, and its first chunk runs at the driver's next round boundary.
///
/// **Mutation.** Run a slice inside `seat` (the admission slice before phase 2): the executor has
/// prefill chunks before the first `advance` and this fails.
#[test]
fn seating_writes_none_of_the_prompt() {
    let mut world =
        ConcurrentWorld::over(ScriptedSteps::new(Vec::new()).holding(vec![vec![0; 4], vec![0; 4]]))
            .expect("a two-seat world");
    world.seat(&prompt_of(120)).expect("seat 0");
    world.seat(&prompt_of(10)).expect("seat 1");
    assert!(
        world.steps.borrow().prefilled.is_empty(),
        "seating wrote prompt chunks: {:?}",
        world.steps.borrow().order
    );
    assert!(
        world
            .steps
            .borrow()
            .reservations
            .iter()
            .filter(|(_, positions)| *positions > 0)
            .count()
            >= 2,
        "seating did not promise both requests their blocks"
    );
    drain(&mut world);
    assert_eq!(
        world.serving.take_answers().len(),
        2,
        "both requests finish"
    );
}

/// The executor's prefill chunks of `seat`, in the order they ran, as `(first position, length,
/// decides the next token)`.
fn chunks_of(steps: &ScriptedSteps, seat: u32) -> Vec<(u64, usize, bool)> {
    steps
        .order
        .iter()
        .filter(|(_, kind)| *kind == StepKind::Prefill)
        .zip(&steps.prefilled)
        .filter(|((held, _), _)| *held == seat)
        .map(|(_, chunk)| *chunk)
        .collect()
}

/// Three prompts of different lengths seated together under `slice`; answers the executor's steps
/// in the first turn, each seat's chunks and the answers' committed tokens in request order.
#[allow(clippy::type_complexity)]
fn three_prompts(
    slice: Duration,
) -> (
    Vec<(u32, StepKind)>,
    Vec<Vec<(u64, usize, bool)>>,
    Vec<Vec<u32>>,
) {
    let mut world = ConcurrentWorld::over(ScriptedSteps::new(Vec::new()).holding(vec![
        vec![0; 4],
        vec![1, 0, 1, 0],
        vec![0, 1, 0, 1],
    ]))
    .expect("a three-seat world");
    world.serving.set_prefill_slice(slice);
    world
        .seat(&prompt_of(120))
        .expect("the long prompt, seat 0");
    world
        .seat(&prompt_of(10))
        .expect("the short prompt, seat 1");
    world
        .seat(&prompt_of(40))
        .expect("the middle prompt, seat 2");
    world.advance().expect("the first turn");
    let first_turn = world.steps.borrow().order.clone();
    drain(&mut world);
    let mut answers = world.serving.take_answers();
    answers.sort_by_key(|answer| answer.request().get());
    let steps = world.steps.borrow();
    (
        first_turn,
        (0..3).map(|seat| chunks_of(&steps, seat)).collect(),
        answers
            .iter()
            .map(|answer| answer.committed_tokens().to_vec())
            .collect(),
    )
}

/// **One slice is shared by the seats still prefilling**: a prompt written with budget left hands
/// the rest on, shortest first, so three prompts seated together are all written before the first
/// decode round when the budget holds them. Every seat's chunks — first position, length, which
/// one decides the first token — and every answer are those of one chunk a slice.
///
/// **Mutation.** End the slice once its first prompt is written (one seat a slice, as before
/// phase 2): a decode step runs before the middle prompt's chunks and this fails.
#[test]
fn a_shared_slice_writes_several_prompts_before_the_next_round() {
    let (first_turn, chunks, answers) = three_prompts(Duration::from_secs(3600));
    let (_, one_a_slice, one_a_slice_answers) = three_prompts(Duration::ZERO);
    // The first turn is one slice and one step, and a first step dispatches nothing (it commits
    // the token the prompt's last chunk decided), so every executor step of it is the slice's.
    assert!(
        first_turn
            .iter()
            .all(|(_, kind)| *kind == StepKind::Prefill),
        "{first_turn:?}"
    );
    let written: Vec<u32> = first_turn.iter().map(|(seat, _)| *seat).collect();
    assert_eq!(
        written.len(),
        chunks.iter().map(Vec::len).sum::<usize>(),
        "the first slice did not write all three prompts: {first_turn:?}"
    );
    let mut deduplicated = written.clone();
    deduplicated.dedup();
    assert_eq!(
        deduplicated,
        vec![1, 2, 0],
        "the shared slice did not write the prompts shortest first: {written:?}"
    );
    assert!(chunks[0].len() > 2 && chunks[2].len() > 1, "{chunks:?}");
    assert_eq!(
        chunks, one_a_slice,
        "sharing the slice changed where a prompt's chunks are cut"
    );
    assert_eq!(
        answers, one_a_slice_answers,
        "sharing the slice changed an answer"
    );
}

/// **A prompt the rest of a slice would only start is left for the next slice**, so the seat just
/// written takes its first step at once rather than after chunks that finish nothing.
///
/// Every chunk takes 20 ms of the fixture's virtual clock and the slice is 100 ms: the short prompt's
/// one chunk leaves 80 ms, and the long prompt's six chunks are 120 ms at the slice's longest chunk.
///
/// **Mutation.** Hand the rest of the slice on whatever the next prompt's length (drop the
/// `ObservedCost::fits` filter in `prefill_turn`): a chunk of the long prompt runs before the short
/// prompt's first step and this fails.
#[test]
fn a_prompt_the_slice_would_only_start_waits_for_the_next_slice() {
    prompt_the_slice_would_only_start(false);
}

/// The same on the packed road (TF-P02-100): the device runs a call's chunks in the batched
/// offer, so the slice prices the offer, not the seats' taking of their held results.
///
/// **Mutation.** Start the call's clock after `prepare_batched_prefill` (the review's M1): the
/// call is priced at nothing, the long prompt's chunks fit, and this fails.
#[test]
fn a_prompt_the_slice_would_only_start_waits_on_the_packed_road() {
    prompt_the_slice_would_only_start(true);
}

/// **A row stating only its verify part leaves the hand-on to the observed cost** (the coordinator's ruling after
/// S6-1d: an absent part claims nothing; AMD's pair and the Apple GPU state such a row beside a DSpine drafter): the
/// world of [`a_prompt_the_slice_would_only_start_waits_for_the_next_slice`] at 20 ms chunks (the observed cost leaves
/// the long prompt for the next slice) and at 1 ms chunks (it hands the long prompt the rest of the slice), on both
/// roads, takes the same first turn with the pair's verify part as the backend's whole row as with no row. The chunks'
/// pauses are spent on the fixture's virtual clock, which times the slice, so the host's load cannot move a decision
/// (at 1 ms on the wall clock a loaded gate made the observed cost leave the long prompt for the next slice).
///
/// **Mutation (run).** Drop `prompt_fits`' `prices_prompts` filter: the verify-only row prices no prompt, so at 1 ms the
/// long prompt waits and this fails.
#[test]
fn a_verify_only_row_leaves_the_hand_on_to_the_observed_cost() {
    let row = crate::execute::PassCostRow {
        verify: Some(crate::execute::PassCost {
            base_per_k: 0.0011,
            row: 0.0,
            row_per_k: 0.0002,
        }),
        ..crate::execute::PassCostRow::NOTHING
    };
    let first_turn = |packed: bool, pause: u64, rules: Option<&crate::concurrent::BackendRules>| {
        let mut steps = ScriptedSteps::new(Vec::new())
            .holding(vec![vec![0; 4], vec![1, 0, 1, 0]])
            .pausing_prefill(Duration::from_millis(pause))
            .on_virtual_time();
        if packed {
            steps = steps.packing_prefill();
        }
        let mut world = ConcurrentWorld::over(steps).expect("a two-seat world");
        world.serving.set_prefill_slice(Duration::from_millis(100));
        if let Some(rules) = rules {
            world.serving.set_rules(rules);
        }
        world
            .seat(&prompt_of(10))
            .expect("the short prompt, seat 0");
        world
            .seat(&prompt_of(120))
            .expect("the long prompt, seat 1");
        world.advance().expect("the first slice and a step");
        let order = world.steps.borrow().order.clone();
        drain(&mut world);
        assert_eq!(
            world.serving.take_answers().len(),
            2,
            "both requests finish"
        );
        order
    };
    let rules = crate::concurrent::BackendRules {
        pass_cost: Some(row),
        ..crate::concurrent::BackendRules::UNBATCHED
    };
    for packed in [false, true] {
        for pause in [20, 1] {
            let none = first_turn(packed, pause, None);
            assert_eq!(
                first_turn(packed, pause, Some(&rules)),
                none,
                "packed={packed} pause={pause} ms"
            );
            if pause == 1 {
                assert_eq!(
                    none.get(..2),
                    Some(&[(0, StepKind::Prefill), (1, StepKind::Prefill)][..]),
                    "packed={packed}: at 1 ms the observed cost hands the slice on"
                );
            }
        }
    }
}

fn prompt_the_slice_would_only_start(packed: bool) {
    let mut steps = ScriptedSteps::new(Vec::new())
        .holding(vec![vec![0; 4], vec![1, 0, 1, 0]])
        .pausing_prefill(Duration::from_millis(20))
        .on_virtual_time();
    if packed {
        steps = steps.packing_prefill();
    }
    let mut world = ConcurrentWorld::over(steps).expect("a two-seat world");
    world.serving.set_prefill_slice(Duration::from_millis(100));
    world
        .seat(&prompt_of(10))
        .expect("the short prompt, seat 0");
    world
        .seat(&prompt_of(120))
        .expect("the long prompt, seat 1");
    world.advance().expect("the first slice and a step");
    // The first step commits the token the prompt's last chunk decided, with no decode dispatch.
    let order = world.steps.borrow().order.clone();
    assert_eq!(
        order,
        vec![(0, StepKind::Prefill)],
        "the slice started a prompt it could not finish before the written seat's first step"
    );
    let progress = world.serving.seat_progress();
    assert_eq!(
        progress
            .iter()
            .map(|seat| seat.generated_tokens)
            .collect::<Vec<_>>(),
        vec![1, 0],
        "the short prompt's first token did not come in the same turn as its slice"
    );
    drain(&mut world);
    assert_eq!(
        world.serving.take_answers().len(),
        2,
        "both requests finish"
    );
}

/// **A backend's stated pass cost decides the hand-on where it states a row** (ADR-0069 step 6, slice S6-1d): the
/// world of [`a_prompt_the_slice_would_only_start_waits_for_the_next_slice`] (20 ms chunks, a 100 ms slice), whose
/// observed cost leaves the long prompt for the next slice, with a stated row that prices every chunk at a microsecond:
/// the long prompt is handed the rest of the slice and runs a chunk before the short prompt's first step. On both
/// roads; with no row the same world is the test above (every backend today).
///
/// **Mutation (run).** Read `None` for the stated row in the driver's hand-on: the long prompt waits and this fails.
#[test]
fn a_stated_pass_cost_decides_the_hand_on() {
    for packed in [false, true] {
        let mut steps = ScriptedSteps::new(Vec::new())
            .holding(vec![vec![0; 4], vec![1, 0, 1, 0]])
            .pausing_prefill(Duration::from_millis(20));
        if packed {
            steps = steps.packing_prefill();
        }
        let mut world = ConcurrentWorld::over(steps).expect("a two-seat world");
        world.serving.set_prefill_slice(Duration::from_millis(100));
        let flat = crate::execute::PassCost {
            base_per_k: 0.0,
            row: 0.0,
            row_per_k: 0.0,
        };
        world.serving.set_rules(&crate::concurrent::BackendRules {
            pass_cost: Some(crate::execute::PassCostRow {
                prompt: Some(flat),
                step: Some(flat),
                verify: Some(flat),
                call: Some(0.001),
            }),
            ..crate::concurrent::BackendRules::UNBATCHED
        });
        world.serving.set_pass_cost_lines(true);
        world
            .seat(&prompt_of(10))
            .expect("the short prompt, seat 0");
        world
            .seat(&prompt_of(120))
            .expect("the long prompt, seat 1");
        world.advance().expect("the first slice and a step");
        let order = world.steps.borrow().order.clone();
        assert_eq!(
            order.get(..2),
            Some(&[(0, StepKind::Prefill), (1, StepKind::Prefill)][..]),
            "packed={packed}: the stated row did not hand the slice on"
        );
        drain(&mut world);
        assert_eq!(
            world.serving.take_answers().len(),
            2,
            "both requests finish"
        );
    }
}

/// **The `pass_cost` line states the call's priced cost against what it took** (S6-1d, D4): its road, chunks, rows,
/// widest context, the stated and the taken milliseconds and how far off the stated one is.
#[test]
fn the_pass_cost_line_states_the_call_against_what_it_took() {
    let row = crate::execute::PassCostRow {
        prompt: Some(crate::execute::PassCost {
            base_per_k: 0.0,
            row: 0.01,
            row_per_k: 0.0,
        }),
        step: Some(crate::execute::PassCost {
            base_per_k: 0.0,
            row: 0.0,
            row_per_k: 0.0,
        }),
        verify: Some(crate::execute::PassCost {
            base_per_k: 0.0,
            row: 0.0,
            row_per_k: 0.0,
        }),
        call: Some(10.0),
    };
    // two chunks of 128 rows: 10 ms · (1 + 2.56) = 35.6 ms, against 40 ms taken
    let line = crate::concurrent::pass_cost_line(
        "packed",
        [(128, 4_096), (128, 8_192)],
        &row,
        Duration::from_millis(40),
    )
    .expect("a line");
    assert_eq!(
        line,
        "tenta serve pass_cost word=prompt road=packed chunks=2 rows=256 context=8192 \
         stated_ms=35.600 took_ms=40.000 off_pct=-11.0"
    );
    assert_eq!(
        crate::concurrent::pass_cost_line("lone", [], &row, Duration::ZERO),
        None
    );
}

/// **What the next prompt is priced at**: the larger of all its chunks at the slice's longest so
/// far and all its tokens at the fastest rate seen, against what is left of the budget; nothing
/// fits a spent budget, and a written prompt is not "next".
///
/// **Mutation.** Price the next prompt at one chunk instead of all of them, or drop the per-token
/// price: one of the cases below fits and this fails.
#[test]
fn the_next_prompt_must_fit_whole_in_what_is_left() {
    use tenta_schedule::planner::ObservedCost as SlicePrice;
    let ms = Duration::from_millis;
    // One full chunk of 128 tokens in 100 ms.
    let mut price = SlicePrice::default();
    price.observe(128, ms(100));
    assert!(price.fits(2, 256, ms(250)));
    assert!(price.fits(2, 256, ms(200)));
    assert!(!price.fits(3, 384, ms(250)));
    assert!(!price.fits(1, 1, Duration::ZERO));
    assert!(!price.fits(0, 0, Duration::from_secs(1)));
    assert!(!price.fits(usize::MAX, usize::MAX, Duration::from_secs(1)));
    // A short chunk of 10 tokens in 10 ms: two full chunks are 256 tokens at 1 ms a token, not
    // two chunks of 10 ms.
    let mut short = SlicePrice::default();
    short.observe(10, ms(10));
    assert!(!short.fits(2, 256, ms(100)));
    assert!(short.fits(2, 256, ms(300)));
    // The fastest rate is kept: a full chunk after the short one prices a token at 0.5 ms.
    short.observe(128, ms(64));
    assert!(short.fits(2, 256, ms(150)));
    assert!(!short.fits(2, 256, ms(127)));
    // A slow short chunk (a chunk's fixed cost) makes the chunk price the larger: three chunks of
    // ten tokens are three of its 200 ms, not 30 tokens at the fastest rate.
    let mut slow = SlicePrice::default();
    slow.observe(128, ms(100));
    slow.observe(10, ms(200));
    assert!(!slow.fits(3, 30, ms(450)));
    assert!(slow.fits(3, 30, ms(600)));
    // Before any chunk ran nothing has a price, and only an unspent budget admits.
    assert!(SlicePrice::default().fits(5, 640, Duration::from_nanos(1)));
}

/// **A long prompt is priced by its tokens, not by a short prompt's one chunk** (review L1). The
/// fixture takes 1 ms a prompt token: the short prompt's one chunk is about 70 ms, and the long
/// prompt is three chunks and about 370 ms. Three of the short chunk (about 210 ms) would fit the
/// budget left; the long prompt's tokens do not.
///
/// **Mutation.** Price by `chunks × longest` alone (the pricing before the review): the long
/// prompt is started in the short prompt's slice and this fails.
#[test]
fn a_long_prompt_is_priced_by_its_tokens_after_a_short_one() {
    let mut world = ConcurrentWorld::over(
        ScriptedSteps::new(Vec::new())
            .holding(vec![vec![0; 4], vec![1, 0, 1, 0]])
            .pausing_prefill_per_token(Duration::from_millis(1)),
    )
    .expect("a two-seat world");
    world
        .seat(&prompt_of(10))
        .expect("the short prompt, seat 0");
    world.seat(&prompt_of(60)).expect("the long prompt, seat 1");
    let tokens: Vec<u64> = world
        .serving
        .seat_progress()
        .iter()
        .map(|seat| seat.prompt_tokens)
        .collect();
    let (short, long) = (tokens[0], tokens[1]);
    let chunks = long.div_ceil(128);
    assert!(
        short < 128 && chunks >= 3 && short * chunks < long,
        "{tokens:?}"
    );
    // What is left after the short prompt is half-way between the two prices.
    let left = (short * chunks + long) / 2;
    world
        .serving
        .set_prefill_slice(Duration::from_millis(short + left));
    world.advance().expect("the first slice and a step");
    let order = world.steps.borrow().order.clone();
    assert_eq!(
        order,
        vec![(0, StepKind::Prefill)],
        "the long prompt was started in a slice its tokens did not fit"
    );
    drain(&mut world);
    assert_eq!(
        world.serving.take_answers().len(),
        2,
        "both requests finish"
    );
}

/// **The starvation guard counts a seat passed over for any later seat the slice wrote, in
/// whatever order it wrote them** (review L3): seats 1 and 3 are short and written in one slice,
/// shortest first, and seats 0 and 2, long, are passed over. Seat 0 is before both written seats
/// and seat 2 before seat 3, so each counts one; the written seats count none. Both orders are
/// run: seat 3 then seat 1, and seat 1 then seat 3.
///
/// **Mutation.** Count against the first or the last seat the slice wrote instead of the latest
/// in seating order (`written.first()` or `written.last()` for `written.iter().max()`): seat 2
/// counts nothing in one of the two orders and this fails.
#[test]
fn a_slice_counts_a_seat_passed_over_for_any_later_seat_it_wrote() {
    for (one, three) in [(20, 10), (10, 20)] {
        let mut world = ConcurrentWorld::over(
            ScriptedSteps::new(Vec::new())
                .holding(vec![vec![0; 4]; 4])
                .pausing_prefill_per_token(Duration::from_millis(1)),
        )
        .expect("a four-seat world");
        world.seat(&prompt_of(60)).expect("long, seat 0");
        world.seat(&prompt_of(one)).expect("short, seat 1");
        world.seat(&prompt_of(60)).expect("long, seat 2");
        world.seat(&prompt_of(three)).expect("short, seat 3");
        let tokens: Vec<u64> = world
            .serving
            .seat_progress()
            .iter()
            .map(|seat| seat.prompt_tokens)
            .collect();
        // Both short prompts, and half of a long one's price on top: no long prompt fits.
        world
            .serving
            .set_prefill_slice(Duration::from_millis(tokens[1] + tokens[3] + tokens[0] / 2));
        world.advance().expect("the first slice and a step");
        let written: Vec<u32> = world
            .steps
            .borrow()
            .order
            .iter()
            .filter(|(_, kind)| *kind == StepKind::Prefill)
            .map(|(seat, _)| *seat)
            .collect();
        let expected = if one < three { vec![1, 3] } else { vec![3, 1] };
        assert_eq!(
            written, expected,
            "the slice wrote other chunks: {tokens:?}"
        );
        assert_eq!(
            world.serving.prefill_passed_over(),
            vec![1, 0, 1, 0],
            "a seat passed over for a later written seat was not counted (written {written:?})"
        );
        drain(&mut world);
        assert_eq!(
            world.serving.take_answers().len(),
            4,
            "every request finishes"
        );
    }
}

/// **A long prompt is passed over by a request that arrived after it, not by one that was seated after it**: a request
/// whose pictures were read off the loop is seated behind texts that arrived later.
///
/// **Mutation.** Compare the seats' places in `seated` instead of their arrivals: the long prompt counts one.
#[test]
fn a_request_seated_late_keeps_the_place_it_arrived_at() {
    for late in [true, false] {
        let mut world = ConcurrentWorld::over(
            ScriptedSteps::new(Vec::new())
                .holding(vec![vec![0; 4]; 2])
                .pausing_prefill_per_token(Duration::from_millis(1)),
        )
        .expect("a two-seat world");
        let (first, second) = (prompt_of(10), prompt_of(60));
        let short = if late { first } else { prompt_of(10) };
        world.seat(&second).expect("long, seat 0");
        world.seat(&short).expect("short, seat 1");
        let tokens = world.serving.seat_progress()[1].prompt_tokens;
        world
            .serving
            .set_prefill_slice(Duration::from_millis(tokens));
        world
            .advance()
            .expect("the slice that writes the short prompt");
        assert_eq!(
            world.serving.prefill_passed_over(),
            vec![usize::from(!late), 0]
        );
        drain(&mut world);
        assert_eq!(world.serving.take_answers().len(), 2);
    }
}

/// **A seat still prefilling takes no share of a verify pass**: a decoding seat beside two prompts
/// being written is asked for a draft of its whole share of a pass of one, as it is alone, and not
/// of a pass over all three seats.
///
/// **Mutation.** Count a request among the live ones from its opening (`counted_live` joining at
/// once, as before phase 2): the decoding seat's drafts are cut to a third of the pass and this
/// fails.
#[test]
fn a_seat_still_prefilling_takes_no_share_of_a_pass() {
    // The draft limits the decoding seat is asked for from its first token on, alone or with two
    // long prompts seated beside it once its first token is committed.
    let run = |neighbours: bool| {
        let decoding: Vec<u32> = (0..12).map(|step| (step % 5) as u32).collect();
        let mut world = ConcurrentWorld::batching_speculating(
            ScriptedSteps::new(Vec::new())
                .holding(vec![decoding, vec![0; 4], vec![0; 4]])
                .not_rewinding()
                .verifying()
                .pricing_rows(0.0)
                .drafting(1),
            true,
        )
        .expect("a batching world");
        world.serving.set_prefill_slice(Duration::ZERO);
        world.seat(&drafting_request(0)).expect("the decoding seat");
        world.advance().expect("its prompt and its first token");
        if neighbours {
            world.seat(&prompt_of(120)).expect("a long prompt, seat 1");
            world.seat(&prompt_of(120)).expect("a long prompt, seat 2");
        }
        world
            .advance()
            .expect("a slice and the decoding seat's step");
        let prefilling = world
            .serving
            .seat_progress()
            .iter()
            .filter(|seat| seat.generated_tokens == 0)
            .count();
        let limits = world.steps.borrow().draft_limits.clone();
        drain(&mut world);
        assert_eq!(
            world.serving.take_answers().len(),
            if neighbours { 3 } else { 1 },
            "every request finishes"
        );
        (limits, prefilling)
    };
    let (alone, _) = run(false);
    let (beside, prefilling) = run(true);
    assert_eq!(
        prefilling, 2,
        "the long prompts were written before the check"
    );
    assert!(!alone.is_empty(), "the decoding seat never drafted");
    assert_eq!(
        beside, alone,
        "a seat still prefilling took a share of the decoding seat's pass"
    );
}

/// **A client that leaves while its prompt is still being written is cancelled before it takes
/// another slice, and the top-up of the request beside it is unaffected; a long open-ended request
/// whose prompt is split across rounds is topped up and runs to its length.**
///
/// The two features meet in `advance_once`: slices run between rounds, the promise is kept before
/// each decode step, and departed clients are ended first. A seat mid-prefill has no pending decode
/// (so no top-up is asked of it, its admission promise covers its prompt) and must be cancellable.
///
/// **Mutation.** Cancel departed seats only after the prefill slice, or skip seats mid-prefill in
/// `cancel_departed`: the departed prompt takes another chunk (or stays seated) and this fails.
#[test]
fn a_client_that_leaves_mid_prefill_is_cancelled_and_topping_up_composes_with_slices() {
    let alone = {
        let mut world = super::open_ended_world(Some(10_000));
        world.serving.set_prefill_slice(Duration::ZERO);
        world.seat(&long_generation()).expect("the long request");
        drain(&mut world);
        world.serving.take_answers().pop().expect("an answer")
    };
    assert_eq!(
        alone.generated_tokens(),
        24,
        "a long open-ended request ran short"
    );
    assert_eq!(alone.capacity_stop(), None);

    let mut world = super::open_ended_world(Some(10_000));
    world.serving.set_prefill_slice(Duration::ZERO);
    world.seat(&generation()).expect("the staying request");
    let leaving = world
        .seat_over(
            &long_generation(),
            Box::new(super::LeavesAfter { after: 0, sent: 0 }),
        )
        .expect("the leaving request");
    // Seating writes none of a prompt (phase 2), so the departed one must have no chunk at all
    // after the turn that cancels it; the staying request's chunks are its own.
    world.advance().expect("the turn that cancels it");
    assert!(
        chunks_of(&world.steps.borrow(), 1).is_empty(),
        "the departed prompt took a slice"
    );
    assert_eq!(
        world.serving.in_flight(),
        1,
        "the departed seat stayed seated"
    );
    let failures = world.serving.take_failures();
    assert_eq!(failures.len(), 1);
    assert_eq!(failures[0].0, leaving);
    {
        let steps = world.steps.borrow();
        assert_eq!(steps.held[1], 0, "the departed prompt kept its blocks");
        assert_eq!(steps.promised[1], 0, "the departed prompt kept its promise");
    }
    drain(&mut world);
    let answers = world.serving.take_answers();
    assert_eq!(answers.len(), 1);
    assert_eq!(answers[0].generated_tokens(), 24);
    // The freed seat takes the next long prompt at once.
    world
        .seat(&long_generation())
        .expect("a request on the freed seat");
    assert_eq!(
        world.serving.in_flight(),
        1,
        "the freed seat took the request at once"
    );
}

// ---- packed calls (TF-P02-100, ADR-0058) -------------------------------------------------------

/// Prompts of `words` each, seated together on a world that writes several seats' chunks in one
/// call when `packed`, or refuses every such call when `refused`; answers the calls, every seat's
/// chunks and the answers' committed tokens in request order.
#[allow(clippy::type_complexity)]
fn seated_together(
    words: &[usize],
    packed: bool,
    refused: bool,
) -> (
    Vec<Vec<(u32, u64, usize, bool)>>,
    Vec<Vec<(u64, usize, bool)>>,
    Vec<Vec<u32>>,
) {
    seated_together_in_calls_of(words, packed, refused, 0)
}

/// [`seated_together`] on a driver whose calls may carry up to `call_rows` rows.
#[allow(clippy::type_complexity)]
fn seated_together_in_calls_of(
    words: &[usize],
    packed: bool,
    refused: bool,
    call_rows: usize,
) -> (
    Vec<Vec<(u32, u64, usize, bool)>>,
    Vec<Vec<(u64, usize, bool)>>,
    Vec<Vec<u32>>,
) {
    seated_together_under(
        words,
        (packed, refused),
        crate::concurrent::BackendRules {
            prefill_call_rows: call_rows,
            ..crate::concurrent::BackendRules::UNBATCHED
        },
    )
}

/// [`seated_together`] on a driver under `rules`.
#[allow(clippy::type_complexity)]
fn seated_together_under(
    words: &[usize],
    (packed, refused): (bool, bool),
    rules: crate::concurrent::BackendRules,
) -> (
    Vec<Vec<(u32, u64, usize, bool)>>,
    Vec<Vec<(u64, usize, bool)>>,
    Vec<Vec<u32>>,
) {
    let scripts: Vec<Vec<u32>> = (0..words.len().max(2))
        .map(|seat| (0..4).map(|step| ((seat + step) % 2) as u32).collect())
        .collect();
    let mut steps = ScriptedSteps::new(Vec::new()).holding(scripts);
    if packed {
        steps = steps.packing_prefill();
    }
    if refused {
        steps = steps.refusing_prefill_calls();
    }
    let mut world = ConcurrentWorld::over(steps).expect("a world of every seat");
    world.serving.set_prefill_slice(Duration::from_secs(3600));
    world.serving.set_rules(&rules);
    for (seat, count) in words.iter().enumerate() {
        world
            .seat(&prompt_of(*count))
            .unwrap_or_else(|_| panic!("seat {seat}"));
    }
    drain(&mut world);
    let mut answers = world.serving.take_answers();
    answers.sort_by_key(|answer| answer.request().get());
    let steps = world.steps.borrow();
    (
        steps.prefill_calls.clone(),
        (0..words.len() as u32)
            .map(|seat| chunks_of(&steps, seat))
            .collect(),
        answers
            .iter()
            .map(|answer| answer.committed_tokens().to_vec())
            .collect(),
    )
}

/// **Short prompts seated together are written in one call**, shortest first, and every seat's
/// chunks and every answer are those of the road that writes each chunk alone.
///
/// **Mutation.** Offer one chunk a call (`packed_call` stopping after the head): three calls of one
/// chunk, and this fails; or take a later seat's chunk past what one pass holds: the widths of the
/// call pass the chunk and this fails.
#[test]
fn short_prompts_seated_together_are_written_in_one_call() {
    let words = [5, 1, 3];
    let (calls, chunks, answers) = seated_together(&words, true, false);
    let (none, alone, alone_answers) = seated_together(&words, false, false);
    assert!(
        none.is_empty(),
        "a backend without the word was offered a call"
    );
    assert_eq!(calls.len(), 1, "{calls:?}");
    let seats: Vec<u32> = calls[0].iter().map(|(seat, ..)| *seat).collect();
    assert_eq!(seats, vec![1, 2, 0], "not shortest first: {calls:?}");
    let widths: usize = calls[0]
        .iter()
        .map(|(_, _, tokens, _)| tenta_schedule::planner::packed_width(*tokens, 128))
        .sum();
    assert!(widths <= 128, "the call passes one pass: {calls:?}");
    assert!(
        calls[0]
            .iter()
            .all(|(_, first, _, decides)| *first == 0 && *decides)
    );
    assert_eq!(chunks, alone, "packing moved where a prompt is cut");
    assert_eq!(answers, alone_answers, "packing changed an answer");
}

/// **A full chunk takes its pass alone, and only the narrower chunks of other seats ride**: every
/// call is one seat's own next chunk each, its widths inside one pass, and a call holding a full
/// chunk holds nothing else. The long prompt's chunks, its tail included, are its own and the
/// answers are the lone road's.
///
/// **Mutation.** Let a rider join a full chunk (drop the `used + width > pass` refusal): a call of
/// a 128-token chunk and another seat's chunk, and this fails.
#[test]
fn a_full_chunk_takes_its_pass_alone_and_narrower_ones_ride_together() {
    let words = [120, 1, 10, 2];
    let (calls, chunks, answers) = seated_together(&words, true, false);
    let (_, alone, alone_answers) = seated_together(&words, false, false);
    assert!(!calls.is_empty());
    for call in &calls {
        let widths: Vec<usize> = call
            .iter()
            .map(|(_, _, tokens, _)| tenta_schedule::planner::packed_width(*tokens, 128))
            .collect();
        assert!(widths.iter().sum::<usize>() <= 128, "{calls:?}");
        if widths.contains(&128) {
            assert_eq!(call.len(), 1, "a full chunk shared its pass: {calls:?}");
        }
    }
    assert!(
        calls.iter().any(|call| call.len() > 1),
        "nothing rode together: {calls:?}"
    );
    // every chunk of every call is the next chunk of its seat, in that seat's own order
    let mut next = vec![0usize; words.len()];
    for call in &calls {
        for (seat, first, tokens, decides) in call {
            let seat = *seat as usize;
            assert_eq!(
                alone[seat].get(next[seat]),
                Some(&(*first, *tokens, *decides)),
                "a call carried another chunk than the seat's next: {calls:?}"
            );
            next[seat] += 1;
        }
    }
    assert_eq!(chunks, alone);
    assert_eq!(answers, alone_answers);
}

/// **A backend that streams its weights once a pass has full chunks of several seats in one call**, up to the rows
/// it declares: the chunks stay each prompt's own pinned cut, no call passes the declared rows, and every answer is
/// the lone road's.
///
/// **Mutation.** Compare against the chunk's width instead of the call's rows in `packed_call` (`used + width >
/// pass`): no call carries two full chunks and this fails; drop the `used >= limit` stop: a call passes 256 rows.
#[test]
fn a_backend_declaring_wide_calls_has_full_chunks_of_several_seats_ride_together() {
    let words = [300, 300, 300, 40];
    let (calls, chunks, answers) = seated_together_in_calls_of(&words, true, false, 256);
    let (_, alone, alone_answers) = seated_together_in_calls_of(&words, false, false, 0);
    assert!(
        calls.iter().any(|call| call
            .iter()
            .filter(|(_, _, tokens, _)| *tokens == 128)
            .count()
            == 2),
        "no call carried two full chunks: {calls:?}"
    );
    for call in &calls {
        let widths: usize = call
            .iter()
            .map(|(_, _, tokens, _)| tenta_schedule::planner::packed_width(*tokens, 128))
            .sum();
        assert!(widths <= 256, "a call passed the declared rows: {calls:?}");
        let mut seats: Vec<u32> = call.iter().map(|(seat, ..)| *seat).collect();
        seats.dedup();
        assert_eq!(
            seats.len(),
            call.len(),
            "a seat twice in one call: {calls:?}"
        );
    }
    assert_eq!(chunks, alone, "packing moved where a prompt is cut");
    assert_eq!(answers, alone_answers, "packing changed an answer");
}

/// Runs as long as a call, on a backend that runs an entry as one pass.
const WHOLE_RUNS: crate::concurrent::PackedRuns = crate::concurrent::PackedRuns {
    entry: usize::MAX,
    pass_ends: 0,
    rounds: 0,
};

/// **Where the backend's calls pack runs, a call carries one prompt whole and then the next** ([`BackendRules::packed_runs`]):
/// of three prompts of one size the oldest is written first, though a later one is shorter, the longest of all last. The
/// chunks stay each prompt's own pinned cut and the answers the lone road's, where a call was refused too.
///
/// **Mutations caught.** One chunk a prompt (`count` 1 in `prompts_ready`): no prompt ends in the first call. The fewest
/// tokens left first (`prefill_order` without the size's class): the second prompt goes before the first.
#[test]
fn a_call_that_packs_runs_writes_prompt_after_prompt() {
    let words = [150, 140, 300, 145];
    let rules = |packed_runs: bool| crate::concurrent::BackendRules {
        prefill_call_rows: 2_048,
        packed_runs: packed_runs.then_some(WHOLE_RUNS),
        ..crate::concurrent::BackendRules::UNBATCHED
    };
    let (calls, chunks, answers) = seated_together_under(&words, (true, false), rules(true));
    let (_, alone, alone_answers) = seated_together_in_calls_of(&words, false, false, 0);
    assert_eq!(chunks, alone, "a run moved where a prompt is cut");
    assert_eq!(answers, alone_answers, "a run changed an answer");
    let (one_each, ..) = seated_together_under(&words, (true, false), rules(false));
    let ends = |calls: &[Vec<(u32, u64, usize, bool)>]| -> Vec<(u32, usize)> {
        let ended = calls.iter().enumerate().flat_map(|(at, call)| {
            let deciding = call.iter().filter(|(.., decides)| *decides);
            deciding.map(move |(seat, ..)| (*seat, at))
        });
        ended.collect()
    };
    let (runs, one_each) = (ends(&calls), ends(&one_each));
    let order: Vec<u32> = runs.iter().map(|(seat, _)| *seat).collect();
    assert_eq!(order, [0, 1, 3, 2], "{calls:?}");
    assert_eq!(
        runs[0].1, 0,
        "the oldest prompt ends in the first call: {calls:?}"
    );
    assert!(
        one_each[0].1 > runs[0].1 && one_each[3].1 >= runs[3].1,
        "{one_each:?} {runs:?}"
    );
    for call in &calls {
        let rows: usize = call.iter().map(|(_, _, tokens, _)| tokens).sum();
        let seats = call.chunk_by(|one, other| one.0 == other.0).count();
        let mut named: Vec<u32> = call.iter().map(|(seat, ..)| *seat).collect();
        named.sort_unstable();
        named.dedup();
        assert!(rows <= 2_048 && seats == named.len(), "{call:?}");
    }
    let (_, refused, refused_answers) = seated_together_under(&words, (true, true), rules(true));
    assert_eq!(
        (refused, refused_answers),
        (alone, alone_answers),
        "a refused run"
    );
}

/// **No entry of a call is longer than the word takes, and the rest of the call is the next prompt's**
/// ([`crate::concurrent::PackedRuns::entry`]): with entries of 256 rows in calls of 1,024, four prompts of five chunks lie in the first
/// call, two chunks each.
///
/// **Mutation caught.** A run as long as the call holds: the first prompt's five chunks are one entry.
#[test]
fn a_run_ends_at_the_longest_entry_and_the_next_prompt_rides() {
    let words = [100, 100, 100, 100];
    let rules = crate::concurrent::BackendRules {
        prefill_call_rows: 1_024,
        packed_runs: Some(crate::concurrent::PackedRuns {
            entry: 256,
            pass_ends: 0,
            rounds: 0,
        }),
        ..crate::concurrent::BackendRules::UNBATCHED
    };
    let (calls, chunks, answers) = seated_together_under(&words, (true, false), rules);
    let entries = |call: &Vec<(u32, u64, usize, bool)>| -> Vec<(u32, usize)> {
        call.chunk_by(|one, other| one.0 == other.0)
            .map(|run| (run[0].0, run.iter().map(|chunk| chunk.2).sum()))
            .collect()
    };
    assert_eq!(entries(&calls[0]), [(0, 256), (1, 256), (2, 256), (3, 256)]);
    let longest = calls.iter().flat_map(entries).map(|entry| entry.1).max();
    assert_eq!(longest, Some(256), "{calls:?}");
    let (_, alone, alone_answers) = seated_together_in_calls_of(&words, false, false, 0);
    assert_eq!((chunks, answers), (alone, alone_answers));
}

/// **A lone prompt's run is no burst** ([`crate::concurrent::PackedCut::burst_lead`]): its chunks are one seat's, so its first call
/// carries as many as fit, where a burst's head goes a chunk ahead.
///
/// **Mutation caught.** Every chunk counted as a waiting seat: the first call is one chunk.
#[test]
fn a_lone_prompts_run_leads_no_burst() {
    let rules = crate::concurrent::BackendRules {
        prefill_call_rows: 1_024,
        packed_runs: Some(WHOLE_RUNS),
        packed_cut: Some(crate::concurrent::PackedCut {
            runs: 4,
            least: 32,
            seats: 4,
            burst_lead: usize::MAX,
            led_whole: usize::MAX,
        }),
        ..crate::concurrent::BackendRules::UNBATCHED
    };
    let (lone, ..) = seated_together_under(&[100], (true, false), rules);
    assert!(lone[0].len() > 1, "{lone:?}");
    let (burst, ..) = seated_together_under(&[100, 100], (true, false), rules);
    assert_eq!(burst[0].len(), 1, "{burst:?}");
}

/// **A slice is handed on to the prompt the next call begins with** ([`crate::concurrent::PackedRuns`]): the oldest and longest prompt has
/// one chunk left, a short one is written, and the order names a prompt of the size between, which does not fit what the
/// slice has left. The slice ends there; the rest of the oldest, which would fit, comes after it.
///
/// **Mutation caught.** The hand-on asked of the prompt with the fewest tokens left: the slice goes on, and its next call
/// begins the prompt that does not fit.
#[test]
fn a_slice_is_handed_on_to_the_prompt_the_next_call_begins() {
    let steps = ScriptedSteps::new(Vec::new())
        .holding(vec![vec![0, 1, 0, 1]; 3])
        .pausing_prefill(Duration::from_millis(100))
        .on_virtual_time()
        .packing_prefill();
    let mut world = ConcurrentWorld::over(steps).expect("a three-seat world");
    world.serving.set_rules(&crate::concurrent::BackendRules {
        prefill_call_rows: 128,
        packed_runs: Some(WHOLE_RUNS),
        ..crate::concurrent::BackendRules::UNBATCHED
    });
    // a chunk a slice, until the oldest has its last one left
    world.serving.set_prefill_slice(Duration::from_millis(50));
    let written = |world: &ConcurrentWorld| world.steps.borrow().prefill_calls.len();
    world
        .seat(&prompt_of(180))
        .expect("the oldest, over 1,024 tokens");
    while written(&world) < 8 {
        world.advance().expect("the oldest is written");
    }
    let left = world.serving.prompt_run_for_test(4);
    assert_eq!(left.len(), 1, "one chunk of the oldest is left: {left:?}");
    world.seat(&prompt_of(15)).expect("the short one");
    world
        .seat(&prompt_of(75))
        .expect("the one between, four chunks");
    world.serving.set_prefill_slice(Duration::from_millis(350));
    let before = written(&world);
    while written(&world) == before {
        world.advance().expect("a turn");
    }
    let heads: Vec<u32> = world.steps.borrow().prefill_calls[before..]
        .iter()
        .map(|call| call[0].0)
        .collect();
    assert_eq!(heads, [1], "the slice ends behind the short prompt");
    drain(&mut world);
    let order: Vec<u32> = world.steps.borrow().prefill_calls[before..]
        .iter()
        .map(|call| call[0].0)
        .collect();
    assert_eq!(order, [1, 2, 2, 2, 2, 0], "by size, then the oldest");
}

/// **A refused call is not a refused slice**: every seat then writes its own chunk, and the
/// chunks and the answers are the lone road's.
///
/// **Mutation.** Answer a refused offer with `?` in `prefill_turn_packed`: the turn fails and no
/// request finishes.
#[test]
fn a_refused_call_leaves_every_seat_to_write_its_own_chunk() {
    let words = [5, 1, 3];
    let (calls, chunks, answers) = seated_together(&words, true, true);
    let (_, alone, alone_answers) = seated_together(&words, false, false);
    assert!(calls.is_empty());
    assert_eq!(chunks, alone);
    assert_eq!(answers, alone_answers);
}

/// **A seat whose own prefill is refused leaves no other seat of its call holding a chunk**: the
/// head of a packed call fails, the riders' chunks the device already wrote are taken by their own
/// prefill in the same slice, and each is offered once. A rider left holding its chunk would stand a
/// chunk ahead of its request, and a swap or a re-offer would then act on a position the request
/// never reached (the second review's suspected case).
///
/// **Mutation.** Return from the slice at the head's refusal without taking the riders' chunks (the
/// old early return): the call is offered again on the next slice and this fails.
#[test]
fn a_refused_head_leaves_the_riders_of_its_call_no_held_chunk() {
    let words = [5, 1, 3];
    let scripts: Vec<Vec<u32>> = (0..words.len())
        .map(|seat| (0..4).map(|step| ((seat + step) % 2) as u32).collect())
        .collect();
    let steps = ScriptedSteps::new(Vec::new())
        .holding(scripts)
        .packing_prefill()
        .failing_prefill_of(1);
    let mut world = ConcurrentWorld::over(steps).expect("a world of every seat");
    world.serving.set_prefill_slice(Duration::from_secs(3600));
    for (seat, count) in words.iter().enumerate() {
        world
            .seat(&prompt_of(*count))
            .unwrap_or_else(|_| panic!("seat {seat}"));
    }
    let mut failed = 0;
    for _ in 0..10_000 {
        let turn = world.advance().expect("a turn");
        if matches!(turn, Turn::Failed { .. }) {
            failed += 1;
        }
        if turn == Turn::Idle || world.serving.in_flight() == 0 {
            break;
        }
    }
    assert_eq!(failed, 1, "only the head's prefill was refused");
    let steps = world.steps.borrow();
    assert_eq!(
        steps.prefill_calls.len(),
        1,
        "the riders' chunks were offered again: {:?}",
        steps.prefill_calls
    );
    assert!(
        steps.prefill_prepared.is_empty(),
        "a rider still holds its chunk: {:?}",
        steps.prefill_prepared
    );
    let riders: Vec<u32> = (0..3).filter(|seat| *seat != 1).collect();
    for seat in riders {
        assert!(
            !chunks_of(&steps, seat).is_empty(),
            "seat {seat} never wrote its prompt"
        );
    }
}

// ---- equal prompts: arrival order and first tokens (TF-P02-116) --------------------------------

/// `seats` equal one-chunk prompts seated at once on a world that forms decode rounds; each slice
/// is one packed call of two chunks when `packed` (a zero slice, calls of 256 rows), else the
/// whole prefill in one slice on the lone road. Answers, per turn, the seats that were written and
/// still had no first token when the turn began and whether the turn ran a prefill chunk; then the
/// order the prompts were written in, the order of first tokens, every seat's chunks and every
/// answer's committed tokens in request order.
#[allow(clippy::type_complexity)]
fn equal_prompts(
    seats: usize,
    packed: bool,
) -> (
    Vec<(Vec<u32>, bool)>,
    Vec<u32>,
    Vec<u32>,
    Vec<Vec<(u64, usize, bool)>>,
    Vec<Vec<u32>>,
) {
    let scripts: Vec<Vec<u32>> = (0..seats)
        .map(|seat| vec![(seat % 2) as u32, 1, 0, SCRIPT_END_OF_SEQUENCE])
        .collect();
    let mut steps = ScriptedSteps::new(Vec::new())
        .holding(scripts)
        .forming_rounds();
    if packed {
        steps = steps.packing_prefill();
    }
    let mut world =
        ConcurrentWorld::wide(steps, true, u32::try_from(seats).expect("seats")).expect("a world");
    if packed {
        world.serving.set_prefill_slice(Duration::ZERO);
        world.serving.set_rules(&crate::concurrent::BackendRules {
            prefill_call_rows: 256,
            ..crate::concurrent::BackendRules::UNBATCHED
        });
    } else {
        world.serving.set_prefill_slice(Duration::from_secs(3600));
    }
    for seat in 0..seats {
        world
            .seat(&prompt_of(20))
            .unwrap_or_else(|refusal| panic!("seat {seat}: {refusal:?}"));
    }
    let mut turns = Vec::new();
    let mut first_tokens: Vec<u32> = Vec::new();
    for _ in 0..10_000 {
        let waiting: Vec<u32> = world
            .serving
            .seat_progress()
            .iter()
            .filter(|seat| !seat.prefilling && seat.generated_tokens == 0)
            .map(|seat| seat.slot.get())
            .collect();
        let chunks_before = world.steps.borrow().prefilled.len();
        let turn = world.advance().expect("a turn");
        let prefilled = world.steps.borrow().prefilled.len() > chunks_before;
        turns.push((waiting, prefilled));
        if let Turn::Stepped { slot, .. } | Turn::Finished { slot, .. } = turn
            && !first_tokens.contains(&slot.get())
        {
            first_tokens.push(slot.get());
        }
        if turn == Turn::Idle || world.serving.in_flight() == 0 {
            break;
        }
    }
    let mut answers = world.serving.take_answers();
    answers.sort_by_key(|answer| answer.request().get());
    let steps = world.steps.borrow();
    let mut written: Vec<u32> = Vec::new();
    for (seat, kind) in &steps.order {
        if *kind == StepKind::Prefill && !written.contains(seat) {
            written.push(*seat);
        }
    }
    (
        turns,
        written,
        first_tokens,
        (0..seats as u32)
            .map(|seat| chunks_of(&steps, seat))
            .collect(),
        answers
            .iter()
            .map(|answer| answer.committed_tokens().to_vec())
            .collect(),
    )
}

/// **Every prompt a slice wrote commits its first token before the next slice runs**, and equal
/// prompts are written, and answer their first tokens, in the order they arrived.
///
/// A seat that has committed nothing has no device step to take (its first token is the deciding
/// row of its last chunk), so it is in no batched pass; before TF-P02-116 it was a candidate only
/// on a boundary turn, which grants one seat, so each slice gave one first token and 22 of 32 equal
/// prompts answered theirs only once every prompt was written (measured on the 3090: first tokens
/// 4.23-4.65 s, p50 4.31 s). The chunks and the answers are the lone road's whole prefill's: only
/// when a first token is committed moves, so FP8-mode answers stay a function of the prompt.
///
/// **Mutation.** Drop the first-token seats from the round in `advance_once`: the second slice
/// runs while the first slice's second prompt still has no first token, and this fails.
#[test]
fn every_prompt_a_slice_wrote_takes_its_first_token_before_the_next_slice() {
    let seats = 8;
    let (turns, written, first_tokens, chunks, answers) = equal_prompts(seats, true);
    let (_, _, _, whole_chunks, whole_answers) = equal_prompts(seats, false);
    let arrival: Vec<u32> = (0..seats as u32).collect();
    assert_eq!(
        written, arrival,
        "equal prompts were not written in arrival order"
    );
    assert_eq!(
        first_tokens, arrival,
        "equal prompts did not answer their first tokens in arrival order"
    );
    assert!(
        turns.iter().filter(|(_, prefilled)| *prefilled).count() >= 3,
        "too few slices to test the rule: {turns:?}"
    );
    for (at, (waiting, prefilled)) in turns.iter().enumerate() {
        assert!(
            !prefilled || waiting.is_empty(),
            "turn {at} ran a slice while seats {waiting:?} still had no first token: {turns:?}"
        );
    }
    assert_eq!(
        chunks, whole_chunks,
        "the first-token rule moved where a prompt is cut"
    );
    assert_eq!(
        answers, whole_answers,
        "the first-token rule changed an answer"
    );
}
