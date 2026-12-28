// =============================================================================
// File: tests/decode_gap.rs
// Description: A slice beside decoding seats pauses for a decode round before a call that would end past the
//              backend's decode gap, and goes on after it with the rest of its hold; a prompt with no decoder
//              beside it runs exactly as before. Virtual time, no card.
// Example: cargo test -p tenta-serving --features fixture decode_gap
// =============================================================================

//! The scripted executor spends a prompt chunk's and a decode step's pause on a virtual clock that times the driver's
//! slices, and records when each step ended ([`super::ScriptedSteps::order_times`]); these tests read that record.

use super::{ConcurrentWorld, ScriptedSteps, StepKind, credential, generation};
use crate::concurrent::{BackendRules, MixedRounds, Turn};
use crate::config::ConfigKey;
use crate::error::ServingRefusal;
use crate::fixture::MODEL;
use crate::ports::PromptTurn;
use crate::request::ServingRequest;
use std::time::Duration;

/// A prompt of `words` repetitions: the fixture encodes a byte a token and cuts chunks of 128.
fn prompt_of(words: usize) -> ServingRequest {
    let content = "Witaj ".repeat(words);
    ServingRequest::generation(credential(), MODEL, vec![PromptTurn::of("user", &content)])
}

/// What one run of [`decoding_beside_long`] left.
struct Run {
    /// Every step of the executor from the long prompt's seating on, with when it ended.
    order: Vec<(u32, StepKind, Duration)>,
    /// The long prompt's chunks.
    chunks: Vec<(u64, usize, bool)>,
    /// Both answers' committed tokens.
    answers: Vec<Vec<u32>>,
    /// The driver's slices opened and pauses taken.
    slices: u64,
    pauses: u64,
    /// The pauses taken before the decode steps became faster ([`Beside::faster`]).
    pauses_before_faster: u64,
}

/// How [`decoding_beside_long`] runs.
#[derive(Clone, Copy)]
struct Beside {
    /// The packed road, or the lone one.
    packed: bool,
    /// What a prompt chunk takes.
    chunk: Duration,
    /// What a decode step takes.
    decode: Duration,
    /// The slice's hold.
    hold: Duration,
    /// The decode gap.
    gap: Option<Duration>,
    /// **The time other drivers' turns take on the loop between two turns of this one** (several models on one loop),
    /// spent on the virtual clock before every turn of the run.
    outside: Duration,
    /// Once the prompt has this many chunks written, every decode step takes this long instead.
    faster: Option<(usize, Duration)>,
}

impl Beside {
    /// 20 ms a chunk, `decode` a step, a 240 ms hold (twelve chunks), the decode gap `gap`, nothing outside.
    const fn new(packed: bool, decode: Duration, gap: Option<Duration>) -> Self {
        Self {
            packed,
            chunk: Duration::from_millis(20),
            decode,
            hold: Duration::from_millis(240),
            gap,
            outside: Duration::ZERO,
            faster: None,
        }
    }
}

/// One decoding seat, then a long prompt of thirty chunks seated beside it, as `setup` says.
fn decoding_beside_long(setup: Beside) -> Run {
    let mut steps = ScriptedSteps::new(Vec::new())
        .holding(vec![vec![0; 96], vec![1, 0, 1, 0]])
        .pausing_prefill(setup.chunk)
        .pausing_decode(setup.decode)
        .on_virtual_time();
    if setup.packed {
        steps = steps.packing_prefill();
    }
    let mut world = ConcurrentWorld::over(steps).expect("a two-seat world");
    world.serving.set_prefill_slice(setup.hold);
    world.serving.set_rules(&BackendRules {
        decode_gap: setup.gap,
        ..BackendRules::UNBATCHED
    });
    world
        .seat(&generation().overriding(ConfigKey::MaxTokens, 32))
        .expect("the decoding request, seat 0");
    // eight turns of seat 0 alone: the driver's figure of a round's cost settles near a step's
    for _ in 0..8 {
        world.advance().expect("seat 0 steps");
    }
    let from = world.steps.borrow().order.len();
    let chunks_from = world.steps.borrow().prefilled.len();
    world
        .seat(&prompt_of(640))
        .expect("the long prompt, seat 1");
    let mut pauses_before_faster = None;
    for _ in 0..10_000 {
        world.steps.borrow().spend(setup.outside);
        if let Some((chunks, decode)) = setup.faster
            && pauses_before_faster.is_none()
            && world.steps.borrow().prefilled.len() - chunks_from >= chunks
        {
            pauses_before_faster = Some(world.serving.decode_gap_counts().1);
            world.steps.borrow_mut().decode_pause = decode;
        }
        let turn = world.advance().expect("a turn");
        if turn == Turn::Idle || world.serving.in_flight() == 0 {
            break;
        }
    }
    let mut answers: Vec<_> = world.serving.take_answers();
    answers.sort_by_key(|answer| answer.request().get());
    let (slices, pauses, _) = world.serving.decode_gap_counts();
    let steps = world.steps.borrow();
    Run {
        order: steps.order[from..]
            .iter()
            .zip(&steps.order_times[from..])
            .map(|((seat, kind), at)| (*seat, *kind, *at))
            .collect(),
        chunks: steps.prefilled[chunks_from..].to_vec(),
        answers: answers
            .iter()
            .map(|answer| answer.committed_tokens().to_vec())
            .collect(),
        slices,
        pauses,
        pauses_before_faster: pauses_before_faster.unwrap_or(pauses),
    }
}

/// The longest time between two decode steps of seat 0 while seat 1's prompt is written (from its first chunk's end to
/// its last's).
fn longest_decode_gap(run: &Run) -> Duration {
    let prompt = |step: &&(u32, StepKind, Duration)| step.0 == 1 && step.1 == StepKind::Prefill;
    let first = run.order.iter().find(prompt).expect("a prompt chunk").2;
    let last = run.order.iter().rfind(prompt).expect("a prompt chunk").2;
    let decodes: Vec<Duration> = run
        .order
        .iter()
        .filter(|step| step.0 == 0 && step.1 == StepKind::Decode)
        .map(|step| step.2)
        .collect();
    decodes
        .windows(2)
        .filter(|pair| pair[1] > first && pair[0] < last)
        .map(|pair| pair[1].saturating_sub(pair[0]))
        .max()
        .unwrap_or_default()
}

/// **Beside a decoding seat a slice pauses for a decode round before a call that would end past the gap, on both
/// roads, and its prompt is written as a whole slice writes it** (ADR-0062 amendment of 2026-12-05): with 20 ms chunks
/// and 2 ms decode steps, a 50 ms gap keeps every decode gap within 50 ms where the whole 240 ms slice holds the seat
/// for more than 200 ms; the long prompt's chunks and both answers are those of whole slices; the slice survives the
/// rounds, so the hold counts prompt time only and as many slices open as without the gap.
///
/// **Mutation caught.** Ignoring the gap in `after_call` or `prefill_for` (never `Pause`) leaves the 240 ms gap; opening
/// a new slice at every boundary instead of going on with the paused one (`slice_for_turn` dropping `open_slice`) opens
/// a slice a pause; pricing the next call at zero in the check lets a call end past the gap.
#[test]
fn a_slice_beside_a_decoder_pauses_before_a_call_past_the_gap() {
    let gap = Duration::from_millis(50);
    let decode = Duration::from_millis(2);
    for packed in [false, true] {
        let whole = decoding_beside_long(Beside::new(packed, decode, None));
        let paused = decoding_beside_long(Beside::new(packed, decode, Some(gap)));
        assert!(
            whole.chunks.len() >= 15,
            "packed={packed}: the prompt was not long enough: {:?}",
            whole.chunks
        );
        assert!(
            longest_decode_gap(&whole) > Duration::from_millis(200),
            "packed={packed}: the control does not hold the decoder for a slice: {:?}",
            longest_decode_gap(&whole)
        );
        assert!(
            longest_decode_gap(&paused) <= gap,
            "packed={packed}: a decode gap past {gap:?}: {:?}",
            longest_decode_gap(&paused)
        );
        for run in [&whole, &paused] {
            let last_chunk = run
                .order
                .iter()
                .rposition(|step| step.0 == 1 && step.1 == StepKind::Prefill);
            let last_decode = run
                .order
                .iter()
                .rposition(|step| step.0 == 0 && step.1 == StepKind::Decode);
            assert!(
                last_decode > last_chunk,
                "packed={packed}: the decoder ended before the prompt was written"
            );
        }
        assert_eq!(whole.pauses, 0, "packed={packed}: no gap, no pause");
        assert!(paused.pauses > 0, "packed={packed}");
        assert_eq!(
            paused.chunks, whole.chunks,
            "packed={packed}: the gap changed the prompt's chunks"
        );
        assert_eq!(
            paused.answers, whole.answers,
            "packed={packed}: the gap changed an answer"
        );
        assert_eq!(
            paused.slices, whole.slices,
            "packed={packed}: a paused slice was not the slice that went on"
        );
    }
}

/// **A slice never spends more than a third of the device on decode rounds** ([`tenta_schedule::planner::PROMPT_SHARE`]):
/// with 30 ms decode steps, 20 ms chunks and a 10 ms gap every call is past the gap, and still at least three chunks
/// (60 ms, twice the round) run between two decode steps, from the prompt's first segment on: the driver learned a
/// round's cost from the rounds before the prompt.
///
/// **Mutation caught.** Dropping the floor from `decode_round_due` (or a `PROMPT_SHARE` of zero) pauses after every
/// chunk; never learning a round's cost leaves it at zero and does the same.
#[test]
fn a_slice_writes_twice_a_rounds_cost_before_it_pauses() {
    for packed in [false, true] {
        let run = decoding_beside_long(Beside::new(
            packed,
            Duration::from_millis(30),
            Some(Duration::from_millis(10)),
        ));
        let prompt_end = run
            .order
            .iter()
            .rposition(|step| step.0 == 1 && step.1 == StepKind::Prefill)
            .expect("a prompt chunk");
        // the chunks of each run between two decode steps, the last run (the prompt's end) aside
        let mut runs = Vec::new();
        let mut chunks = 0_usize;
        for step in &run.order[..=prompt_end] {
            match step {
                (1, StepKind::Prefill, _) => chunks += 1,
                (0, StepKind::Decode, _) if chunks > 0 => {
                    runs.push(chunks);
                    chunks = 0;
                }
                _ => {}
            }
        }
        assert!(run.pauses >= 3, "packed={packed}: {runs:?}");
        assert!(
            runs.iter().all(|chunks| *chunks >= 3),
            "packed={packed}: a segment shorter than twice a round: {runs:?}"
        );
    }
}

/// **A prompt with no decoder beside it never takes the new road** (ADR-0062 amendment of 2026-12-05): a long prompt
/// alone, under a gap, runs turn for turn and chunk for chunk what it runs with no gap, opens the same slices and
/// pauses none; the per-round line says `pauses=0`.
///
/// **Mutation caught.** Building the gap's clock with no seat decoding (`gap_clock` without its decoder check) pauses
/// the lone prompt and moves its turns.
#[test]
fn a_prompt_alone_runs_as_before_under_a_gap() {
    let lone = |packed: bool, gap: Option<Duration>| {
        let mut steps = ScriptedSteps::new(Vec::new())
            .holding(vec![vec![1, 0, 1, 0], vec![1, 0, 1, 0]])
            .pausing_prefill(Duration::from_millis(20))
            .on_virtual_time();
        if packed {
            steps = steps.packing_prefill();
        }
        let mut world = ConcurrentWorld::over(steps).expect("a two-seat world");
        world.serving.set_prefill_slice(Duration::from_millis(200));
        world.serving.set_rules(&BackendRules {
            decode_gap: gap,
            ..BackendRules::UNBATCHED
        });
        // an offer was made before the prompt: the gap's clock has its start
        world.seat(&generation()).expect("a first request");
        for _ in 0..100 {
            if world.advance().expect("a turn") == Turn::Idle || world.serving.in_flight() == 0 {
                break;
            }
        }
        world.serving.take_answers();
        world.seat(&prompt_of(640)).expect("the long prompt");
        let mut turns = Vec::new();
        for _ in 0..10_000 {
            let turn = world.advance().expect("a turn");
            turns.push((turn, world.steps.borrow().order.len()));
            if turn == Turn::Idle || world.serving.in_flight() == 0 {
                break;
            }
        }
        let (slices, pauses, _) = world.serving.decode_gap_counts();
        let steps = world.steps.borrow();
        (
            turns,
            steps.order.clone(),
            steps.order_times.clone(),
            slices,
            pauses,
        )
    };
    for packed in [false, true] {
        let whole = lone(packed, None);
        let gapped = lone(packed, Some(Duration::from_millis(10)));
        assert_eq!(gapped.4, 0, "packed={packed}: a lone prompt paused");
        assert!(gapped.3 >= 2, "packed={packed}: the prompt took one slice");
        assert_eq!(gapped, whole, "packed={packed}");
    }
}

/// **A round's cost is the round's own time, never the loop's** (several models on one loop): with 200 ms of other
/// drivers' turns between every two turns of this one, 2 ms decode steps and a 50 ms gap, every call is past the gap
/// and the driver's round stays 2 ms, so the slice keeps pausing for the decoder through the whole prompt, and the
/// prompt is written as whole slices write it.
///
/// **Mutation caught.** Learning a round's cost from a pause's length, which holds the other drivers' turns: the figure
/// passes half the hold after the first pause, the floor never passes again, and the slice stops pausing.
#[test]
fn a_rounds_cost_is_its_own_time_not_the_loops() {
    for packed in [false, true] {
        let outside = |gap| Beside {
            outside: Duration::from_millis(200),
            ..Beside::new(packed, Duration::from_millis(2), gap)
        };
        let whole = decoding_beside_long(outside(None));
        let paused = decoding_beside_long(outside(Some(Duration::from_millis(50))));
        assert!(
            paused.pauses >= 20,
            "packed={packed}: the slice stopped pausing: {} pauses over {} chunks",
            paused.pauses,
            paused.chunks.len()
        );
        assert_eq!(paused.chunks, whole.chunks, "packed={packed}");
        assert_eq!(paused.answers, whole.answers, "packed={packed}");
    }
}

/// **A round's cost learned while rounds were slow comes down when they are fast** (the figure is learned from every
/// round, paused slice or not): with 25 ms decode steps the floor (twice a round) passes the 40 ms hold and no slice
/// pauses; once the steps take 2 ms the figure decays round by round and the slices pause again.
///
/// **Mutation caught.** Learning only from a round a paused slice waits for (or from a pause's length): the first pause,
/// taken before any figure was learned, leaves a slow round's figure, the floor never passes again, nothing pauses, and
/// nothing is learned again.
#[test]
fn a_rounds_cost_learned_slow_comes_down_when_rounds_are_fast() {
    for packed in [false, true] {
        let run = decoding_beside_long(Beside {
            chunk: Duration::from_millis(10),
            hold: Duration::from_millis(40),
            faster: Some((4, Duration::from_millis(2))),
            ..Beside::new(
                packed,
                Duration::from_millis(25),
                Some(Duration::from_millis(25)),
            )
        });
        assert!(
            run.pauses >= run.pauses_before_faster + 2,
            "packed={packed}: no pause once the rounds were fast: {} pauses, {} before",
            run.pauses,
            run.pauses_before_faster
        );
    }
}

/// What one run of [`mixed_beside_long`] left.
struct Mixed {
    /// Every step of the executor from the long prompt's seating on.
    order: Vec<(u32, StepKind)>,
    /// The long prompt's chunks.
    chunks: Vec<(u64, usize, bool)>,
    /// Both answers' committed tokens.
    answers: Vec<Vec<u32>>,
    /// The device calls that wrote prompt chunks, mixed and packed.
    calls: usize,
    /// The driver's mixed round counts.
    counts: crate::concurrent::MixedRoundCounts,
    /// The pauses taken.
    pauses: u64,
}

/// **One decoding seat beside a long prompt on a mixing backend**: 20 ms a prompt chunk, 10 ms a decode step (a riding
/// row's claim included), a 240 ms hold, the decode gap `gap`.
fn mixed_beside_long(gap: Option<Duration>) -> Mixed {
    let steps = ScriptedSteps::new(Vec::new())
        .holding(vec![vec![0; 96], vec![1, 0, 1, 0]])
        .forming_rounds()
        .packing_prefill()
        .pausing_prefill(Duration::from_millis(20))
        .pausing_decode(Duration::from_millis(10))
        .on_virtual_time()
        .strictly()
        .mixing_decode_rows();
    let mut world = ConcurrentWorld::wide(steps, true, 2).expect("a two-seat world");
    world.serving.set_prefill_slice(Duration::from_millis(240));
    world.serving.set_rules(&BackendRules {
        mixed: Some(MixedRounds::whole(512)),
        decode_gap: gap,
        ..BackendRules::UNBATCHED
    });
    world
        .seat(&generation().overriding(ConfigKey::MaxTokens, 32))
        .expect("the decoding request, seat 0");
    for _ in 0..8 {
        world.advance().expect("seat 0 steps");
    }
    let (from, chunks_from, calls_from) = {
        let steps = world.steps.borrow();
        (
            steps.order.len(),
            steps.prefilled.len(),
            steps.mixed_calls.len() + steps.prefill_calls.len(),
        )
    };
    world
        .seat(&prompt_of(640))
        .expect("the long prompt, seat 1");
    for _ in 0..10_000 {
        let turn = world.advance().expect("a turn");
        if turn == Turn::Idle || world.serving.in_flight() == 0 {
            break;
        }
    }
    let mut answers: Vec<_> = world.serving.take_answers();
    answers.sort_by_key(|answer| answer.request().get());
    let (_, pauses, _) = world.serving.decode_gap_counts();
    let counts = world.serving.mixed_round_counts();
    let steps = world.steps.borrow();
    Mixed {
        order: steps.order[from..].to_vec(),
        chunks: steps.prefilled[chunks_from..].to_vec(),
        answers: answers
            .iter()
            .map(|answer| answer.committed_tokens().to_vec())
            .collect(),
        calls: steps.mixed_calls.len() + steps.prefill_calls.len() - calls_from,
        counts,
        pauses,
    }
}

/// The prompt chunks seat 1 wrote between two of seat 0's decode steps, while seat 0 decoded beside the prompt (the
/// run after its last decode left out).
fn segments(order: &[(u32, StepKind)]) -> Vec<usize> {
    let mut runs = Vec::new();
    let mut chunks = 0_usize;
    for step in order {
        match step {
            (1, StepKind::Prefill) => chunks += 1,
            (0, StepKind::Decode) if chunks > 0 => {
                runs.push(chunks);
                chunks = 0;
            }
            _ => {}
        }
    }
    runs
}

/// **A mixed round's slice pauses too, its gap measured from the call its decode rows rode, and its counts are its own
/// calls'** (ADR-0062 amendment of 2026-12-05): with 20 ms chunks and a 10 ms round, a 35 ms gap pauses right after the
/// mixed call (the next call would end at 40 ms) and a 45 ms gap after the call behind it (60 ms), so seat 1's
/// prompt is written one and two chunks between two of seat 0's steps. The chunks and answers are those of whole
/// slices, and the mixed counts never pass what the device ran.
///
/// **Mutation caught.** A mixed round that never pauses at its first call (carrying on into the packed calls) writes
/// two chunks at 35 ms; measuring the gap from the round's offer (`offer` not moved to the call) writes one at 45 ms;
/// counting a resumed slice's chunks and calls from its start, not from the round's own, passes the device's.
#[test]
fn a_mixed_rounds_slice_pauses_from_its_call_and_counts_its_own() {
    let whole = mixed_beside_long(None);
    assert!(whole.counts.rounds > 0, "the control mixed no round");
    for (gap, chunks) in [(35, 1), (45, 2)] {
        let run = mixed_beside_long(Some(Duration::from_millis(gap)));
        let runs = segments(&run.order);
        assert!(run.pauses >= 3, "{gap} ms: {runs:?}");
        assert!(
            runs.len() > 3 && runs[..runs.len() - 1].iter().all(|run| *run == chunks),
            "{gap} ms: the segments were not of {chunks}: {runs:?}"
        );
        assert_eq!(run.chunks, whole.chunks, "{gap} ms");
        assert_eq!(run.answers, whole.answers, "{gap} ms");
        assert!(
            run.counts.chunks as usize <= run.chunks.len()
                && run.counts.calls as usize <= run.calls,
            "{gap} ms: the counts passed the device's: {:?} against {} chunks and {} calls",
            run.counts,
            run.chunks.len(),
            run.calls
        );
    }
}

/// **A prompt pass cut while a decoder waits goes on from its cut when the decoder has ended** (ABI 80, the held cut of
/// the ADR-0013 amendment of 2026-12-10 on a prompt pass cut by its layers): a long prompt (past
/// the rule's cut line, drawn under the fixture's 4,096-position window) is written beside a decoder that ends after a few rounds, the backend
/// cutting every budgeted chunk into ten segments. The served trace of 2026-12-10 (four and eight 8.3K prompts on the
/// Apple GPU) gave six cuts up this way: the decoders ended between two segments, the same chunk was offered with no
/// budget, and the backend ran it again from its first layer. Here no held cut is given up, every chunk is written
/// once, and the cut road was taken.
///
/// **Mutation caught.** Offering the held cut's chunk with no budget once no decoder waits (the order before the held
/// cut) gives it up.
#[test]
fn a_held_cut_goes_on_when_its_decoders_have_ended() {
    let steps = ScriptedSteps::new(Vec::new())
        .holding(vec![vec![0; 96], vec![1, 0, 1, 0]])
        .pausing_prefill(Duration::from_millis(20))
        .pausing_decode(Duration::from_millis(2))
        .on_virtual_time()
        .packing_prefill()
        .cutting_passes(10);
    let mut world = ConcurrentWorld::over(steps).expect("a two-seat world");
    world.serving.set_prefill_slice(Duration::from_millis(240));
    world.serving.set_rules(&BackendRules {
        decode_gap: Some(Duration::from_millis(50)),
        // the fixture's window is 4,096 positions: the line drawn below the prompt, as `CUT_PROMPT_PAST` is below a
        // served prompt past it
        prompt_cut: Some(2_048),
        ..BackendRules::UNBATCHED
    });
    world
        .seat(&generation().overriding(ConfigKey::MaxTokens, 12))
        .expect("the decoding request, seat 0");
    for _ in 0..8 {
        world.advance().expect("seat 0 steps");
    }
    let calls_from = world.steps.borrow().prefill_calls.len();
    world
        .seat(&prompt_of(600))
        .expect("the long prompt, seat 1");
    for _ in 0..100_000 {
        let turn = world.advance().expect("a turn");
        if turn == Turn::Idle || world.serving.in_flight() == 0 {
            break;
        }
    }
    let steps = world.steps.borrow();
    assert!(steps.cuts_answered > 0, "the long prompt's passes were cut");
    assert_eq!(
        steps.cuts_given_up,
        Vec::new(),
        "no held cut is given up (seat, first position, segments run)"
    );
    let mut written: Vec<u64> = steps.prefill_calls[calls_from..]
        .iter()
        .flatten()
        .filter(|call| call.0 == 1)
        .map(|call| call.1)
        .collect();
    let all = written.len();
    written.dedup();
    assert_eq!(
        written.len(),
        all,
        "every chunk of the long prompt is written once"
    );
    assert!(
        written.len() * 128 >= 600 * 6,
        "the whole prompt is written: {} chunks",
        written.len()
    );
}

/// **A prompt call stopped at a layer's end fills no other** ([`ConcurrentServing::prompts_fill_a_call`]): its rows are
/// written with it, so a request that waits to be seated still finds room in the call behind it. Chunks and calls of 128
/// rows, each stopped ten times beside a decoder: with one chunk held, the prompt fills the next call from 256 rows left.
///
/// **Mutation caught.** The held rows counted as the next call's: with 128 to 255 rows left the seating ends one call early.
#[test]
fn a_held_calls_rows_do_not_fill_the_call_behind_it() {
    let steps = ScriptedSteps::new(Vec::new())
        .holding(vec![vec![0; 600], vec![1, 0, 1, 0]])
        .pausing_prefill(Duration::from_millis(20))
        .pausing_decode(Duration::from_millis(2))
        .on_virtual_time()
        .packing_prefill()
        .cutting_passes(10);
    let mut world = ConcurrentWorld::over(steps).expect("a two-seat world");
    world.serving.set_prefill_slice(Duration::from_millis(240));
    world.serving.set_rules(&BackendRules {
        decode_gap: Some(Duration::from_millis(50)),
        prompt_cut: Some(256),
        ..BackendRules::UNBATCHED
    });
    world
        .seat(&generation().overriding(ConfigKey::MaxTokens, 32))
        .expect("the decoding request, seat 0");
    for _ in 0..8 {
        world.advance().expect("seat 0 steps");
    }
    world.seat(&prompt_of(60)).expect("the prompt, seat 1");
    let (mut held, mut all) = (Vec::new(), 0);
    while world.serving.in_flight() == 2 {
        world.advance().expect("a turn");
        let written = world.serving.prompt_positions_written();
        all = all.max(written);
        if world.steps.borrow().held_cut.is_some() {
            held.push((written, world.serving.prompts_fill_a_call()));
        }
    }
    let left = |written| all - written;
    assert!(
        held.iter()
            .any(|(written, _)| (128..256).contains(&left(*written))),
        "a cut was held with the last but one chunk"
    );
    for (written, fills) in held {
        assert_eq!(fills, left(written) >= 256, "{} rows left", left(written));
    }
}

/// Two prompts packed on a driver whose calls carry up to 512 rows (four 128-token chunks), each chunk 150 us a token;
/// with `decoder` a decoding seat is seated first and steps beside them throughout. Answers every packed call's seats.
fn packed_beside(decoder: bool) -> Vec<Vec<u32>> {
    let steps = ScriptedSteps::new(Vec::new())
        .holding(vec![vec![0; 600], vec![1, 0, 1, 0], vec![0, 1, 0, 1]])
        .pausing_prefill_per_token(Duration::from_micros(150))
        .pausing_decode(Duration::from_millis(2))
        .on_virtual_time()
        .packing_prefill();
    let mut world = ConcurrentWorld::over(steps).expect("a three-seat world");
    world.serving.set_prefill_slice(Duration::from_millis(240));
    world.serving.set_rules(&BackendRules {
        decode_gap: Some(Duration::from_millis(250)),
        prefill_call_rows: 512,
        ..BackendRules::UNBATCHED
    });
    if decoder {
        world
            .seat(&generation().overriding(ConfigKey::MaxTokens, 32))
            .expect("the decoding request, seat 0");
        for _ in 0..8 {
            world.advance().expect("seat 0 steps");
        }
    }
    let calls_from = world.steps.borrow().prefill_calls.len();
    for seat in 0..2 {
        world
            .seat(&prompt_of(60))
            .unwrap_or_else(|_| panic!("prompt {seat}"));
    }
    for _ in 0..100_000 {
        let turn = world.advance().expect("a turn");
        if turn == Turn::Idle || world.serving.in_flight() == 0 {
            break;
        }
    }
    let steps = world.steps.borrow();
    if decoder {
        assert_eq!(
            steps.order.iter().filter(|step| step.0 == 0).count(),
            32,
            "the decoder outlived both prompts"
        );
    }
    steps.prefill_calls[calls_from..]
        .iter()
        .map(|call| call.iter().map(|chunk| chunk.0).collect())
        .collect()
}

/// **While a decoder waits a packed call carries what the cut budget writes, and with none it packs** (the coordinator's
/// rule of 2026-12-10, `tenta_schedule::planner::packed_rows_while_decoders_wait`): two 360-token prompts on a driver
/// whose calls carry up to 512 rows. Alone they share calls; beside a decoder (2 ms rounds, so the 24 ms floor's budget,
/// 160 rows at 150 us a token) every call is one 128-token chunk, so no call holds the decoder past a cut pass's time.
///
/// **Mutation caught.** Packing at the backend's call rows while decoders wait puts both prompts' chunks in one call.
#[test]
fn a_packed_call_beside_a_decoder_carries_one_chunk_and_alone_packs() {
    let alone = packed_beside(false);
    assert!(
        alone.iter().any(|call| call.len() > 1),
        "alone, the two prompts share a call: {alone:?}"
    );
    let beside = packed_beside(true);
    assert!(!beside.is_empty(), "the prompts were written");
    assert!(
        beside.iter().all(|call| call.len() == 1),
        "beside a decoder every call is one chunk: {beside:?}"
    );
}

/// **Prompts that arrive while a packed slice runs with no decoder are packed with it** (the first burst after a start,
/// 2026-12-11: two of eight 1K prompts seated before the others started a slice that ran all its calls in one turn; the
/// six seated after it were written beside the two as decoders, one chunk a call, their first tokens 0.4 s apart). Two
/// 360-token prompts are seated and the driver takes one turn; two more are seated (the fixture's quota is four) and it
/// runs on. With no decoder
/// waiting the turn ends after one call, so every late prompt's first chunk is written in a call beside an early one's.
///
/// **Mutation caught.** Carrying the slice on with no decoder waiting (`after_call`'s `due` from the gap alone) writes
/// the early prompts whole in the first turn, and the late ones one chunk a call.
#[test]
fn prompts_seated_while_a_packed_slice_runs_alone_join_its_next_call() {
    let steps = ScriptedSteps::new(Vec::new())
        .holding(vec![vec![1, 0, 1, 0]; 4])
        .pausing_prefill_per_token(Duration::from_micros(150))
        .pausing_decode(Duration::from_millis(2))
        .on_virtual_time()
        .packing_prefill();
    let mut world = ConcurrentWorld::over(steps).expect("a four-seat world");
    world.serving.set_prefill_slice(Duration::from_millis(240));
    world.serving.set_rules(&BackendRules {
        decode_gap: Some(Duration::from_millis(250)),
        prefill_call_rows: 1_024,
        ..BackendRules::UNBATCHED
    });
    for seat in 0..2 {
        world
            .seat(&prompt_of(60))
            .unwrap_or_else(|_| panic!("early prompt {seat}"));
    }
    world.advance().expect("the first turn");
    for seat in 0..2 {
        world
            .seat(&prompt_of(60))
            .unwrap_or_else(|_| panic!("late prompt {seat}"));
    }
    for _ in 0..100_000 {
        let turn = world.advance().expect("a turn");
        if turn == Turn::Idle || world.serving.in_flight() == 0 {
            break;
        }
    }
    let steps = world.steps.borrow();
    let calls: Vec<Vec<(u32, u64)>> = steps
        .prefill_calls
        .iter()
        .map(|call| call.iter().map(|chunk| (chunk.0, chunk.1)).collect())
        .collect();
    let slots = |calls: &[Vec<(u32, u64)>]| -> std::collections::BTreeSet<u32> {
        calls.iter().flatten().map(|chunk| chunk.0).collect()
    };
    let all = slots(&calls);
    assert_eq!(all.len(), 4, "every prompt was written: {calls:?}");
    // the first call holds the early seats alone
    let early_slots = slots(&calls[..1]);
    assert_eq!(
        early_slots.len(),
        2,
        "the first call is the early prompts': {calls:?}"
    );
    for slot in all.difference(&early_slots) {
        let first = calls
            .iter()
            .find(|call| call.iter().any(|chunk| chunk.0 == *slot && chunk.1 == 0))
            .unwrap_or_else(|| panic!("seat {slot}'s first chunk: {calls:?}"));
        assert!(
            first.iter().any(|chunk| early_slots.contains(&chunk.0)),
            "seat {slot}'s first chunk is written beside an early prompt's: {calls:?}"
        );
    }
}

/// What [`drafting_beside_a_cut_prompt`] left: the answers by slot, the verify passes that carried a draft while the long
/// prompt was being written and after it, and what the executor was told of the seats' drafting.
struct CutBesideDrafts {
    answers: Vec<(u32, Vec<u32>)>,
    drafted_during: usize,
    drafted_after: usize,
    told: Vec<(u32, bool)>,
    cuts: usize,
}

/// Two drafting requests (every draft accepted, rounds priced so drafts pay) decode on a scripted executor that verifies,
/// then a prompt past the cut line (`prompt_cut` 100 tokens, so the fixture's 512-position window holds it) is seated
/// beside them; its passes are cut into four segments while they wait. Run to the end with speculation `speculating`.
fn drafting_beside_a_cut_prompt(speculating: bool) -> CutBesideDrafts {
    drafting_beside_a_long_prompt(speculating, Some(100), false)
}

/// [`drafting_beside_a_cut_prompt`] with the cut line `prompt_cut`, over a drafter that pays a pass a token where
/// `pass_a_token`.
fn drafting_beside_a_long_prompt(
    speculating: bool,
    prompt_cut: Option<usize>,
    pass_a_token: bool,
) -> CutBesideDrafts {
    use super::speculation_policy::{script, speculating_world};
    let scripts = vec![script(0, 60), script(1, 60), script(2, 60)];
    let mut steps = ScriptedSteps::new(Vec::new())
        .holding(scripts)
        .not_rewinding()
        .verifying()
        .drafting_per_seat(vec![99; 3])
        .pricing_rows(0.015)
        .pricing_rounds(0.2)
        .cutting_rounds(1)
        .pausing_prefill(Duration::from_millis(20))
        .pausing_decode(Duration::from_millis(2))
        .on_virtual_time()
        .packing_prefill()
        .cutting_passes(4);
    if pass_a_token {
        steps = steps.paying_a_pass_a_token();
    }
    let mut world = speculating_world(steps, 3, 32, speculating);
    world.serving.set_prefill_slice(Duration::from_millis(240));
    world.serving.set_rules(&BackendRules {
        decode_gap: Some(Duration::from_millis(50)),
        prompt_cut,
        ..BackendRules::UNBATCHED
    });
    for _ in 0..2 {
        world
            .seat(&generation().overriding(ConfigKey::MaxTokens, 32))
            .expect("a decoding request");
    }
    for _ in 0..4 {
        world.advance().expect("the decoders step");
    }
    let long = ServingRequest::generation(
        credential(),
        MODEL,
        vec![PromptTurn::of("user", &"Witaj ".repeat(60))],
    );
    world.seat(&long).expect("the long prompt, seat 2");
    let drafted = |world: &ConcurrentWorld| {
        world
            .steps
            .borrow()
            .verify_passes
            .iter()
            .filter(|pass| pass.iter().any(|(_, _, tokens)| tokens.len() > 1))
            .count()
    };
    let long_calls = |world: &ConcurrentWorld| {
        world
            .steps
            .borrow()
            .prefill_calls
            .iter()
            .flatten()
            .filter(|call| call.0 == 2)
            .count()
    };
    // (inside a turn the prompt's call comes before the round, so a pass of the turn that wrote the first call is beside
    // the prompt and one of the turn that wrote the last is after it)
    let (mut at_first, mut at_last, mut last_calls) = (None, 0, 0);
    for _ in 0..100_000 {
        let before = drafted(&world);
        let turn = world.advance().expect("a turn");
        let calls = long_calls(&world);
        if calls > 0 && at_first.is_none() {
            at_first = Some(before);
        }
        if calls > last_calls {
            last_calls = calls;
            at_last = before;
        }
        if turn == Turn::Idle || world.serving.in_flight() == 0 {
            break;
        }
    }
    let mut answers: Vec<(u32, Vec<u32>)> = world
        .serving
        .take_answers()
        .iter()
        .map(|answer| (answer.slot().get(), answer.committed_tokens().to_vec()))
        .collect();
    answers.sort();
    let steps = world.steps.borrow();
    let total = steps
        .verify_passes
        .iter()
        .filter(|pass| pass.iter().any(|(_, _, tokens)| tokens.len() > 1))
        .count();
    CutBesideDrafts {
        answers,
        drafted_during: at_last - at_first.unwrap_or(at_last),
        drafted_after: total - at_last,
        told: steps.drafting_told.clone(),
        cuts: steps.cuts_answered,
    }
}

/// **Beside a prompt whose passes are cut for the decoders no round verifies, and the decoders draft again once it is
/// written** (ABI 80, 2026-12-11): a 10.6K prompt beside two drafting clients (Qwen4-35B-A3B with its DFlash 2 drafter on
/// one R9700) ran its cut segments between verify rounds three times a chained plain step's cost, and its first token
/// came 0.75 s after speculation off's. Here the long prompt's passes are cut, no verify pass carries a draft between its
/// first and its last call, the executor is told each decoder drafts nothing and then drafts again, drafts carry on after
/// the prompt, and every answer is speculation off's.
///
/// **Mutation caught.** Holding no seat beside the cut prompt (`hold_beside_a_cut_prompt` answering nothing, or the
/// driver never telling the runtime one waits): the decoders draft between the segments and this fails.
#[test]
fn drafting_seats_step_plain_beside_a_cut_prompt_and_draft_again_after_it() {
    let off = drafting_beside_a_cut_prompt(false);
    let on = drafting_beside_a_cut_prompt(true);
    assert!(on.cuts > 0, "the long prompt's passes were cut");
    assert_eq!(on.answers.len(), 3);
    assert_eq!(on.answers, off.answers, "speculation changed an answer");
    assert_eq!(
        on.drafted_during, 0,
        "a decoder drafted beside the cut prompt"
    );
    assert!(
        on.drafted_after > 0,
        "the decoders drafted again after the prompt"
    );
    for slot in 0..2 {
        let told: Vec<bool> = on
            .told
            .iter()
            .filter(|(at, _)| *at == slot)
            .map(|(_, drafts)| *drafts)
            .collect();
        assert!(
            told.windows(2).any(|pair| pair == [false, true]),
            "seat {slot} was held and released: {:?}",
            on.told
        );
    }
}

/// **Nobody drafts beside a prompt being written where each token of a draft costs the drafter a pass**, whether or not the
/// backend cuts a lone prompt's passes ([`crate::ports::FlowRuntime::note_first_texts`]): eight clients that drafted
/// between two calls of NemoChonk Nano's 29K prompt waited 290 ms, a verify's round behind a call sized for a plain one.
/// Under a drafter that writes its block in one pass the decoders draft there as before.
///
/// **Mutation caught.** A request's wait for its first text counted from its written prompt on.
#[test]
fn nobody_drafts_beside_a_prompt_where_a_draft_pays_a_pass_a_token() {
    let off = drafting_beside_a_long_prompt(false, None, false);
    for pass_a_token in [true, false] {
        let on = drafting_beside_a_long_prompt(true, None, pass_a_token);
        assert_eq!(on.cuts, 0, "this backend cuts no lone prompt");
        assert_eq!(on.answers, off.answers, "speculation changed an answer");
        assert_eq!(
            on.drafted_during == 0,
            pass_a_token,
            "{} rounds drafted beside the prompt",
            on.drafted_during
        );
    }
}

/// What [`a_first_text_beside_drafting_seats`] left: the answers by slot and, from the third request's seating on, what the
/// executor was told of each seat's drafting and the verifies that carried a draft.
struct FirstTextBesideDrafts {
    answers: Vec<(u32, Vec<u32>)>,
    told: Vec<(u32, bool)>,
    drafted: usize,
}

/// Two drafting requests decode, then a third with a short prompt is seated beside them; every draft is accepted.
fn a_first_text_beside_drafting_seats(
    speculating: bool,
    pass_a_token: bool,
) -> FirstTextBesideDrafts {
    use super::speculation_policy::{script, speculating_world};
    let mut steps = ScriptedSteps::new(Vec::new())
        .holding(vec![script(0, 60), script(1, 60), script(2, 60)])
        .not_rewinding()
        .verifying()
        .drafting_per_seat(vec![99; 3])
        .pricing_rows(0.015)
        .pricing_rounds(0.2)
        .pausing_prefill(Duration::from_millis(20))
        .pausing_decode(Duration::from_millis(2))
        .on_virtual_time();
    if pass_a_token {
        steps = steps.paying_a_pass_a_token();
    }
    let mut world = speculating_world(steps, 3, 32, speculating);
    let request = generation().overriding(ConfigKey::MaxTokens, 32);
    for _ in 0..2 {
        world.seat(&request).expect("a decoding request");
    }
    let drafted = |world: &ConcurrentWorld| {
        let steps = world.steps.borrow();
        let drafts = |pass: &&Vec<(u32, u64, Vec<u32>)>| pass.iter().any(|run| run.2.len() > 1);
        steps.verify_passes.iter().filter(drafts).count()
    };
    for _ in 0..100 {
        if !speculating || drafted(&world) > 0 {
            break;
        }
        world.advance().expect("the decoders step");
    }
    let told_before = world.steps.borrow().drafting_told.len();
    let drafted_before = drafted(&world);
    world.seat(&request).expect("the third request, seat 2");
    for _ in 0..100_000 {
        if world.advance().expect("a turn") == Turn::Idle || world.serving.in_flight() == 0 {
            break;
        }
    }
    let mut answers: Vec<(u32, Vec<u32>)> = world
        .serving
        .take_answers()
        .iter()
        .map(|answer| (answer.slot().get(), answer.committed_tokens().to_vec()))
        .collect();
    answers.sort();
    let told = world.steps.borrow().drafting_told[told_before..].to_vec();
    let drafted = drafted(&world) - drafted_before;
    FirstTextBesideDrafts {
        answers,
        told,
        drafted,
    }
}

/// **No draft is made between a prompt's end and its request's first text where each token of a draft costs the drafter
/// a pass** ([`crate::ports::FlowRuntime::note_first_texts`]): such a drafter reads what it owes of the prompt before
/// its first draft, so the executor is told that the decoders beside a prompt draft nothing in the round behind it and
/// that they draft again behind that one. Under a drafter that writes its block in one pass no seat is
/// held, and every answer is speculation off's.
///
/// **Mutation caught.** The driver never telling the runtime that a first text waits: no seat is held and this fails.
#[test]
fn a_round_behind_a_prompt_is_plain_where_a_draft_pays_a_pass_a_token() {
    let off = a_first_text_beside_drafting_seats(false, false).answers;
    assert_eq!(off.len(), 3);
    for pass_a_token in [true, false] {
        let FirstTextBesideDrafts {
            answers,
            told,
            drafted,
        } = a_first_text_beside_drafting_seats(true, pass_a_token);
        assert_eq!(answers, off, "speculation changed an answer");
        assert!(drafted > 0, "the seats draft on: {pass_a_token}");
        for slot in 0..2 {
            let own: Vec<bool> = told
                .iter()
                .filter(|(at, _)| *at == slot)
                .map(|(_, drafts)| *drafts)
                .collect();
            assert_eq!(
                own.windows(2).any(|pair| pair == [false, true]),
                pass_a_token,
                "seat {slot} was held and released, a pass a token {pass_a_token}: {told:?}"
            );
        }
    }
}

/// The scripted words, the first of which is no text by itself: an answer that begins with it gives its first text a step later, as
/// one behind a hidden mark does.
const HIDDEN_FIRST: &[&[u8]] = &[b"\xE2", b"aj", b" ", b"ubr", b"ze", b"!", b"<eos>"];

/// Three answers over [`HIDDEN_FIRST`], the third of which begins with no text.
fn hiding_the_thirds_first_word() -> ScriptedSteps {
    use super::speculation_policy::script;
    let third = [vec![0], script(2, 60)].concat();
    ScriptedSteps::over(HIDDEN_FIRST, 6, Vec::new()).holding(vec![
        script(0, 60),
        script(1, 60),
        third,
    ])
}

/// **Behind a prompt the seats that read check their drafts at once, as far as the decode gap lets them, and the new request's own
/// seat steps plain beside them** ([`crate::ports::FlowRuntime::note_first_texts`]), under a drafter that pays a pass a token. A prompt
/// call of 20 ms and a check of 12 end within a gap of 125 and not within one of 25, where all of them step plain, as they do
/// without the backend's row ([`BackendRules::first_texts_lead`]).
///
/// **Mutations caught.** Every seat held until the new request has its text (`check_fits` answering `false`); the wait since the
/// last texts left out of `check_fits`; the new seat not held (`first_texts` left out of `hold_beside_a_cut_prompt`).
#[test]
fn the_seats_that_read_check_behind_a_prompt_where_the_gap_lets_them() {
    use super::speculation_policy::speculating_world;
    let round = |seats: usize| {
        let check = tenta_schedule::planner::VerifyRoundPrice {
            calls: 1,
            extra_rows: seats as f64,
            seconds: 0.012,
            slope: Some(0.0001),
        };
        let prices = crate::execute::RoundPrices {
            plain: 0.010,
            verify: vec![check],
            pass_rows: 128,
        };
        (seats, prices)
    };
    for (gap, lead, checks) in [(125, true, true), (25, true, false), (125, false, false)] {
        let gap = Duration::from_millis(gap);
        let mut steps = hiding_the_thirds_first_word()
            .not_rewinding()
            .verifying()
            .drafting_per_seat(vec![99; 3])
            .paying_a_pass_a_token()
            .pricing_rows(0.015)
            .pricing_rounds(0.2)
            .cutting_rounds(1)
            .pricing_whole_rounds((1..=3).map(round).collect())
            .packing_prefill()
            .pausing_prefill(Duration::from_millis(20))
            .pausing_decode(Duration::from_millis(2))
            .on_virtual_time();
        steps.gap = Some(gap);
        let mut world = speculating_world(steps, 3, 48, true);
        world.serving.set_rules(&BackendRules {
            decode_gap: Some(gap),
            first_texts_lead: lead,
            ..BackendRules::UNBATCHED
        });
        let request = generation().overriding(ConfigKey::MaxTokens, 48);
        for _ in 0..2 {
            world.seat(&request).expect("a decoding request");
        }
        // (their first check, and none of them is done)
        for _ in 0..100 {
            if !world.steps.borrow().verify_passes.is_empty() {
                break;
            }
            world.advance().expect("the decoders step");
        }
        world.seat(&request).expect("the third request, seat 2");
        for _ in 0..100_000 {
            if world.advance().expect("a turn") == Turn::Idle || world.serving.in_flight() == 0 {
                break;
            }
        }
        let steps = world.steps.borrow();
        let (_, written, prompt, _) = *(steps.prefill_calls.iter().flatten())
            .rfind(|call| call.0 == 2)
            .expect("the prompt's last call");
        let first = written + prompt as u64;
        let new = |pass: &&Vec<(u32, u64, Vec<u32>)>| pass.iter().any(|run| run.0 == 2);
        let pass = steps.verify_passes.iter().find(new).expect("seat 2 drafts");
        let own = pass.iter().find(|run| run.0 == 2).expect("its run");
        assert_eq!(own.1 == first, checks, "{gap:?}: {pass:?}, first {first}");
        // (where no check fits the seats that read are held too, so that their steps ride the device's chain)
        let told = &steps.drafting_told;
        assert_eq!(told.contains(&(1, false)), !checks, "{gap:?}: {told:?}");
        if checks {
            assert_eq!(own.2.len(), 1, "the new seat drafted: {pass:?}");
            let old = pass.iter().filter(|run| run.0 != 2 && run.2.len() > 1);
            assert_eq!(old.count(), 2, "the others did not: {pass:?}");
        }
    }
}

/// What [`packed_cut_beside`] left: every call that wrote chunks (its seats' `(slot, first position)`), every call offered
/// a budget the backend cut or ran to its end (each a segment), the cuts answered and the held cuts given up.
struct PackedCut {
    written: Vec<Vec<(u32, u64)>>,
    segments: Vec<Vec<(u32, u64)>>,
    cuts: usize,
    given_up: usize,
}

/// A decoding seat, then two prompts of 360 tokens each in chunks of 128, past the cut line where `line` is 100 tokens, on a
/// driver whose calls carry up to 512 rows, each chunk 150 us a token, the backend cutting every budgeted pass into three
/// segments, a packed call's too where `packed` (stated by [`BackendRules::packed_cut`] and done by the fixture). With
/// `late`, a third, shorter prompt is seated once the first cut is held: it has fewer tokens left, so the host's order
/// names it first.
fn packed_cut_beside(packed: bool, late: bool, line: usize) -> PackedCut {
    packed_cut_of((packed, false), late, line)
}

/// Runs as long as a call, on a backend that runs an entry as one pass.
const WHOLE_RUNS: crate::concurrent::PackedRuns = crate::concurrent::PackedRuns {
    entry: usize::MAX,
    pass_ends: 0,
    rounds: 0,
};

/// [`packed_cut_beside`] whose calls pack runs where `runs` ([`BackendRules::packed_runs`]).
fn packed_cut_of((packed, runs): (bool, bool), late: bool, line: usize) -> PackedCut {
    let mut steps = ScriptedSteps::new(Vec::new())
        .holding(vec![
            vec![0; 600],
            vec![1, 0, 1, 0],
            vec![0, 1, 0, 1],
            vec![1, 1, 0, 0],
        ])
        .pausing_prefill_per_token(Duration::from_micros(150))
        .pausing_decode(Duration::from_millis(2))
        .on_virtual_time()
        .packing_prefill()
        .cutting_passes(3);
    if packed {
        steps = steps.cutting_packed_passes();
    }
    let mut world = ConcurrentWorld::over(steps).expect("a four-seat world");
    world.serving.set_prefill_slice(Duration::from_millis(240));
    world.serving.set_rules(&BackendRules {
        decode_gap: Some(Duration::from_millis(250)),
        prefill_call_rows: 512,
        packed_runs: runs.then_some(WHOLE_RUNS),
        prompt_cut: Some(line),
        packed_cut: packed.then_some(tenta_schedule::planner::PackedCut {
            runs: 4,
            least: 32,
            seats: 4,
            burst_lead: 0,
            led_whole: usize::MAX,
        }),
        ..BackendRules::UNBATCHED
    });
    world
        .seat(&generation().overriding(ConfigKey::MaxTokens, 32))
        .expect("the decoding request, seat 0");
    for _ in 0..2 {
        world.advance().expect("seat 0 steps");
    }
    let calls_from = world.steps.borrow().prefill_calls.len();
    for seat in 0..2 {
        world
            .seat(&prompt_of(60))
            .unwrap_or_else(|_| panic!("prompt {seat}"));
    }
    let mut seated_late = !late;
    for _ in 0..100_000 {
        let turn = world.advance().expect("a turn");
        if !seated_late && world.steps.borrow().cuts_answered > 0 {
            world.seat(&prompt_of(30)).expect("the late prompt");
            seated_late = true;
        }
        if turn == Turn::Idle || world.serving.in_flight() == 0 {
            break;
        }
    }
    assert!(seated_late, "the late prompt was seated");
    let steps = world.steps.borrow();
    // the decoder outlived the prompts: every call was made beside it
    let last = |slot: u32, kind: StepKind| {
        steps
            .order
            .iter()
            .zip(&steps.order_times)
            .filter(|(step, _)| step.0 == slot && step.1 == kind)
            .map(|(_, at)| *at)
            .max()
    };
    let decoded = last(0, StepKind::Decode).expect("the decoder stepped");
    for slot in 1..=3 {
        assert!(
            last(slot, StepKind::Prefill).is_none_or(|prefilled| prefilled < decoded),
            "the decoder outlived prompt {slot}"
        );
    }
    PackedCut {
        written: steps.prefill_calls[calls_from..]
            .iter()
            .map(|call| call.iter().map(|chunk| (chunk.0, chunk.1)).collect())
            .collect(),
        segments: steps.cut_calls.clone(),
        cuts: steps.cuts_answered,
        given_up: steps.cuts_given_up.len(),
    }
}

/// **Beside a decoder, a packed call the backend cuts carries one chunk of every waiting seat, and one it does not cut is
/// capped as before** (ABI 82, ADR-0013 amendment of 2026-12-11 on a packed call's cut; the planner's
/// `packed_rows_while_decoders_wait`): on a backend that states `packed_cut`, the two long prompts' chunks share their
/// calls and those calls are cut (decode rounds between their segments), no cut is given up and every chunk is written
/// once; on one that does not, every call is one chunk, as the coordinator's rule of 2026-12-10 has it.
///
/// **Mutation caught.** Capping every packed call at what the budget writes (ignoring `packed_cut`) makes every call one
/// chunk on the cutting backend; carrying the call rows on the backend that does not cut packs its calls.
#[test]
fn a_packed_call_beside_a_decoder_carries_every_seats_chunk_where_the_backend_cuts_it() {
    let cut = packed_cut_beside(true, false, 100);
    assert!(cut.cuts > 0, "the packed calls were cut");
    assert!(
        cut.segments.iter().any(|call| call.len() == 2),
        "a cut call carries both prompts' chunks: {:?}",
        cut.segments
    );
    assert!(
        cut.written.iter().any(|call| call.len() == 2),
        "a written call carries both prompts' chunks: {:?}",
        cut.written
    );
    assert_eq!(cut.given_up, 0, "no held cut was given up");
    let mut chunks: Vec<(u32, u64)> = cut.written.iter().flatten().copied().collect();
    let all = chunks.len();
    chunks.sort_unstable();
    chunks.dedup();
    assert_eq!(chunks.len(), all, "every chunk is written once");
    assert_eq!(all, 6, "both prompts are written whole: {:?}", cut.written);
    // prompts short of the lone cut line (the served burst's 1K prompts beside the 8K line): a packed call is cut all the
    // same, where a lone chunk of theirs would run whole
    let short = packed_cut_beside(true, false, 10_000);
    assert!(short.cuts > 0, "short prompts' packed calls were cut");
    assert!(
        short.segments.iter().all(|call| call.len() == 2),
        "only packed calls are cut below the line: {:?}",
        short.segments
    );
    let whole = packed_cut_beside(false, false, 100);
    assert!(
        whole.written.iter().all(|call| call.len() == 1),
        "a backend that cuts no packed call writes one chunk a call beside a decoder: {:?}",
        whole.written
    );
}

/// **A cut call that carries a prompt's run goes on exactly as it was offered** ([`BackendRules::packed_runs`]): its first
/// prompt's three chunks lie in one call, decode rounds stand between its segments, a shorter prompt that is seated
/// meanwhile does not join it, and every chunk is written once.
///
/// **Mutation caught.** A held call re-issued with each seat's next chunk alone (`held_call` asking [`next_chunks`] for
/// one): the backend gives the cut up.
#[test]
fn a_cut_call_with_a_run_is_reissued_whole() {
    let cut = packed_cut_of((true, true), true, 100);
    assert!(cut.cuts > 1, "the call was cut");
    assert_eq!(
        cut.given_up, 0,
        "no held cut was given up: {:?}",
        cut.segments
    );
    let slot = cut.written[0][0].0;
    assert_eq!(cut.written[0][..3], [(slot, 0), (slot, 128), (slot, 256)]);
    let mut chunks: Vec<(u32, u64)> = cut.written.iter().flatten().copied().collect();
    let all = chunks.len();
    chunks.sort_unstable();
    chunks.dedup();
    assert_eq!((chunks.len(), all), (8, 8), "{:?}", cut.written);
}

/// What [`runs_beside`] left: the calls that were written as `(slot, first position, rows)`, the held cuts given up as
/// `(slot, rows)` a seat, the rows every seat's prompt was written of, and the seats of each cut call offered since `held` was done.
struct RunsBeside {
    written: Vec<Vec<(u32, u64, usize)>>,
    given_up: Vec<Vec<(u32, usize)>>,
    rows: Vec<usize>,
    offered: Vec<Vec<u32>>,
}

/// The runs of a call: each seat's chunks as `(slot, first position, rows)`.
fn runs_of(call: &[(u32, u64, usize)]) -> Vec<(u32, u64, usize)> {
    call.chunk_by(|one, other| one.0 == other.0)
        .map(|run| (run[0].0, run[0].1, run.iter().map(|chunk| chunk.2).sum()))
        .collect()
}

/// A decoding seat beside `prompts`, on a driver whose calls of up to `call` rows pack `runs` and whose every pass under a
/// budget is cut into three segments; `held` is done once, as soon as a cut call is held.
fn runs_beside(
    steps: impl FnOnce(ScriptedSteps) -> ScriptedSteps,
    prompts: &[ServingRequest],
    (call, runs): (usize, crate::concurrent::PackedRuns),
    held: impl FnOnce(&mut ConcurrentWorld, &[tenta_core_types::RequestId]),
) -> RunsBeside {
    let script = steps(
        ScriptedSteps::new(Vec::new())
            .holding(vec![vec![0; 600]; 4])
            .pausing_prefill_per_token(Duration::from_micros(150))
            .pausing_decode(Duration::from_millis(2))
            .on_virtual_time()
            .packing_prefill()
            .cutting_passes(3)
            .cutting_packed_passes(),
    );
    let mut world = ConcurrentWorld::over(script).expect("a four-seat world");
    world.serving.set_rules(&BackendRules {
        decode_gap: Some(Duration::from_millis(250)),
        prefill_call_rows: call,
        packed_runs: Some(runs),
        packed_cut: Some(tenta_schedule::planner::PackedCut {
            runs: 4,
            least: 32,
            seats: 4,
            burst_lead: 0,
            led_whole: 0,
        }),
        ..BackendRules::UNBATCHED
    });
    world
        .seat(&generation().overriding(ConfigKey::MaxTokens, 32))
        .expect("the decoding request, seat 0");
    for _ in 0..2 {
        world.advance().expect("seat 0 steps");
    }
    let from = world.steps.borrow().prefill_calls.len();
    let requests: Vec<_> = prompts
        .iter()
        .map(|prompt| world.seat(prompt).expect("a prompt"))
        .collect();
    let mut held = Some(held);
    let mut offers = 0;
    for _ in 0..100_000 {
        let turn = world.advance().expect("a turn");
        if world.steps.borrow().held_cut.is_some()
            && let Some(held) = held.take()
        {
            offers = world.steps.borrow().cut_calls.len();
            held(&mut world, &requests);
        }
        if turn == Turn::Idle || world.serving.in_flight() == 0 {
            break;
        }
    }
    assert!(held.is_none(), "a call was held between two segments");
    let steps = world.steps.borrow();
    let mut rows = vec![0; 4];
    for (slot, ..) in steps.wrote.iter().skip_while(|wrote| wrote.0 == 0) {
        rows[*slot as usize] += 1;
    }
    let seats = |chunks: &Vec<crate::execute::PrefillChunk>| {
        chunks
            .iter()
            .map(|chunk| (chunk.slot.get(), chunk.tokens.len()))
            .collect()
    };
    RunsBeside {
        written: steps.prefill_calls[from..]
            .iter()
            .map(|call| {
                call.iter()
                    .map(|chunk| (chunk.0, chunk.1, chunk.2))
                    .collect()
            })
            .collect(),
        given_up: steps
            .cuts_given_up
            .iter()
            .map(|(held, _)| seats(held))
            .collect(),
        rows,
        offered: steps.cut_calls[offers..]
            .iter()
            .map(|call| call.iter().map(|chunk| chunk.0).collect())
            .collect(),
    }
}

/// **Beside a decoder no run crosses a position at which the backend cuts its pass** ([`PackedRuns::pass_ends`]), so every
/// call is one pass and its budget holds: with passes that end at multiples of 384 rows and calls of 640, the first
/// prompt's run stops at 384, the second's first two chunks fill the call, and that prompt goes on from 256 up to 384 and
/// no further, though the call has room.
///
/// **Mutation caught.** A run cut without its pass's end (`pass_ends` zero): the first run is 640 rows long.
#[test]
fn a_run_beside_a_decoder_ends_with_the_backends_pass() {
    let runs = crate::concurrent::PackedRuns {
        entry: usize::MAX,
        pass_ends: 384,
        rounds: 0,
    };
    let served = runs_beside(
        |steps| steps,
        &[prompt_of(150), prompt_of(150)],
        (640, runs),
        |_, _| {},
    );
    let all: Vec<_> = served
        .written
        .iter()
        .flat_map(|call| runs_of(call))
        .collect();
    let first = [(1, 0, 384), (2, 0, 256), (1, 384, 384), (2, 256, 128)];
    assert_eq!(all[..4], first, "{all:?}");
    for (_, from, rows) in &all {
        let from = *from as usize;
        assert!(from / 384 == (from + rows - 1) / 384, "{all:?}");
    }
    assert!(served.given_up.is_empty(), "{:?}", served.given_up);
}

/// **Beside a decoder a call with a long prompt is no longer than the rounds a newcomer may wait for it**
/// ([`crate::concurrent::PackedRuns::rounds`]), by what the call before took: at 150 us a token a gap of 250 ms leaves about 1,650 tokens a round,
/// so with one round the second call of a prompt of 3,850 tokens has no more than that, where the calls hold 1,920. A row without
/// the limit fills them, and so do prompts that are shorter than a call, whatever the limit (four RTX 3090s, 32 prompts of 5K:
/// 15 to 19 % less rate with every call held, 2026-12-28).
///
/// **Mutations caught.** The last call's speed not handed to the planner: the second call is full. Every call held: the short
/// prompts' second one is not.
#[test]
fn a_call_beside_a_decoder_ends_within_the_rounds_a_newcomer_waits() {
    let calls_of = |rounds, prompts: &[ServingRequest]| -> Vec<usize> {
        let runs = crate::concurrent::PackedRuns {
            rounds,
            ..WHOLE_RUNS
        };
        let served = runs_beside(|steps| steps, prompts, (1_920, runs), |_, _| {});
        let rows = |call: &Vec<(u32, u64, usize)>| call.iter().map(|chunk| chunk.2).sum();
        served.written.iter().map(rows).collect()
    };
    let calls = |rounds| calls_of(rounds, &[prompt_of(640)]);
    let (free, limited) = (calls(0), calls(1));
    assert_eq!(free[..2], [1_920, 1_920], "{free:?}");
    assert_eq!(limited[0], 1_920, "no call has told a speed: {limited:?}");
    assert!(
        limited[1..].iter().all(|&rows| rows <= 1_700) && limited[1] >= 1_024,
        "{limited:?}"
    );
    assert_eq!(free.iter().sum::<usize>(), limited.iter().sum::<usize>());
    let short = || [prompt_of(300), prompt_of(300), prompt_of(300)];
    let full = calls_of(1, &short());
    assert!(full[1..].iter().any(|&rows| rows > 1_700), "{full:?}");
    assert_eq!(full, calls_of(0, &short()));
}

/// **A held call keeps its chunks though a prompt that arrives meanwhile would like a snapshot inside its run**: the call of
/// four chunks goes on to its end, the point inside is written past, and nothing is given up.
///
/// **Mutation caught.** A held call made anew from [`next_chunks`]: the run ends at the wanted point, the call no longer
/// is the one the backend holds, and its segments are lost.
#[test]
fn a_snapshot_wanted_inside_a_held_run_does_not_cut_it() {
    let turn = |content: String| {
        ServingRequest::generation(credential(), MODEL, vec![PromptTurn::of("user", &content)])
    };
    let own = "Witaj ".repeat(100);
    let shares = format!("{}{}", "Witaj ".repeat(50), "Inny ".repeat(60));
    let (own, shares) = (turn(own), turn(shares));
    let served = runs_beside(
        |steps| steps.sharing_at_own_end(),
        &[own],
        (512, WHOLE_RUNS),
        |world, _| {
            let ends = |world: &ConcurrentWorld| {
                let seat = world.serving.prompt_run_for_test(4);
                seat.iter().map(|chunk| chunk.tokens.len()).sum::<usize>()
            };
            assert_eq!(ends(world), 512, "nothing inside the run is wanted yet");
            world.note(&shares);
            world.note(&shares);
            assert!(ends(world) < 512, "a point inside the run is wanted now");
        },
    );
    assert!(served.given_up.is_empty(), "{:?}", served.given_up);
    assert_eq!(
        runs_of(&served.written[0]),
        [(1, 0, 512)],
        "{:?}",
        served.written
    );
}

/// A prompt of four chunks in one held call and a request told to wait for the point behind its second chunk, which arrives
/// after `segments` of the call's three; a call of another prompt ended before, so the price of a row is known. Answers what
/// was served, and whether the epoch moved before anything was published.
fn a_follower_after(segments: usize) -> (RunsBeside, bool) {
    let turn = |content: String| {
        ServingRequest::generation(credential(), MODEL, vec![PromptTurn::of("user", &content)])
    };
    let before = turn("Hallo ".repeat(50));
    let leader = turn("Witaj ".repeat(150));
    let follower = turn(format!("{}{}", "Witaj ".repeat(50), "Inny ".repeat(60)));
    let mut asked_again = false;
    let served = runs_beside(
        |steps| steps.sharing_at_own_end(),
        &[before],
        (512, WHOLE_RUNS),
        |world, _| {
            let calls = |world: &ConcurrentWorld| world.steps.borrow().prefill_calls.len();
            let offers = |world: &ConcurrentWorld| world.steps.borrow().cut_calls.len();
            let written = |world: &ConcurrentWorld| {
                let steps = world.steps.borrow();
                let mut chunks = steps.prefill_calls.iter().flatten();
                chunks.any(|(slot, _, _, last)| *slot == 1 && *last)
            };
            while !written(world) {
                world.advance().expect("the first prompt's calls");
            }
            let (ended, begun) = (calls(world), offers(world));
            world.seat(&leader).expect("the leader");
            while offers(world) < begun + segments {
                world.advance().expect("a segment of the leader's call");
            }
            assert_eq!(calls(world), ended, "the call still stands");
            let refused = world.seat(&follower).err();
            assert!(
                matches!(
                    refused,
                    Some(ServingRefusal::PrefixLeaderPrefilling { positions: 256 })
                ),
                "{refused:?}"
            );
            let epoch = world.runtime.prefix_leader_epoch();
            let published = super::share_words(world, "publish").len();
            while calls(world) == ended {
                world.advance().expect("the leader's call");
            }
            // (the serve loop asks a request put off for a leader again once the epoch moves)
            for _ in 0..8 {
                if world.runtime.prefix_leader_epoch() != epoch {
                    break;
                }
                world.advance().expect("the leader's chunks land");
            }
            asked_again = world.runtime.prefix_leader_epoch() != epoch
                && super::share_words(world, "publish").len() == published;
            if let Err(refused) = world.seat(&follower) {
                let steps = world.steps.borrow();
                let written = steps.prefill_calls.iter().skip(ended).collect::<Vec<_>>();
                panic!("behind {segments} segments: {refused:?}, written {written:?}");
            }
        },
    );
    (served, asked_again)
}

/// **A request told to wait for a point inside a held run gets it where that saves more than it costs**: a third of a call of
/// 512 rows is given up for 256 rows, once, the run ends at the point and the request writes 256 rows fewer. Behind two
/// thirds of the call the run is finished past the point, nothing is given up, and the request is asked again at once, though
/// nothing was published.
///
/// **Mutations caught.** A held call never cut anew: the first request writes its whole prompt. One cut wherever somebody
/// waits: the second call is given up. The point skipped without a word (`publication_skipped` for `publication_passed`): the
/// epoch stands still.
#[test]
fn a_request_told_to_wait_for_a_point_in_a_held_run_gets_it_where_it_pays() {
    let (early, _) = a_follower_after(1);
    let (late, asked_again) = a_follower_after(2);
    let of_leader = |served: &RunsBeside| {
        let calls = served.written.iter();
        let mut own = calls
            .flat_map(|call| runs_of(call))
            .filter(|run| run.0 == 2);
        own.next().expect("the leader's first run")
    };
    assert_eq!(of_leader(&early), (2, 0, 256), "{:?}", early.written);
    assert_eq!(early.given_up.len(), 1, "{:?}", early.given_up);
    assert_eq!(of_leader(&late), (2, 0, 512), "{:?}", late.written);
    assert!(late.given_up.is_empty(), "{:?}", late.given_up);
    assert!(asked_again, "the point was written past");
    assert_eq!(late.rows[3], early.rows[3] + 256);
}

/// **A held call whose seat has left, or whose run the card no longer holds, is packed afresh**: the other prompt's chunks
/// are written, each once, and a run is never longer than the card's room.
///
/// **Mutations caught.** A held call that does not ask for its requests: the call names a seat that is gone. One whose room
/// is asked for its first chunk alone: the whole run is written past the card.
#[test]
fn a_held_call_that_lost_a_seat_or_its_room_is_packed_afresh() {
    let whole = |world: &ConcurrentWorld| world.steps.borrow().held_cut.clone().expect("a call").0;
    let cancelled = runs_beside(
        |steps| steps,
        &[prompt_of(40), prompt_of(60)],
        (1_024, WHOLE_RUNS),
        |world, requests| {
            assert!(whole(world).iter().any(|chunk| chunk.slot.get() == 1));
            assert!(whole(world).iter().any(|chunk| chunk.slot.get() == 2));
            let gone = ServingRefusal::ExecutorRefused {
                subject: "a request",
                reason: "its client left".to_owned(),
            };
            let left = world.serving.abandon(requests[0], gone, &world.runtime);
            assert!(left.expect("abandoned"));
        },
    );
    assert_eq!(cancelled.given_up.len(), 1, "{:?}", cancelled.given_up);
    assert_eq!(cancelled.rows[1], 0, "the seat that left is not written");
    assert!(
        cancelled.offered.iter().flatten().all(|slot| *slot != 1),
        "no call offered names it either: {:?}",
        cancelled.offered
    );
    let second: Vec<_> = cancelled
        .written
        .iter()
        .flatten()
        .filter(|chunk| chunk.0 == 2)
        .collect();
    let mut end = 0;
    for (_, from, rows) in &second {
        assert_eq!(
            *from as usize, end,
            "its prompt is written once: {second:?}"
        );
        end += rows;
    }
    assert!(end > 360, "and whole: {second:?}");

    let short = runs_beside(
        |steps| steps,
        &[prompt_of(100)],
        (1_024, WHOLE_RUNS),
        |world, _| {
            assert!(whole(world).len() > 2, "a run of several chunks is held");
            let mut steps = world.steps.borrow_mut();
            steps.card_blocks = Some(steps.pool_used() + 300);
        },
    );
    assert_eq!(short.given_up.len(), 1, "{:?}", short.given_up);
    let first = runs_of(&short.written[0]);
    assert!(
        first[0].2 <= 300 && first[0].2 >= 128,
        "{:?}",
        short.written
    );
}

/// **A refused call's chunks give way to the decoders between them**: two prompts of five chunks of 50 ms lie in one call that the
/// backend refuses, so each chunk runs by itself, and no turn runs more of them than the gap of 250 ms holds.
///
/// **Mutation caught.** A refused call claimed whole (`alone` `None`): the decoder waits for all ten chunks.
#[test]
fn a_refused_calls_chunks_give_way_to_the_decoders() {
    let steps = ScriptedSteps::new(Vec::new())
        .holding(vec![vec![0; 600]; 3])
        .pausing_prefill(Duration::from_millis(50))
        .pausing_decode(Duration::from_millis(2))
        .on_virtual_time()
        .packing_prefill()
        .refusing_prefill_calls();
    let mut world = ConcurrentWorld::over(steps).expect("a three-seat world");
    world.serving.set_rules(&BackendRules {
        decode_gap: Some(Duration::from_millis(250)),
        prefill_call_rows: 2_048,
        packed_runs: Some(WHOLE_RUNS),
        packed_cut: Some(tenta_schedule::planner::PackedCut {
            runs: 4,
            least: 32,
            seats: 4,
            burst_lead: 0,
            led_whole: 0,
        }),
        ..BackendRules::UNBATCHED
    });
    world
        .seat(&generation().overriding(ConfigKey::MaxTokens, 32))
        .expect("the decoding request, seat 0");
    for _ in 0..4 {
        world.advance().expect("seat 0 steps");
    }
    for _ in 0..2 {
        world.seat(&prompt_of(100)).expect("a prompt");
    }
    let chunks = |world: &ConcurrentWorld| {
        let steps = world.steps.borrow();
        let own = |step: &&(u32, StepKind)| step.0 != 0 && step.1 == StepKind::Prefill;
        steps.order.iter().filter(own).count()
    };
    // (counted a turn: the round between two of them may hand out a first token, which asks the device for nothing)
    let mut turns = Vec::new();
    for _ in 0..100_000 {
        let before = chunks(&world);
        let turn = world.advance().expect("a turn");
        turns.push(chunks(&world) - before);
        if turn == Turn::Idle || world.serving.in_flight() == 0 {
            break;
        }
    }
    assert_eq!(turns.iter().sum::<usize>(), 10, "{turns:?}");
    let longest = turns.iter().max();
    assert!(
        longest.is_some_and(|most| (2..=5).contains(most)),
        "{turns:?}"
    );
}

/// **Rounds a little longer than their price starve no prompt** (ADR-0013 amendment of 2026-12-23 on a gap's one round): a
/// round of 78 ms beside a gap of 125 ms leaves a call just over its share, and 3 ms of the loop's own work between two
/// turns, which no round's price holds, leave it just under. So the call yields after a round; it goes after the next one,
/// and the prompt is written while the decoder still runs.
///
/// **Mutation caught.** Clearing the yield at a round that ran (`note_round_turn`): the call yields after every round, and
/// the prompt's first chunk waits for the decoder's end.
#[test]
fn a_call_that_yielded_goes_after_the_round() {
    let steps = ScriptedSteps::new(Vec::new())
        .holding(vec![vec![0; 600], vec![1, 0, 1, 0]])
        .pausing_prefill_per_token(Duration::from_micros(150))
        .pausing_decode(Duration::from_millis(78))
        .on_virtual_time()
        .packing_prefill()
        .cutting_passes(3)
        .cutting_packed_passes();
    let mut world = ConcurrentWorld::over(steps).expect("a two-seat world");
    world.serving.set_rules(&BackendRules {
        decode_gap: Some(Duration::from_millis(125)),
        prefill_call_rows: 512,
        packed_cut: Some(tenta_schedule::planner::PackedCut {
            runs: 4,
            least: 32,
            seats: 4,
            burst_lead: 0,
            led_whole: 0,
        }),
        ..BackendRules::UNBATCHED
    });
    world
        .seat(&generation().overriding(ConfigKey::MaxTokens, 32))
        .expect("the decoding request, seat 0");
    // the driver's figure of a round's cost settles
    for _ in 0..8 {
        world.advance().expect("seat 0 steps");
    }
    world.seat(&prompt_of(60)).expect("the prompt, seat 1");
    for _ in 0..100_000 {
        world.steps.borrow().spend(Duration::from_millis(3));
        if world.advance().expect("a turn") == Turn::Idle || world.serving.in_flight() == 0 {
            break;
        }
    }
    let steps = world.steps.borrow();
    let last =
        |slot: u32, kind: StepKind| steps.order.iter().rposition(|step| *step == (slot, kind));
    let (written, decoded) = (last(1, StepKind::Prefill), last(0, StepKind::Decode));
    assert!(written.is_some(), "the prompt was written");
    assert!(
        written < decoded,
        "the prompt waited for the decoder's end: {written:?} of {decoded:?}"
    );
}

/// **What prompts were offered between every two steps of a decoder** (its budgets in milliseconds and the time they ran),
/// where rounds take 90 ms beside a gap of 125 ms, so the gap leaves 35 ms and a prompt gets its share of 54. Two prompts
/// of 360 tokens, a chunk of 128 a call, the backend cutting every call into two segments of `segment` for a whole chunk:
/// the second one ends its pass inside a gap with the next call waiting. A slice holds `hold`, and `outlasts` is
/// the backend's [`BackendRules::share_outlasts_hold`]. The gaps between the first call and the last.
fn offers_a_gap(segment: Duration, hold: Duration, outlasts: bool) -> Vec<(Vec<u16>, Duration)> {
    let steps = ScriptedSteps::new(Vec::new())
        .holding(vec![vec![0; 600], vec![1, 0, 1, 0], vec![0, 1, 0, 1]])
        .pausing_prefill_per_token(segment * 2 / 128)
        .pausing_decode(Duration::from_millis(90))
        .on_virtual_time()
        .packing_prefill()
        .cutting_passes(2)
        .cutting_packed_passes()
        .counting_passes();
    let mut world = ConcurrentWorld::over(steps).expect("a three-seat world");
    world.serving.set_prefill_slice(hold);
    world.serving.set_rules(&BackendRules {
        decode_gap: Some(Duration::from_millis(125)),
        prefill_call_rows: 128,
        packed_cut: Some(tenta_schedule::planner::PackedCut {
            runs: 1,
            least: 32,
            seats: 4,
            burst_lead: 0,
            led_whole: 0,
        }),
        share_outlasts_hold: outlasts,
        ..BackendRules::UNBATCHED
    });
    world
        .seat(&generation().overriding(ConfigKey::MaxTokens, 32))
        .expect("the decoding request, seat 0");
    // the driver's figure of a round's cost settles
    for _ in 0..8 {
        world.advance().expect("seat 0 steps");
    }
    // each prompt answers one token, read off its own rows: a round of it alone runs no pass and steps no decoder
    for seat in 1..=2 {
        world
            .seat(&prompt_of(60).overriding(ConfigKey::MaxTokens, 1))
            .unwrap_or_else(|_| panic!("prompt {seat}"));
    }
    for _ in 0..100_000 {
        if world.advance().expect("a turn") == Turn::Idle || world.serving.in_flight() == 0 {
            break;
        }
    }
    let steps = world.steps.borrow();
    let rounds: Vec<Duration> = steps
        .order
        .iter()
        .zip(&steps.order_times)
        .filter(|(step, _)| **step == (0, StepKind::Decode))
        .map(|(_, at)| *at)
        .collect();
    let written = steps
        .order
        .iter()
        .filter(|(slot, kind)| *slot > 0 && *kind == StepKind::Prefill)
        .count();
    assert!(written >= 6, "both prompts were written: {written} chunks");
    let (first, last) = match steps.cut_offers.as_slice() {
        [first, .., last] => (first.1, last.2),
        offers => panic!("no call was cut: {offers:?}"),
    };
    assert!(
        rounds.last().is_some_and(|round| *round > last),
        "the decoder outlived the prompts"
    );
    rounds
        .windows(2)
        .filter(|pair| pair[1] > first && pair[0] < last)
        .map(|pair| {
            let own = steps
                .cut_offers
                .iter()
                .filter(|(_, began, _)| *began >= pair[0] && *began < pair[1]);
            (
                own.clone().map(|(budget, _, _)| *budget).collect(),
                own.map(|(_, began, ended)| *ended - *began).sum(),
            )
        })
        .collect()
}

/// **A gap holds one share of prompt time, whichever calls run it** (ADR-0013 amendment of 2026-12-24): a pass that ends
/// inside a gap leaves the call behind it the rest of the share, and where that is under the floor of 24 ms the decoders'
/// round goes first. What a gap leaves of its share, because a segment ends with a layer, the next one adds to its own, up
/// to the floor. **And a prompt moves in every gap**, however long the round is. Where the first prompt ends the decoder steps
/// ahead of its only token ([`ConcurrentServing::steps_before_first_tokens`](crate::concurrent::ConcurrentServing)), so no gap
/// runs over it.
///
/// **Mutation caught.** Offering the second call a share of its own (`written` left at zero) runs 80 ms of prompts in a gap
/// of 54; keeping what earlier gaps ran (no reset at a round, `note_round_turn`) offers less than a share behind a round;
/// owing nothing (`gap_owed` left at zero) writes 40 ms a gap where the share is 54.
#[test]
fn calls_of_one_gap_share_one_share_and_a_prompt_moves_in_every_gap() {
    // a prompt's last chunk is shorter, and so are its two segments: 17, 34 and 46 ms
    let whole: [(u64, &[&[u16]]); 3] = [
        (
            20,
            &[
                &[54],
                &[78, 58],
                &[78, 58],
                &[78, 60],
                &[78, 58],
                &[78, 58],
                &[78],
            ],
        ),
        (
            40,
            &[
                &[54],
                &[68, 28],
                &[54],
                &[68],
                &[78, 43],
                &[57],
                &[71],
                &[78, 38],
                &[57],
            ],
        ),
        (
            54,
            &[
                &[54],
                &[54],
                &[54],
                &[54],
                &[54],
                &[61],
                &[69],
                &[69],
                &[69],
                &[69],
                &[69],
                &[76],
            ],
        ),
    ];
    for (segment, budgets) in whole {
        let gaps = offers_a_gap(Duration::from_millis(segment), crate::HOLD, true);
        let offered: Vec<&[u16]> = gaps.iter().map(|(own, _)| own.as_slice()).collect();
        assert_eq!(offered, budgets, "segments of {segment} ms: {gaps:?}");
        let ran: Duration = gaps.iter().map(|(_, ran)| *ran).sum();
        let share = Duration::from_millis(54) * u32::try_from(gaps.len()).expect("a few gaps");
        assert!(
            ran <= share,
            "segments of {segment} ms ran {ran:?} of {share:?}"
        );
    }
}

/// **A prompt's segment is a share of the plain round behind it, not of the checks before it** (2026-12-27). Two drafting
/// clients check every round, 140 ms each; a plain round is 60, the gap 125 and the share 85 %. Then a prompt arrives, beside
/// which nobody drafts. A segment is what the gap leaves of a plain round, 65 ms, or its share, 51, with at most 24 owed.
///
/// **Mutation (run).** Take the share of the rounds before (`cost_beside_a_prompt` answering `round_cost`): the first
/// segments run 119 and 102 ms, so a client waits 179 ms for its next word.
#[test]
fn a_segment_behind_checks_is_a_share_of_the_plain_round_to_come() {
    use super::speculation_policy::{script, speculating_world};
    let steps = ScriptedSteps::new(Vec::new())
        .holding(vec![script(0, 200), script(1, 200), script(2, 60)])
        .not_rewinding()
        .verifying()
        .drafting_per_seat(vec![99; 3])
        .pricing_rows(0.015)
        .pricing_rounds(0.2)
        .paying_a_pass_a_token()
        .pausing_prefill_per_token(Duration::from_millis(2))
        .pausing_decode(Duration::from_millis(60))
        .pausing_verify(Duration::from_millis(140))
        .on_virtual_time()
        .packing_prefill()
        .cutting_by_budget()
        .counting_passes();
    let mut world = speculating_world(steps, 3, 120, true);
    world.serving.set_rules(&BackendRules {
        decode_gap: Some(Duration::from_millis(125)),
        prefill_call_rows: 128,
        cut_share_percent: 85,
        draft_pass_a_token: true,
        packed_cut: Some(tenta_schedule::planner::PackedCut {
            runs: 1,
            least: 32,
            seats: 4,
            burst_lead: 0,
            led_whole: 0,
        }),
        share_outlasts_hold: true,
        ..BackendRules::UNBATCHED
    });
    for _ in 0..2 {
        world
            .seat(&generation().overriding(ConfigKey::MaxTokens, 120))
            .expect("a decoding request");
    }
    let checks = |world: &ConcurrentWorld| {
        let steps = world.steps.borrow();
        let drafts = |pass: &&Vec<(u32, u64, Vec<u32>)>| pass.iter().any(|run| run.2.len() > 1);
        steps.verify_passes.iter().filter(drafts).count()
    };
    for _ in 0..1_000 {
        if checks(&world) >= 6 {
            break;
        }
        world.advance().expect("the decoders step");
    }
    assert!(checks(&world) >= 6, "the decoders draft");
    let before = world.steps.borrow().cut_offers.len();
    world.seat(&prompt_of(60)).expect("the prompt, seat 2");
    for _ in 0..100_000 {
        if world.advance().expect("a turn") == Turn::Idle || world.serving.in_flight() == 0 {
            break;
        }
    }
    let steps = world.steps.borrow();
    let segments: Vec<Duration> = steps.cut_offers[before..]
        .iter()
        .map(|(_, began, ended)| *ended - *began)
        .collect();
    assert!(segments.len() > 3, "the prompt was cut: {segments:?}");
    assert!(
        segments.iter().all(|ran| *ran <= Duration::from_millis(75)),
        "{segments:?} of {:?}",
        &steps.cut_offers[before..]
    );
}

/// **A late short prompt goes ahead of a long one after a slice's hold, wherever the long one's passes end** (TF-P02-142):
/// rounds take 48 ms beside a gap of 125 and every pass of the long prompt ends 20 ms behind a round, so none ends with the
/// gap's share. The slice holds 60 ms, a pass and a half; the short prompt arrives behind the first.
///
/// **Mutation caught.** Going on with the carried prompt where the share outlasts the hold (`Carry(head)`, no slice opened
/// anew) writes the long prompt to its end first.
#[test]
fn a_late_short_prompt_waits_a_hold_and_not_for_a_long_ones_end() {
    let steps = ScriptedSteps::new(Vec::new())
        .holding(vec![vec![0; 600], vec![1, 0, 1, 0], vec![0, 1, 0, 1]])
        .pausing_prefill_per_token(Duration::from_millis(40) / 128)
        .pausing_decode(Duration::from_millis(48))
        .on_virtual_time()
        .packing_prefill()
        .cutting_passes(2)
        .cutting_packed_passes()
        .counting_passes();
    let mut world = ConcurrentWorld::over(steps).expect("a three-seat world");
    world.serving.set_prefill_slice(Duration::from_millis(60));
    world.serving.set_rules(&BackendRules {
        decode_gap: Some(Duration::from_millis(125)),
        prefill_call_rows: 128,
        packed_cut: Some(tenta_schedule::planner::PackedCut {
            runs: 1,
            least: 32,
            seats: 4,
            burst_lead: 0,
            led_whole: 0,
        }),
        share_outlasts_hold: true,
        ..BackendRules::UNBATCHED
    });
    world
        .seat(&generation().overriding(ConfigKey::MaxTokens, 32))
        .expect("the decoding request, seat 0");
    for _ in 0..8 {
        world.advance().expect("seat 0 steps");
    }
    let chunks = |world: &ConcurrentWorld, seat: u32| {
        let steps = world.steps.borrow();
        let written = |step: &&(u32, StepKind)| **step == (seat, StepKind::Prefill);
        steps.order.iter().filter(written).count()
    };
    world
        .seat(&prompt_of(95).overriding(ConfigKey::MaxTokens, 1))
        .expect("the long prompt, seat 1");
    for _ in 0..100 {
        if chunks(&world, 1) > 0 {
            break;
        }
        world.advance().expect("a turn");
    }
    assert_eq!(chunks(&world, 1), 1, "the long prompt's first chunk");
    world
        .seat(&prompt_of(10).overriding(ConfigKey::MaxTokens, 1))
        .expect("the late prompt, seat 2");
    for _ in 0..100_000 {
        if world.advance().expect("a turn") == Turn::Idle || world.serving.in_flight() == 0 {
            break;
        }
    }
    let steps = world.steps.borrow();
    let before = steps
        .order
        .iter()
        .take_while(|step| **step != (2, StepKind::Prefill))
        .filter(|step| **step == (1, StepKind::Prefill))
        .count();
    assert_eq!(
        before, 2,
        "chunks of the long prompt ahead of the late one: {:?}",
        steps.order
    );
}

/// **A round that was over when it was asked for leaves the prompts no more of the gap** (TF-P02-142): rounds take 48 ms
/// beside a gap of 125, so every call behind a round is offered 77. One round in the middle ran behind the call before it and
/// takes 2 ms. Its text came with the offer, so the call behind it is offered 77 as well, and the round's price stands. So it
/// is where the round takes 20 ms, the pass of a seat that had just joined.
///
/// **Mutation caught.** Measuring the gap from the offer whatever the round took (`over_before` left out) offers the call
/// 123 ms, and the decoder's next text comes 171 ms behind its last; taking the 2 ms for a price leaves less than 48. Leaving
/// `sooner_than_a_plain_round` out offers 105 behind the round of 20 ms.
#[test]
fn a_round_that_was_over_when_asked_for_leaves_the_prompts_no_more_of_the_gap() {
    for took in [2, 20] {
        a_round_in_the_middle_takes(Duration::from_millis(took));
    }
}

fn a_round_in_the_middle_takes(took: Duration) {
    let round = Duration::from_millis(48);
    let steps = ScriptedSteps::new(Vec::new())
        .holding(vec![vec![0; 600], vec![1, 0, 1, 0]])
        .pausing_prefill_per_token(Duration::from_millis(1))
        .pausing_decode(round)
        .on_virtual_time()
        .packing_prefill()
        .cutting_passes(2)
        .cutting_packed_passes()
        .counting_passes();
    let mut world = ConcurrentWorld::over(steps).expect("a two-seat world");
    world.serving.set_rules(&BackendRules {
        decode_gap: Some(Duration::from_millis(125)),
        prefill_call_rows: 128,
        packed_cut: Some(tenta_schedule::planner::PackedCut {
            runs: 1,
            least: 1,
            seats: 1,
            burst_lead: 0,
            led_whole: 0,
        }),
        ..BackendRules::UNBATCHED
    });
    world
        .seat(&generation().overriding(ConfigKey::MaxTokens, 32))
        .expect("the decoding request, seat 0");
    for _ in 0..8 {
        world.advance().expect("seat 0 steps");
    }
    world.seat(&prompt_of(100)).expect("the prompt, seat 1");
    let (mut early, mut offers) = (None, 0);
    for _ in 0..100_000 {
        // the round behind the third offer is over when it is asked for
        let decoded = {
            let steps = world.steps.borrow();
            offers = steps.cut_offers.len();
            steps
                .order
                .iter()
                .filter(|step| **step == (0, StepKind::Decode))
                .count()
        };
        if offers == 3 && early.is_none() {
            early = Some(decoded);
        }
        let is_over = early == Some(decoded);
        world.steps.borrow_mut().decode_pause = if is_over { took } else { round };
        if world.advance().expect("a turn") == Turn::Idle || offers >= 8 {
            break;
        }
    }
    let steps = world.steps.borrow();
    let budgets: Vec<u16> = steps
        .cut_offers
        .iter()
        .map(|(budget, _, _)| *budget)
        .collect();
    assert!(early.is_some() && offers >= 8, "{budgets:?}");
    assert!(
        budgets.iter().skip(1).all(|budget| *budget <= 77),
        "{took:?}: {budgets:?}"
    );
    assert_eq!(world.serving.decode_gap_counts().2, Some(round));
}

/// **The driver may come late to two rounds in a row, and the prompts behind them still get what the gap leaves**
/// (TF-P02-142): rounds take 48 ms and are queued ahead, the driver has 38 ms of other work before each of two, so it waits
/// 10 ms for either. The call behind them is offered what it is offered behind two plain rounds. Two rounds of 10 ms with no
/// other work before them are a price that fell, and the call gets more.
///
/// **Mutation caught.** Taking every second such round for a price that fell (`price_fell` without the time since the round
/// before) offers the call 38 ms more, and the decoder waits past the gap; never taking one for it leaves the third case as
/// the first. Without the backend's row ([`BackendRules::late_rounds_keep_price`]) the late driver's two rounds are such a
/// price too: the last case.
#[test]
fn a_driver_late_to_two_rounds_leaves_the_prompts_no_more_of_the_gap() {
    let ms = Duration::from_millis;
    let cases = [
        (0, 48, true),
        (38, 10, true),
        (0, 10, true),
        (38, 10, false),
    ];
    let [plain, late, fell, unruled] = cases.map(|(work, took, late_rounds_keep_price)| {
        let (work, took) = (ms(work), ms(took));
        let steps = ScriptedSteps::new(Vec::new())
            .holding(vec![vec![0; 600], vec![1, 0, 1, 0]])
            .pausing_prefill_per_token(ms(1))
            .pausing_decode(ms(48))
            .on_virtual_time()
            .packing_prefill()
            .cutting_by_budget()
            .counting_passes();
        let mut world = ConcurrentWorld::over(steps).expect("a two-seat world");
        world.serving.set_rules(&BackendRules {
            decode_gap: Some(ms(125)),
            prefill_call_rows: 128,
            packed_cut: Some(tenta_schedule::planner::PackedCut {
                runs: 1,
                least: 1,
                seats: 1,
                burst_lead: 0,
                led_whole: 0,
            }),
            late_rounds_keep_price,
            ..BackendRules::UNBATCHED
        });
        world
            .seat(&generation().overriding(ConfigKey::MaxTokens, 32))
            .expect("the decoding request, seat 0");
        for _ in 0..8 {
            world.advance().expect("seat 0 steps");
        }
        for _ in 0..2 {
            world.steps.borrow_mut().decode_pause = took;
            world.steps.borrow().spend(work);
            world.advance().expect("seat 0 steps");
        }
        world.steps.borrow_mut().decode_pause = ms(48);
        world.seat(&prompt_of(100)).expect("the prompt, seat 1");
        for _ in 0..100 {
            if !world.steps.borrow().cut_offers.is_empty() {
                break;
            }
            world.advance().expect("a turn");
        }
        let steps = world.steps.borrow();
        steps.cut_offers.first().expect("an offer").0
    });
    assert_eq!(late, plain);
    assert!(fell > plain, "{fell} behind rounds of 10 ms, {plain} of 48");
    assert!(
        unruled > plain,
        "{unruled} without the row, {plain} with it"
    );
}

/// **A slice beside decoders lasts as long as the gap's share, however short its hold**: a pass that spent the hold leaves
/// the rest of the share to the next call, and so does the last pass of a prompt.
///
/// **Mutation caught.** Reading the hold first (`after_call`) ends the slice with every pass, and a gap of 54 ms holds one
/// segment of 20.
#[test]
fn a_spent_hold_leaves_the_rest_of_the_share_to_the_next_call() {
    for segment in [20, 40, 54] {
        let [long, short] = [crate::HOLD, Duration::from_millis(1)]
            .map(|hold| offers_a_gap(Duration::from_millis(segment), hold, true));
        assert_eq!(long, short, "segments of {segment} ms");
    }
}

/// **Where the backend's share does not outlast the hold, a spent hold ends the slice** ([`BackendRules::share_outlasts_hold`],
/// the Apple GPU): a gap holds one call, whatever is left of its share. Where the first prompt ends the decoder steps ahead of
/// its only token, so the call behind it has a round before it too. A hold that lasts changes nothing.
///
/// **Mutation caught.** Going on without asking the rule offers a second call of 58 ms in the second gap.
#[test]
fn a_spent_hold_ends_the_slice_where_the_share_does_not_outlast_it() {
    let segment = Duration::from_millis(20);
    let spent = offers_a_gap(segment, Duration::from_millis(1), false);
    assert!(spent.iter().all(|(own, _)| own.len() == 1), "{spent:?}");
    let lasting = |outlasts| offers_a_gap(segment, crate::HOLD, outlasts);
    assert_eq!(lasting(false), lasting(true));
}

/// **A held packed cut is re-issued exactly, and nothing joins it** (ABI 82): a shorter prompt seated while the first
/// packed call's cut is held (the host's order names it first) waits for the held call's last segment; every segment of
/// a cut call is the same chunks in the same order, so the backend never gives a held cut up, and the late prompt is
/// written once the held call is.
///
/// **Mutation caught.** Choosing the call afresh while a cut is held (no `held_call`) puts the late prompt's chunk at the
/// head of the next call: the backend gives the held cut up and this fails.
#[test]
fn a_held_packed_cut_is_reissued_whole_and_nothing_joins_it() {
    let run = packed_cut_beside(true, true, 100);
    assert!(run.cuts > 0, "the packed calls were cut");
    assert_eq!(
        run.given_up, 0,
        "no held cut was given up: {:?}",
        run.segments
    );
    let first = run.segments.first().expect("a cut call").clone();
    assert_eq!(
        first.len(),
        2,
        "the first cut call is both prompts': {first:?}"
    );
    let held: Vec<&Vec<(u32, u64)>> = run
        .segments
        .iter()
        .take_while(|call| **call == first)
        .collect();
    assert_eq!(
        held.len(),
        3,
        "the first call ran its three segments alone: {:?}",
        run.segments
    );
    let late_slot = run
        .written
        .iter()
        .flatten()
        .map(|chunk| chunk.0)
        .find(|slot| !first.iter().any(|(held, _)| held == slot))
        .expect("the late prompt was written");
    let late_at = run
        .written
        .iter()
        .position(|call| call.iter().any(|chunk| chunk.0 == late_slot))
        .expect("the late prompt's first call");
    assert!(
        late_at > 0,
        "the late prompt waited for the held call: {:?}",
        run.written
    );
}
