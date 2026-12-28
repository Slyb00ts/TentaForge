// =============================================================================
// File: tests/prompt_chunk_runs.rs
// Description: ABI 72's prompt chunk run at the host: a lone prompt crosses as one word of its
//              pinned chunks, its chunks and answer those of one chunk a word; a prompt beside a
//              decoding seat stays one chunk a word; a stopped run's rest runs one chunk a word; a lone
//              prompt's slice ends after a run rather than run one chunk alone.
// Example: cargo test -p tenta-serving prompt_chunk_runs
// =============================================================================

//! The scripted executor records every run it was handed ([`super::ScriptedSteps::chunk_run_calls`]) and every chunk
//! it wrote ([`super::ScriptedSteps::prefilled`], [`super::ScriptedSteps::wrote`]); these tests read that record.

use super::{ConcurrentWorld, ScriptedSteps, credential};
use crate::concurrent::Turn;
use crate::error::ServingRefusal;
use crate::fixture::MODEL;
use crate::ports::PromptTurn;
use crate::request::ServingRequest;
use std::time::Duration;

/// A prompt of `words` repetitions: the fixture encodes a byte a token and cuts chunks of 128.
fn prompt_of(words: usize) -> ServingRequest {
    let content = "Hello ".repeat(words);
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

/// What one served world wrote: the runs it was handed, every chunk written (first position, tokens, decides), every
/// position written with its token, and each request's committed tokens in request order.
struct Served {
    /// The positions each published handle stands at.
    published: Vec<usize>,
    runs: Vec<Vec<(u32, u64, usize, bool)>>,
    prefilled: Vec<(u64, usize, bool)>,
    wrote: Vec<(u32, u64, u32)>,
    answers: Vec<Vec<u32>>,
}

/// Serves `prompts`, seated in order, over a packing executor, with the run rule `chunk_run` and the executor's runs
/// `runs` (`None`: it runs none; `Some(stop)`: it stops a run at chunk `stop`, if any).
fn serve(prompts: &[usize], chunk_run: bool, runs: Option<Option<usize>>) -> Served {
    serve_with(prompts, chunk_run, runs, (0, 0))
}

/// Where the handles of the scripted executor stand.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Handles {
    /// Nowhere in particular: a tree of blocks, if any.
    Anywhere,
    /// Only at their own end (ABI 73, a ring's).
    OwnEnd,
    /// Where a recurrence that folds its rows one by one keeps one snapshot inside the prompt's last passes.
    KeptInAPass,
}

/// [`serve`] over an executor whose handles stand as `handles` says.
fn serve_publishing(prompts: &[usize], chunk_run: bool, handles: Handles) -> Served {
    serve_over(prompts, chunk_run, Some(None), (0, 0), handles)
}

/// [`serve`] with `queued` requests told queued before every turn, and an executor whose run answers count `overcount`
/// chunks past what it held.
fn serve_with(
    prompts: &[usize],
    chunk_run: bool,
    runs: Option<Option<usize>>,
    counts: (usize, usize),
) -> Served {
    serve_over(prompts, chunk_run, runs, counts, Handles::Anywhere)
}

/// [`serve_with`] over an executor whose handles stand as `handles` says.
fn serve_over(
    prompts: &[usize],
    chunk_run: bool,
    runs: Option<Option<usize>>,
    (queued, overcount): (usize, usize),
    handles: Handles,
) -> Served {
    // two seats at least: the world declares two
    let scripts: Vec<Vec<u32>> = (0..prompts.len().max(2))
        .map(|seat| (0..6).map(|step| ((seat + step) % 2) as u32).collect())
        .collect();
    let mut steps = ScriptedSteps::new(Vec::new())
        .holding(scripts)
        .packing_prefill();
    if let Some(stop) = runs {
        steps = steps.running_chunks(stop);
    }
    steps.chunk_run_overcount = overcount;
    steps = match handles {
        Handles::Anywhere => steps,
        Handles::OwnEnd => steps.sharing_at_own_end(),
        Handles::KeptInAPass => { steps.not_rewinding().snapshotting(8) }
            .on_snapshot_grid(32)
            .folding_row_by_row(),
    };
    let mut world = ConcurrentWorld::over(steps).expect("a world");
    world.serving.set_prefill_slice(Duration::from_secs(3600));
    world.serving.set_rules(&crate::concurrent::BackendRules {
        chunk_run,
        ..crate::concurrent::BackendRules::UNBATCHED
    });
    for (seat, words) in prompts.iter().enumerate() {
        world
            .seat(&prompt_of(*words))
            .unwrap_or_else(|_| panic!("seat {seat}"));
    }
    world.serving.note_queued(queued);
    drain(&mut world);
    let mut answers = world.serving.take_answers();
    answers.sort_by_key(|answer| answer.request().get());
    let published = super::share_words(&world, "publish")
        .iter()
        .map(|(_, _, at)| *at)
        .collect();
    let steps = world.steps.borrow();
    Served {
        published,
        runs: steps.chunk_run_calls.clone(),
        prefilled: steps.prefilled.clone(),
        wrote: steps.wrote.clone(),
        answers: answers
            .iter()
            .map(|answer| answer.committed_tokens().to_vec())
            .collect(),
    }
}

/// **A lone prompt crosses as one word of its pinned chunks, and writes what one chunk a word writes** (ABI 72): a
/// 720-token prompt cut at 128 is one run of its six chunks, the last deciding; every chunk, every position written
/// and the answer are those of the road that runs one chunk a word.
///
/// **Mutation.** `chunk_run_of` answering one chunk, or the executor's take of a held chunk out of position order:
/// this fails.
#[test]
fn a_lone_prompt_is_one_run_and_writes_what_one_chunk_a_word_writes() {
    let one_a_word = serve(&[120], false, Some(None));
    let run = serve(&[120], true, Some(None));
    assert!(one_a_word.runs.is_empty(), "no run without the rule");
    assert_eq!(run.runs.len(), 1, "one run: {:?}", run.runs);
    let chunks = &run.runs[0];
    assert_eq!(chunks.len(), 6, "{chunks:?}");
    assert!(chunks.iter().rev().skip(1).all(|chunk| !chunk.3));
    assert!(chunks.last().is_some_and(|chunk| chunk.3));
    // contiguous, from zero, to the prompt's end
    let mut at = 0_u64;
    for (slot, first, tokens, _) in chunks {
        assert_eq!((*slot, *first), (0, at));
        at += *tokens as u64;
    }
    assert_eq!(run.prefilled, one_a_word.prefilled);
    assert_eq!(run.wrote, one_a_word.wrote);
    assert_eq!(run.answers, one_a_word.answers);
}

/// What a long prompt left that runs in four segments ([`a_run_in_segments`]).
struct Segments {
    /// The first position and the chunks of each run that ended.
    ended: Vec<(u64, usize)>,
    /// The prompt calls before each segment, and its budget.
    offers: Vec<(usize, u16)>,
    runs: usize,
    /// The seats of each prompt call.
    calls: Vec<Vec<u32>>,
    /// How often the long prompt's seat was given back whole: at its seating, and at its end if it left.
    given_back: usize,
    answers: Vec<Vec<u32>>,
}

/// Serves a prompt of six chunks whose run stops between `segments` segments, and seats one of `late` words behind each of
/// its first turns. With `leaves` the long prompt's request is cancelled once the first of them is seated.
fn a_run_in_segments(segments: usize, late: &[usize], leaves: bool) -> Segments {
    runs_in_segments(segments, 2_048, late, leaves)
}

/// [`a_run_in_segments`] with runs of at most `word` tokens.
fn runs_in_segments(segments: usize, word: usize, late: &[usize], leaves: bool) -> Segments {
    let rules = crate::concurrent::BackendRules {
        chunk_run: true,
        run_word: word,
        run_segment: Some(Duration::from_millis(250)),
        ..crate::concurrent::BackendRules::UNBATCHED
    };
    runs_under(&rules, segments, late, leaves)
}

/// [`a_run_in_segments`] under `rules`, over an executor that stops a run wherever it is given a budget.
fn runs_under(
    rules: &crate::concurrent::BackendRules,
    segments: usize,
    late: &[usize],
    leaves: bool,
) -> Segments {
    // a late prompt's answer ends with its first token: beside a seat that writes, no run starts
    let scripts: Vec<Vec<u32>> = std::iter::once(vec![0, 1, 0, 1, super::SCRIPT_END_OF_SEQUENCE])
        .chain((0..late.len().max(1)).map(|_| vec![super::SCRIPT_END_OF_SEQUENCE]))
        .collect();
    let steps = ScriptedSteps::new(Vec::new())
        .holding(scripts)
        .packing_prefill()
        .stopping_runs(segments);
    let clients = u32::try_from(late.len() + 1).expect("a few");
    let mut world = ConcurrentWorld::wide(steps, false, clients).expect("a world");
    world.serving.set_prefill_slice(Duration::from_secs(3600));
    world.serving.set_rules(rules);
    let long = world.seat(&prompt_of(120)).expect("the long prompt");
    for words in late {
        world.advance().expect("a turn");
        world.seat(&prompt_of(*words)).expect("a late prompt");
        if leaves {
            let gone = ServingRefusal::ExecutorRefused {
                subject: "a client",
                reason: "left".to_owned(),
            };
            let left = world.serving.abandon(long, gone, &world.runtime);
            assert!(matches!(left, Ok(true)), "{left:?}");
        }
    }
    drain(&mut world);
    let mut answers = world.serving.take_answers();
    answers.sort_by_key(|answer| answer.request().get());
    let steps = world.steps.borrow();
    let seats = |call: &Vec<(u32, u64, usize, bool)>| call.iter().map(|chunk| chunk.0).collect();
    let ended = |run: &Vec<(u32, u64, usize, bool)>| (run[0].1, run.len());
    Segments {
        ended: steps.chunk_run_calls.iter().map(ended).collect(),
        offers: steps.run_offers.clone(),
        runs: steps.chunk_run_calls.len(),
        calls: steps.prefill_calls.iter().map(seats).collect(),
        given_back: (steps.truncations.iter())
            .filter(|cut| **cut == (0, 0))
            .count(),
        answers: answers
            .iter()
            .map(|answer| answer.committed_tokens().to_vec())
            .collect(),
    }
}

/// **A prompt that arrives behind a run goes ahead of it between two of its segments** (ABI 93): one call of the late
/// prompt, a segment of the run, the next late prompt's call. The run is one run to its end, its seat rides no other call,
/// and every answer is that of the road with whole runs.
///
/// **Mutation.** The held run's seat left in the packed calls, the run given no segment behind a prompt that went ahead,
/// or a late prompt left behind the run: this fails.
#[test]
fn a_late_prompt_goes_ahead_of_a_run_between_two_of_its_segments() {
    let whole = a_run_in_segments(1, &[], false);
    assert_eq!((whole.offers.as_slice(), whole.runs), (&[(0, 250)][..], 1));

    let alone = a_run_in_segments(4, &[], false);
    assert_eq!(alone.offers, [(0, 250); 4]);
    assert_eq!((alone.runs, alone.answers), (1, whole.answers.clone()));

    let late = a_run_in_segments(4, &[10, 10], false);
    let before: Vec<usize> = late.offers.iter().map(|(calls, _)| *calls).collect();
    assert_eq!(before, [0, 1, 2, 2]);
    assert_eq!((late.runs, &late.calls), (1, &vec![vec![1], vec![2]]));
    assert_eq!(late.answers.len(), 3);
    assert_eq!(late.answers[0], whole.answers[0]);
}

/// **A long prompt goes from run to run beside prompts that wait** (ABI 93): one arrives behind every segment, and none
/// ever waits for a chunk of the long prompt that nothing stops.
///
/// **Mutation.** A run kept from starting beside another seat: a chunk of the long prompt goes as a call of its own, and
/// this fails.
#[test]
fn a_run_follows_a_run_beside_prompts_that_wait() {
    let whole = a_run_in_segments(1, &[], false);
    let late = runs_in_segments(2, 384, &[10, 10, 10], false);
    assert_eq!(late.ended, [(0, 3), (384, 3)]);
    assert!(late.calls.iter().flatten().all(|seat| *seat != 0));
    assert_eq!(late.answers[0], whole.answers[0]);
    // six chunks in runs of five: four and two, and none alone
    let two = runs_in_segments(2, 640, &[10], false);
    assert_eq!(two.ended, [(0, 4), (512, 2)]);
}

/// **Prompts that go ahead of a run pass nobody over** (ABI 93): the run had a segment behind each of them, so the guard
/// against starvation never puts it first, and every one of them waits for one segment.
///
/// **Mutation.** The count of the run's seat kept over its segments: the fourth late prompt waits for the whole run, and
/// this fails.
#[test]
fn a_run_with_a_segment_behind_each_late_prompt_is_not_starved() {
    let late = a_run_in_segments(12, &[10; 9], false);
    let before: Vec<usize> = late.offers.iter().map(|(calls, _)| *calls).collect();
    assert_eq!(before, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9]);
}

/// **A long prompt ends in bounded time whatever arrives** (ABI 93): a prompt arrives behind every turn, and each of the
/// long prompt's segments still waits for one call of them, each of its runs for as many as the guard against starvation
/// lets pass. The stream outlasts the prompt.
///
/// **Mutation.** The run given no segment behind a prompt that went ahead: the prompt waits for the end of the stream, and
/// this fails.
#[test]
fn a_long_prompt_ends_in_bounded_time_whatever_arrives() {
    let whole = a_run_in_segments(1, &[], false);
    for words in [1, 10] {
        let late = runs_in_segments(4, 384, &[words; 31], false);
        assert_eq!(late.ended, [(0, 3), (384, 3)], "{words}");
        let ahead = late.offers.last().expect("a segment").0;
        let most = late.offers.len() + late.runs * crate::concurrent::PREFILL_STARVATION_SLICES;
        assert!(ahead <= most, "{words}: {ahead} calls, {:?}", late.offers);
        assert!(ahead < 31, "{words}: the stream ended first");
        assert_eq!(late.answers[0], whole.answers[0], "{words}");
    }
}

/// **A backend that stops no run is served as it was** ([`BackendRules::run_segment`](crate::concurrent::BackendRules)
/// `None`: AMD, the Apple GPU, two cards, and every NVIDIA card but the GB10): no run is given a budget, a lone prompt's is
/// written whole, a late prompt's call comes behind it, and beside another seat no run starts at all.
///
/// **Mutation.** A run let start beside another seat under every rule, or a budget handed to one: this fails.
#[test]
fn a_backend_that_stops_no_run_is_served_as_it_was() {
    let rules = crate::concurrent::BackendRules {
        chunk_run: true,
        run_word: 2_048,
        ..crate::concurrent::BackendRules::UNBATCHED
    };
    assert_eq!(rules.run_segment, None);
    let one_run = runs_under(&rules, 4, &[10, 10], false);
    assert!(one_run.offers.is_empty(), "{:?}", one_run.offers);
    assert_eq!(one_run.ended, [(0, 6)]);
    assert_eq!(one_run.calls, [vec![1], vec![2]]);
    let narrow = crate::concurrent::BackendRules {
        run_word: 384,
        ..rules
    };
    let two_runs = runs_under(&narrow, 4, &[10; 9], false);
    assert!(two_runs.offers.is_empty(), "{:?}", two_runs.offers);
    assert_eq!(two_runs.ended[0], (0, 3));
}

/// **A prompt with more left than the run's waits for it** (ABI 93), as the order of the prompts has it: the run's segments
/// go on without a call between them.
///
/// **Mutation.** Every prompt let ahead of the run: the longer one's first chunk goes between two segments, and this fails.
#[test]
fn a_longer_prompt_waits_for_the_run_that_stands() {
    let late = a_run_in_segments(4, &[300], false);
    assert_eq!(late.offers[..4], [(0, 250); 4]);
    assert_eq!(late.ended[0], (0, 6));
}

/// **A run that stands keeps its chunks though a prompt that arrives meanwhile wants a snapshot inside it** (ABI 93): it goes
/// on to its end in its four segments, and the point inside is written past.
///
/// **Mutation caught.** The run made anew from the prompt's next chunks between two segments: it ends at the wanted point, is
/// no longer the run the backend holds, and what was done is lost.
#[test]
fn a_snapshot_wanted_inside_a_run_that_stands_does_not_cut_it() {
    let turn = |content: String| {
        ServingRequest::generation(credential(), MODEL, vec![PromptTurn::of("user", &content)])
    };
    let shares = turn(format!("{}{}", "Witaj ".repeat(50), "Inny ".repeat(60)));
    let steps = ScriptedSteps::new(Vec::new())
        .holding(vec![vec![super::SCRIPT_END_OF_SEQUENCE]; 2])
        .packing_prefill()
        .stopping_runs(4)
        .sharing_at_own_end();
    let mut world = ConcurrentWorld::over(steps).expect("a world");
    world.serving.set_rules(&crate::concurrent::BackendRules {
        chunk_run: true,
        run_word: 512,
        run_segment: Some(Duration::from_millis(250)),
        ..crate::concurrent::BackendRules::UNBATCHED
    });
    world
        .seat(&turn("Witaj ".repeat(100)))
        .expect("the long prompt");
    world.advance().expect("the run's first segment");
    let rows = |world: &ConcurrentWorld| {
        // (the prompt has five chunks, and a run leaves no lone one behind it)
        let run = world.serving.prompt_run_for_test(3);
        run.iter().map(|chunk| chunk.tokens.len()).sum::<usize>()
    };
    let whole = rows(&world);
    world.note(&shares);
    world.note(&shares);
    assert!(rows(&world) < whole, "a point inside the run is wanted now");
    drain(&mut world);
    let steps = world.steps.borrow();
    let first = &steps.chunk_run_calls[0];
    let wrote = first.iter().map(|chunk| chunk.2).sum::<usize>();
    assert_eq!(
        (first[0].1, wrote),
        (0, whole),
        "{:?}",
        steps.chunk_run_calls
    );
    let segments = steps.run_offers.iter().filter(|offer| offer.0 == 0).count();
    assert_eq!(
        segments % 4,
        0,
        "no segment was lost: {:?}",
        steps.run_offers
    );
}

/// **A run that stands ends at the point a request was told to wait for inside it** (ABI 93): the run begins anew, ends there,
/// and the request writes only what it does not share.
///
/// **Mutation caught.** The run kept as it was offered whoever waits: it is written past the point.
#[test]
fn a_run_that_stands_ends_where_a_request_waits_for_it() {
    let turn = |content: String| {
        ServingRequest::generation(credential(), MODEL, vec![PromptTurn::of("user", &content)])
    };
    let follower = turn(format!("{}{}", "Witaj ".repeat(50), "Inny ".repeat(60)));
    let steps = ScriptedSteps::new(Vec::new())
        .holding(vec![vec![super::SCRIPT_END_OF_SEQUENCE]; 2])
        .packing_prefill()
        .stopping_runs(4)
        .sharing_at_own_end();
    let mut world = ConcurrentWorld::over(steps).expect("a world");
    world.serving.set_rules(&crate::concurrent::BackendRules {
        chunk_run: true,
        run_word: 512,
        run_segment: Some(Duration::from_millis(250)),
        ..crate::concurrent::BackendRules::UNBATCHED
    });
    world
        .seat(&turn("Witaj ".repeat(100)))
        .expect("the long prompt");
    world.advance().expect("the run's first segment");
    let refused = world.seat(&follower).err();
    assert!(
        matches!(
            refused,
            Some(ServingRefusal::PrefixLeaderPrefilling { positions: 256 })
        ),
        "{refused:?}"
    );
    while world.seat(&follower).is_err() {
        world.advance().expect("the long prompt goes on");
    }
    drain(&mut world);
    let steps = world.steps.borrow();
    let first = &steps.chunk_run_calls[0];
    let wrote = first.iter().map(|chunk| chunk.2).sum::<usize>();
    assert_eq!((first[0].1, wrote), (0, 256), "{:?}", steps.chunk_run_calls);
    let from = steps.wrote.iter().find(|wrote| wrote.0 == 1);
    assert_eq!(from.expect("the follower's first row").1, 256);
}

/// A backend's rules as the Apple GPU's are for NemoChonk Nano: runs that stop between two layers, packed calls that are cut
/// too, and a decode gap.
fn cut_rules() -> crate::concurrent::BackendRules {
    crate::concurrent::BackendRules {
        chunk_run: true,
        run_word: 2_048,
        run_segment: Some(Duration::from_millis(250)),
        decode_gap: Some(Duration::from_millis(250)),
        prefill_call_rows: 512,
        packed_runs: Some(crate::concurrent::PackedRuns {
            entry: usize::MAX,
            pass_ends: 0,
            rounds: 0,
        }),
        packed_cut: Some(tenta_schedule::planner::PackedCut {
            runs: 4,
            least: 32,
            seats: 4,
            burst_lead: 0,
            led_whole: 0,
        }),
        ..crate::concurrent::BackendRules::UNBATCHED
    }
}

/// A world under [`cut_rules`] whose seats answer `scripts`, whose runs take `segments` segments of 60 ms and whose packed
/// calls take three.
fn cut_world(segments: usize, scripts: Vec<Vec<u32>>) -> ConcurrentWorld {
    let clients = u32::try_from(scripts.len()).expect("a few");
    let mut steps = ScriptedSteps::new(Vec::new())
        .holding(scripts)
        .pausing_prefill_per_token(Duration::from_micros(150))
        .pausing_decode(Duration::from_millis(2))
        .on_virtual_time()
        .packing_prefill()
        .cutting_passes(3)
        .cutting_packed_passes()
        .stopping_runs(segments);
    steps.segment_pause = Duration::from_millis(60);
    let mut world = ConcurrentWorld::wide(steps, false, clients).expect("a world");
    world.serving.set_rules(&cut_rules());
    world
}

/// Turns until `done`, and no more than a thousand: a world that never gets there fails instead of hanging.
fn until(world: &mut ConcurrentWorld, what: &str, done: impl Fn(&ConcurrentWorld) -> bool) {
    for _ in 0..1_000 {
        if done(world) {
            return;
        }
        world.advance().expect("a turn");
    }
    let steps = world.steps.borrow();
    panic!(
        "{what}: never; cuts {}, runs {:?}, decoder waits {}",
        steps.cuts_answered,
        steps.run_offers,
        world.serving.a_decoder_waits()
    );
}

/// The script of a seat that writes `tokens` tokens and ends.
fn writes(tokens: usize) -> Vec<u32> {
    let words = [0, 1].into_iter().cycle().take(tokens);
    words.chain([super::SCRIPT_END_OF_SEQUENCE]).collect()
}

/// **A run that stands moves though the prompts ahead of it leave between two segments of their calls**: a call that was cut
/// went ahead of the run as a whole one does, so when its client is gone the run has a segment before the next shorter prompt.
///
/// **Mutation caught.** The run owed nothing behind a cut call: six prompts whose clients leave go ahead one behind the other,
/// and the run stands where it stood.
#[test]
fn a_run_moves_while_the_calls_ahead_of_it_are_cancelled() {
    let mut world = cut_world(20, vec![writes(0), writes(200), writes(0)]);
    world.seat(&prompt_of(120)).expect("the long prompt");
    world.advance().expect("the run's first segment");
    world.seat(&prompt_of(10)).expect("the decoding request");
    until(&mut world, "its prompt", |world| {
        world.serving.a_decoder_waits()
    });
    let began = world.steps.borrow().run_offers.len();
    assert!(began > 0, "the run began before the client decoded");
    let mut segments = Vec::new();
    for client in 0..6 {
        // (each of another length: the scripted backend goes on with a cut whose chunks it is offered again)
        let short = world.seat(&prompt_of(60 - client));
        let short = short.expect("a shorter prompt");
        let cuts = world.steps.borrow().cuts_answered;
        until(&mut world, "a cut call", |world| {
            world.steps.borrow().cuts_answered > cuts
        });
        assert!(world.serving.a_decoder_waits(), "the decoder still writes");
        segments.push(world.steps.borrow().run_offers.len());
        let gone = ServingRefusal::ExecutorRefused {
            subject: "a client",
            reason: "left".to_owned(),
        };
        let left = world.serving.abandon(short, gone, &world.runtime);
        assert!(matches!(left, Ok(true)), "{left:?}");
    }
    let moved: Vec<_> = segments.iter().map(|now| now - began).collect();
    assert_eq!(moved, [0, 1, 2, 3, 4, 5]);
    drain(&mut world);
}

/// **A run whose request leaves is not offered again** (ABI 93): the late prompt goes on alone, and the seat of the run is
/// given back whole, as one that wrote nothing.
///
/// **Mutation.** The record kept past its request: the next segment names a seat that holds nothing, and this fails.
#[test]
fn a_run_whose_request_leaves_lapses() {
    let left = a_run_in_segments(4, &[10], true);
    assert_eq!(left.offers, [(0, 250)]);
    assert_eq!((left.runs, left.calls), (0, vec![vec![1]]));
    let stays = a_run_in_segments(4, &[10], false);
    assert_eq!(left.given_back, stays.given_back + 1);
}

/// A prompt that shares its first `shared` tokens with [`prompt_of`]`(120)`, up to a few, and goes on alone for `own`.
fn sharing(shared: usize, own: usize) -> ServingRequest {
    let content = "Hello ".repeat(shared / 6) + &"other ".repeat(own / 6);
    ServingRequest::generation(credential(), MODEL, vec![PromptTurn::of("user", &content)])
}

/// What happens behind a segment of [`a_wanted_run`].
#[derive(Clone, Copy, PartialEq, Eq)]
enum Then {
    /// A prompt arrives that shares so many tokens with the long one: it is asked again behind every turn until it is seated.
    Shares(usize),
    /// The same with so much of its own behind them that no wait is worth it: it is seated at once.
    SharesLittle(usize),
    /// The long prompt's client leaves.
    Leaves,
    /// The long prompt goes out to host memory.
    GoesOut,
}

/// What [`a_wanted_run`] left.
struct Wanted {
    /// The first position and the chunks of each run of the long prompt that ended.
    ended: Vec<(u64, usize)>,
    /// The segments offered up to the end of the long prompt's last run.
    offers: usize,
    /// The prompt calls made before the last of them, and in all.
    calls: (usize, usize),
    /// The answers of the long prompt and of those that share its beginning, by their arrival, and the tokens that each
    /// attached.
    answers: Vec<(Vec<u32>, usize)>,
    /// The end of every handle that was published.
    published: Vec<usize>,
}

impl Wanted {
    /// The long prompt's segments waited for one call each, its runs for as many as the guard against starvation lets pass,
    /// and more calls came behind the last.
    fn ends_beside_the_stream(&self) {
        let (ahead, all) = self.calls;
        let most = self.offers + self.ended.len() * crate::concurrent::PREFILL_STARVATION_SLICES;
        assert!(
            ahead <= most,
            "{ahead} calls before {} segments",
            self.offers
        );
        assert!(
            ahead + 3 < all,
            "{ahead} calls of {all}: the stream ended first"
        );
    }
}

/// **A prompt of six chunks in runs of at most `word` tokens and four segments of 100 ms, over a model of snapshots, beside
/// a prompt of one chunk that arrives behind every turn**, 60 of them. `then` says what else happens behind which segment. With
/// `known` another prompt of that length has gone first, so the server knows what a run takes.
fn a_wanted_run(word: usize, known: bool, then: &[(usize, Then)]) -> Wanted {
    const STREAM: usize = 60;
    let clients = 1 + STREAM + then.len();
    // the long prompt's answer has two tokens, every other ends with its first: beside a seat that writes, no run starts
    let own = u32::from(known);
    let answer = |seat: usize| {
        if seat == own as usize {
            [1, 2, super::SCRIPT_END_OF_SEQUENCE].repeat(STREAM)
        } else {
            vec![super::SCRIPT_END_OF_SEQUENCE; STREAM]
        }
    };
    let scripts = (0..clients).map(answer).collect();
    let mut steps = ScriptedSteps::new(Vec::new())
        .holding(scripts)
        .parking()
        .packing_prefill()
        .stopping_runs(4)
        .not_rewinding()
        .snapshotting(8)
        .on_virtual_time();
    steps.segment_pause = Duration::from_millis(100);
    let clients = u32::try_from(clients).expect("a few");
    let mut world = ConcurrentWorld::wide(steps, false, clients).expect("a world");
    world.serving.set_prefill_slice(Duration::from_secs(3600));
    world.serving.set_rules(&crate::concurrent::BackendRules {
        chunk_run: true,
        run_word: word,
        run_segment: Some(Duration::from_millis(250)),
        ..crate::concurrent::BackendRules::UNBATCHED
    });
    if known {
        let other = "world ".repeat(120);
        let other =
            ServingRequest::generation(credential(), MODEL, vec![PromptTurn::of("user", &other)]);
        world.seat(&other).expect("another long prompt");
        drain(&mut world);
        world.serving.take_answers();
        let mut steps = world.steps.borrow_mut();
        steps.chunk_run_calls.clear();
        steps.run_offers.clear();
        steps.share_calls.clear();
    }
    let long = world.seat(&prompt_of(120)).expect("the long prompt");
    let mut asked: Vec<(ServingRequest, Option<tenta_core_types::RequestId>)> = Vec::new();
    let (mut answers, mut seen, mut runs, mut offers) = (Vec::new(), 0, 0, 0);
    for turn in 1..=2_000 {
        world.advance().expect("a turn");
        let segments = world.steps.borrow().run_offers.len();
        let now = seen + 1..=segments;
        seen = segments;
        for (_, what) in then.iter().filter(|(at, _)| now.contains(at)) {
            match what {
                Then::Shares(tokens) => asked.push((sharing(*tokens, tokens * 3 / 4), None)),
                Then::SharesLittle(tokens) => asked.push((sharing(*tokens, tokens * 4), None)),
                Then::Leaves => {
                    let gone = ServingRefusal::ExecutorRefused {
                        subject: "a client",
                        reason: "left".to_owned(),
                    };
                    let left = world.serving.abandon(long, gone, &world.runtime);
                    assert!(matches!(left, Ok(true)), "{left:?}");
                }
                Then::GoesOut => {
                    let gone = world
                        .serving
                        .swap_a_prompt_out_for_test(&world.runtime, own);
                    assert!(gone, "the long prompt went out");
                }
            }
        }
        for (request, seated) in asked.iter_mut().filter(|(_, seated)| seated.is_none()) {
            match world.seat(request) {
                Ok(identifier) => *seated = Some(identifier),
                // (nobody is seated while a prompt that went out waits for its room)
                Err(
                    ServingRefusal::PrefixLeaderPrefilling { .. }
                    | ServingRefusal::KvPoolExhausted { .. },
                ) => {}
                Err(refusal) => panic!("refused: {refusal}"),
            }
        }
        if turn <= STREAM {
            match world.seat(&prompt_of(1 + turn % 10)) {
                Ok(_) | Err(ServingRefusal::KvPoolExhausted { .. }) => {}
                Err(refusal) => panic!("refused: {refusal}"),
            }
        }
        answers.extend(world.serving.take_answers());
        let steps = world.steps.borrow();
        let ended = steps.chunk_run_calls.iter();
        let ended = ended.filter(|run| run[0].0 == own).count();
        if ended > runs && answers.iter().all(|answer| answer.request() != long) {
            (runs, offers) = (ended, steps.run_offers.len());
        }
        drop(steps);
        if turn > STREAM && world.serving.in_flight() == 0 {
            break;
        }
    }
    let failures = world.serving.take_failures();
    assert!(failures.is_empty(), "{failures:?}");
    let named = std::iter::once(Some(long)).chain(asked.iter().map(|(_, seated)| *seated));
    let answers = named
        .filter_map(|request| {
            let own = answers.iter().find(|own| Some(own.request()) == request)?;
            Some((own.committed_tokens().to_vec(), own.reused_prefix_tokens()))
        })
        .collect();
    let published = super::share_words(&world, "publish");
    let steps = world.steps.borrow();
    let ahead = steps.run_offers.get(offers.wrapping_sub(1));
    let own = steps.chunk_run_calls.iter().filter(|run| run[0].0 == own);
    Wanted {
        ended: own.take(runs).map(|run| (run[0].1, run.len())).collect(),
        offers,
        calls: (ahead.map_or(0, |own| own.0), steps.prefill_calls.len()),
        answers,
        published: published.iter().map(|(_, _, at)| *at).collect(),
    }
}

/// **A boundary wanted inside a run that stands gives the run up, and its prompt is answered beside prompts that keep
/// arriving** (ABI 93): a prompt that shares three chunks arrives between two segments and waits for the snapshot there.
/// The next run ends at it, and the prompt attaches it. It is the first run of its server, so nothing says how far it was.
///
/// **Mutation.** Leave the run as it stands while its chunks no longer count as offered: its seat rides no call and has no
/// segment, both prompts wait until the stream has ended, and this fails.
#[test]
fn a_run_that_a_newcomer_wants_a_boundary_of_ends_there() {
    let plain = a_wanted_run(2_048, false, &[]);
    assert_eq!(plain.ended[0].0, 0);
    assert!(plain.ended[0].1 > 3, "{:?}", plain.ended);
    let wanted = a_wanted_run(2_048, false, &[(1, Then::Shares(400))]);
    assert_eq!(wanted.ended[0], (0, 3), "{:?}", wanted.ended);
    wanted.ends_beside_the_stream();
    assert_eq!(wanted.published[0], 384, "{:?}", wanted.published);
    assert_eq!(wanted.answers.len(), 2);
    assert_eq!(wanted.answers[1].1, 384, "the newcomer attached it");
    assert_eq!(wanted.answers[0].0, plain.answers[0].0);
}

/// **A run goes on where a prompt shares its beginning and waits for nothing** (one GB10, 2026-12-28: seven of eight runs of
/// NemoChonk Nano were given up after 0.2 to 1.1 s for a prompt that had its seat already and wrote the shared part itself).
/// That prompt attaches nothing either way.
///
/// **Mutation (run).** Give a run up for every boundary the tree has seen twice, as before: it begins anew, and this fails.
#[test]
fn a_run_goes_on_where_nobody_waits_for_its_boundary() {
    let plain = a_wanted_run(2_048, false, &[]);
    let beside = a_wanted_run(2_048, false, &[(1, Then::SharesLittle(200))]);
    assert_eq!(beside.ended[0], plain.ended[0]);
    assert_eq!(beside.offers, plain.offers);
    assert_eq!(beside.answers.len(), 2);
    assert_eq!(beside.answers[1].1, 0, "it had its seat");
    assert_eq!(beside.answers[0].0, plain.answers[0].0);
}

/// **A run that has had most of its time ends as it began** (ABI 93), once the server knows what one takes. The boundary
/// that it wrote past is not published by it, and the newcomer is seated without.
///
/// **Mutation.** Give every such run up: it begins anew behind three of four segments, and this fails.
#[test]
fn a_run_that_is_half_done_is_not_given_up() {
    let plain = a_wanted_run(2_048, true, &[]);
    let late = a_wanted_run(2_048, true, &[(3, Then::Shares(400))]);
    assert_eq!(late.ended[0], plain.ended[0]);
    assert_eq!(late.offers, plain.offers);
    // its own end first; the newcomer, seated without, publishes what it wrote itself
    assert_eq!(late.published[0], 640, "{:?}", late.published);
    assert_eq!(late.answers.len(), 2);
    assert_eq!(late.answers[1].1, 0, "there was nothing to attach");
    assert_eq!(late.answers[0].0, plain.answers[0].0);
    let early = a_wanted_run(2_048, true, &[(1, Then::Shares(400))]);
    assert_eq!(early.ended[0], (0, 3), "{:?}", early.ended);
}

/// **Boundaries that keep changing cost a prompt one beginning** (ABI 93): a second newcomer wants an earlier one of the run
/// that began anew, and that run goes on.
///
/// **Mutation.** Forget the run that was given up: the third run ends at the first chunk, and this fails.
#[test]
fn a_run_is_given_up_once_at_a_position() {
    let twice = a_wanted_run(
        2_048,
        false,
        &[(1, Then::Shares(400)), (3, Then::Shares(150))],
    );
    assert_eq!(twice.ended[0], (0, 3), "{:?}", twice.ended);
    twice.ends_beside_the_stream();
    assert_eq!(twice.answers.len(), 3);
}

/// **A run whose boundary is wanted leaves with its seat** (ABI 93): its client goes, or its seat is swapped out, between
/// two segments. The newcomer is answered; a prompt that comes back begins its run anew and answers what it always did.
///
/// A run that had two of its four segments when it went out has had none of them when it comes back, so a boundary wanted
/// behind its next segment still ends it.
///
/// **Mutation.** Keep the record of a run whose seat went out: it comes back as half done, writes past the boundary, and this
/// fails.
#[test]
fn a_run_whose_boundary_is_wanted_leaves_with_its_seat() {
    let left = a_wanted_run(2_048, false, &[(1, Then::Shares(400)), (1, Then::Leaves)]);
    assert_eq!(left.answers.len(), 1, "the newcomer alone");
    assert_eq!(left.answers[0].1, 0, "nobody published for it");
    let plain = a_wanted_run(384, false, &[]);
    let second = |runs: &Wanted| runs.ended.iter().any(|run| run.0 == 384);
    assert!(second(&plain), "{:?}", plain.ended);
    let out = a_wanted_run(384, false, &[(5, Then::Shares(530)), (5, Then::GoesOut)]);
    assert_eq!(out.answers.len(), 2);
    assert_eq!(out.answers[0].0, plain.answers[0].0);
    let back = a_wanted_run(384, false, &[(6, Then::GoesOut), (7, Then::Shares(530))]);
    // (one chunk is left up to the boundary, and that is no run)
    assert!(
        back.ended.iter().all(|run| run.0 != 384),
        "{:?}",
        back.ended
    );
    assert_eq!(back.answers.len(), 2);
    assert_eq!(back.answers[1].1, 512, "the newcomer attached it");
    assert_eq!(back.answers[0].0, plain.answers[0].0);
}

/// **A prompt beside another seat stays one chunk a word** (ABI 72, the coordinator's rule: the decode gap never
/// grows): two seated prompts, one short and one long, are never written as a run while both are seated, and the
/// answers are those of the road with no run.
#[test]
fn a_prompt_beside_another_seat_stays_one_chunk_a_word() {
    let one_a_word = serve(&[10, 120], false, Some(None));
    let run = serve(&[10, 120], true, Some(None));
    assert_eq!(run.answers, one_a_word.answers);
    assert_eq!(run.wrote, one_a_word.wrote);
    // the long prompt (seat 1) may run alone only once the short one has left: its chunks were written one a word
    // while both were seated, so a run of it starts past position zero
    for chunks in &run.runs {
        assert!(
            chunks.iter().all(|chunk| chunk.0 == 1) && chunks[0].1 > 0,
            "{chunks:?}"
        );
    }
}

/// **A run the backend stops short holds the chunks it wrote, and the rest runs one chunk a word** (ABI 72): stopped
/// after two chunks, the prompt's every chunk, position and answer are those of the road with no run, and a run
/// stopped at its first chunk holds nothing and changes nothing.
#[test]
fn a_stopped_run_holds_what_it_wrote_and_the_rest_runs_on() {
    let one_a_word = serve(&[120], false, Some(None));
    for stop in [2, 0] {
        let run = serve(&[120], true, Some(Some(stop)));
        assert!(!run.runs.is_empty(), "stop {stop}: a run was offered");
        assert_eq!(run.prefilled, one_a_word.prefilled, "stop {stop}");
        assert_eq!(run.wrote, one_a_word.wrote, "stop {stop}");
        assert_eq!(run.answers, one_a_word.answers, "stop {stop}");
    }
}

/// **A runtime that runs no chunk run changes nothing** (ABI 72): the rule set over an executor that answers every
/// run with zero (a backend that declares no group 48) writes one chunk a word, as before.
#[test]
fn a_runtime_without_runs_writes_one_chunk_a_word() {
    let one_a_word = serve(&[120], false, None);
    let ruled = serve(&[120], true, None);
    assert!(ruled.runs.is_empty());
    assert_eq!(ruled.prefilled, one_a_word.prefilled);
    assert_eq!(ruled.answers, one_a_word.answers);
}

/// **A request queued for a seat keeps a lone prompt one chunk a word** (ABI 72, the review of eda176125): with one
/// request told queued, a lone prompt is never written as a run, and its answer is the road's with no run.
#[test]
fn a_queued_request_keeps_a_lone_prompt_one_chunk_a_word() {
    let one_a_word = serve(&[120], false, Some(None));
    let queued = serve_with(&[120], true, Some(None), (1, 0));
    assert!(queued.runs.is_empty(), "{:?}", queued.runs);
    assert_eq!(queued.answers, one_a_word.answers);
}

/// **An executor's count past its run commits no more than the run** (ABI 72, the review of eda176125): a run answered
/// two chunks past what it held writes every chunk and position once, and answers what one chunk a word answers.
#[test]
fn a_count_past_the_run_commits_no_more_than_the_run() {
    let one_a_word = serve(&[120], false, Some(None));
    let over = serve_with(&[120], true, Some(None), (0, 2));
    assert_eq!(over.runs.len(), 1);
    assert_eq!(over.prefilled, one_a_word.prefilled);
    assert_eq!(over.wrote, one_a_word.wrote);
    assert_eq!(over.answers, one_a_word.answers);
}

/// **A run ends where a handle at its own end stands** (ABI 72 beside ABI 73, ADR-0013 amendment of 2026-12-08): a
/// ring's lone 720-token prompt cut at 128 is a run of its first five chunks, ending at its last chunk point, where its
/// handle is published while the seat stands exactly there; its last chunk is written alone. Every chunk, position,
/// publication and answer is the road's with no run.
///
/// **Mutation.** `pending_prefill_run` not ending at `publishes_at`: the run passes the point, the seat no longer
/// stands there when its chunk lands, and the handle is published nowhere.
#[test]
fn a_run_ends_where_a_handle_at_its_own_end_stands() {
    let one_a_word = serve_publishing(&[120], false, Handles::OwnEnd);
    let run = serve_publishing(&[120], true, Handles::OwnEnd);
    assert_eq!(
        one_a_word.published,
        vec![640],
        "one handle at the last chunk point"
    );
    assert_eq!(run.runs.len(), 1, "{:?}", run.runs);
    let chunks = &run.runs[0];
    assert_eq!(chunks.len(), 5, "{chunks:?}");
    assert_eq!(chunks.iter().map(|chunk| chunk.2).sum::<usize>(), 640);
    assert_eq!(run.published, one_a_word.published);
    assert_eq!(run.prefilled, one_a_word.prefilled);
    assert_eq!(run.wrote, one_a_word.wrote);
    assert_eq!(run.answers, one_a_word.answers);
}

/// **A run goes on past the snapshot the device keeps inside a pass, on a chunk's end too**: the kept point of this
/// prompt, 660 letters and its markers, is 640, its last chunk point. One run writes all six chunks, and the snapshot
/// is published there as by the road with no run.
///
/// **Mutation.** `publishes_at` answering for the kept point: the run ends at 640 and the rest is a pass of its own.
#[test]
fn a_run_goes_on_past_the_snapshot_kept_at_a_chunks_end() {
    let one_a_word = serve_publishing(&[110], false, Handles::KeptInAPass);
    let run = serve_publishing(&[110], true, Handles::KeptInAPass);
    assert_eq!(one_a_word.published, vec![640]);
    assert_eq!(run.runs.len(), 1, "{:?}", run.runs);
    assert_eq!(run.runs[0].len(), 6, "{:?}", run.runs);
    assert!(run.runs[0].last().is_some_and(|chunk| chunk.3));
    assert_eq!(run.published, one_a_word.published);
    assert_eq!(run.wrote, one_a_word.wrote);
    assert_eq!(run.answers, one_a_word.answers);
}

/// Serves `prompts` over a packing executor that runs chunk runs on virtual time, each chunk `chunk` long, with prefill
/// slices of `hold`; seat zero's script is `decodes` tokens long. Answers the runs, the one-chunk calls, the order of the
/// steps with their virtual times and the answers.
#[allow(clippy::type_complexity)]
fn serve_timed(
    prompts: &[usize],
    (chunk, hold): (Duration, Duration),
    decodes: usize,
) -> (
    Vec<Vec<(u32, u64, usize, bool)>>,
    Vec<Vec<(u32, u64, usize, bool)>>,
    Vec<(u32, bool, Duration)>,
    Vec<Vec<u32>>,
) {
    let scripts: Vec<Vec<u32>> = (0..prompts.len().max(2))
        .map(|seat| {
            let steps = if seat == 0 { decodes } else { 6 };
            (0..steps).map(|step| ((seat + step) % 2) as u32).collect()
        })
        .collect();
    let steps = ScriptedSteps::new(Vec::new())
        .holding(scripts)
        .packing_prefill()
        .running_chunks(None)
        .pausing_prefill(chunk)
        .pausing_decode(Duration::from_millis(1))
        .on_virtual_time();
    let mut world = ConcurrentWorld::over(steps).expect("a world");
    world.serving.set_prefill_slice(hold);
    world.serving.set_rules(&crate::concurrent::BackendRules {
        chunk_run: true,
        ..crate::concurrent::BackendRules::UNBATCHED
    });
    for (seat, words) in prompts.iter().enumerate() {
        world
            .seat(&prompt_of(*words))
            .unwrap_or_else(|error| panic!("seat {seat}: {error:?}"));
    }
    drain(&mut world);
    let mut answers = world.serving.take_answers();
    answers.sort_by_key(|answer| answer.request().get());
    let steps = world.steps.borrow();
    let order = steps
        .order
        .iter()
        .zip(&steps.order_times)
        .map(|((slot, kind), at)| (*slot, matches!(kind, super::StepKind::Decode), *at))
        .collect();
    (
        steps.chunk_run_calls.clone(),
        steps.prefill_calls.clone(),
        order,
        answers
            .iter()
            .map(|answer| answer.committed_tokens().to_vec())
            .collect(),
    )
}

/// **A lone long prompt's runs leave no chunk to cross alone** (ABI 72, the NVIDIA 3090 session's measure of 2026-12-12,
/// [`tenta_schedule::planner::run_ends_the_slice`]): the fixture's window is 4K, so its 4K prompt cut at 128 stands for a
/// 32K one cut at 256 (the planner's test holds that shape): each chunk 10 ms against a 165 ms hold, a slice runs
/// sixteen chunks (the unpriced first run's 2,048 tokens) and leaves 5 ms, which ran the seventeenth chunk as a word of
/// its own; now the slice ends there, so every chunk crosses inside a run and no one-chunk call is made.
///
/// **Mutation.** `run_ends_the_slice` answering `false`: a one-chunk call, and this fails.
#[test]
fn a_lone_long_prompts_runs_leave_no_chunk_to_cross_alone() {
    let (runs, calls, _, answers) = serve_timed(
        &[660],
        (Duration::from_millis(10), Duration::from_millis(165)),
        6,
    );
    assert!(calls.is_empty(), "one-chunk calls: {}", calls.len());
    assert_eq!(runs.len(), 2, "{runs:?}");
    assert!(runs.iter().all(|run| run.len() >= 2));
    let written: usize = runs.iter().flatten().map(|chunk| chunk.2).sum();
    assert!(written >= 3_960, "{written} tokens in runs");
    assert_eq!(answers.len(), 1);
}

/// **Beside a decoding seat the hold is today's** (ABI 72): a short prompt decoding while a 4K prompt is written, the
/// long prompt crosses one chunk a word while the short one decodes, and between two of its decode steps the prompt
/// spends no more than the hold and one chunk.
#[test]
fn beside_a_decoding_seat_the_hold_is_kept() {
    let chunk = Duration::from_millis(10);
    let hold = Duration::from_millis(165);
    let (runs, _, order, _) = serve_timed(&[10, 660], (chunk, hold), 200);
    let decodes: Vec<Duration> = order
        .iter()
        .filter(|(slot, decode, _)| *slot == 0 && *decode)
        .map(|(_, _, at)| *at)
        .collect();
    assert!(decodes.len() >= 2, "{} decode steps", decodes.len());
    let last_decode = *decodes.last().expect("a decode");
    for pair in decodes.windows(2) {
        let prompt: Duration = order
            .iter()
            .filter(|(slot, decode, at)| *slot == 1 && !*decode && *at > pair[0] && *at <= pair[1])
            .map(|_| chunk)
            .sum();
        assert!(
            prompt <= hold + chunk,
            "{prompt:?} between two decode steps"
        );
    }
    // no run while seat zero still decodes
    let first_run = runs.first().map(|run| run[0].1);
    let runs_before = order
        .iter()
        .filter(|(slot, decode, at)| *slot == 1 && !*decode && *at <= last_decode)
        .count();
    assert!(
        first_run.is_none_or(|first| first as usize >= runs_before * 128),
        "a run started at {first_run:?} while seat zero decoded"
    );
}

/// What [`a_burst`] wrote: every packed call and every run (each chunk's slot and first position), the turn at which
/// each seat's first token was committed, the packed calls made before it, and the calls the backend was offered a cut
/// budget for (each a segment).
struct Burst {
    calls: Vec<Vec<(u32, u64)>>,
    runs: Vec<Vec<(u32, u64)>>,
    first_token_turn: Vec<usize>,
    calls_before_first_token: Vec<usize>,
    segments: usize,
}

/// **A burst seated at once** (the Apple GPU's eight simultaneous clients of 2026-12-14): seat 0's 180-byte prompt
/// (two chunks of 128) and three 360-byte prompts (three chunks each), all seated before the first turn, on a driver
/// whose calls carry up to 512 rows (four chunks), that runs chunk runs, keeps a 250 ms decode gap, a 5 s hold, 1 ms a
/// prompt token and cuts every budgeted pass, a packed one too, into three segments, its packed rule `burst_lead` as
/// given (the longest head it leads, zero none).
fn a_burst(burst_lead: usize) -> Burst {
    a_burst_under(burst_lead, 512)
}

/// [`a_burst`] on a driver whose calls carry up to `call_rows` rows.
fn a_burst_under(burst_lead: usize, call_rows: usize) -> Burst {
    a_burst_seated(burst_lead, call_rows, false)
}

/// [`a_burst_under`]; with `head_alone`, the head (seat 0, here a 360-byte prompt of three chunks) is seated alone and
/// writes one chunk (runs stop after one) before the three others are seated, as a 64K client whose first chunk lands
/// before the burst's other requests are read.
fn a_burst_seated(burst_lead: usize, call_rows: usize, head_alone: bool) -> Burst {
    let scripts: Vec<Vec<u32>> = (0..4)
        .map(|seat| (0..6).map(|step| ((seat + step) % 2) as u32).collect())
        .collect();
    let steps = ScriptedSteps::new(Vec::new())
        .holding(scripts)
        .packing_prefill()
        .running_chunks(head_alone.then_some(1))
        .pausing_prefill_per_token(Duration::from_millis(1))
        .pausing_decode(Duration::from_millis(2))
        .on_virtual_time()
        .cutting_passes(3)
        .cutting_packed_passes();
    let mut world = ConcurrentWorld::over(steps).expect("a four-seat world");
    // a hold the next prompt's chunks fit, as the cell's observed price did: the lead's slice must end on its own rule
    world.serving.set_prefill_slice(Duration::from_secs(5));
    world.serving.set_rules(&crate::concurrent::BackendRules {
        chunk_run: true,
        decode_gap: Some(Duration::from_millis(250)),
        prompt_cut: Some(100),
        prefill_call_rows: call_rows,
        packed_cut: Some(tenta_schedule::planner::PackedCut {
            runs: 4,
            least: 32,
            seats: 4,
            burst_lead,
            led_whole: usize::MAX,
        }),
        ..crate::concurrent::BackendRules::UNBATCHED
    });
    let words = if head_alone {
        [60; 4]
    } else {
        [30, 60, 60, 60]
    };
    for (seat, words) in words.into_iter().enumerate() {
        world
            .seat(&prompt_of(words))
            .unwrap_or_else(|_| panic!("request {seat}"));
        if head_alone && seat == 0 {
            world.advance().expect("the head's first turn");
            assert!(
                world.serving.seat_progress()[0].generated_tokens == 0,
                "the head answered alone"
            );
        }
    }
    let mut first_token_turn = vec![usize::MAX; 4];
    let mut calls_before_first_token = vec![usize::MAX; 4];
    for turn in 0..10_000 {
        let advanced = world.advance().expect("a turn");
        let calls = world.steps.borrow().prefill_calls.len();
        for (seat, progress) in world.serving.seat_progress().iter().enumerate() {
            if progress.generated_tokens > 0
                && let (Some(first), Some(before)) = (
                    first_token_turn.get_mut(seat),
                    calls_before_first_token.get_mut(seat),
                )
                && *first == usize::MAX
            {
                *first = turn;
                *before = calls;
            }
        }
        if advanced == Turn::Idle || world.serving.in_flight() == 0 {
            break;
        }
    }
    assert_eq!(
        world.serving.take_answers().len(),
        4,
        "every request answers"
    );
    let steps = world.steps.borrow();
    let of = |calls: &[Vec<(u32, u64, usize, bool)>]| -> Vec<Vec<(u32, u64)>> {
        calls
            .iter()
            .map(|call| call.iter().map(|chunk| (chunk.0, chunk.1)).collect())
            .collect()
    };
    Burst {
        calls: of(&steps.prefill_calls),
        runs: of(&steps.chunk_run_calls),
        first_token_turn,
        calls_before_first_token,
        segments: steps.cut_calls.len(),
    }
}

/// **A burst's shortest prompt is written ahead of it, where the backend's row says so**
/// ([`tenta_schedule::planner::burst_lead`]): with the row off, the first call carries every seat's first chunk and the
/// second every seat's second, so the shortest prompt answers only once a call of four seats' rows has run twice; with
/// it on, the shortest prompt crosses first as one run, alone, and the three others are then packed together exactly as
/// before (their first chunks in one call, their second in the next, their tails in the last). The head's first token
/// is answered before the burst's first packed call, and the burst's calls run whole beside its decode (no cut budget
/// offered), the head decoding between them.
///
/// **Mutation.** `burst_lead` answering `false`, `chunk_run_of` keeping the burst's head beside the seats, the lead's
/// slice handing on to the burst, or the gap kept while the led burst's prompts are unwritten: this fails.
#[test]
fn a_bursts_shortest_prompt_is_written_ahead_of_it() {
    let before = a_burst(0);
    assert!(before.runs.is_empty(), "{:?}", before.runs);
    assert_eq!(
        before.calls.first(),
        Some(&vec![(0, 0), (1, 0), (2, 0), (3, 0)]),
        "{:?}",
        before.calls
    );
    let now = a_burst(512);
    assert_eq!(
        now.runs,
        vec![vec![(0, 0), (0, 128)]],
        "calls {:?}",
        now.calls
    );
    assert!(
        now.calls
            .iter()
            .all(|call| call.iter().all(|&(seat, _)| seat != 0)),
        "{:?}",
        now.calls
    );
    assert_eq!(
        now.calls,
        vec![
            vec![(1, 0), (2, 0), (3, 0)],
            vec![(1, 128), (2, 128), (3, 128)],
            vec![(1, 256), (2, 256), (3, 256)],
        ]
    );
    // the head answers before the others, and no later than it did without the lead
    let head = now.first_token_turn[0];
    assert!(
        now.first_token_turn[1..].iter().all(|&turn| turn > head),
        "{:?}",
        now.first_token_turn
    );
    assert!(
        head <= before.first_token_turn[0],
        "{:?} against {:?}",
        now.first_token_turn,
        before.first_token_turn
    );
    assert_eq!(
        now.calls_before_first_token[0], 0,
        "the head answered after a packed call"
    );
    assert_eq!(now.segments, 0, "a led burst's call was offered a cut");
}

/// **A burst's head is led by the row's length, not the call's** ([`tenta_schedule::planner::burst_lead`], AMD's row
/// reaching any head: eight 2K clients on one R9700 carried prompts a little past its 2,048-row call and were never led,
/// all eight answering at 3.09 s): under calls of 512 rows, a row shorter than the head's prompt (128 tokens against its
/// two chunks) leads nothing and the burst packs exactly as with no row; a row past every call (`usize::MAX`) leads the
/// head as one run, alone, exactly as a row of the call's rows does; under calls of 128 rows, which the head's prompt
/// passes, a row of any length still leads it as one run and a row of the call's rows leads nothing.
///
/// **Mutation.** `burst_lead` bounding the head by the call's rows (or the smaller of the two), or ignoring the row's
/// length: this fails.
#[test]
fn a_bursts_head_is_led_by_the_rows_length_not_the_calls() {
    let short = a_burst(128);
    assert!(short.runs.is_empty(), "{:?}", short.runs);
    assert_eq!(short.calls, a_burst(0).calls);
    let any = a_burst(usize::MAX);
    let call = a_burst(512);
    assert_eq!(
        any.runs,
        vec![vec![(0, 0), (0, 128)]],
        "calls {:?}",
        any.calls
    );
    assert_eq!(any.calls, call.calls);
    assert_eq!(any.first_token_turn, call.first_token_turn);
    // a head past the call's rows (its two chunks against calls of 128 rows): a row of any length still leads it as one
    // run, alone, where a row of the call's rows leads nothing
    let past = a_burst_under(usize::MAX, 128);
    assert_eq!(
        past.runs,
        vec![vec![(0, 0), (0, 128)]],
        "calls {:?}",
        past.calls
    );
    assert!(
        past.calls
            .iter()
            .all(|call| call.iter().all(|&(seat, _)| seat != 0)),
        "{:?}",
        past.calls
    );
    assert!(a_burst_under(128, 128).runs.is_empty());
}

/// A packed driver with the burst lead on: calls of `call_rows`, chunk runs, and the scripted executor `steps` (four
/// seats, packing, running chunks); `gap` keeps a 250 ms decode gap on virtual time with every budgeted pass cut in three.
fn lead_world(steps: ScriptedSteps, call_rows: usize, gap: bool) -> ConcurrentWorld {
    lead_world_holding(steps, call_rows, gap, usize::MAX)
}

/// [`lead_world`] whose row lets a led burst's calls run whole only while its seats have at most `led_whole` prompt
/// tokens left ([`tenta_schedule::planner::PackedCut::led_whole`]).
fn lead_world_holding(
    steps: ScriptedSteps,
    call_rows: usize,
    gap: bool,
    led_whole: usize,
) -> ConcurrentWorld {
    let mut steps = steps.packing_prefill().running_chunks(None);
    if gap {
        steps = steps
            .pausing_prefill_per_token(Duration::from_millis(1))
            .pausing_decode(Duration::from_millis(2))
            .on_virtual_time()
            .cutting_passes(3)
            .cutting_packed_passes();
    }
    let mut world = ConcurrentWorld::over(steps).expect("a four-seat world");
    world.serving.set_prefill_slice(Duration::from_secs(5));
    world.serving.set_rules(&crate::concurrent::BackendRules {
        chunk_run: true,
        decode_gap: gap.then_some(Duration::from_millis(250)),
        prompt_cut: gap.then_some(100),
        prefill_call_rows: call_rows,
        packed_cut: Some(tenta_schedule::planner::PackedCut {
            runs: 4,
            least: 32,
            seats: 4,
            burst_lead: call_rows,
            led_whole,
        }),
        ..crate::concurrent::BackendRules::UNBATCHED
    });
    world
}

fn four_scripts() -> Vec<Vec<u32>> {
    (0..4)
        .map(|seat| (0..6).map(|step| ((seat + step) % 2) as u32).collect())
        .collect()
}

/// **A stream of refused burst leaders never holds a longer prompt back for good** (the review of ead4ee887, its H1):
/// seat 0's 720-byte prompt beside seat 1's short prompt, whose every prefill the backend refuses; each turn a new short
/// request takes the freed seat 1 and leads the burst again. The abandoned leader passes over seat 0 in the starvation
/// guard, so seat 0 is written within the guard's count of refused leaders (and two), while they keep coming.
///
/// **Mutation (run).** `count_passed_over` ignoring `passed` (the refused leader's seats): seat 0 is not written behind
/// nine refused leaders and this fails.
#[test]
fn refused_burst_leaders_never_starve_a_longer_prompt() {
    let steps = ScriptedSteps::new(Vec::new())
        .holding(four_scripts())
        .failing_prefill_of(1);
    let mut world = lead_world(steps, 512, false);
    world
        .seat(&prompt_of(120))
        .expect("the long prompt, seat 0");
    world
        .seat(&prompt_of(10))
        .expect("a refused short prompt, seat 1");
    // seat 0 written while refused leaders still kept coming, within the guard's count of them
    let written_zero = |world: &ConcurrentWorld| {
        let steps = world.steps.borrow();
        steps
            .prefill_calls
            .iter()
            .chain(&steps.chunk_run_calls)
            .flatten()
            .any(|chunk| chunk.0 == 0)
    };
    let (mut refused, mut seated) = (0, 1);
    while !written_zero(&world) && seated < 10 {
        if matches!(world.advance().expect("a turn"), Turn::Failed { .. }) {
            refused += 1;
        }
        if world.serving.in_flight() < 2 && !written_zero(&world) {
            world
                .seat(&prompt_of(10))
                .expect("another refused short prompt, seat 1");
            seated += 1;
        }
    }
    assert!(
        written_zero(&world),
        "seat 0 was never written behind {refused} refused leaders"
    );
    assert!(
        (1..=crate::concurrent::PREFILL_STARVATION_SLICES + 2).contains(&refused),
        "seat 0 was written after {refused} refused leaders"
    );
}

/// **A lead goes on until its head's prompt is written** (the review of ead4ee887, its M1): a 3,000-byte head (24
/// chunks of 128) fits the 4,096-row call, but its first run is the unpriced 2,048 tokens; the rest is still written
/// alone, and no chunk of the three others crosses before the head's last.
///
/// **Mutation.** `burst_lead` ignoring `head_leads`: the head's rest rides the others' calls and this fails.
#[test]
fn a_lead_goes_on_until_its_heads_prompt_is_written() {
    let mut world = lead_world(
        ScriptedSteps::new(Vec::new()).holding(four_scripts()),
        4_096,
        false,
    );
    world.seat(&prompt_of(500)).expect("the head, seat 0");
    for seat in 1..4 {
        world
            .seat(&prompt_of(600))
            .unwrap_or_else(|_| panic!("request {seat}"));
    }
    drain(&mut world);
    assert_eq!(world.serving.take_answers().len(), 4);
    let steps = world.steps.borrow();
    assert!(
        steps.chunk_run_calls.len() >= 2,
        "{:?}",
        steps.chunk_run_calls.len()
    );
    // every chunk in call order: the head's last comes before any other seat's first
    let order: Vec<u32> = steps
        .order
        .iter()
        .filter(|step| step.1 == super::StepKind::Prefill)
        .map(|step| step.0)
        .collect();
    let head_last = order
        .iter()
        .rposition(|seat| *seat == 0)
        .expect("the head was written");
    let others_first = order
        .iter()
        .position(|seat| *seat != 0)
        .expect("the others were written");
    assert!(head_last < others_first, "{order:?}");
}

/// **A led burst's gap stays off only for calls that carry its seats** (the review of ead4ee887, its M2): a one-chunk
/// head leads three 360-byte prompts on calls of 128 rows; once the head decodes, a short request seated later takes
/// the order's head and its call carries no member of the burst, so it is offered a cut budget beside the decoder,
/// while every call that carries a member runs whole.
///
/// **Mutation.** The gap kept off while any member is unwritten (the call's seats unread): the late call is never cut
/// and this fails.
#[test]
fn a_led_bursts_gap_stays_off_only_for_its_own_seats_calls() {
    let mut world = lead_world(
        ScriptedSteps::new(Vec::new()).holding(four_scripts()),
        128,
        true,
    );
    world.seat(&prompt_of(12)).expect("the head, seat 0");
    for seat in 1..3 {
        world
            .seat(&prompt_of(60))
            .unwrap_or_else(|_| panic!("request {seat}"));
    }
    let mut late = None;
    for _ in 0..10_000 {
        let turn = world.advance().expect("a turn");
        if late.is_none()
            && world
                .serving
                .seat_progress()
                .first()
                .is_some_and(|seat| seat.generated_tokens > 0)
        {
            late = Some(world.seat(&prompt_of(12)).expect("the late request"));
        }
        if turn == Turn::Idle || world.serving.in_flight() == 0 {
            break;
        }
    }
    assert!(late.is_some(), "the head never answered");
    assert_eq!(world.serving.take_answers().len(), 4);
    let steps = world.steps.borrow();
    let late_slot = 3;
    assert!(
        steps
            .cut_calls
            .iter()
            .any(|call| call.iter().any(|chunk| chunk.0 == late_slot)),
        "the late request's call was never offered a cut: {:?}",
        steps.cut_calls
    );
    assert!(
        steps.cut_calls.iter().all(|call| call
            .iter()
            .all(|chunk| chunk.0 == late_slot || chunk.0 == 0)),
        "a member's call was cut: {:?}",
        steps.cut_calls
    );
}

/// **A led burst's calls run whole beside its lead only while its seats' rest is within the row**
/// ([`tenta_schedule::planner::led_burst_rides_whole`], AMD's own-64K cell of 2026-12-15: four 64K members rode 255 whole
/// calls and the lead decoded at 3.7 t/s): a one-chunk head leads two 360-byte prompts on calls of 128 rows. Under a row
/// that holds any rest (`usize::MAX`, the Apple GPU's) no member's call is offered a cut while the head decodes; under a
/// row of zero every member's call keeps the gap, and some are offered a cut beside the decoding head. Every request
/// answers under both.
///
/// **Mutation.** `led_burst_rides_whole` answering `true`, or `carries_a_led_member` not asking it: no member's call is
/// cut under the zero row and this fails.
#[test]
fn a_led_bursts_calls_keep_the_gap_past_the_rows_rest() {
    // the members' prompt tokens as seated
    let rest = {
        let mut world = lead_world_holding(
            ScriptedSteps::new(Vec::new()).holding(four_scripts()),
            128,
            true,
            0,
        );
        world.seat(&prompt_of(12)).expect("the head, seat 0");
        for _ in 1..3 {
            world.seat(&prompt_of(60)).expect("a member");
        }
        world
            .serving
            .seat_progress()
            .iter()
            .skip(1)
            .map(|seat| seat.prompt_tokens as usize)
            .sum::<usize>()
    };
    let members_cut = |led_whole: usize| -> usize {
        let mut world = lead_world_holding(
            ScriptedSteps::new(Vec::new()).holding(four_scripts()),
            128,
            true,
            led_whole,
        );
        world.seat(&prompt_of(12)).expect("the head, seat 0");
        for seat in 1..3 {
            world
                .seat(&prompt_of(60))
                .unwrap_or_else(|_| panic!("request {seat}"));
        }
        for _ in 0..10_000 {
            let turn = world.advance().expect("a turn");
            if turn == Turn::Idle || world.serving.in_flight() == 0 {
                break;
            }
        }
        assert_eq!(
            world.serving.take_answers().len(),
            3,
            "every request answers"
        );
        let steps = world.steps.borrow();
        steps
            .cut_calls
            .iter()
            .filter(|call| call.iter().any(|chunk| chunk.0 != 0))
            .count()
    };
    assert_eq!(
        members_cut(usize::MAX),
        0,
        "a member's call was cut under a row that holds any rest"
    );
    let past = members_cut(0);
    assert!(past > 0, "no member's call kept the gap past the row");
    // the row at the members' whole rest holds it from the first call: no call is cut
    assert_eq!(
        members_cut(rest),
        0,
        "a call was cut under a row of the whole rest ({rest})"
    );
    // a row at half the rest is crossed as the members write: some calls are cut, and fewer than under a zero row
    let crossed = members_cut(rest / 2);
    assert!(
        crossed > 0 && crossed < past,
        "a row crossed mid-burst cut {crossed} calls of {past} (rest {rest})"
    );
}

/// **A head that wrote a chunk alone before the burst seated beside it still leads it** (the 64K burst of 2026-12-15,
/// whose first request wrote a chunk before the seven others were read and was then packed with them, all eight
/// answering at 76 s): its own chunks start nothing, so its rest is written alone, a run or a call of its chunk alone,
/// never beside the burst's chunks; without a row it rides the burst's calls. A burst beside another seat's chunk is still never led
/// ([`a_bursts_shortest_prompt_is_written_ahead_of_it`] keeps the burst's start).
///
/// **Mutation.** The lead's start counting the head's own chunks: this fails.
#[test]
fn a_head_that_started_alone_still_leads_the_burst_seated_after_it() {
    let before = a_burst_seated(0, 512, true);
    assert!(
        before
            .calls
            .iter()
            .any(|call| call.len() > 1 && call.iter().any(|&(seat, _)| seat == 0)),
        "{:?}",
        before.calls
    );
    let now = a_burst_seated(usize::MAX, 512, true);
    // the head's rest goes alone (a run, or a call of its chunk only), never beside the burst's chunks
    assert!(
        now.calls
            .iter()
            .all(|call| call.len() == 1 || call.iter().all(|&(seat, _)| seat != 0)),
        "calls {:?} runs {:?}",
        now.calls,
        now.runs
    );
    let head = now.first_token_turn[0];
    assert!(
        now.first_token_turn[1..].iter().all(|&turn| turn > head),
        "{:?}",
        now.first_token_turn
    );
    // no call of the burst's chunks runs before the head's first token; without the row one does
    let burst_calls_before = |burst: &Burst| {
        burst.calls[..burst.calls_before_first_token[0]]
            .iter()
            .filter(|call| call.iter().any(|&(seat, _)| seat != 0))
            .count()
    };
    assert_eq!(burst_calls_before(&now), 0, "{:?}", now.calls);
    assert!(burst_calls_before(&before) > 0, "{:?}", before.calls);
}

/// **Seats seated one by one** on [`a_burst_seated`]'s driver (calls of 512 rows, AMD's row leading any head, runs of
/// one chunk, a 50 ms slice): seat `i`'s prompt of `words[i]` words (six tokens a word) is seated once the chunk
/// `seated_after[i]` (seat, offset) of an earlier seat has run, in a call or a run, then every request is answered. The
/// calls and the runs (each its one written chunk), as `(seat, offset)`.
fn seats_seated_late(words: &[usize], seated_after: &[Option<(u32, u64)>]) -> Late {
    let scripts: Vec<Vec<u32>> = (0..words.len())
        .map(|seat| (0..6).map(|step| ((seat + step) % 2) as u32).collect())
        .collect();
    let steps = ScriptedSteps::new(Vec::new())
        .holding(scripts)
        .packing_prefill()
        .running_chunks(Some(1))
        .pausing_prefill_per_token(Duration::from_millis(1))
        .pausing_decode(Duration::from_millis(2))
        .on_virtual_time()
        .cutting_passes(3)
        .cutting_packed_passes();
    let mut world = ConcurrentWorld::over(steps).expect("a world");
    world.serving.set_prefill_slice(Duration::from_millis(50));
    world.serving.set_rules(&crate::concurrent::BackendRules {
        chunk_run: true,
        decode_gap: Some(Duration::from_millis(250)),
        prompt_cut: Some(100),
        prefill_call_rows: 512,
        packed_cut: Some(tenta_schedule::planner::PackedCut {
            runs: 4,
            least: 32,
            seats: 4,
            burst_lead: usize::MAX,
            led_whole: usize::MAX,
        }),
        ..crate::concurrent::BackendRules::UNBATCHED
    });
    // a run stops at its first chunk: only that one was written
    let ran = |world: &ConcurrentWorld, chunk: (u32, u64)| {
        let steps = world.steps.borrow();
        steps
            .prefill_calls
            .iter()
            .flat_map(|call| call.iter())
            .chain(steps.chunk_run_calls.iter().filter_map(|run| run.first()))
            .any(|c| (c.0, c.1) == chunk)
    };
    for (seat, (&words, &after)) in words.iter().zip(seated_after).enumerate() {
        if let Some(chunk) = after {
            for _ in 0..1_000 {
                if ran(&world, chunk) {
                    break;
                }
                world.advance().expect("a turn before the next seating");
            }
            assert!(ran(&world, chunk), "seat {seat} waited for {chunk:?}");
        }
        world
            .seat(&prompt_of(words))
            .unwrap_or_else(|_| panic!("request {seat}"));
    }
    for _ in 0..10_000 {
        let advanced = world.advance().expect("a turn");
        if advanced == Turn::Idle || world.serving.in_flight() == 0 {
            break;
        }
    }
    assert_eq!(
        world.serving.take_answers().len(),
        words.len(),
        "every request answers"
    );
    let steps = world.steps.borrow();
    let of = |calls: &[Vec<(u32, u64, usize, bool)>]| -> Vec<Vec<(u32, u64)>> {
        calls
            .iter()
            .map(|call| call.iter().map(|chunk| (chunk.0, chunk.1)).collect())
            .collect()
    };
    let runs = of(&steps.chunk_run_calls)
        .into_iter()
        .map(|mut run| {
            run.truncate(1);
            run
        })
        .collect();
    Late {
        calls: of(&steps.prefill_calls),
        runs,
        written: steps
            .order
            .iter()
            .filter(|step| step.1 == super::StepKind::Prefill)
            .map(|step| step.0)
            .collect(),
    }
}

/// What [`seats_seated_late`] left: the packed calls and the runs (each its one written chunk), as `(seat, offset)`, and
/// the seat of every prompt chunk in the order the executor wrote them.
struct Late {
    calls: Vec<Vec<(u32, u64)>>,
    runs: Vec<Vec<(u32, u64)>>,
    written: Vec<u32>,
}

/// **A lead never survives a decoder or another seat's progress** (the review of 7438bef29, its H): A (1,800 tokens)
/// writes a chunk alone, B (2,100) is seated and A leads, writing its second chunk alone, then D (72) is seated,
/// shorter than A's rest by more than one call's rows (a near-tie leaves the started head leading). D's chunk ends the
/// lead: D is packed beside A and B, decodes, and every chunk A writes from then on rides beside B's,
/// where a remembered leader went on writing A alone and shut B out beside D's decode.
///
/// **Mutation.** The leader remembered past another seat's chunk (7438bef29's `head_leads`): this fails.
#[test]
fn a_lead_ends_once_another_seat_writes_or_decodes() {
    let Late { calls, runs, .. } =
        seats_seated_late(&[300, 350, 12], &[None, Some((0, 0)), Some((0, 128))]);
    // A's chunks after the lead ended: never alone, always beside B's, which has prompt left until after A's last
    let alone: Vec<_> = calls
        .iter()
        .chain(&runs)
        .filter(|call| {
            call.iter()
                .any(|&(seat, offset)| seat == 0 && offset >= 256)
                && call.iter().all(|&(seat, _)| seat != 1)
        })
        .collect();
    assert!(alone.is_empty(), "calls {calls:?} runs {runs:?}");
    assert!(
        calls
            .iter()
            .any(|call| call.contains(&(2, 0)) && call.contains(&(1, 0))),
        "D was not packed beside the burst: calls {calls:?} runs {runs:?}"
    );
}

/// **A carried prompt never takes the lead from a much shorter newcomer** (the review of 7438bef29, its M1): A (1,800
/// tokens) writes a chunk alone, then B (72) is seated. B's prompt is shorter than A's rest by more than one call's
/// rows, so the lead's head is B, never the carried seat a call promotes, and A has written, so nothing leads: B's
/// chunk rides beside A's next. A slice carries a seat across turns only where it paused for a decode round, and a
/// decoder already ends any lead (the H of the same review), so this holds the order as a second guard; it names no
/// mutation of its own.
#[test]
fn a_carried_prompt_never_leads_ahead_of_a_much_shorter_newcomer() {
    let Late { calls, runs, .. } = seats_seated_late(&[300, 12], &[None, Some((0, 0))]);
    assert!(
        calls
            .iter()
            .any(|call| call.contains(&(0, 128)) && call.contains(&(1, 0))),
        "calls {calls:?} runs {runs:?}"
    );
}

/// **A started head keeps the lead over a near-tie** (the eight own 64K prompts of 2026-12-15, within 330 tokens of
/// each other): A (1,800 tokens) writes a chunk alone, then B and C (1,620 each, shorter than A's rest by 52 tokens)
/// are seated. A stays the head, leads, and its whole prompt is written before any chunk of B's or C's, where B, the
/// fewest left by 52 tokens, took the head and, A started, nothing led until the slices' order reached it.
///
/// **Mutation.** The head always the first of the slices' order: B is written before A's last chunk and this fails.
#[test]
fn a_started_head_keeps_the_lead_over_a_near_tie() {
    let late = seats_seated_late(&[300, 270, 270], &[None, Some((0, 0)), None]);
    let last_of_a = late
        .written
        .iter()
        .rposition(|&seat| seat == 0)
        .expect("A's chunks");
    let first_of_others = late
        .written
        .iter()
        .position(|&seat| seat != 0)
        .expect("a chunk of B or C");
    assert!(
        last_of_a < first_of_others,
        "written {:?} calls {:?} runs {:?}",
        late.written,
        late.calls,
        late.runs
    );
}
