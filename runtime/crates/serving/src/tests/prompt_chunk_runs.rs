// =============================================================================
// File: tests/prompt_chunk_runs.rs
// Description: ABI 72's prompt chunk run at the host: a lone prompt crosses as one word of its
//              pinned chunks, its chunks and answer those of one chunk a word; a prompt beside a
//              decoding seat stays one chunk a word; a stopped run's rest runs one chunk a word.
// Example: cargo test -p tenta-serving prompt_chunk_runs
// =============================================================================

//! The scripted executor records every run it was handed ([`super::ScriptedSteps::chunk_run_calls`]) and every chunk
//! it wrote ([`super::ScriptedSteps::prefilled`], [`super::ScriptedSteps::wrote`]); these tests read that record.

use super::{ConcurrentWorld, ScriptedSteps, credential};
use crate::concurrent::Turn;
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

/// [`serve`] over an executor whose handles attach only at their own end (ABI 73, a ring's).
fn serve_at_own_end(prompts: &[usize], chunk_run: bool) -> Served {
    serve_over(prompts, chunk_run, Some(None), (0, 0), true)
}

/// [`serve`] with `queued` requests told queued before every turn, and an executor whose run answers count `overcount`
/// chunks past what it held.
fn serve_with(
    prompts: &[usize],
    chunk_run: bool,
    runs: Option<Option<usize>>,
    counts: (usize, usize),
) -> Served {
    serve_over(prompts, chunk_run, runs, counts, false)
}

/// [`serve_with`] over an executor whose handles attach only at their own end where `own_end`.
fn serve_over(
    prompts: &[usize],
    chunk_run: bool,
    runs: Option<Option<usize>>,
    (queued, overcount): (usize, usize),
    own_end: bool,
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
    if own_end {
        steps = steps.sharing_at_own_end();
    }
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
    let one_a_word = serve_at_own_end(&[120], false);
    let run = serve_at_own_end(&[120], true);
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
