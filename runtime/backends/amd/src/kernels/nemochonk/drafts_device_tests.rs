// =============================================================================
// File: drafts_device_tests.rs
// Description: A loaded NemoChonk target with its own prediction head on two real cards: drafted texts against plain ones, drafts beside others against drafts alone, and the pace of both.
// Example: cargo test --release -p tenta-backend-amd nemochonk::drafts_device_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

use super::block_device_tests::UNIT_FILE;
use super::decode_device_tests::{coded, own};
use super::drafts::{DRAFTS, HEAD_ROWS, HEAD_SEATS, HeadRun, Readout, Readouts, SPARE_READOUTS};
use super::head_device_tests::published;
use super::prompt::SeatPrompt;
use super::round::{StepAnswer, StepAsk, StepToken};
use super::step::{MOST_STEP_ROWS, MOST_STEP_SEATS};
use super::target::{NemochonkTarget, StepAsked};
use super::unsure::UNSURE_ROWS;
use crate::memory::MemoryBuffer;
use std::time::{Duration, Instant};
use tenta_pool_runtime::head_drafts::{HeadTokens, READ_ROWS, SEAT_READOUTS};

/// So many seats that two prompts may leave the head every row of a ring: with fewer it gets a part, and no ring is ever full.
const FULL_RING_SEATS: usize = (2 * READ_ROWS).div_ceil(SEAT_READOUTS);

fn with_head(seats: usize, positions: usize) -> (NemochonkTarget, MemoryBuffer) {
    let mut target = coded(UNIT_FILE, seats, positions);
    target.tries().unwrap();
    let (head, image, _) = published(&target.grid.cards_mut().last_mut().unwrap().runner);
    let clock = Instant::now();
    target.attach_head(&head, image.va()).unwrap();
    println!("attached in {:.2} s", clock.elapsed().as_secs_f64());
    (target, image)
}

/// The best token of a row.
fn best(row: &[f32]) -> u32 {
    let most = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    row.iter().position(|own| *own == most).unwrap() as u32
}

fn picks(answers: Vec<StepAnswer>) -> Vec<u32> {
    let pick = |answer| match answer {
        StepAnswer::Greedy(pick) => pick.token,
        _ => panic!("no pick"),
    };
    answers.into_iter().map(pick).collect()
}

/// What a test keeps of a seat for the head.
struct Drafting {
    taken: usize,
    /// The rows the head has not read.
    owed: Vec<(u32, Option<Readout>)>,
    /// The readout of the last position, and the token behind it.
    last: Readout,
    next: u32,
    text: Vec<u32>,
}

/// Runs the prompts, all of them in one call, and answers their first tokens and, where asked, what the head is to read.
fn prompted(
    target: &mut NemochonkTarget,
    prompts: &[Vec<u32>],
    reads: bool,
) -> Vec<(u32, Vec<Readout>)> {
    let places = prompts.iter().enumerate().map(|(seat, ids)| {
        target.reset(seat).unwrap();
        reads.then(|| {
            // As a served prompt: the head goes on from one readout where too few places are free.
            target
                .readouts(ids.len().min(READ_ROWS), SPARE_READOUTS)
                .or_else(|| target.readouts(1, 0))
                .unwrap()
        })
    });
    let places = places.collect::<Vec<_>>();
    let runs = prompts.iter().zip(&places).enumerate();
    let runs = runs.map(|(seat, (tokens, places))| SeatPrompt {
        seat,
        tokens,
        last: true,
        left: places.as_ref().map(Readouts::left),
        kept: None,
    });
    let rows = target
        .prompt(&runs.collect::<Vec<_>>(), None)
        .unwrap()
        .unwrap();
    let rows = rows.into_iter().zip(places);
    rows.map(|(row, places)| {
        let places = places.map_or_else(Vec::new, Readouts::each);
        (best(&row.expect("a row of numbers")), places)
    })
    .collect()
}

/// `count` tokens of every seat by plain steps.
fn plain(target: &mut NemochonkTarget, prompts: &[Vec<u32>], count: usize) -> Vec<Vec<u32>> {
    let first = prompted(target, prompts, false);
    let mut texts = first
        .into_iter()
        .map(|(token, _)| vec![token])
        .collect::<Vec<_>>();
    for _ in 1..count {
        let rows = texts.iter().enumerate().map(|(seat, text)| StepAsked {
            seat,
            token: StepToken::Given(*text.last().unwrap()),
            ask: StepAsk::Greedy,
            left: None,
        });
        let answers = target.step(&rows.collect::<Vec<_>>()).unwrap();
        for (text, pick) in texts.iter_mut().zip(picks(answers)) {
            text.push(pick);
        }
    }
    texts
}

/// Seats whose prompts have run and whose heads have read all but the last rows.
fn drafting(target: &mut NemochonkTarget, prompts: &[Vec<u32>]) -> Vec<Drafting> {
    let first = prompted(target, prompts, true);
    let seats = prompts.iter().zip(first).map(|(ids, (next, readouts))| {
        let from = ids.len() - readouts.len();
        let before = readouts.iter().cloned().map(Some);
        let start = (from == 0).then_some((ids[0], None));
        let owed = start
            .into_iter()
            .chain(ids[from + 1..].iter().copied().zip(before));
        Drafting {
            taken: 0,
            owed: owed.collect(),
            last: readouts.last().unwrap().clone(),
            next,
            text: vec![next],
        }
    });
    let mut seats = seats.collect::<Vec<_>>();
    for (seat, own) in seats.iter_mut().enumerate() {
        while own.owed.len() > DRAFTS {
            let rows = own
                .owed
                .drain(..own.owed.len().min(HEAD_ROWS))
                .collect::<Vec<_>>();
            let run = HeadRun {
                ring: seat,
                taken: own.taken,
                rows: rows
                    .iter()
                    .map(|(token, before)| (*token, before.as_ref()))
                    .collect(),
                wants: 0,
                ends: true,
            };
            let read = HeadTokens::to_the_length(Vec::new(), 0);
            assert_eq!(target.draft(&[run]).unwrap(), [read]);
            own.taken += rows.len();
        }
    }
    seats
}

fn run_of(seat: usize, own: &Drafting, wants: usize, ends: bool) -> HeadRun<'_> {
    let rows = own
        .owed
        .iter()
        .map(|(token, before)| (*token, before.as_ref()));
    HeadRun {
        ring: seat,
        taken: own.taken,
        rows: rows.chain([(own.next, Some(&own.last))]).collect(),
        wants,
        ends,
    }
}

/// How the rounds of [`drafted`] went: all of them, and the times and the tokens of those that every seat was in.
#[derive(Default)]
struct Pace {
    rounds: usize,
    full: usize,
    tokens: usize,
    draft: Duration,
    whole: Duration,
}

/// `count` tokens of every seat, of which `wants` says how many each round drafts, and `ends` whether an unsure head drafts
/// fewer.
fn drafted(
    target: &mut NemochonkTarget,
    prompts: &[Vec<u32>],
    count: usize,
    ends: bool,
    wants: impl Fn(usize, usize) -> usize,
) -> (Vec<Vec<u32>>, Pace) {
    let mut seats = drafting(target, prompts);
    let mut pace = Pace::default();
    while seats.iter().any(|own| own.text.len() < count) {
        let going = seats
            .iter()
            .enumerate()
            .filter(|(_, own)| own.text.len() < count);
        let going = going.map(|(seat, _)| seat).collect::<Vec<_>>();
        let began = Instant::now();
        let mut told = vec![None; going.len()];
        for (going, all) in going.chunks(HEAD_SEATS).zip(told.chunks_mut(HEAD_SEATS)) {
            let runs = going
                .iter()
                .map(|&seat| run_of(seat, &seats[seat], wants(seat, pace.rounds), ends));
            let runs = runs.filter(|run| run.wants > 0).collect::<Vec<_>>();
            if runs.is_empty() {
                continue;
            }
            for (run, own) in runs.iter().zip(target.draft(&runs).unwrap()) {
                assert!(!own.no_number && own.tokens.len() <= run.wants);
                assert!(ends || own.tokens.len() == run.wants);
                let at = going.iter().position(|&seat| seat == run.ring).unwrap();
                all[at] = Some(own.tokens);
            }
        }
        for (&seat, told) in going.iter().zip(&told) {
            // The head has read the owed rows and the next token's. What it read behind them is written over.
            if told.is_some() {
                seats[seat].taken += seats[seat].owed.len() + 1;
            }
        }
        let read = told.iter().map(Option::is_some).collect::<Vec<_>>();
        let drafts = told.into_iter().map(Option::unwrap_or_default);
        let drafts = drafts.collect::<Vec<_>>();
        let draft = began.elapsed();
        let mut asked = Vec::new();
        let mut left = Vec::new();
        for (&seat, drafts) in going.iter().zip(&drafts) {
            let places = target.readouts(1 + drafts.len(), 0).unwrap();
            assert_eq!(places.rows(), 1 + drafts.len());
            let tokens = [seats[seat].next].into_iter().chain(drafts.iter().copied());
            let own = places.left();
            asked.push(
                tokens
                    .enumerate()
                    .map(|(row, token)| StepAsked {
                        seat,
                        token: StepToken::Given(token),
                        ask: StepAsk::Greedy,
                        left: Some(own.part(row..row + 1)),
                    })
                    .collect::<Vec<_>>(),
            );
            left.push(places.each());
        }
        let mut answers = Vec::new();
        let mut call = Vec::new();
        for (at, rows) in asked.iter().enumerate() {
            call.extend_from_slice(rows);
            let next = asked.get(at + 1).map_or(UNSURE_ROWS + 1, Vec::len);
            if call.len() + next > UNSURE_ROWS {
                answers.extend(picks(target.verify(&call).unwrap()));
                call.clear();
            }
        }
        let mut answers = answers.into_iter();
        let mut kept = Vec::new();
        for (((&seat, drafts), left), read) in going.iter().zip(&drafts).zip(left).zip(read) {
            let picks = answers.by_ref().take(left.len()).collect::<Vec<_>>();
            let held = drafts
                .iter()
                .zip(&picks)
                .take_while(|(draft, pick)| draft == pick)
                .count();
            kept.push((seat, 1 + held));
            let own = &mut seats[seat];
            if read {
                own.owed.clear();
            } else {
                own.owed.push((own.next, Some(own.last.clone())));
            }
            own.owed
                .extend((0..held).map(|at| (drafts[at], Some(left[at].clone()))));
            own.last = left[held].clone();
            own.next = picks[held];
            own.text.extend(&picks[..=held]);
        }
        target.keep(&kept).unwrap();
        pace.rounds += 1;
        if kept.len() == seats.len() {
            pace.full += 1;
            pace.tokens += kept.iter().map(|(_, rows)| rows).sum::<usize>();
            pace.draft += draft;
            pace.whole += began.elapsed();
        }
    }
    let texts = seats.into_iter().map(|mut own| {
        own.text.truncate(count);
        own.text
    });
    (texts.collect(), pace)
}

/// Prompts of mixed lengths, one of them on both sides of the position from which the index chooses.
fn prompts(seats: usize) -> Vec<Vec<u32>> {
    let length = |seat: usize| match seat % 8 {
        0 => 38,
        1 => 2040 + seat,
        2 => 1,
        3 => 700 + 13 * seat,
        4 => 255 + seat / 8,
        _ => 60 + 29 * seat,
    };
    (0..seats).map(|seat| own(seat, length(seat))).collect()
}

/// Seats that draft to uneven depths have the texts of plain steps, also where an unsure head ends a draft, and a seat's draft is
/// the same alone and beside others.
#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf and its prediction head"]
fn drafted_texts_are_the_plain_ones() {
    const COUNT: usize = 40;
    let (mut target, _image) = with_head(MOST_STEP_SEATS, 4096);
    let prompts = prompts(MOST_STEP_SEATS);
    let known = plain(&mut target, &prompts, COUNT);
    for (seats, ends) in [
        (1, false),
        (5, true),
        (MOST_STEP_SEATS, true),
        (MOST_STEP_SEATS, false),
    ] {
        let depth = |seat: usize, round: usize| {
            if seats == 1 {
                DRAFTS
            } else {
                (seat + round) % (DRAFTS + 1)
            }
        };
        let (texts, pace) = drafted(&mut target, &prompts[..seats], COUNT, ends, depth);
        for (seat, (text, known)) in texts.iter().zip(&known).enumerate() {
            assert_eq!(
                text,
                known,
                "seat {seat} of {seats}, {} tokens",
                prompts[seat].len()
            );
        }
        println!(
            "{seats} seats, ended by the head {ends}: {COUNT} tokens each in {} rounds",
            pace.rounds
        );
    }
    // A draft's rows take the places of the oldest ones in a full ring, so each side drafts behind prompts read anew.
    let [alone, together] = [1, MOST_STEP_SEATS].map(|beside| {
        let seats = drafting(&mut target, &prompts);
        let runs = seats
            .iter()
            .enumerate()
            .map(|(seat, own)| run_of(seat, own, 1 + seat % DRAFTS, seat % 2 == 0));
        let runs = runs.collect::<Vec<_>>();
        let told = runs.chunks(beside).map(|runs| target.draft(runs).unwrap());
        told.collect::<Vec<_>>().concat()
    });
    for (seat, (alone, together)) in alone.iter().zip(&together).enumerate() {
        assert_eq!(alone, together, "seat {seat}");
    }
}

/// A draft whose tokens are refused leaves rows in the ring of its seat. The next draft does not read them, also where they took
/// the places of rows long read: the same draft twice behind each other has the same bits, on both sides of a full ring.
#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf and its prediction head"]
fn a_refused_draft_is_never_read() {
    let (mut target, _image) = with_head(FULL_RING_SEATS, 6144);
    for length in [900, READ_ROWS + 1, READ_ROWS + 300, 5000] {
        let seats = drafting(&mut target, &[own(0, length)]);
        let run = run_of(0, &seats[0], DRAFTS, false);
        let read = run.taken + run.rows.len();
        assert_eq!(read, (length + 1).min(READ_ROWS), "behind {length} tokens");
        let [first, again] = [(); 2].map(|()| {
            let told = target
                .draft(&[run_of(0, &seats[0], DRAFTS, false)])
                .unwrap();
            (told, target.shares(DRAFTS).unwrap())
        });
        assert_eq!(first, again, "behind {length} tokens");
    }
}

/// Two seats write the same text while their rings go round. One has a draft refused before every token, the other drafts nothing.
/// Whatever the refused rows covered, both draft alike at the end of it, to the bit.
#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf and its prediction head"]
fn a_ring_forgets_its_refused_drafts() {
    const ROUNDS: usize = 60;
    let (mut target, _image) = with_head(FULL_RING_SEATS, 4096);
    let prompt = own(0, READ_ROWS - ROUNDS / 2);
    let mut seats = drafting(&mut target, &[prompt.clone(), prompt.clone()]);
    for own in &seats {
        assert_eq!(own.taken + own.owed.len(), prompt.len());
    }
    for _ in 0..ROUNDS {
        for (seat, wants) in [(0, DRAFTS), (1, 0)] {
            let run = run_of(seat, &seats[seat], wants, false);
            target.draft(&[run]).unwrap();
        }
        let left = [(); 2].map(|()| target.readouts(1, 0).unwrap());
        let rows = seats.iter().zip(&left).enumerate();
        let rows = rows.map(|(seat, (own, left))| StepAsked {
            seat,
            token: StepToken::Given(own.next),
            ask: StepAsk::Greedy,
            left: Some(left.left()),
        });
        let answers = target.step(&rows.collect::<Vec<_>>()).unwrap();
        for ((own, pick), left) in seats.iter_mut().zip(picks(answers)).zip(left) {
            own.taken += own.owed.len() + 1;
            own.owed.clear();
            own.last = left.each().remove(0);
            own.next = pick;
            own.text.push(pick);
        }
    }
    assert_eq!(seats[0].text, seats[1].text);
    let told = [0, 1].map(|seat| {
        let run = run_of(seat, &seats[seat], DRAFTS, false);
        let told = target.draft(&[run]).unwrap();
        (told, target.shares(DRAFTS).unwrap())
    });
    assert_eq!(told[0], told[1]);
}

/// How many scripts a run with uneven depths builds, and what one costs the host.
#[test]
#[ignore = "a diagnostic: opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf and its prediction head"]
fn uneven_drafts_build_scripts() {
    let (mut target, _image) = with_head(MOST_STEP_SEATS, 4096);
    for seats in [2, 8, 32] {
        let prompts = (0..seats)
            .map(|seat| own(seat, 400 + 11 * seat))
            .collect::<Vec<_>>();
        for _ in 0..2 {
            target.steps.built = Default::default();
            let uneven = |seat: usize, round: usize| (seat * 5 + round * 3) % (DRAFTS + 1);
            let (_, pace) = drafted(&mut target, &prompts, 64, false, uneven);
            let (built, took) = target.steps.built;
            println!(
                "diagnostic: {seats} seats, uneven: {built} scripts built in {} rounds, {:.2} ms each, {:.2} ms a round of {:.2} ms",
                pace.rounds,
                took.as_secs_f64() * 1e3 / built.max(1) as f64,
                took.as_secs_f64() * 1e3 / pace.rounds as f64,
                pace.whole.as_secs_f64() * 1e3 / pace.rounds as f64,
            );
        }
    }
}

/// How fast seats decode by the depth of their drafts, over a text the model goes on with, and where the head ends them. The
/// rounds that every seat is in count, those behind a seat's end do not.
#[test]
#[ignore = "a rate: opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf and its prediction head"]
fn the_pace_of_drafts() {
    const COUNT: usize = 160;
    let (mut target, _image) = with_head(MOST_STEP_SEATS, 4096);
    for seats in [1, 2, 4, 8, 16, 32] {
        let prompts = (0..seats)
            .map(|seat| own(seat, 400 + 11 * seat))
            .collect::<Vec<_>>();
        let arms = (1..=DRAFTS).map(|depth| (depth, false));
        let arms = arms.chain([(DRAFTS.min(3), true), (DRAFTS, true)]);
        for (depth, ends) in arms.filter(|(depth, _)| seats * (1 + depth) <= MOST_STEP_ROWS) {
            let (_, pace) = drafted(&mut target, &prompts, COUNT, ends, |_, _| depth);
            let tokens = pace.tokens as f64;
            let each = |time: Duration| time.as_secs_f64() * 1e3 / pace.full as f64;
            println!(
                "diagnostic: {seats} seats, {depth} deep, ended by the head {ends}: {:.1} tok/s, {:.2} tokens a round and seat, draft {:.2} ms, verify {:.2} ms, round {:.2} ms",
                tokens / pace.whole.as_secs_f64(),
                tokens / pace.full as f64 / seats as f64,
                each(pace.draft),
                each(pace.whole - pace.draft),
                each(pace.whole),
            );
        }
    }
}

/// What the readouts of a round cost while no seat drafts: rounds that leave none, that leave each row by a copy of its own, and
/// that leave all rows by one copy, in turns, each with the next round queued.
#[test]
#[ignore = "a rate: opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf and its prediction head"]
fn the_pace_of_rounds_beside_a_resting_head() {
    const ROUNDS: usize = 40;
    const TURNS: usize = 10;
    const ARMS: [&str; 3] = ["none", "each", "together"];
    let (mut target, _image) = with_head(MOST_STEP_SEATS, 4096);
    for seats in [8, 16, 32] {
        let prompts = (0..seats)
            .map(|seat| own(seat, 300 + 11 * seat))
            .collect::<Vec<_>>();
        let first = prompted(&mut target, &prompts, false);
        let mut next = first.iter().map(|(token, _)| *token).collect::<Vec<_>>();
        let mut kept = std::collections::VecDeque::new();
        let mut took = [const { Vec::new() }; ARMS.len()];
        for turn in 0..TURNS * ARMS.len() {
            let arm = match (turn / ARMS.len()) % 2 {
                0 => turn % ARMS.len(),
                _ => ARMS.len() - 1 - turn % ARMS.len(),
            };
            let mut round = |target: &NemochonkTarget, token: &dyn Fn(usize) -> StepToken| {
                let places = match arm {
                    0 => None,
                    // Every other place, so that no two rows lie behind each other.
                    1 => target.readouts(2 * seats, 0),
                    _ => target.readouts(seats, 0),
                };
                let left = places.as_ref().map(Readouts::left);
                let apart = left.map_or(0, |left| left.rows() / seats);
                assert_eq!(apart, arm % 2 * 2 + arm / 2, "too few places are free");
                let rows = (0..seats).map(|seat| StepAsked {
                    seat,
                    token: token(seat),
                    ask: StepAsk::Greedy,
                    left: left.map(|left| left.part(seat * apart..seat * apart + 1)),
                });
                let rows = rows.collect::<Vec<_>>();
                kept.push_back(places);
                // A round that lands has at most one other behind it.
                if kept.len() > 4 {
                    kept.pop_front();
                }
                rows
            };
            let rows = round(&target, &|seat| StepToken::Given(next[seat]));
            let clock = Instant::now();
            target.start(&rows).unwrap();
            for _ in 1..ROUNDS {
                let rows = round(&target, &StepToken::Picked);
                target.start(&rows).unwrap();
                target.finish().unwrap();
            }
            next = picks(target.finish().unwrap().0);
            took[arm].push(clock.elapsed().as_secs_f64() * 1e3 / ROUNDS as f64);
        }
        for (name, took) in ARMS.iter().zip(&mut took) {
            took.sort_by(f64::total_cmp);
            println!(
                "diagnostic: {seats} seats, readouts {name}: median {:.3} ms a round, from {:.3} to {:.3}",
                (took[TURNS / 2 - 1] + took[TURNS / 2]) / 2.,
                took[0],
                took[TURNS - 1],
            );
        }
    }
}

/// The cards' own time of every stage of one drafted round: the head's passes, the verify, and the rows that stay (a diagnostic).
#[test]
#[ignore = "a diagnostic: opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf and its prediction head"]
fn the_stages_of_drafts() {
    crate::diagnostics::gpu_stamps();
    crate::diagnostics::timing_grid();
    crate::diagnostics::gpu_timeline(0);
    let (mut target, _image) = with_head(MOST_STEP_SEATS, 4096);
    for (seats, depth) in [(1, 3), (8, 1), (16, 1), (16, 2), (32, 1)] {
        let prompts = (0..seats)
            .map(|seat| own(seat, 400 + 11 * seat))
            .collect::<Vec<_>>();
        let (_, pace) = drafted(&mut target, &prompts, 40, false, |seat, round| {
            if (seat, round) == (0, 10) {
                eprintln!("ROUND seats={seats} depth={depth}");
                crate::kernels::restart_gpu_stamps();
            }
            depth
        });
        eprintln!("ENDED seats={seats} depth={depth} rounds={}", pace.rounds);
    }
}
