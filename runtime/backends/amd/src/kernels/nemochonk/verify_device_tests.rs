// =============================================================================
// File: verify_device_tests.rs
// Description: Rows of a loaded NemoChonk target that may be taken back, on two real cards: the bits of as many steps, whatever stays of them and whoever runs beside.
// Example: cargo test --release -p tenta-backend-amd nemochonk::verify_device_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

use super::NANO;
use super::block_device_tests::UNIT_FILE;
use super::decode_device_tests::{coded, own};
use super::device_tests::{digest, loaded_under};
use super::prompt::SeatPrompt;
use super::round::{StepAnswer, StepAsk, StepToken};
use super::step::MOST_STEP_SEATS;
use super::target::{NemochonkTarget, StepAsked};
use super::unsure::{FEW_ROWS, LENT_ROWS, UNSURE_ROWS};
use crate::kernels::qwen::JudgedProposal;
use std::collections::BTreeMap;
use std::time::{Duration, Instant};
use tenta_device::plugin::repr::{
    DraftProposalRepr, GreedyPickRepr, SPECULATIVE_KEPT, SampledPickRepr, SamplingParamsRepr,
    SpeculativePickRepr,
};

/// The tokens every seat goes on by.
const STEPS: usize = 9;

/// How many tokens a seat holds before them: around the ends of the cards' runs and of a block, and on both sides of the
/// position from which the index chooses.
fn length(seat: usize) -> usize {
    match seat {
        0..8 => [1, 15, 16, 17, 31, 32, 33, 64][seat],
        8..16 => [2041, 2042, 2043, 2044, 2046, 2047, 2048, 2400][seat - 8],
        _ => 40 + 37 * (seat - 16),
    }
}

/// The same for seats around position 8,192, and one far in front of it.
fn far_length(seat: usize) -> usize {
    [8188, 8190, 8192, 300][seat]
}

/// The token of a seat's step.
const fn token(seat: usize, step: usize) -> u32 {
    (1000 + 77 * seat + 13 * step) as u32
}

fn filled(target: &mut NemochonkTarget, seats: usize) {
    filled_to(target, seats, length);
}

fn filled_to(target: &mut NemochonkTarget, seats: usize, length: fn(usize) -> usize) {
    for seat in 0..seats {
        target.reset(seat).unwrap();
        let ids = own(seat, length(seat));
        target.prompt_block(seat, &ids, false).unwrap();
    }
}

fn row_of(seat: usize, token: u32) -> StepAsked {
    StepAsked {
        seat,
        token: StepToken::Given(token),
        ask: StepAsk::Row,
        left: None,
    }
}

/// The seats whose state is compared, for the host reads a card's memory slowly. A wrong state of another one shows in the
/// rows behind it.
const WATCHED: [usize; 7] = [0, 7, 11, 14, 15, 16, 31];

/// The digests of what every seat answers over its steps, and of what the watched ones hold behind them.
struct Known {
    /// How many tokens a seat holds in front of its steps.
    length: fn(usize) -> usize,
    rows: Vec<Vec<String>>,
    states: Vec<Vec<[u8; 32]>>,
}

fn states(target: &mut NemochonkTarget, seats: usize) -> Vec<Vec<[u8; 32]>> {
    // The host reads the cards' memory by itself, and rows that stay may be on their way into the records.
    target.settle();
    let watched = WATCHED.into_iter().filter(|&seat| seat < seats);
    watched
        .map(|seat| target.state_digests(seat).unwrap())
        .collect()
}

fn known(target: &mut NemochonkTarget, seats: usize, length: fn(usize) -> usize) -> Known {
    filled_to(target, seats, length);
    let mut rows = vec![Vec::new(); seats];
    for step in 0..STEPS {
        let asked = (0..seats).map(|seat| (seat, token(seat, step)));
        let answers = target.decode(&asked.collect::<Vec<_>>()).unwrap();
        for (rows, answer) in rows.iter_mut().zip(answers) {
            rows.push(digest(&answer.expect("a row of numbers")));
        }
    }
    let states = states(target, seats);
    Known {
        length,
        rows,
        states,
    }
}

/// The most rows of a call where two of them wait at once.
const CALL_ROWS: usize = UNSURE_ROWS / 2;

/// Runs of up to `most` rows, of which some stay, in calls of up to [`CALL_ROWS`] rows, two of which wait at once.
fn tried(target: &mut NemochonkTarget, known: &Known, (most, turn): (usize, usize)) {
    let (seats, length) = (known.rows.len(), known.length);
    filled_to(target, seats, length);
    let mut held = vec![0; seats];
    for round in 0.. {
        let going = (0..seats).map(|at| (at * 7 + round) % seats);
        let going = going.filter(|&seat| held[seat] < STEPS);
        // How many rows a seat runs, and how many of them stay: none of a run, all of it, and what lies between.
        let runs = going.map(|seat| {
            let rows = 1 + (seat * 5 + round * 3 + turn) % most;
            let kept = match rows {
                1 => 1,
                _ => (seat + round * 2 + turn) % (rows + 1),
            };
            (seat, rows, kept.min(STEPS - held[seat]))
        });
        let mut runs = runs.collect::<Vec<_>>().into_iter();
        let mut next = runs.next();
        if next.is_none() {
            break;
        }
        while next.is_some() {
            let mut calls = Vec::new();
            for _ in 0..2 {
                let mut call = Vec::new();
                let mut rows = 0;
                while let Some(run) = next.filter(|run| rows + run.1 <= CALL_ROWS) {
                    rows += run.1;
                    call.push(run);
                    next = runs.next();
                }
                calls.push(call);
            }
            calls.retain(|call| !call.is_empty());
            for call in &calls {
                let asked = call.iter().flat_map(|&(seat, rows, kept)| {
                    let from = held[seat];
                    (0..rows).map(move |at| {
                        let id = if at < kept {
                            token(seat, from + at)
                        } else {
                            90_000 + at as u32
                        };
                        row_of(seat, id)
                    })
                });
                let answers = target.verify(&asked.collect::<Vec<_>>(), &[]).unwrap();
                let mut answers = answers.into_iter().map(StepAnswer::row);
                for &(seat, rows, kept) in call {
                    for at in 0..rows {
                        let row = answers.next().unwrap().expect("a row of numbers");
                        if at < kept {
                            let step = held[seat] + at;
                            assert_eq!(
                                digest(&row),
                                known.rows[seat][step],
                                "seat {seat}, step {step}: row {at} of {rows} in round {round}"
                            );
                        }
                    }
                }
                assert!(answers.next().is_none());
            }
            // The seat's own rows wait, so it takes nothing else.
            let (first, ..) = calls[0][0];
            assert!(target.decode(&[(first, 1)]).is_err());
            for call in calls.iter().rev() {
                let kept = call.iter().map(|&(seat, _, kept)| (seat, kept));
                target.keep(&kept.collect::<Vec<_>>()).unwrap();
                for &(seat, _, kept) in call {
                    held[seat] += kept;
                    assert_eq!(target.position(seat), length(seat) + held[seat]);
                }
            }
        }
    }
    for ((seat, state), known) in WATCHED.iter().zip(states(target, seats)).zip(&known.states) {
        assert_eq!(state, *known, "seat {seat}");
    }
}

/// Whatever a seat runs at once and whatever stays of it, it answers and holds what its steps leave, in rounds with 31 other
/// seats of other lengths on both sides of the choice, and a step goes on from there.
#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"]
fn rows_that_stay_are_as_many_steps() {
    let clock = Instant::now();
    let mut target = coded(UNIT_FILE, MOST_STEP_SEATS, 3072);
    assert!(target.verify(&[row_of(0, 1)], &[]).is_err(), "no room yet");
    target.tries().unwrap();
    eprintln!("loaded: {:.1} s", clock.elapsed().as_secs_f64());
    let known = known(&mut target, MOST_STEP_SEATS, length);
    eprintln!("the steps: {:.1} s", clock.elapsed().as_secs_f64());
    let behind = (0..MOST_STEP_SEATS)
        .map(|seat| (seat, 7))
        .collect::<Vec<_>>();
    let digests = |rows: super::prompt::VocabularyRows| {
        { rows.into_iter() }
            .map(|row| digest(&row.unwrap()))
            .collect::<Vec<_>>()
    };
    let step = digests(target.decode(&behind).unwrap());
    for way in [(4, 1), (8, 2)] {
        let clock = Instant::now();
        tried(&mut target, &known, way);
        assert_eq!(
            digests(target.decode(&behind).unwrap()),
            step,
            "a step behind them"
        );
        eprintln!(
            "runs of up to {}: {:.1} s",
            way.0,
            clock.elapsed().as_secs_f64()
        );
    }
}

/// The same for seats that go past 8,192 positions inside a run, whose rows choose among many more of them.
#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"]
fn far_rows_that_stay_are_as_many_steps() {
    const SEATS: usize = 4;
    let mut target = coded(UNIT_FILE, SEATS, 8448);
    target.tries().unwrap();
    let known = known(&mut target, SEATS, far_length);
    for way in [(4, 1), (4, 2), (8, 0)] {
        tried(&mut target, &known, way);
    }
}

/// Seats have the memory that rows of a verify wait in as soon as they are short of it, but not while rows wait there. The host
/// counts on it before. What a verify answers does not tell whether its memory went and came back. While the seats have it all,
/// also those that have ended, a few seats verify in room of their own, and a verify past that is refused with no seat moved.
/// A budget with too little for the wide room lends the narrow one until there is enough.
#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"]
fn seats_take_the_memory_of_waiting_rows() {
    const DRAFTING: usize = 3;
    // Too little for every seat, also with nothing lent.
    const BUDGET: u64 = 560 << 20;
    let shape = (MOST_STEP_SEATS, 3072);
    let (mut target, _) = loaded_under(UNIT_FILE, usize::MAX, true, shape, Some(BUDGET));
    target.tries().unwrap();
    let known = known(&mut target, DRAFTING, length);
    let supply = [target.record_supply().0, target.blocks()[1]];
    for turn in 0..3 {
        let clock = Instant::now();
        assert!(target.lend().unwrap());
        eprintln!("lent in {:.2} ms", clock.elapsed().as_secs_f64() * 1e3);
        assert_eq!([target.record_supply().0, target.blocks()[1]], supply);
        tried(&mut target, &known, (4, turn));

        // A row waits, so its memory stays, and the seats have what is left beside it.
        target.verify(&[row_of(0, 1)], &[]).unwrap();
        let mut rest = DRAFTING..MOST_STEP_SEATS;
        let refused = rest.find(|&seat| !target.acquire(seat).unwrap());
        let refused = refused.expect("a budget that is short of a seat");
        assert!(target.steps.lent().is_some());
        target.keep(&[(0, 0)]).unwrap();
        let clock = Instant::now();
        assert!(target.acquire(refused).unwrap());
        eprintln!(
            "seat {refused} has the memory back in {:.2} ms",
            clock.elapsed().as_secs_f64() * 1e3
        );
        assert!(target.steps.lent().is_none());
        let state = target.state_digests(0).unwrap();
        while target
            .acquire(rest.next().expect("a seat too many"))
            .unwrap()
        {}
        assert!(!target.lend().unwrap());
        // No request goes on with any of these seats, and a caller is told what they would have to give.
        assert!(target.tries_owed() > 0);
        let crowd = [row_of(0, 1); FEW_ROWS + 1];
        assert!(target.verify(&crowd, &[]).is_err());
        assert_eq!(target.state_digests(0).unwrap(), state);
        tried(&mut target, &known, (4, turn));
        assert!(target.steps.lent().is_none());
        // Seat by seat the memory comes back: first enough for the narrow room, then for the wide one in its place.
        let mut rooms = Vec::new();
        for seat in (DRAFTING..MOST_STEP_SEATS).rev() {
            target.retire(seat).unwrap();
            if target.lend().unwrap() && rooms.last() != Some(&target.tries_rows()) {
                rooms.push(target.tries_rows());
                tried(&mut target, &known, (4, turn));
            }
        }
        assert_eq!(rooms, [LENT_ROWS[1], LENT_ROWS[0]]);
    }
}

/// Rows that wait and prompts keep apart. A seat takes no prompt until it is said what stays of its rows, and a verify of a
/// seat whose prompt stopped behind a layer drops that prompt. What both leave is what the seat has alone.
#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"]
fn waiting_rows_and_prompts_keep_apart() {
    const SEATS: usize = 2;
    const HELD: usize = 300;
    let mut target = coded(UNIT_FILE, SEATS, 2048);
    target.tries().unwrap();
    let ids = (0..SEATS).map(|seat| own(seat, 1200)).collect::<Vec<_>>();
    let run = |seat: usize| SeatPrompt {
        seat,
        tokens: &ids[seat][HELD..],
        last: true,
        left: None,
        before: None,
        kept: None,
    };
    let last = |target: &mut NemochonkTarget, seat: usize| {
        let row = target.prompt(&[run(seat)], None).unwrap().unwrap();
        digest(&row.into_iter().next().unwrap().expect("a row of numbers"))
    };
    let state = |target: &NemochonkTarget, seat: usize| target.state_digests(seat).unwrap();
    let fill = |target: &mut NemochonkTarget| {
        for (seat, ids) in ids.iter().enumerate() {
            target.reset(seat).unwrap();
            target.prompt_block(seat, &ids[..HELD], false).unwrap();
        }
    };
    // Alone: the first seat steps twice and goes on with its prompt, the second one only with its prompt.
    fill(&mut target);
    let steps = (0..2).map(|at| {
        let row = target.decode(&[(0, token(0, at))]).unwrap().remove(0);
        digest(&row.expect("a row of numbers"))
    });
    let steps = steps.collect::<Vec<_>>();
    let stepped = state(&target, 0);
    let known = [last(&mut target, 0), last(&mut target, 1)];

    // The rows of the first seat, by steps or by a verify, with no prompt and over one that stopped: its own, or another's.
    let stops = Some(Duration::ZERO);
    let asked = (0..3).map(|at| row_of(0, token(0, at))).collect::<Vec<_>>();
    let mut wrong = Vec::new();
    for prompts in [&[][..], &[1], &[0, 1]] {
        for verify in [false, true] {
            fill(&mut target);
            let runs = prompts.iter().map(|&seat| run(seat)).collect::<Vec<_>>();
            for _ in 0..if runs.is_empty() { 0 } else { 2 } {
                assert!(target.prompt(&runs, stops).unwrap().is_none());
            }
            let rows = if verify {
                target.verify(&asked, &[]).unwrap()
            } else {
                let rows = asked[..2].iter();
                rows.map(|row| target.step(&[*row]).unwrap().remove(0))
                    .collect()
            };
            let rows = rows.into_iter().take(2);
            let rows = rows.map(|answer| digest(&answer.row().expect("a row of numbers")));
            for (at, (row, step)) in rows.zip(&steps).enumerate() {
                if row != *step {
                    wrong.push((prompts, verify, at));
                }
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "(stopped prompts, a verify, the row): {wrong:?}"
    );
    for left in [None, stops] {
        for runs in [vec![run(0)], vec![run(1), run(0)]] {
            assert!(target.prompt(&runs, left).is_err(), "its rows wait");
        }
    }
    assert_eq!([0, 1].map(|seat| target.position(seat)), [HELD; 2]);
    assert_eq!(
        last(&mut target, 1),
        known[1],
        "a prompt beside waiting rows"
    );
    target.keep(&[(0, 2)]).unwrap();
    // The cards still take the rows into the record, which the host reads past their queues.
    target.settle();
    assert_eq!(state(&target, 0), stepped);
    assert_eq!(last(&mut target, 0), known[0], "a prompt behind kept rows");
}

/// A run whose seat meets a value that is no number answers none from there on, and a seat that keeps such a row has ended.
/// What is refused moves nothing.
#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"]
fn a_run_with_no_number_ends_alone() {
    const SEATS: usize = 4;
    let mut target = coded(UNIT_FILE, SEATS, 256);
    target.tries().unwrap();
    let asked = (0..SEATS).flat_map(|seat| (0..3).map(move |at| row_of(seat, token(seat, at))));
    let asked = asked.collect::<Vec<_>>();
    let all = (0..SEATS).map(|seat| (seat, 3)).collect::<Vec<_>>();
    let rows = |answers: Vec<StepAnswer>| {
        let rows = answers.into_iter().map(StepAnswer::row);
        rows.map(|row| row.map(|row| digest(&row)))
            .collect::<Vec<_>>()
    };
    filled(&mut target, SEATS);
    let known = rows(target.verify(&asked, &[]).unwrap());
    assert!(known.iter().all(Option::is_some));
    for wrong in [&[(0, 4)][..], &[(0, 1), (0, 1)], &[(SEATS, 1)]] {
        assert!(target.keep(wrong).is_err());
    }
    assert!(target.verify(&asked[..3], &[]).is_err(), "its rows wait");
    target.keep(&all).unwrap();
    assert!(target.keep(&all).is_err(), "they were kept");
    for (rank, ill) in [(0, 2), (1, 1)] {
        filled(&mut target, SEATS);
        target.spoil(rank, ill).unwrap();
        let answers = rows(target.verify(&asked, &[]).unwrap());
        for (at, (answer, known)) in answers.iter().zip(&known).enumerate() {
            assert_eq!(
                answer,
                if at / 3 == ill { &None } else { known },
                "row {at}"
            );
        }
        target.keep(&all).unwrap();
        for seat in 0..SEATS {
            assert_eq!(target.ended(seat), seat == ill);
            assert_eq!(target.position(seat), length(seat) + 3);
        }
        let again = rows(target.verify(&asked, &[]).unwrap());
        assert!(
            again
                .iter()
                .enumerate()
                .all(|(at, row)| row.is_none() == (at / 3 == ill))
        );
        target.keep(&all).unwrap();
    }
}

/// A verify whose picks are made on the card answers what the definitions make of its rows: a proposed token that stays or
/// another one drawn in its place, a plain draw behind the last one, and the greedy pick beside them.
#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"]
fn proposals_are_judged_as_the_definition_judges_them() {
    const SEATS: usize = 5;
    const DEPTH: usize = 4;
    let mut target = coded(UNIT_FILE, SEATS, 256);
    target.tries().unwrap();
    filled(&mut target, SEATS);
    let asked = (0..SEATS * DEPTH).map(|at| row_of(at / DEPTH, token(at / DEPTH, at % DEPTH)));
    let mut asked = asked.collect::<Vec<_>>();
    let none = (0..SEATS).map(|seat| (seat, 0)).collect::<Vec<_>>();
    let rows = target.verify(&asked, &[]).unwrap();
    let rows = rows
        .into_iter()
        .map(|answer| answer.row().expect("a row of numbers"))
        .collect::<Vec<_>>();
    target.keep(&none).unwrap();
    let mut verdicts = [0_usize; 2];
    for turn in 0..6_u64 {
        let params = |at: usize| SamplingParamsRepr {
            temperature: [0.7, 1., 1.6][at % 3],
            top_p: [1., 0.95][at % 2],
            top_k: [0, 40][usize::from(at % 5 == 4)],
            soft_cap: 0.,
            seed: 1_000_003 * turn + (at / DEPTH) as u64,
            position: (at % DEPTH) as u64,
        };
        // The row's best token, which mostly stays, or one far behind it.
        let proposed = |at: usize| {
            let best = GreedyPickRepr::of_row(&rows[at]).token;
            let far = (at as u64 + turn) % 4 == 3;
            DraftProposalRepr::point(if far { (best + 1000) % 100_000 } else { best })
        };
        for (at, row) in asked.iter_mut().enumerate() {
            row.ask = if at / DEPTH == SEATS - 1 {
                StepAsk::Greedy
            } else if at % DEPTH == DEPTH - 1 {
                StepAsk::Sampled(params(at))
            } else {
                let judge = JudgedProposal::of(&proposed(at), &params(at), NANO.vocabulary);
                StepAsk::Judged(params(at), judge.expect("a proposal to judge"))
            };
        }
        let answers = target.verify(&asked, &[]).unwrap();
        target.keep(&none).unwrap();
        for (at, (answer, row)) in answers.iter().zip(&rows).enumerate() {
            match answer {
                StepAnswer::Greedy(pick) => assert_eq!(*pick, GreedyPickRepr::of_row(row)),
                StepAnswer::Sampled(pick) => {
                    assert_eq!(*pick, SampledPickRepr::of_row(row, &params(at)));
                }
                StepAnswer::Judged(pick) => {
                    let known = SpeculativePickRepr::of_row(row, &params(at), Some(&proposed(at)));
                    assert_eq!(*pick, known, "row {at} in turn {turn}");
                    verdicts[usize::from(pick.verdict == SPECULATIVE_KEPT)] += 1;
                }
                StepAnswer::Row(_) | StepAnswer::NoNumber => panic!("row {at}: no pick"),
            }
        }
    }
    eprintln!("diagnostic: {verdicts:?} proposals drawn anew and kept");
    assert!(verdicts.iter().all(|&count| count > 0));
}

/// How long a verify takes and how long the host has with what stays, by the seats and their rows. A diagnostic, not a
/// benchmark: no server is involved.
#[test]
#[ignore = "a rate: opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"]
fn the_pace_of_verifies() {
    let mut target = coded(UNIT_FILE, MOST_STEP_SEATS, 4096);
    target.tries().unwrap();
    for seat in 0..MOST_STEP_SEATS {
        let ids = own(seat, 1000 + seat);
        target.prompt_block(seat, &ids, false).unwrap();
    }
    for (seats, depth) in [
        (1, 1),
        (1, 2),
        (1, 4),
        (2, 4),
        (4, 4),
        (8, 2),
        (8, 4),
        (16, 4),
        (32, 1),
        (32, 2),
        (32, 3),
        (32, 4),
    ] {
        let mut times = BTreeMap::<&str, Vec<f64>>::new();
        assert!(depth * seats <= UNSURE_ROWS);
        for round in 0..48 {
            let mut asked = Vec::new();
            for seat in 0..seats {
                asked.extend((0..depth).map(|at| StepAsked {
                    ask: StepAsk::Greedy,
                    ..row_of(seat, token(seat, round + at))
                }));
            }
            let clock = Instant::now();
            target.verify(&asked, &[]).unwrap();
            let verified = clock.elapsed();
            let kept = (0..seats).map(|seat| (seat, depth)).collect::<Vec<_>>();
            target.keep(&kept).unwrap();
            let told = clock.elapsed();
            target.settle();
            let whole = clock.elapsed();
            if round >= 8 {
                let mut note = |name, time: std::time::Duration| {
                    times
                        .entry(name)
                        .or_default()
                        .push(time.as_secs_f64() * 1e3);
                };
                note("verify", verified);
                note("keep", told - verified);
                note("until it is kept", whole - told);
            }
        }
        let medians = times.iter_mut().map(|(name, times)| {
            times.sort_by(f64::total_cmp);
            format!("{name} {:.3}", times[times.len() / 2])
        });
        let medians = medians.collect::<Vec<_>>().join(", ");
        eprintln!("diagnostic: {seats} seats of {depth} rows, median ms: {medians}");
    }
}

/// Far behind that, over a text in which nothing repeats: a check of any width answers the rows of as many steps, a step goes
/// on behind it and behind refused rows, and the widest blocks of a prompt leave the state of the narrow ones.
#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"]
fn deep_rows_are_as_many_steps() {
    const TAIL: usize = 6;
    let row = |answer: StepAnswer| digest(&answer.row().expect("a row of numbers"));
    let mut target = coded(UNIT_FILE, 1, 32_768);
    target.tries().unwrap();
    for length in [12_000, 29_000] {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let ids = (0..length + TAIL + 1).map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            1000 + (state >> 20) as u32 % 60_000
        });
        let ids = ids.collect::<Vec<_>>();
        let (prompt, tail) = ids.split_at(length);
        let fill = |target: &mut NemochonkTarget, most: usize| {
            target.reset(0).unwrap();
            for ids in prompt.chunks(most) {
                target.prompt_block(0, ids, false).unwrap();
            }
            target.settle();
        };
        let step = |target: &mut NemochonkTarget, at: usize| {
            let mut rows = target.decode(&[(0, tail[at])]).unwrap();
            digest(&rows.remove(0).expect("a row of numbers"))
        };
        fill(&mut target, length);
        let wide = target.state_digests(0).unwrap();
        let most = target.most_rows();
        fill(&mut target, most);
        assert_eq!(target.state_digests(0).unwrap(), wide, "{length} tokens");
        let known = (0..=TAIL)
            .map(|at| step(&mut target, at))
            .collect::<Vec<_>>();
        for rows in [1, 2, 4, TAIL] {
            fill(&mut target, length);
            let asked = tail[..rows].iter().map(|&token| row_of(0, token));
            let answers = target.verify(&asked.collect::<Vec<_>>(), &[]).unwrap();
            let answers = answers.into_iter().map(row).collect::<Vec<_>>();
            assert_eq!(answers, known[..rows], "{rows} rows behind {length}");
            target.keep(&[(0, rows)]).unwrap();
            assert_eq!(step(&mut target, rows), known[rows]);
        }
        fill(&mut target, length);
        for at in [0, 2] {
            let asked = [tail[at], tail[at + 1], 77_777, 88_888, 99_999, 66_666];
            let answers = target
                .verify(&asked.map(|token| row_of(0, token)), &[])
                .unwrap();
            let answers = answers.into_iter().take(2).map(row).collect::<Vec<_>>();
            assert_eq!(answers, known[at..at + 2], "beside refused rows");
            target.keep(&[(0, 2)]).unwrap();
        }
        assert_eq!(step(&mut target, 4), known[4], "behind refused rows");
    }
}
