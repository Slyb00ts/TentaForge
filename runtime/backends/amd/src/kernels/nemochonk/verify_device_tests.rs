// =============================================================================
// File: verify_device_tests.rs
// Description: Rows of a loaded NemoChonk target that may be taken back, on two real cards: the bits of as many steps, whatever stays of them and whoever runs beside.
// Example: cargo test --release -p tenta-backend-amd nemochonk::verify_device_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

use super::NANO;
use super::block_device_tests::UNIT_FILE;
use super::decode_device_tests::{coded, own};
use super::device_tests::digest;
use super::prompt::SeatPrompt;
use super::round::{StepAnswer, StepAsk, StepToken};
use super::script::spoiled;
use super::step::MOST_STEP_SEATS;
use super::target::{NemochonkTarget, StepAsked};
use super::unsure::UNSURE_ROWS;
use crate::kernels::qwen::JudgedProposal;
use crate::memory::MemoryBuffer;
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
    runs_that_stay(coded(UNIT_FILE, MOST_STEP_SEATS, 3072));
}

pub(super) fn runs_that_stay(mut target: NemochonkTarget) {
    let clock = Instant::now();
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
    let known = known(&mut target, SEATS, far_length);
    for way in [(4, 1), (4, 2), (8, 0)] {
        tried(&mut target, &known, way);
    }
}

/// Words that are no number in any width a card reads, over the memory that planes share in turn. They lie there in every step
/// and in every pass of the head while this lives, wherever nothing in that memory is alive.
pub(super) struct Spoiled(Vec<MemoryBuffer>);

impl Spoiled {
    /// Chooses for no more than `rows` rows at once.
    pub(super) fn over(target: &mut NemochonkTarget, rows: usize) -> Self {
        const BYTES: usize = 32 << 20;
        let words = [0xff, 0xff, 0xff, 0x7f].repeat(BYTES / 4);
        let sources = target.grid.cards_mut().iter_mut().map(|card| {
            let mut source = card.runner.allocate_device(BYTES as u64).unwrap();
            source.write(0, &words).unwrap();
            source
        });
        let own = Self(sources.collect());
        let ranges = own.0.iter().map(|own| own.va()..own.va() + BYTES as u64);
        spoiled::from(ranges.collect(), rows);
        Self::rebuilt(target);
        own
    }

    pub(super) fn end(self, target: &mut NemochonkTarget) {
        spoiled::from(Vec::new(), usize::MAX);
        Self::rebuilt(target);
    }

    fn rebuilt(target: &mut NemochonkTarget) {
        target.settle();
        target.steps.forget_scripts();
        if let Some(head) = &mut target.head {
            head.forget_scripts();
        }
    }
}

/// The best token of a row.
fn best(row: &[f32]) -> u32 {
    let most = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    row.iter().position(|own| *own == most).unwrap() as u32
}

/// **Planes that share memory never live at the same time.** On the first card the vocabulary rows lie over what the layers
/// use, on the second one the scores of a choice over what the attention and the heads write. Words that are no number are laid
/// over that memory between the last reader of the one and the first writer of the other, both ways, in every layer: steps of
/// one row and of a seat each, chained steps, and checks of 64 and 96 rows, have the bits of every seat alone without them, on both sides of
/// the position from which the index chooses, also where the choice takes turns. Rounds of 128 seats:
/// `a_seat_among_more_than_32_is_the_seat_alone`.
///
/// **Mutation caught:** a plane that is read past such a place and lies in the shared memory (the note names three).
#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"]
fn planes_in_one_place_are_never_alive_together() {
    const RUN: usize = UNSURE_ROWS / MOST_STEP_SEATS;
    const CHAINED: usize = 5;
    let mut target = coded(UNIT_FILE, MOST_STEP_SEATS, 3072);
    let alone = |target: &mut NemochonkTarget| {
        let seats = (0..MOST_STEP_SEATS).map(|seat| {
            let rows = (0..RUN).map(|at| {
                let row = target.decode(&[(seat, token(seat, at))]).unwrap().remove(0);
                let row = row.expect("a row of numbers");
                (digest(&row), best(&row))
            });
            rows.collect::<Vec<_>>()
        });
        seats.collect::<Vec<_>>()
    };
    filled(&mut target, MOST_STEP_SEATS);
    let known = alone(&mut target);
    let held = states(&mut target, MOST_STEP_SEATS);
    // The seats' own texts, each alone, for steps that go on from picks no host has seen.
    filled(&mut target, MOST_STEP_SEATS);
    let told = (0..MOST_STEP_SEATS).map(|seat| {
        let mut next = token(seat, 0);
        let rows = (0..CHAINED).map(|_| {
            let row = target.decode(&[(seat, next)]).unwrap().remove(0);
            let row = row.expect("a row of numbers");
            next = best(&row);
            (digest(&row), next)
        });
        rows.collect::<Vec<_>>()
    });
    let told = told.collect::<Vec<_>>();
    let left = states(&mut target, MOST_STEP_SEATS);
    for turn in [usize::MAX, 5] {
        let spoiled = Spoiled::over(&mut target, turn);
        filled(&mut target, MOST_STEP_SEATS);
        assert_eq!(alone(&mut target), known, "a row alone, turns of {turn}");
        assert_eq!(states(&mut target, MOST_STEP_SEATS), held);

        filled(&mut target, MOST_STEP_SEATS);
        for at in 0..RUN {
            let asked = (0..MOST_STEP_SEATS).map(|seat| (seat, token(seat, at)));
            let rows = target.decode(&asked.collect::<Vec<_>>()).unwrap();
            for (seat, (row, known)) in rows.into_iter().zip(&known).enumerate() {
                let row = digest(&row.expect("a row of numbers"));
                assert_eq!(row, known[at].0, "seat {seat}, step {at}, turns of {turn}");
            }
        }
        assert_eq!(states(&mut target, MOST_STEP_SEATS), held);

        // Two steps on the cards at once: the next one's planes lie where the vocabulary rows of the one before are picked from.
        filled(&mut target, MOST_STEP_SEATS);
        for at in 0..=CHAINED {
            if at < CHAINED {
                let rows = (0..MOST_STEP_SEATS).map(|seat| StepAsked {
                    seat,
                    token: match at {
                        0 => StepToken::Given(token(seat, 0)),
                        _ => StepToken::Picked(seat),
                    },
                    ask: match at + 1 {
                        CHAINED => StepAsk::Row,
                        _ => StepAsk::Greedy,
                    },
                    left: None,
                });
                target.start(&rows.collect::<Vec<_>>()).unwrap();
            }
            if at == 0 {
                continue;
            }
            assert_eq!(target.under_way(), if at < CHAINED { 2 } else { 1 });
            let (answers, _) = target.finish().unwrap();
            assert_eq!(answers.len(), MOST_STEP_SEATS);
            for (seat, answer) in answers.into_iter().enumerate() {
                let (row, pick) = &told[seat][at - 1];
                let same = match answer {
                    StepAnswer::Greedy(own) => own.token == *pick,
                    answer => digest(&answer.row().expect("a row of numbers")) == *row,
                };
                assert!(same, "seat {seat}, chained step {at}, turns of {turn}");
            }
        }
        assert_eq!(states(&mut target, MOST_STEP_SEATS), left, "chained steps");

        // Whole rows of the last of each run, for a check answers no more of them, and the picks of those in front.
        for rows in [2, RUN] {
            filled(&mut target, MOST_STEP_SEATS);
            let asked = (0..MOST_STEP_SEATS).flat_map(|seat| {
                (0..rows).map(move |at| StepAsked {
                    ask: if at + 1 < rows {
                        StepAsk::Greedy
                    } else {
                        StepAsk::Row
                    },
                    ..row_of(seat, token(seat, at))
                })
            });
            let asked = asked.collect::<Vec<_>>();
            assert_eq!(asked.len(), rows * MOST_STEP_SEATS);
            let answers = target.verify(&asked, &[]).unwrap();
            for (at, answer) in answers.into_iter().enumerate() {
                let (seat, step) = (at / rows, at % rows);
                let (row, pick) = &known[seat][step];
                let same = match answer {
                    StepAnswer::Greedy(own) => own.token == *pick,
                    answer => digest(&answer.row().expect("a row of numbers")) == *row,
                };
                assert!(same, "seat {seat}, row {step} of {rows}, turns of {turn}");
            }
            let kept = (0..MOST_STEP_SEATS).map(|seat| (seat, rows));
            target.keep(&kept.collect::<Vec<_>>()).unwrap();
            for at in rows..RUN {
                let asked = (0..MOST_STEP_SEATS).map(|seat| (seat, token(seat, at)));
                target.decode(&asked.collect::<Vec<_>>()).unwrap();
            }
            assert_eq!(states(&mut target, MOST_STEP_SEATS), held, "{rows} rows");
        }
        spoiled.end(&mut target);
    }
}

/// A check of all the rows that have room, in front of a prompt that stands behind a layer and of one that begins. They write
/// where its rows wait as soon as it is said what stays. Every seat has what it has alone. A check of one row more is refused, and
/// moves nothing.
#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"]
fn a_full_check_and_prompts_keep_apart() {
    const RUN: usize = 8;
    const SEATS: usize = UNSURE_ROWS / RUN;
    const HELD: usize = 300;
    const WATCHED: [usize; 4] = [1, 5, 8, 11];
    let mut target = coded(UNIT_FILE, SEATS + 3, 3072);
    let prompts = [SEATS, SEATS + 1].map(|seat| (seat, own(seat, 1900)));
    let run = |at: usize| SeatPrompt {
        seat: prompts[at].0,
        tokens: &prompts[at].1[HELD..],
        last: true,
        left: None,
        before: None,
        kept: None,
    };
    let last = |target: &mut NemochonkTarget, at: usize| {
        let row = target.prompt(&[run(at)], None).unwrap().unwrap();
        digest(&row.into_iter().next().unwrap().expect("a row of numbers"))
    };
    let fill = |target: &mut NemochonkTarget| {
        filled(target, SEATS);
        for (seat, ids) in &prompts {
            target.reset(*seat).unwrap();
            target.prompt_block(*seat, &ids[..HELD], false).unwrap();
        }
        target.reset(SEATS + 2).unwrap();
        target
            .prompt_block(SEATS + 2, &own(SEATS + 2, 40), false)
            .unwrap();
    };
    let step = |target: &mut NemochonkTarget, seat: usize, at: usize| {
        let row = target.decode(&[(seat, token(seat, at))]).unwrap().remove(0);
        row.expect("a row of numbers")
    };
    // None of a run stays, all of it, and what lies between.
    let stays = |seat: usize| (seat * 5) % (RUN + 1);
    let left = |target: &mut NemochonkTarget| {
        target.settle();
        let states = WATCHED.map(|seat| target.state_digests(seat).unwrap());
        let behind = (0..SEATS).map(|seat| digest(&step(target, seat, stays(seat))));
        (states, behind.collect::<Vec<_>>())
    };
    fill(&mut target);
    let picks = (0..SEATS).map(|seat| {
        let rows = (0..stays(seat)).map(|at| best(&step(&mut target, seat, at)));
        rows.collect::<Vec<_>>()
    });
    let picks = picks.collect::<Vec<_>>();
    let known = left(&mut target);
    let ends = [0, 1].map(|at| last(&mut target, at));

    let asked = (0..SEATS).flat_map(|seat| {
        (0..RUN).map(move |at| StepAsked {
            ask: StepAsk::Greedy,
            ..row_of(
                seat,
                if at < stays(seat) {
                    token(seat, at)
                } else {
                    90_000 + at as u32
                },
            )
        })
    });
    let asked = asked.collect::<Vec<_>>();
    assert_eq!(asked.len(), UNSURE_ROWS);
    let more = [&asked[..], &[row_of(SEATS + 2, 1)]].concat();
    for resumed in [0, 1] {
        fill(&mut target);
        for _ in 0..3 {
            let stopped = target.prompt(&[run(resumed)], Some(Duration::ZERO));
            assert!(stopped.unwrap().is_none());
        }
        let before = WATCHED.map(|seat| target.state_digests(seat).unwrap());
        let places = (0..SEATS + 3).map(|seat| target.position(seat));
        let places = places.collect::<Vec<_>>();
        assert!(target.verify(&more, &[]).is_err(), "a row too many");
        assert!(!target.tries_wait(|_| false));
        assert_eq!(
            WATCHED.map(|seat| target.state_digests(seat).unwrap()),
            before
        );
        assert!((0..SEATS + 3).all(|seat| target.position(seat) == places[seat]));

        let answers = target.verify(&asked, &[]).unwrap();
        for (at, answer) in answers.into_iter().enumerate() {
            let (seat, row) = (at / RUN, at % RUN);
            let StepAnswer::Greedy(pick) = answer else {
                panic!("no pick");
            };
            assert!(
                picks[seat]
                    .get(row)
                    .is_none_or(|known| pick.token == *known),
                "seat {seat}, row {row}"
            );
        }
        assert!(
            target.verify(&[row_of(SEATS + 2, 1)], &[]).is_err(),
            "no room beside them"
        );
        let kept = (0..SEATS).map(|seat| (seat, stays(seat)));
        target.keep(&kept.collect::<Vec<_>>()).unwrap();
        for at in [resumed, 1 - resumed] {
            assert_eq!(
                last(&mut target, at),
                ends[at],
                "prompt {at}, {resumed} stopped"
            );
        }
        assert_eq!(left(&mut target), known, "{resumed} stopped");
    }
}

/// Rows that wait and prompts keep apart. No seat takes a prompt until it is said what stays of all rows, and a verify of a
/// seat whose prompt stopped behind a layer drops that prompt. What both leave is what the seat has alone.
#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"]
fn waiting_rows_and_prompts_keep_apart() {
    const SEATS: usize = 2;
    const HELD: usize = 300;
    let mut target = coded(UNIT_FILE, SEATS, 2048);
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
    // Rows wait where a block writes, so no prompt runs beside them, whoever's it is.
    for left in [None, stops] {
        for runs in [vec![run(0)], vec![run(1)], vec![run(1), run(0)]] {
            assert!(target.prompt(&runs, left).is_err(), "rows wait");
        }
    }
    assert_eq!([0, 1].map(|seat| target.position(seat)), [HELD; 2]);
    // The rows that stay are still on their way into a record when the next block is asked for: one that starts, and one of a
    // prompt that has stood behind a layer since before the verify.
    target.keep(&[(0, 2)]).unwrap();
    assert_eq!(last(&mut target, 1), known[1], "a prompt behind a verify");
    target.settle();
    assert_eq!(state(&target, 0), stepped);
    for _ in 0..4 {
        fill(&mut target);
        for _ in 0..3 {
            assert!(target.prompt(&[run(1)], stops).unwrap().is_none());
        }
        target.verify(&asked, &[]).unwrap();
        target.keep(&[(0, 2)]).unwrap();
        assert_eq!(last(&mut target, 1), known[1], "over a verify");
        target.settle();
        assert_eq!(state(&target, 0), stepped, "rows a block wrote over");
    }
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
    a_run_with_no_number(coded(UNIT_FILE, 4, 256));
}

/// Four seats of 256 positions, one of which ends inside a verify.
pub(super) fn a_run_with_no_number(mut target: NemochonkTarget) {
    const SEATS: usize = 4;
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
            // Turn two and three remove all simple draws from both saved scripts.
            // Their next uses restore a different mix of masks, points and cut rows.
            top_p: if turn == 2 || turn == 3 || (at + turn as usize).is_multiple_of(3) {
                0.95
            } else {
                1.
            },
            top_k: [0, 40][usize::from(at % 5 == 4)],
            soft_cap: if at == 2 || at == 7 { 3. } else { 0. },
            seed: 1_000_003 * turn + (at / DEPTH) as u64,
            position: (at % DEPTH) as u64,
        };
        // The row's best token, which mostly stays, or one far behind it.
        let proposed = |at: usize| {
            let best = GreedyPickRepr::of_row(&rows[at]).token;
            let far = (at as u64 + turn) % 4 == 3;
            if at == 8 {
                return DraftProposalRepr::drawn(
                    &[best, (best + 1) % NANO.vocabulary as u32],
                    &[1., 0.5],
                    &params(at),
                )
                .unwrap();
            }
            DraftProposalRepr::point(if far { (best + 1000) % 100_000 } else { best })
        };
        for (at, row) in asked.iter_mut().enumerate() {
            // Nano returns the whole score row for a soft cap. The host applies the cap.
            row.ask = if at == SEATS * DEPTH - 1 || params(at).soft_cap != 0. {
                StepAsk::Row
            } else if at / DEPTH == SEATS - 1 {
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
                StepAnswer::Row(answer) => assert_eq!(answer, row),
                StepAnswer::NoNumber => panic!("row {at}: no pick"),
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
        (24, 4),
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

/// A row crossing the point at which the two cards share its expert input tiles has the logits of
/// a step on its own. Ask for one full vocabulary row per seat at a time, keeping the whole group
/// in a single check even when it has more rows than fit on the host's readout page.
#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"]
fn shared_expert_tiles_preserve_every_row_across_the_boundary() {
    use super::decode::SHARED_LATENT_ROWS;

    let most = SHARED_LATENT_ROWS + 1;
    let depth = most.div_ceil(MOST_STEP_SEATS);
    let seats = most.div_ceil(depth);
    let mut target = coded(UNIT_FILE, MOST_STEP_SEATS, 3072);
    let short = |seat| 17 + seat;
    filled_to(&mut target, seats, short);
    let mut single = Vec::new();
    for at in 0..most {
        let seat = at / depth;
        let given = token(seat, at % depth);
        let mut rows = target.decode(&[(seat, given)]).unwrap();
        single.push(digest(&rows.pop().unwrap().unwrap()));
    }
    filled_to(&mut target, seats, short);
    for count in [SHARED_LATENT_ROWS - 1, SHARED_LATENT_ROWS, most] {
        let back = (0..count.div_ceil(depth))
            .map(|seat| (seat, 0))
            .collect::<Vec<_>>();
        for read in 0..depth {
            let asked = (0..count).map(|at| {
                let (seat, step) = (at / depth, at % depth);
                let mut row = row_of(seat, token(seat, step));
                if step != read {
                    row.ask = StepAsk::Greedy;
                }
                row
            });
            let answers = target.verify(&asked.collect::<Vec<_>>(), &[]).unwrap();
            assert_eq!(answers.len(), count);
            for (at, answer) in answers.into_iter().enumerate().skip(read).step_by(depth) {
                let row = answer.row().expect("a full vocabulary row");
                assert_eq!(digest(&row), single[at], "row {at} of {count}");
            }
            target.keep(&back).unwrap();
            target.settle();
        }
    }
}
