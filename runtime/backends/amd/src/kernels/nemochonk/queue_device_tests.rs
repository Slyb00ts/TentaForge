// =============================================================================
// File: queue_device_tests.rs
// Description: Steps of several NemoChonk seats that wait on the cards behind the one before them, against the same steps one by one.
// Example: cargo test --release -p tenta-backend-amd --features amd --lib kernels::nemochonk::queue_device_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

use super::NANO;
use super::block_device_tests::{SMALL_FILE, UNIT_FILE};
use super::decode_device_tests::{coded, own};
use super::round::{StepAnswer, StepAsk, StepToken};
use super::step::MOST_STEP_ROWS;
use super::target::{NemochonkTarget, StepAsked};
use super::verify_device_tests::Spoiled;
use std::time::Instant;
use tenta_device::plugin::repr::{GreedyPickRepr, SampledPickRepr, SamplingParamsRepr};

pub(super) const SEATS: usize = 9;
/// The seats of each round. Some join and some leave, and the order changes.
const ROUNDS: [&[usize]; 9] = [
    &[0, 1, 2, 3, 4],
    &[0, 1, 2, 3, 4, 5, 6],
    &[6, 1, 3, 0],
    &[8, 7, 6, 5, 4, 3, 2, 1, 0],
    &[8, 7, 6, 5, 4, 3, 2, 1, 0],
    &[2],
    &[2],
    &[2, 5, 8],
    &[0, 1, 2, 3, 4, 5, 6, 7, 8],
];

/// Every third seat draws its token.
fn ask(seat: usize, round: usize) -> StepAsk {
    if seat % 3 != 2 {
        return StepAsk::Greedy;
    }
    StepAsk::Sampled(SamplingParamsRepr {
        temperature: 1.1,
        top_p: 0.95,
        top_k: if seat == 2 { 40 } else { 0 },
        soft_cap: 0.,
        seed: seat as u64 * 1_000_003,
        position: round as u64,
    })
}

/// A pick as its words, and its token.
type Pick = ([u32; 4], u32);

fn greedy(pick: &GreedyPickRepr) -> Pick {
    (
        [pick.token, pick.candidates, pick.value, pick.reserved],
        pick.token,
    )
}

fn sampled(pick: &SampledPickRepr) -> Pick {
    (
        [pick.token, pick.candidates, pick.draws, pick.reserved],
        pick.token,
    )
}

fn picked(answer: &StepAnswer) -> Option<Pick> {
    match answer {
        StepAnswer::NoNumber => None,
        StepAnswer::Row(_) | StepAnswer::Judged(_) => panic!("an answer nobody asked for"),
        StepAnswer::Greedy(pick) => Some(greedy(pick)),
        StepAnswer::Sampled(pick) => Some(sampled(pick)),
    }
}

/// Every seat behind a prompt of its own length, on both sides of the choice, and its next token.
fn filled(target: &mut NemochonkTarget) -> Vec<u32> {
    for seat in 0..SEATS {
        target.reset(seat).unwrap();
        let ids = own(seat, 30 + 270 * seat);
        target.prompt_block(seat, &ids, false).unwrap();
    }
    (0..SEATS as u32).map(|seat| 700 + seat).collect()
}

/// [`SEATS`] seats of 4096 positions.
pub(super) fn queued_steps(mut target: NemochonkTarget) {
    for ill in [None, Some(3)] {
        let spoil = |target: &mut NemochonkTarget| {
            if let Some(seat) = ill {
                target.spoil(1, seat).unwrap();
            }
        };
        // One by one, with the picks of the host.
        let mut next = filled(&mut target);
        spoil(&mut target);
        let mut known = Vec::new();
        for (round, seats) in ROUNDS.iter().enumerate() {
            let rows = seats
                .iter()
                .map(|&seat| (seat, next[seat]))
                .collect::<Vec<_>>();
            let rows = target.decode(&rows).unwrap();
            let picks = seats.iter().zip(rows).map(|(&seat, row)| {
                let row = row?;
                let pick = match ask(seat, round) {
                    StepAsk::Sampled(params) => sampled(&SampledPickRepr::of_row(&row, &params)),
                    _ => greedy(&GreedyPickRepr::of_row(&row)),
                };
                next[seat] = pick.1;
                Some(pick)
            });
            known.push(picks.collect::<Vec<_>>());
        }
        let state = |target: &NemochonkTarget| {
            let seats = (0..SEATS).filter(|seat| Some(*seat) != ill);
            seats
                .map(|seat| target.state_digests(seat).unwrap())
                .collect::<Vec<_>>()
        };
        let left = state(&target);
        assert_eq!(known.iter().flatten().any(Option::is_none), ill.is_some());
        // The same with a round behind the one that runs. A seat of the round before goes on from its pick there.
        let mut next = filled(&mut target);
        spoil(&mut target);
        let mut given = Vec::new();
        for (round, seats) in ROUNDS.iter().enumerate() {
            if target.under_way() == 2 {
                let (answers, _) = target.finish().unwrap();
                let picks = answers.iter().map(picked).collect::<Vec<_>>();
                for (&seat, pick) in ROUNDS[round - 2].iter().zip(&picks) {
                    next[seat] = pick.map_or(0, |pick| pick.1);
                }
                given.push(picks);
            }
            let before = if round > 0 { ROUNDS[round - 1] } else { &[] };
            let rows = seats.iter().map(|&seat| StepAsked {
                seat,
                token: match before.iter().position(|&other| other == seat) {
                    Some(row) => StepToken::Picked(row),
                    None => StepToken::Given(next[seat]),
                },
                ask: ask(seat, round),
                left: None,
            });
            target.start(&rows.collect::<Vec<_>>()).unwrap();
        }
        assert!(target.start(&[]).is_err());
        while target.under_way() > 0 {
            given.push(target.finish().unwrap().0.iter().map(picked).collect());
        }
        assert_eq!(given, known, "with the ill seat {ill:?}");
        assert_eq!(state(&target), left, "with the ill seat {ill:?}");
    }
}

/// A round that waits on the cards behind the one before it, and goes on from its picks, leaves what the same round leaves
/// alone: the picks of both kinds, the seats, and an ill seat that ends alone.
#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"]
fn a_queued_step_is_the_step_alone() {
    queued_steps(coded(UNIT_FILE, SEATS, 4096));
}

#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"]
fn a_queued_step_over_two_bit_types_is_the_step_alone() {
    queued_steps(coded(SMALL_FILE, SEATS, 4096));
}

/// Three steps of the first `count` seats behind prompts of their own lengths, a few of them past the choice, the last one from the picks
/// of the one before: alone, or in one round and the last one queued. The answers, and what a few of the seats hold then.
fn wide(
    target: &mut NemochonkTarget,
    count: usize,
    alone: bool,
) -> (Vec<Pick>, Vec<Vec<[u8; 32]>>) {
    let far = |seat: usize| if seat % 13 == 5 { 2000 } else { 0 };
    for seat in 0..count {
        target.reset(seat).unwrap();
        let ids = own(seat, 20 + 3 * seat + far(seat));
        target.prompt_block(seat, &ids, false).unwrap();
    }
    // at most 32 rows go to the host whole, others each time
    let asks = |seat: usize, step: usize| {
        if seat % 4 == step {
            StepAsk::Row
        } else {
            ask(seat, step)
        }
    };
    let row = |seat: usize, step: usize, token: StepToken| StepAsked {
        seat,
        token,
        ask: asks(seat, step),
        left: None,
    };
    let told = |answers: &[StepAnswer]| {
        let told = answers.iter().map(|answer| match answer {
            StepAnswer::Row(row) => greedy(&GreedyPickRepr::of_row(row)),
            _ => picked(answer).unwrap(),
        });
        told.collect::<Vec<_>>()
    };
    let mut all = Vec::new();
    let mut next = (0..count as u32)
        .map(|seat| 900 + 53 * seat)
        .collect::<Vec<_>>();
    let step = |target: &mut NemochonkTarget, at: usize, next: &[u32]| {
        let rows = next.iter().enumerate();
        let rows = rows.map(|(seat, &token)| row(seat, at, StepToken::Given(token)));
        let rows = rows.collect::<Vec<_>>();
        let rows = rows.chunks(if alone { 1 } else { count });
        let answers = rows.flat_map(|rows| told(&target.step(rows).unwrap()));
        answers.collect::<Vec<_>>()
    };
    let mut keep = |picks: Vec<Pick>, next: &mut Vec<u32>| {
        *next = picks.iter().map(|pick| pick.1).collect();
        all.extend(picks);
    };
    let picks = step(target, 0, &next);
    keep(picks, &mut next);
    if alone {
        for at in [1, 2] {
            let picks = step(target, at, &next);
            keep(picks, &mut next);
        }
    } else {
        // a vocabulary row leaves no pick on the card, so its seat goes on from the host's
        let first = next.iter().enumerate();
        let first = first.map(|(seat, &token)| row(seat, 1, StepToken::Given(token)));
        target.start(&first.collect::<Vec<_>>()).unwrap();
        let second = (0..count).filter(|seat| seat % 4 != 1);
        let second = second.map(|seat| row(seat, 2, StepToken::Picked(seat)));
        target.start(&second.collect::<Vec<_>>()).unwrap();
        let picks = told(&target.finish().unwrap().0);
        keep(picks, &mut next);
        let queued = told(&target.finish().unwrap().0);
        let rest = (0..count).filter(|seat| seat % 4 == 1);
        let rest = rest.map(|seat| row(seat, 2, StepToken::Given(next[seat])));
        let rest = told(&target.step(&rest.collect::<Vec<_>>()).unwrap());
        let [mut queued, mut rest] = [queued, rest].map(Vec::into_iter);
        let picks = (0..count).map(|seat| {
            let own = if seat % 4 == 1 {
                &mut rest
            } else {
                &mut queued
            };
            own.next().unwrap()
        });
        keep(picks.collect(), &mut next);
    }
    let seats = [0, 5, 31, 32, count - 1];
    let states = seats.map(|seat| target.state_digests(seat).unwrap());
    (all, states.to_vec())
}

/// A round of more seats than the host has vocabulary rows for is one round, and gives each seat what it gets alone.
#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"]
fn a_seat_among_more_than_32_is_the_seat_alone() {
    let mut target = coded(UNIT_FILE, MOST_STEP_ROWS, 3072);
    let (alone, _) = wide(&mut target, MOST_STEP_ROWS, true);
    for count in [33, 40, 64, 97, MOST_STEP_ROWS] {
        let (picks, states) = wide(&mut target, count, false);
        for (step, picks) in picks.chunks(count).enumerate() {
            let alone = &alone[step * MOST_STEP_ROWS..][..count];
            assert_eq!(picks, alone, "{count} seats, step {step}");
        }
        assert_eq!(states, wide(&mut target, count, true).1, "{count} seats");
        eprintln!("{count} seats in one round: the bits of each alone");
    }
    // the widest rounds with words that are no number between the planes that share memory, also where the choice takes turns
    let known = wide(&mut target, MOST_STEP_ROWS, false);
    for turn in [usize::MAX, 5] {
        let spoiled = Spoiled::over(&mut target, turn);
        let own = wide(&mut target, MOST_STEP_ROWS, false);
        assert!(own == known, "turns of {turn}");
        spoiled.end(&mut target);
    }
    // more vocabulary rows than there is room for go round after round
    let rows = |step: u32| {
        let rows = (0..40).map(|seat| (seat, 70 + step + seat as u32));
        rows.collect::<Vec<_>>()
    };
    assert!(target.decode(&rows(0)).unwrap().iter().all(Option::is_some));
}

/// The vocabulary rows of a round stand until the host has read them, also where the round behind it has ended before that.
#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"]
fn a_rounds_vocabulary_rows_outlast_the_next_round() {
    let mut target = coded(UNIT_FILE, SEATS, 4096);
    let rows = |tokens: &[u32]| {
        let rows = tokens.iter().enumerate().map(|(seat, &token)| StepAsked {
            seat,
            token: StepToken::Given(token),
            ask: StepAsk::Row,
            left: None,
        });
        rows.collect::<Vec<_>>()
    };
    let words = |answers: Vec<StepAnswer>| {
        let words = answers.into_iter().map(|answer| match answer {
            StepAnswer::Row(row) => row.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
            _ => panic!("no vocabulary row"),
        });
        words.collect::<Vec<_>>()
    };
    let first = filled(&mut target);
    let second = first.iter().map(|token| token + 5000).collect::<Vec<_>>();
    let known = [&first, &second].map(|tokens| words(target.step(&rows(tokens)).unwrap()));
    assert!(known[0] != known[1]);
    filled(&mut target);
    target.start(&rows(&first)).unwrap();
    target.start(&rows(&second)).unwrap();
    target.settle();
    for (round, known) in known.iter().enumerate() {
        let landed = words(target.finish().unwrap().0);
        assert!(landed == *known, "round {round} has other rows");
    }
}

/// The time of a round by its rows, one by one and with the next one queued. A diagnostic, not a benchmark: no server is
/// involved.
#[test]
#[ignore = "a rate: opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"]
fn the_pace_of_queued_steps() {
    const TURNS: usize = 60;
    let mut target = coded(UNIT_FILE, MOST_STEP_ROWS, 4096);
    for seat in 0..MOST_STEP_ROWS {
        target
            .prompt_block(seat, &own(seat, 1000 + seat), false)
            .unwrap();
    }
    for count in [1, 2, 4, 8, 16, 32, 33, 36, 40, 48, 64, 96, 128] {
        let rows = |token: &dyn Fn(usize) -> StepToken| {
            let rows = (0..count).map(|seat| StepAsked {
                seat,
                token: token(seat),
                ask: StepAsk::Greedy,
                left: None,
            });
            rows.collect::<Vec<_>>()
        };
        let first =
            rows(&|seat| StepToken::Given((1000 + 77 * seat) as u32 % NANO.vocabulary as u32));
        let mut picks = first.clone();
        let clock = Instant::now();
        for _ in 0..TURNS {
            let answers = target.step(&picks).unwrap();
            for (row, answer) in picks.iter_mut().zip(&answers) {
                row.token = StepToken::Given(picked(answer).unwrap().1);
            }
        }
        let alone = clock.elapsed().as_secs_f64() * 1e3 / TURNS as f64;
        let clock = Instant::now();
        target.start(&first).unwrap();
        for _ in 1..TURNS {
            target.start(&rows(&StepToken::Picked)).unwrap();
            target.finish().unwrap();
        }
        target.finish().unwrap();
        let queued = clock.elapsed().as_secs_f64() * 1e3 / TURNS as f64;
        eprintln!(
            "diagnostic queued: rows={count} alone_ms={alone:.3} queued_ms={queued:.3} per_s={:.0}",
            count as f64 * 1e3 / queued
        );
    }
}
