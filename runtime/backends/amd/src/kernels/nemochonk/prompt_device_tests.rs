// =============================================================================
// File: prompt_device_tests.rs
// Description: The prompts of several NemoChonk seats over a loaded target: in one block, stopped behind any layer, dropped, and with a value that is no number.
// Example: cargo test --release -p tenta-backend-amd --features amd --lib kernels::nemochonk::prompt_device_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

use super::block_device_tests::{SMALL_FILE, UNIT_FILE};
use super::decode_device_tests::{coded, own};
use super::device_tests::digest;
use super::prompt::SeatPrompt;
use super::seats::SHADOWS;
use super::step::MOST_STEP_SEATS;
use super::target::NemochonkTarget;
use std::time::{Duration, Instant};

/// What a prompt call leaves of a seat: its answer, its state and the row of the step behind it.
pub(super) type Left = (Option<String>, Vec<[u8; 32]>, String);

/// The tokens a seat holds before the call, and those it takes in it.
pub(super) type Part = (usize, usize);

/// Runs one call of `parts`, a seat each from the first on, and answers what it leaves of each. `left` is the time of each
/// part of the call; between two of them the last [`MOST_STEP_SEATS`] seats take a step, which leaves nothing of the scratch.
fn called(
    target: &mut NemochonkTarget,
    parts: &[(usize, Part)],
    left: Option<Duration>,
) -> (Vec<Left>, usize) {
    for &(seat, (first, rows)) in parts {
        target.reset(seat).unwrap();
        if first > 0 {
            let ids = own(seat, first + rows);
            target.prompt_block(seat, &ids[..first], false).unwrap();
        }
    }
    goes_on(target, parts, left)
}

/// [`called`] over seats that hold their first tokens already.
pub(super) fn goes_on(
    target: &mut NemochonkTarget,
    parts: &[(usize, Part)],
    left: Option<Duration>,
) -> (Vec<Left>, usize) {
    goes_on_keeping(target, parts, &vec![None; parts.len()], left)
}

/// [`goes_on`] with the state of each seat kept at a position inside the call, where one is named.
pub(super) fn goes_on_keeping(
    target: &mut NemochonkTarget,
    parts: &[(usize, Part)],
    kept: &[Option<usize>],
    left: Option<Duration>,
) -> (Vec<Left>, usize) {
    let own = |seat: usize, (first, rows): Part| own(seat, first + rows);
    let ids = parts.iter().map(|&(seat, part)| own(seat, part));
    let ids = ids.collect::<Vec<_>>();
    let runs = parts
        .iter()
        .zip(&ids)
        .zip(kept)
        .map(|((&(seat, (first, _)), ids), &kept)| SeatPrompt {
            seat,
            tokens: &ids[first..],
            last: seat % 3 != 1,
            left: None,
            before: None,
            kept,
        });
    let runs = runs.collect::<Vec<_>>();
    let beside = target.shape().0 - MOST_STEP_SEATS..target.shape().0;
    for seat in beside.clone() {
        target.reset(seat).unwrap();
    }
    let mut stops = 0;
    let answers = loop {
        if let Some(answers) = target.prompt(&runs, left).unwrap() {
            break answers;
        }
        stops += 1;
        for &(seat, (first, _)) in parts {
            assert_eq!(
                target.position(seat),
                first,
                "seat {seat} moved in a stopped call"
            );
        }
        let rows = beside.clone().map(|seat| (seat, (7 + stops + seat) as u32));
        let rows = target.decode(&rows.collect::<Vec<_>>()).unwrap();
        assert!(rows.iter().all(Option::is_some));
    };
    let mut all = Vec::new();
    for ((run, answer), &(seat, (first, rows))) in runs.iter().zip(answers).zip(parts) {
        assert_eq!(answer.is_some(), run.last, "seat {seat}");
        assert_eq!(target.position(seat), first + rows);
        let state = target.state_digests(seat).unwrap();
        let next = target.decode(&[(seat, 900)]).unwrap().remove(0).unwrap();
        all.push((answer.as_deref().map(digest), state, digest(&next)));
    }
    (all, stops)
}

/// A seat's answer, state and next step are what it gets alone and in one go: beside others in a block, over several blocks,
/// behind a stop at any layer, and with steps of another seat in between.
fn prompts_do_not_see_each_other(file: &str) {
    let mut target = coded(file, 9 + MOST_STEP_SEATS, 6000);
    let packs: [&[Part]; 5] = [
        &[(0, 39), (0, 1), (5, 300)],
        &[(0, 1000), (17, 900), (0, 200), (31, 40)],
        &[(2040, 20), (0, 500), (3000, 100), (0, 2100)],
        &[(0, 16); 9],
        &[(700, 3000)],
    ];
    for pack in packs {
        let parts = pack.iter().copied().enumerate().collect::<Vec<_>>();
        let alone = parts.iter().map(|&part| {
            let (mut left, _) = called(&mut target, &[part], None);
            left.remove(0)
        });
        let alone = alone.collect::<Vec<_>>();
        for left in [None, Some(Duration::ZERO), Some(Duration::from_millis(20))] {
            let (beside, stops) = called(&mut target, &parts, left);
            eprintln!("prompts: {pack:?} in {left:?}: {stops} stops");
            assert_eq!(stops > 0, left.is_some(), "{pack:?} in {left:?}");
            for (seat, (alone, beside)) in alone.iter().zip(&beside).enumerate() {
                assert_eq!(alone, beside, "seat {seat} of {pack:?} in {left:?}");
            }
        }
    }
}

#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"]
fn a_prompt_beside_others_and_behind_a_stop_is_the_one_alone() {
    prompts_do_not_see_each_other(UNIT_FILE);
}

#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"]
fn a_prompt_over_two_bit_types_beside_others_and_behind_a_stop_is_the_one_alone() {
    prompts_do_not_see_each_other(SMALL_FILE);
}

/// A stopped call that is dropped moved nobody, whatever dropped it. A call that needs more copies than there are is refused
/// with no effect.
#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"]
fn a_dropped_call_moves_no_seat() {
    let seats = SHADOWS + 1;
    let mut target = coded(UNIT_FILE, seats, 2000);
    let ids = (0..seats).map(|seat| own(seat, 900)).collect::<Vec<_>>();
    let run = |seat: usize, first: usize| SeatPrompt {
        seat,
        tokens: &ids[seat][first..],
        last: true,
        left: None,
        before: None,
        kept: None,
    };
    let held = |seat: usize| 40 + seat;
    let fill = |target: &mut NemochonkTarget| {
        for (seat, ids) in ids.iter().enumerate() {
            target.reset(seat).unwrap();
            target
                .prompt_block(seat, &ids[..held(seat)], false)
                .unwrap();
        }
    };
    fill(&mut target);
    let state = |target: &NemochonkTarget, seat: usize| target.state_digests(seat).unwrap();
    let before = (0..seats)
        .map(|seat| state(&target, seat))
        .collect::<Vec<_>>();
    let runs = (0..seats)
        .map(|seat| run(seat, held(seat)))
        .collect::<Vec<_>>();
    let short = Some(Duration::from_millis(30));
    let whole = target.prompt(&runs, None).unwrap().unwrap();
    let whole = whole
        .iter()
        .map(|row| digest(row.as_ref().unwrap()))
        .collect::<Vec<_>>();
    fill(&mut target);
    assert!(
        target.prompt(&runs, short).is_err(),
        "more copies than there are"
    );
    let pair = &runs[..2];
    for way in 0..4 {
        assert!(target.prompt(pair, short).unwrap().is_none());
        assert!(target.prompt(pair, short).unwrap().is_none());
        match way {
            0 => target.lapse(1),
            // Another call, a step, and a seat that is emptied.
            1 => assert!(target.prompt(&runs[2..3], short).unwrap().is_none()),
            2 => target.lapse(0),
            _ => {
                target.reset(1).unwrap();
                target.prompt_block(1, &ids[1][..held(1)], false).unwrap();
            }
        }
        (0..seats).for_each(|seat| target.lapse(seat));
        for (seat, before) in before.iter().enumerate() {
            assert_eq!(target.position(seat), held(seat));
            assert_eq!(&state(&target, seat), before, "seat {seat}, way {way}");
        }
    }
    let again = target.prompt(&runs, None).unwrap().unwrap();
    let again = again
        .iter()
        .map(|row| digest(row.as_ref().unwrap()))
        .collect::<Vec<_>>();
    assert_eq!(again, whole, "behind the dropped calls");
}

/// A seat whose state holds a value that is no number ends alone in a block of several, wherever its rows lie in the block,
/// whichever card met the value, and whether the call stops or not. It answers nothing until it is emptied.
#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"]
fn a_prompt_with_no_number_ends_alone() {
    let mut target = coded(UNIT_FILE, 4, 3000);
    let ids = (0..4).map(|seat| own(seat, 700)).collect::<Vec<_>>();
    let fill = |target: &mut NemochonkTarget| {
        for (seat, ids) in ids.iter().enumerate() {
            target.reset(seat).unwrap();
            target.prompt_block(seat, &ids[..20 + seat], false).unwrap();
        }
    };
    let runs = ids.iter().enumerate().map(|(seat, ids)| SeatPrompt {
        seat,
        tokens: &ids[20 + seat..],
        last: true,
        left: None,
        before: None,
        kept: None,
    });
    let runs = runs.collect::<Vec<_>>();
    fill(&mut target);
    let known = target.prompt(&runs, None).unwrap().unwrap();
    let known = known
        .iter()
        .map(|row| digest(row.as_ref().unwrap()))
        .collect::<Vec<_>>();
    let calls = [None, Some(Duration::from_millis(40))];
    let places = calls
        .iter()
        .flat_map(|&left| (0..2).flat_map(move |rank| (0..4).map(move |ill| (rank, ill, left))));
    for (rank, ill, left) in places {
        fill(&mut target);
        target.spoil(rank, ill).unwrap();
        let answers = loop {
            if let Some(answers) = target.prompt(&runs, left).unwrap() {
                break answers;
            }
        };
        for (seat, answer) in answers.iter().enumerate() {
            let expected = (seat != ill).then(|| known[seat].clone());
            assert_eq!(
                answer.as_deref().map(digest),
                expected,
                "seat {seat} beside {ill}, card {rank}, {left:?}"
            );
        }
        assert!(target.ended(ill) && target.decode(&[(ill, 1)]).unwrap()[0].is_none());
        assert_eq!(target.position(ill), 701);
        let healthy = (ill + 1) % 4;
        assert!(target.decode(&[(healthy, 1)]).unwrap()[0].is_some());
    }
}

/// How long a part of a call takes that is told to end within a time. A diagnostic, not a benchmark: no server is involved.
#[test]
#[ignore = "a rate: opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"]
fn the_pace_of_stopped_prompts() {
    let mut target = coded(UNIT_FILE, 8, 10_000);
    for rows in [1024, 512, 128] {
        for (seats, given) in [(1, 100), (1, 70), (4, 70), (1, 30)] {
            let ids = (0..seats)
                .map(|seat| own(seat, 2 * rows))
                .collect::<Vec<_>>();
            for (seat, ids) in ids.iter().enumerate() {
                target.reset(seat).unwrap();
                target.prompt_block(seat, &ids[..rows], false).unwrap();
            }
            let runs = ids.iter().enumerate().map(|(seat, ids)| SeatPrompt {
                seat,
                tokens: &ids[rows..rows + rows / seats],
                last: true,
                left: None,
                before: None,
                kept: None,
            });
            let runs = runs.collect::<Vec<_>>();
            let mut took = Vec::new();
            loop {
                let clock = Instant::now();
                let ended = target
                    .prompt(&runs, Some(Duration::from_millis(given)))
                    .unwrap();
                took.push(format!("{:.1}", clock.elapsed().as_secs_f64() * 1e3));
                if ended.is_some() {
                    break;
                }
            }
            eprintln!(
                "diagnostic stops: rows={rows} seats={seats} given_ms={given} took_ms={}",
                took.join(" ")
            );
        }
    }
}
