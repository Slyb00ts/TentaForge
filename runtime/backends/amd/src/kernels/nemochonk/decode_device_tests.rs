// =============================================================================
// File: decode_device_tests.rs
// Description: One-token steps of a loaded NemoChonk target on real cards, against its prompt blocks and the retained greedy texts.
// Example: cargo test --release -p tenta-backend-amd --features amd --lib kernels::nemochonk::decode_device_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

use super::NANO;
use super::block_device_tests::{SMALL_FILE, UNIT_FILE, apart};
use super::device_tests::{ANSWERS, SEAT, digest, loaded, loaded_over, story};
use super::matrix::CodeWidth;
use super::step::{MOST_STEP_ROWS, MOST_STEP_SEATS};
use super::target::NemochonkTarget;
use sha2::{Digest, Sha256};
use std::time::Instant;

const FILE: &str = "whole/NemoChonk-Nano-95B-A7B-Preview-UD-Q3_K_XL.gguf";

/// Tokens of a greedy text: one pick from the prompt's last row, then one from each step's.
const TEXT: usize = 256;

/// The greedy texts of the story prompt on two R9700s by prompt length, retained since the attention reads a list of
/// positions (TF-P02-142): the digest of the 256 tokens as 32-bit words, and that of the last step's row in binary64.
const TEXTS: [(usize, &str, &str); 3] = [
    (
        39,
        "f80d9fd289ea77fa9c0eb7b18fd1e5c656766104c397ee302a04480c40cec875",
        "cb66bf04e1778798b07406e31c19e39c17b198a56427a636d8c776a0c2099d31",
    ),
    (
        1024,
        "b06ef59a4879e8b2d068c948e1c0103d2286b2eabee5179cc75d601af87ff839",
        "383737569fec091819195a53127d31f10138d067f660d5d49370397891e1fb38",
    ),
    (
        1792,
        "35eb2607c944ba321a6e8e2a80e776019125005c615f8190c7a554e75df6daae",
        "fa049885719686c4a321c9a92aabfbb602b4d919a329429cbbefe749ec9b8e5a",
    ),
];

/// The first of the greatest scores.
fn greedy(row: &[f32]) -> u32 {
    let most = row.iter().copied().max_by(f32::total_cmp).unwrap();
    let place = row.iter().position(|v| v.to_bits() == most.to_bits());
    place.unwrap() as u32
}

fn hashed(bytes: impl Iterator<Item = u8>) -> String {
    let hash = Sha256::digest(bytes.collect::<Vec<_>>());
    hash.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// The row of the next token of the first seat.
fn step(target: &mut NemochonkTarget, token: u32) -> Vec<f32> {
    let mut rows = target.decode(&[(0, token)]).unwrap();
    assert_eq!(rows.len(), 1);
    rows.remove(0).expect("a row of numbers")
}

/// The retained texts, each from an empty seat. The rates are diagnostic, not a benchmark.
fn texts(target: &mut NemochonkTarget) {
    let (mut given, mut known) = (Vec::new(), Vec::new());
    for (length, tokens, scores) in TEXTS {
        target.reset(0).unwrap();
        let row = target
            .prompt_block(0, &story(length), true)
            .unwrap()
            .unwrap();
        let (_, answer) = ANSWERS.iter().find(|(of, _)| *of == length).unwrap();
        known.push([*answer, tokens, scores].map(String::from));
        let answer = digest(&row);
        let mut text = vec![greedy(&row)];
        let mut last = Vec::new();
        let clock = Instant::now();
        while text.len() < TEXT {
            last = step(target, text[text.len() - 1]);
            text.push(greedy(&last));
        }
        let ms = clock.elapsed().as_secs_f64() * 1e3 / (TEXT - 1) as f64;
        eprintln!("diagnostic: {length} tokens, then {ms:.3} ms a step");
        assert_eq!(target.position(0), length + TEXT - 1);
        let text = text.iter().flat_map(|token| token.to_le_bytes());
        let last = last.iter().flat_map(|&v| f64::from(v).to_le_bytes());
        given.push([answer, hashed(text), hashed(last)]);
    }
    assert_eq!(
        given, known,
        "the prompts' scores, the texts and their last scores"
    );
    // A prompt behind the steps starts from an empty seat and finds the cards at rest.
    target.reset(0).unwrap();
    let row = target.prompt_block(0, &story(39), true).unwrap().unwrap();
    assert_eq!(digest(&row), ANSWERS[0].1);
}

/// Greedy steps behind three prompts give the retained texts and scores.
#[test]
#[ignore = "opens /dev/kfd on every RDNA4 card and needs NemoChonk-Nano-95B-A7B-Preview-UD-Q3_K_XL.gguf"]
fn greedy_steps_give_the_retained_texts() {
    texts(&mut loaded(FILE));
}

/// The same with all recurrent heads on the first card, as where the others have no room.
#[test]
#[ignore = "opens /dev/kfd on every RDNA4 card and needs NemoChonk-Nano-95B-A7B-Preview-UD-Q3_K_XL.gguf"]
fn steps_with_the_heads_on_one_card_give_the_retained_texts() {
    let (mut target, _) = loaded_over(FILE, 1, false, (1, SEAT));
    assert_eq!(target.stepping(), 1);
    texts(&mut target);
}

/// A step is a prompt block of one row: the same scores and the same seat, wherever steps and blocks follow each other,
/// from an empty seat to a full one.
#[test]
#[ignore = "opens /dev/kfd on every RDNA4 card and needs NemoChonk-Nano-95B-A7B-Preview-UD-Q3_K_XL.gguf"]
fn steps_and_prompt_blocks_share_one_seat() {
    let mut target = loaded(FILE);
    let prompt = |target: &mut NemochonkTarget, ids: &[u32]| {
        target.prompt_block(0, ids, true).unwrap().unwrap()
    };
    // Every token by a step, from an empty seat.
    let ids = story(39);
    target.reset(0).unwrap();
    let mut row = Vec::new();
    for &id in &ids {
        row = step(&mut target, id);
    }
    assert_eq!((target.position(0), row.len()), (39, NANO.vocabulary));
    assert_eq!(digest(&row), ANSWERS[0].1);
    // Prompt, steps, prompt.
    target.reset(0).unwrap();
    prompt(&mut target, &ids[..20]);
    for &id in &ids[20..25] {
        step(&mut target, id);
    }
    let row = prompt(&mut target, &ids[25..]);
    assert_eq!(digest(&row), ANSWERS[0].1);
    // Steps against blocks of one row at the cuts of the cards' positions, and to the end of the seat. The keys and
    // values of the round before stay stored, so both rounds overwrite the same ones.
    let full = story(SEAT);
    for (start, count) in [(14, 4), (30, 4), (255, 3), (SEAT - 9, 9)] {
        let steps = &full[start..start + count];
        target.reset(0).unwrap();
        prompt(&mut target, &full[..start]);
        let blocks = steps
            .iter()
            .map(|&id| digest(&prompt(&mut target, &[id])))
            .collect::<Vec<_>>();
        let state = target.state_digests(0).unwrap();
        target.reset(0).unwrap();
        prompt(&mut target, &full[..start]);
        for (i, (&id, scores)) in steps.iter().zip(&blocks).enumerate() {
            let row = step(&mut target, id);
            assert_eq!(target.position(0), start + i + 1);
            assert_eq!(digest(&row), *scores, "position {}", start + i);
        }
        assert_eq!(target.state_digests(0).unwrap(), state, "behind {start}");
    }
    // A full seat refuses the next step and keeps what it holds.
    let state = target.state_digests(0).unwrap();
    assert_eq!(target.position(0), SEAT);
    assert!(target.decode(&[(0, 1)]).is_err());
    assert_eq!(target.position(0), SEAT);
    assert_eq!(target.state_digests(0).unwrap(), state);
    // So does a token outside the vocabulary, and the seat goes on.
    target.reset(0).unwrap();
    prompt(&mut target, &ids[..38]);
    assert!(target.decode(&[(0, NANO.vocabulary as u32)]).is_err());
    assert_eq!(target.position(0), 38);
    let row = step(&mut target, ids[38]);
    assert_eq!(digest(&row), ANSWERS[0].1);
}

/// The same where the index chooses the positions, from the last row that sees all of them on.
#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-UD-Q3_K_XL.gguf"]
fn steps_and_prompt_blocks_choose_the_same_positions() {
    let (mut target, _) = loaded_over(FILE, usize::MAX, false, (1, 5000));
    let full = story(5000);
    let prompt = |target: &mut NemochonkTarget, ids: &[u32]| {
        target.prompt_block(0, ids, true).unwrap().unwrap()
    };
    for (start, count) in [(2046, 4), (4093, 5)] {
        target.reset(0).unwrap();
        prompt(&mut target, &full[..start]);
        let steps = full[start..start + count].iter();
        let steps = steps.map(|&id| digest(&step(&mut target, id)));
        let steps = steps.collect::<Vec<_>>();
        let state = target.state_digests(0).unwrap();
        // blocks of one row, then one block of all of them
        target.reset(0).unwrap();
        prompt(&mut target, &full[..start]);
        for (i, scores) in steps.iter().enumerate() {
            let row = prompt(&mut target, &full[start + i..][..1]);
            assert_eq!(digest(&row), *scores, "position {}", start + i);
        }
        assert_eq!(target.state_digests(0).unwrap(), state, "behind {start}");
        for (cut, most) in [(start - 100, 256), (1000, 77)] {
            target.reset(0).unwrap();
            prompt(&mut target, &full[..cut]);
            let row = target.prompt_blocks_of(0, &full[cut..start + count], true, most);
            let row = digest(&row.unwrap().unwrap());
            assert_eq!(
                Some(&row),
                steps.last(),
                "{cut} positions, then {most} rows a block"
            );
            assert_eq!(target.state_digests(0).unwrap(), state, "behind {cut}");
        }
    }
}

/// Steps that read codes over a pair of cards, for `seats` seats.
pub(super) fn coded(file: &str, seats: usize, positions: usize) -> NemochonkTarget {
    let (target, _) = loaded_over(file, usize::MAX, true, (seats, positions));
    assert_eq!(
        target.most_seats(std::iter::empty()),
        MOST_STEP_ROWS,
        "the cards have no room for coded steps"
    );
    target
}

/// Steps that read codes answer as prompt blocks of one row over the same codes and the same dots of the decays do, on both
/// sides of the choice, each behind the state of its own steps before it. A block sums the experts of each card first and
/// its answer comes from the exact output matrix, so the two lie near each other and are not the same bits. In a long
/// context two experts or positions can be so nearly equal that the last bit decides between them. That moves a single
/// answer far, as it does between any two orders of the exact products, so the bound there is the median's.
/// Behind a few tokens nothing is that near. There the distance is the block's streams and attention in BF16, which a step
/// keeps in FP32: 1e-7 nats without them, up to 3.8e-3 with them. The median's bound is as wide for the same reason.
fn steps_are_near_wide_blocks(file: &str) {
    let mut target = coded(file, 2, 2600);
    target.wide_dots(true);
    let full = story(2600);
    let mut distances = Vec::new();
    for (start, count) in [(0, 3), (14, 4), (255, 3), (2046, 4), (2590, 2)] {
        target.coded_by(CodeWidth::Int8);
        for seat in 0..2 {
            target.reset(seat).unwrap();
            if start > 0 {
                target.prompt_block(seat, &full[..start], false).unwrap();
            }
        }
        target.coded_by(CodeWidth::Int16);
        for (i, &id) in full[start..start + count].iter().enumerate() {
            let block = target.prompt_block(0, &[id], true).unwrap().unwrap();
            let row = target.decode(&[(1, id)]).unwrap().remove(0).unwrap();
            let distance = apart(&block, &row);
            eprintln!("coded steps: position {}: {distance:.2e} nats", start + i);
            assert!(
                start > 14 || distance.abs() < 1e-2,
                "position {}: {distance}",
                start + i
            );
            distances.push(distance.abs());
        }
    }
    distances.sort_by(f64::total_cmp);
    let median = distances[distances.len() / 2];
    assert!(median < 1e-2, "the median distance is {median}");
}

#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"]
fn a_coded_step_is_near_a_wide_block_of_one_row() {
    steps_are_near_wide_blocks(UNIT_FILE);
}

#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-UD-Q3_K_XL.gguf"]
fn a_coded_step_of_mixed_types_is_near_a_wide_block_of_one_row() {
    steps_are_near_wide_blocks(FILE);
}

#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"]
fn a_coded_step_of_two_bit_types_is_near_a_wide_block_of_one_row() {
    steps_are_near_wide_blocks(SMALL_FILE);
}

/// How many tokens each of the seats holds before its steps: around the ends of the cards' runs and of a block, and on
/// both sides of the choice.
fn lengths() -> [usize; MOST_STEP_SEATS] {
    std::array::from_fn(|seat| match seat {
        0..8 => [1, 15, 16, 17, 31, 32, 33, 64][seat],
        8..16 => [2045, 2046, 2047, 2048, 2049, 2050, 2400, 3001][seat - 8],
        _ => 40 + 37 * (seat - 16),
    })
}

/// What a seat answers over its steps, and what it holds behind them.
pub(super) type Told = (Vec<String>, Vec<[u8; 32]>);

/// Fills every seat with its own tokens.
fn seated(target: &mut NemochonkTarget) {
    for (seat, length) in lengths().into_iter().enumerate() {
        target.reset(seat).unwrap();
        target
            .prompt_block(seat, &own(seat, length), false)
            .unwrap();
    }
}

/// The first tokens of a seat, which are no other's.
pub(super) fn own(seat: usize, length: usize) -> Vec<u32> {
    let mut ids = story(length.max(39));
    ids.truncate(length);
    ids.rotate_left(seat % length);
    ids
}

/// Three steps of every seat, those of the `n`th step in rounds of `groups[n % groups.len()]` seats. A round takes every
/// `apart`th seat, so it has gaps, is out of order and has other seats than the round before.
pub(super) fn told(target: &mut NemochonkTarget, groups: &[&[usize]], apart: usize) -> Vec<Told> {
    let mut all = vec![(Vec::new(), Vec::new()); MOST_STEP_SEATS];
    seated(target);
    for step in 0..3 {
        let mut rest = (0..MOST_STEP_SEATS).map(|i| (i * apart + step) % MOST_STEP_SEATS);
        for &count in groups[step % groups.len()].iter().cycle() {
            let seats = rest.by_ref().take(count).collect::<Vec<_>>();
            if seats.is_empty() {
                break;
            }
            let rows = seats
                .iter()
                .map(|&seat| (seat, (1000 + 77 * seat + step) as u32));
            let rows = target.decode(&rows.collect::<Vec<_>>()).unwrap();
            for (&seat, row) in seats.iter().zip(rows) {
                all[seat].0.push(digest(&row.expect("a row of numbers")));
            }
        }
    }
    for (seat, told) in all.iter_mut().enumerate() {
        told.1 = target.state_digests(seat).unwrap();
    }
    all
}

/// Seats at different positions have the logits, the state and the cache they get alone, in groups of every size.
pub(super) fn seats_do_not_see_each_other(mut target: NemochonkTarget) {
    let alone = told(&mut target, &[&[1]], 1);
    let ways: [(&[&[usize]], usize); 4] = [
        (&[&[MOST_STEP_SEATS]], 1),
        (
            &[
                &[MOST_STEP_SEATS - 1, 1],
                &[16, 8, 5, 3],
                &[MOST_STEP_SEATS],
            ],
            7,
        ),
        (&[&[3], &[2]], 11),
        (&[&[5, 3, 8, 2, 1], &[17, 9, 4, 2]], 5),
    ];
    for (groups, apart) in ways {
        let beside = told(&mut target, groups, apart);
        for (seat, (alone, beside)) in alone.iter().zip(&beside).enumerate() {
            assert_eq!(
                alone, beside,
                "seat {seat} in rounds of {groups:?}, {apart} apart"
            );
        }
    }
}

#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"]
fn a_seat_has_the_bits_it_gets_alone() {
    seats_do_not_see_each_other(coded(UNIT_FILE, MOST_STEP_SEATS, 3072));
}

#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"]
fn a_seat_over_two_bit_types_has_the_bits_it_gets_alone() {
    seats_do_not_see_each_other(coded(SMALL_FILE, MOST_STEP_SEATS, 3072));
}

#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-UD-Q3_K_XL.gguf"]
fn a_seat_over_mixed_types_has_the_bits_it_gets_alone() {
    seats_do_not_see_each_other(coded(FILE, MOST_STEP_SEATS, 3072));
}

/// Rounds in which so many rows choose their positions and the others see all of theirs, the long ones spread over the round
/// or behind the others: every row and every seat has the bits it gets alone.
pub(super) fn long_and_short_rows_share_a_round(mut target: NemochonkTarget) {
    for (long, count) in [(1, 8), (3, 8), (7, 8), (1, 32), (20, 32)] {
        // The states of 32 seats take minutes to read, and the second step's rows follow from them.
        let few = count == 8;
        for spread in [true, false].into_iter().take(1 + usize::from(few)) {
            let lengths = (0..count).map(|row| {
                let far = if spread {
                    row * long % count < long
                } else {
                    row >= count - long
                };
                if far { 2048 + 31 * row } else { 40 + 61 * row }
            });
            let lengths = lengths.collect::<Vec<_>>();
            assert_eq!(lengths.iter().filter(|&&n| n >= 2048).count(), long);
            let mut told = |together: usize| {
                for (seat, &length) in lengths.iter().enumerate() {
                    target.reset(seat).unwrap();
                    let ids = own(seat, length);
                    target.prompt_block(seat, &ids, false).unwrap();
                }
                let mut all = Vec::new();
                for step in 0..2 {
                    let rows = (0..count).map(|seat| (seat, (900 + 53 * seat + step) as u32));
                    for rows in rows.collect::<Vec<_>>().chunks(together) {
                        let rows = target.decode(rows).unwrap();
                        all.extend(rows.iter().map(|row| digest(row.as_ref().unwrap())));
                    }
                }
                let state = (0..count).filter(|_| few);
                let state = state.map(|seat| target.state_digests(seat).unwrap());
                (all, state.collect::<Vec<_>>())
            };
            let alone = told(1);
            assert_eq!(alone, told(count), "{long} of {count}, spread {spread}");
            println!("{long} long rows of {count}, spread {spread}: the bits of each alone");
        }
    }
}

#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"]
fn a_row_beside_longer_ones_has_the_bits_it_gets_alone() {
    long_and_short_rows_share_a_round(coded(UNIT_FILE, MOST_STEP_SEATS, 3072));
}

#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-UD-Q3_K_XL.gguf"]
fn a_row_of_mixed_types_beside_longer_ones_has_the_bits_it_gets_alone() {
    long_and_short_rows_share_a_round(coded(FILE, MOST_STEP_SEATS, 3072));
}

/// A seat whose state holds a value that is no number ends alone, on either card. A step that is refused moves no seat.
#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"]
fn a_seat_with_no_number_ends_alone() {
    the_seat_with_no_number_ends_alone(coded(UNIT_FILE, 5, 128));
}

/// The first, the middle and the last seat of a target in turn, on each card. All seats step at once, in as many rounds as it takes.
pub(super) fn the_seat_with_no_number_ends_alone(mut target: NemochonkTarget) {
    let (seats, _) = target.shape();
    let last = seats - 1;
    let length = |seat: usize| 20 + 9 * (seat % 8) + seat / 8;
    let fill = |target: &mut NemochonkTarget| {
        for seat in 0..seats {
            target.reset(seat).unwrap();
            target
                .prompt_block(seat, &own(seat, length(seat)), false)
                .unwrap();
        }
    };
    let rows = (0..seats)
        .map(|seat| (seat, 500 + seat as u32))
        .collect::<Vec<_>>();
    fill(&mut target);
    let known = target.decode(&rows).unwrap();
    let known = known
        .iter()
        .map(|row| digest(row.as_ref().unwrap()))
        .collect::<Vec<_>>();
    let state = (0..seats)
        .map(|seat| target.state_digests(seat).unwrap())
        .collect::<Vec<_>>();
    for (rank, ill) in [0, 1]
        .into_iter()
        .flat_map(|rank| [0, seats / 2, last].map(|ill| (rank, ill)))
    {
        fill(&mut target);
        target.spoil(rank, ill).unwrap();
        // Refused whole: a full seat, a token of no vocabulary, a seat twice, a seat that is none.
        for (seat, token) in [(last, NANO.vocabulary as u32), (0, 1), (seats, 1)] {
            let mut rows = rows.clone();
            rows.push((seat, token));
            rows.swap_remove(if seat == last { last } else { last - 1 });
            assert!(target.decode(&rows).is_err(), "seat {seat}, token {token}");
        }
        for seat in 0..seats {
            assert_eq!(target.position(seat), length(seat));
        }
        let answers = target.decode(&rows).unwrap();
        for (seat, answer) in answers.iter().enumerate() {
            if seat == ill {
                assert!(answer.is_none(), "card {rank}");
                continue;
            }
            assert_eq!(digest(answer.as_ref().unwrap()), known[seat], "seat {seat}");
            assert_eq!(
                target.state_digests(seat).unwrap(),
                state[seat],
                "seat {seat}"
            );
        }
        assert!(target.ended(ill));
        assert!(
            target.decode(&[(ill, 1)]).unwrap()[0].is_none(),
            "an ended seat steps on"
        );
        assert!(target.decode(&[(1, 1)]).unwrap()[0].is_some());
        println!("card {rank}, seat {ill} of {seats} ended alone");
    }
    fill(&mut target);
    let again = target.decode(&rows).unwrap();
    let again = again
        .iter()
        .map(|row| digest(row.as_ref().unwrap()))
        .collect::<Vec<_>>();
    assert_eq!(again, known, "behind the ended seats");
}

/// Queues that are taken off the cards while their waves run, as other processes' turns do, go on with the same bits. The
/// waves lie in host memory in between.
#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"]
fn queues_that_take_turns_keep_their_bits() {
    use std::sync::atomic::{AtomicBool, Ordering};
    let mut target = coded(UNIT_FILE, 4, 4096);
    let told = |target: &mut NemochonkTarget| {
        let mut all = Vec::new();
        for seat in 0..4 {
            target.reset(seat).unwrap();
            let ids = own(seat, 2500 + 300 * seat);
            target.prompt_block(seat, &ids, false).unwrap();
        }
        for step in 0..48 {
            let rows =
                std::array::from_fn::<_, 4, _>(|seat| (seat, (700 + 31 * seat + step) as u32));
            let rows = target.decode(&rows).unwrap();
            all.extend(rows.iter().map(|row| digest(row.as_ref().unwrap())));
        }
        let state = (0..4).map(|seat| target.state_digests(seat).unwrap());
        (all, state.collect::<Vec<_>>())
    };
    let known = told(&mut target);
    let turns = target
        .queues_for_a_test()
        .map(|queue| queue.turns_for_a_test().unwrap());
    let turns = turns.collect::<Vec<_>>();
    // A queue stands with waves on its card a part of the time only, and the others run dry behind it then. So each pass of the
    // same work takes one queue alone, the first that has never been taken in the middle of its waves.
    let (mut taken, mut saved) = (0, vec![false; turns.len()]);
    for _ in 0..4 * turns.len() {
        let Some(queue) = saved.iter().position(|&saved| !saved) else {
            break;
        };
        let ended = AtomicBool::new(false);
        taken += std::thread::scope(|scope| {
            let taker = scope.spawn(|| {
                let mut taken = 0;
                while !ended.load(Ordering::Relaxed) {
                    turns[queue].take().expect("a turn");
                    taken += 1;
                    // Another part of a step each time.
                    std::thread::sleep(std::time::Duration::from_micros(400 + taken * 370 % 1700));
                }
                taken
            });
            let shared =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| told(&mut target)));
            ended.store(true, Ordering::Relaxed);
            let taken = taker.join().expect("the taker");
            assert!(
                shared.expect("the work between the turns") == known,
                "bits of {taken} turns of queue {queue}"
            );
            taken
        });
        for (saved, now) in saved.iter_mut().zip(target.saved_waves().unwrap()) {
            *saved |= now;
        }
    }
    println!("{taken} turns, waves saved: {saved:?}");
    assert!(taken > 20 && saved.iter().all(|&saved| saved));
}

/// A queue whose wait fails ends the whole model: the other queues of both cards run dry instead of standing behind it, and
/// no word goes to any of them again. A first card's second queue, then a second card's first one.
#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"]
fn a_queue_that_stops_ends_the_model() {
    for stopped in [1, 2] {
        let mut target = coded(UNIT_FILE, 2, 4096);
        target.prompt_block(0, &own(0, 700), false).unwrap();
        assert!(target.decode(&[(0, 700)]).unwrap()[0].is_some());
        let queue = target.queues_for_a_test().nth(stopped);
        queue.unwrap().read_next_signal_live_for_a_test();
        let error = target.decode(&[(0, 701)]).unwrap_err();
        println!("queue {stopped}: {error}");
        assert!(target.failed());
        let mut queues = target.queues_for_a_test();
        assert!(queues.all(|queue| queue.ran_dry_for_a_test().unwrap()));
        drop(queues);
        assert!(target.decode(&[(0, 702)]).is_err());
        assert!(target.prompt_block(1, &own(1, 700), false).is_err());
        assert!(target.reset(0).is_err());
    }
}

/// The time of a step by its rows, which starts when the last one's answer is there. A diagnostic, not a benchmark: no
/// server is involved.
pub(super) fn paces(mut target: NemochonkTarget) {
    for seat in 0..MOST_STEP_SEATS {
        target
            .prompt_block(seat, &own(seat, 1000 + seat), false)
            .unwrap();
    }
    for count in [1, 2, 4, 8, 16, 32] {
        let mut picks = (0..count)
            .map(|seat| (seat, 1000 + 77 * seat as u32))
            .collect::<Vec<_>>();
        let mut taken = Vec::new();
        for round in 0..72 {
            let clock = Instant::now();
            let rows = target.decode(&picks).unwrap();
            if round >= 8 {
                taken.push(clock.elapsed().as_secs_f64() * 1e3);
            }
            for (pick, row) in picks.iter_mut().zip(rows) {
                pick.1 = greedy(&row.unwrap());
            }
        }
        taken.sort_by(f64::total_cmp);
        let median = taken[taken.len() / 2];
        let rate = count as f64 / median * 1e3;
        eprintln!("diagnostic pace: rows={count} median_ms={median:.3} tokens_a_second={rate:.0}");
    }
}

#[test]
#[ignore = "a rate: opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"]
fn the_pace_of_steps() {
    paces(coded(UNIT_FILE, MOST_STEP_SEATS, 4096));
}

#[test]
#[ignore = "a rate: opens /dev/kfd on both RDNA4 cards and needs the UD-Q3_K_XL and the UD-IQ2_XXS file"]
fn the_pace_of_steps_over_other_types() {
    paces(coded(FILE, MOST_STEP_SEATS, 4096));
    paces(coded(SMALL_FILE, MOST_STEP_SEATS, 4096));
}

/// The cards' own time of every stage of a step of so many rows behind about 1,024 tokens, and of every wait in it
/// (`--diagnostics gpu-stamps` and `gpu-timeline`; a diagnostic, never a gate).
pub(super) fn stages(rows: usize, target: impl FnOnce() -> NemochonkTarget) {
    crate::diagnostics::gpu_stamps();
    crate::diagnostics::timing_grid();
    crate::diagnostics::gpu_timeline(0);
    let mut target = target();
    let mut picks = Vec::new();
    for seat in 0..rows {
        let row = target.prompt_block(seat, &own(seat, 1000 + seat), true);
        picks.push((seat, greedy(&row.unwrap().unwrap())));
    }
    for round in 0..12 {
        if round == 10 {
            // What was stamped so far goes, and the two steps behind it are printed in order.
            crate::kernels::restart_gpu_stamps();
        }
        let answers = target.decode(&picks).unwrap();
        for (pick, row) in picks.iter_mut().zip(answers) {
            pick.1 = greedy(&row.unwrap());
        }
    }
}

#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"]
fn the_stages_of_a_step() {
    stages(1, || coded(UNIT_FILE, 1, 2048));
}

#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"]
fn the_stages_of_a_full_step() {
    stages(MOST_STEP_SEATS, || coded(UNIT_FILE, MOST_STEP_SEATS, 2048));
}
