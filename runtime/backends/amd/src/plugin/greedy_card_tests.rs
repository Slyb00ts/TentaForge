// =============================================================================
// File: greedy_card_tests.rs
// Description: ABI 32/33 group 33 (ADR-0063) on the card: over a random plan on the Qwen 3.8 hybrid model, every pick `step_greedy`, `prefill_greedy` and `verify_greedy` answer is `GreedyPickRepr::of_row` of the row `step_rows`, `prefill_rows` and `verify_rows` answer a twin seat holding the same tokens, every row of an unflagged entry is that row bit for bit, and the seats then move alike.
// Example: cargo test --release -p tenta-backend-amd --lib plugin::greedy_card_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

//! **In-process hosting**, through the adapter's own admission of every word
//! (`admit_*_greedy_request` before the call, `GreedyPickRepr::admit` of every answered
//! record after it). Seat `i` answers the ordinary words and seat `SIDE + i`, holding the same
//! prompt, the greedy ones with a random mix of flags; the plan mixes batched and lone steps,
//! verify passes of random runs and prompts re-read in chunks, packed and alone.

use super::async_card_tests::{load_qwen, step, try_load_qwen_spanning};
use super::executor;
use super::vision_card_tests::Host;
use tenta_device::plugin::hosting::TrustedModelTransport;
use tenta_device::plugin::repr::{
    BatchedStepRepr, CHAINED_TOKEN_GIVEN, CHAINED_TOKEN_PREVIOUS_PICK, ChainedStepRepr,
    CommitVerifiedRepr, GreedyPickRepr, PrefillChunkInput, VerifyRunInput,
};

const SIDE: u32 = 3;

fn bits(row: &[f32]) -> Vec<u32> {
    row.iter().map(|value| value.to_bits()).collect()
}

/// A small deterministic generator.
struct Draw(u64);

impl Draw {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

/// Holds the greedy twin's answers to the ordinary word's rows: a flagged entry's record to the
/// row's `of_row`, an unflagged entry's row bit for bit.
fn hold(
    what: &str,
    reference: &[Vec<f32>],
    flags: &[u8],
    rows: &[Vec<f32>],
    picks: &[GreedyPickRepr],
) -> usize {
    let (mut row_at, mut pick_at, mut picked) = (0, 0, 0);
    for (index, (want, flag)) in reference.iter().zip(flags).enumerate() {
        if *flag == 1 {
            assert_eq!(
                picks[pick_at],
                GreedyPickRepr::of_row(want),
                "{what}: answer {index}'s record is the row's pick"
            );
            pick_at += 1;
            picked += 1;
        } else {
            assert!(
                bits(&rows[row_at]) == bits(want),
                "{what}: answer {index}'s row is the ordinary word's bit for bit"
            );
            row_at += 1;
        }
    }
    assert_eq!(row_at, rows.len(), "{what}: every row answered");
    assert_eq!(pick_at, picks.len(), "{what}: every record answered");
    picked
}

/// Destinations for `flags`: one row an unflagged entry, one record a flagged one.
fn destinations(flags: &[u8], vocabulary: usize) -> (Vec<Vec<f32>>, Vec<GreedyPickRepr>) {
    let picked = flags.iter().filter(|flag| **flag == 1).count();
    (
        vec![vec![0.0_f32; vocabulary]; flags.len() - picked],
        // armed with a record no backend answers, so one left unwritten is seen
        vec![
            GreedyPickRepr {
                token: 7,
                candidates: 7,
                value: 7,
                reserved: 7,
            };
            picked
        ],
    )
}

/// **The three greedy words answer `of_row` of the ordinary words' rows, over a random plan**
/// (ADR-0063 §1, ABI 33 §1): batched and lone `step_greedy` with mixed flags, `prefill_greedy` over
/// packed and lone chunks with the deciding chunk flagged or not, and `verify_greedy` with a flag a
/// run, each against its twin's ordinary word; the twins' later rows stay equal, so the seat
/// effects are the ordinary words'.
#[test]
#[ignore = "opens /dev/kfd and needs the 19 GB Qwen 3.8 27B Q4_K_M file (TENTA_QWEN38, default <test models>/bench/qwen38-27b-Q4_K_M.gguf); a smaller Qwen file is not a stand-in: its prompts cut off the delta rule's 16-token grid"]
fn the_greedy_words_answer_the_ordinary_words_rows_picks() {
    const ROUNDS: usize = 30;
    let _lock = executor::plugin_lock();
    executor::reset();
    let mut host = Host::open();
    let (text, vocabulary, prompts) = load_qwen(&mut host, 2 * SIDE);
    let mut draw = Draw(0x9e37_79b9_7f4a_7c15);
    let mut next = vec![0_u32; SIDE as usize];
    let mut at = vec![0_u64; SIDE as usize];
    let (mut picks_held, mut rows_held) = (0_usize, 0_usize);

    // ---- a prompt on every pair: the ordinary seats in one packed call, the twins in another ----
    let prompt_pairs = |host: &mut Host,
                        pairs: &[u32],
                        draw: &mut Draw,
                        next: &mut [u32],
                        at: &mut [u64]|
     -> (usize, usize) {
        for &pair in pairs {
            let prompt = &prompts[pair as usize];
            for slot in [pair, pair + SIDE] {
                host.fresh_seat(&text, slot, prompt.len() as u64 + 512);
            }
        }
        // each prompt cut in two: a chunk that does not decide, then the deciding one
        let cut: Vec<usize> = pairs
            .iter()
            // the cut stands on the delta rule's 16-token group boundary: a pass starting elsewhere is refused
            .map(|pair| (prompts[*pair as usize].len() / 2 / 16 * 16).max(16))
            .collect();
        let chunks = |offset: u32, second: bool| -> Vec<PrefillChunkInput<'_>> {
            pairs
                .iter()
                .zip(&cut)
                .map(|(pair, cut)| {
                    let prompt = &prompts[*pair as usize];
                    PrefillChunkInput {
                        slot: pair + offset,
                        decides: second,
                        decode_row: false,
                        first_position: if second { *cut as u64 } else { 0 },
                        tokens: if second {
                            &prompt[*cut..]
                        } else {
                            &prompt[..*cut]
                        },
                        prompt_end: prompt.len() as u64,
                    }
                })
                .collect()
        };
        let seat = host.seat(&text, 0);
        for second in [false, true] {
            let ordinary = chunks(0, second);
            let mut reference =
                vec![vec![0.0_f32; vocabulary]; if second { pairs.len() } else { 0 }];
            {
                let mut views: Vec<&mut [f32]> =
                    reference.iter_mut().map(Vec::as_mut_slice).collect();
                host.adapter
                    .prefill_rows(text.executable, &seat, &ordinary, &mut views)
                    .expect("the ordinary prefill");
            }
            let greedy = chunks(SIDE, second);
            let flags: Vec<u8> = greedy
                .iter()
                .map(|chunk| u8::from(chunk.decides && !draw.next().is_multiple_of(4)))
                .collect();
            let deciding_flags: Vec<u8> = greedy
                .iter()
                .zip(&flags)
                .filter(|(chunk, _)| chunk.decides)
                .map(|(_, flag)| *flag)
                .collect();
            let (mut rows, mut picks) = destinations(&deciding_flags, vocabulary);
            let answered = {
                let mut views: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
                host.adapter
                    .prefill_greedy(
                        text.executable,
                        &seat,
                        &greedy,
                        &flags,
                        &mut views,
                        &mut picks,
                    )
                    .expect("prefill_greedy")
            };
            assert_eq!(answered, reference.len() as u64, "the deciding chunks");
            if second {
                let picked = hold("prefill_greedy", &reference, &deciding_flags, &rows, &picks);
                for (pair, row) in pairs.iter().zip(&reference) {
                    next[*pair as usize] = GreedyPickRepr::of_row(row).token;
                    at[*pair as usize] = prompts[*pair as usize].len() as u64;
                }
                return (picked, reference.len() - picked);
            }
        }
        unreachable!("the second call returns")
    };
    let all: Vec<u32> = (0..SIDE).collect();
    let (picked, rows) = prompt_pairs(&mut host, &all, &mut draw, &mut next, &mut at);
    picks_held += picked;
    rows_held += rows;

    for round in 0..ROUNDS {
        let mask = draw.next() % 7 + 1;
        let mut chosen: Vec<u32> = (0..SIDE).filter(|index| mask & (1 << index) != 0).collect();
        if draw.next().is_multiple_of(2) {
            chosen.reverse();
        }
        let seat = host.seat(&text, 0);
        match draw.next() % 5 {
            // a step of the chosen pairs (one pair is a lone step), flags at random
            0 | 1 => {
                let ordinary: Vec<BatchedStepRepr> = chosen
                    .iter()
                    .map(|&index| step(index, next[index as usize], at[index as usize]))
                    .collect();
                let twins: Vec<BatchedStepRepr> = chosen
                    .iter()
                    .map(|&index| step(index + SIDE, next[index as usize], at[index as usize]))
                    .collect();
                let mut reference = vec![vec![0.0_f32; vocabulary]; ordinary.len()];
                let mut presence = vec![0_u8; ordinary.len()];
                {
                    let mut views: Vec<&mut [f32]> =
                        reference.iter_mut().map(Vec::as_mut_slice).collect();
                    host.adapter
                        .step_rows(text.executable, &seat, &ordinary, &mut views, &mut presence)
                        .expect("step_rows");
                }
                let flags: Vec<u8> = twins
                    .iter()
                    .map(|_| u8::from(!draw.next().is_multiple_of(3)))
                    .collect();
                let (mut rows, mut picks) = destinations(&flags, vocabulary);
                let mut marks = vec![0_u8; twins.len()];
                let answered = {
                    let mut views: Vec<&mut [f32]> =
                        rows.iter_mut().map(Vec::as_mut_slice).collect();
                    host.adapter
                        .step_greedy(
                            text.executable,
                            &seat,
                            &twins,
                            &flags,
                            &mut views,
                            &mut picks,
                            &mut marks,
                        )
                        .expect("step_greedy")
                };
                assert_eq!(answered, twins.len() as u64, "round {round}: every step");
                assert!(
                    marks.iter().all(|mark| *mark == 1),
                    "round {round}: presence"
                );
                let picked = hold(
                    &format!("round {round} step_greedy {chosen:?}"),
                    &reference,
                    &flags,
                    &rows,
                    &picks,
                );
                picks_held += picked;
                rows_held += flags.len() - picked;
                for (index, row) in chosen.iter().zip(&reference) {
                    next[*index as usize] = GreedyPickRepr::of_row(row).token;
                    at[*index as usize] += 1;
                }
            }
            // a verify pass of the chosen pairs: the anchor and random drafts, a flag a run
            2 | 3 => {
                let runs: Vec<Vec<u32>> = chosen
                    .iter()
                    .map(|index| {
                        let length = (draw.next() % 6) as usize;
                        std::iter::once(next[*index as usize])
                            .chain((0..length).map(|_| (draw.next() % 1_000) as u32 + 100))
                            .collect()
                    })
                    .collect();
                let inputs = |offset: u32| -> Vec<VerifyRunInput<'_>> {
                    chosen
                        .iter()
                        .zip(&runs)
                        .map(|(index, tokens)| VerifyRunInput {
                            slot: index + offset,
                            first_position: at[*index as usize],
                            tokens,
                        })
                        .collect()
                };
                let total: usize = runs.iter().map(Vec::len).sum();
                let mut reference = vec![vec![0.0_f32; vocabulary]; total];
                {
                    let mut views: Vec<&mut [f32]> =
                        reference.iter_mut().map(Vec::as_mut_slice).collect();
                    host.adapter
                        .verify_rows(text.executable, &seat, &inputs(0), &mut views)
                        .expect("verify_rows");
                }
                let flags: Vec<u8> = runs
                    .iter()
                    .map(|_| u8::from(!draw.next().is_multiple_of(3)))
                    .collect();
                let per_row: Vec<u8> = runs
                    .iter()
                    .zip(&flags)
                    .flat_map(|(run, flag)| std::iter::repeat_n(*flag, run.len()))
                    .collect();
                let (mut rows, mut picks) = destinations(&per_row, vocabulary);
                let answered = {
                    let mut views: Vec<&mut [f32]> =
                        rows.iter_mut().map(Vec::as_mut_slice).collect();
                    host.adapter
                        .verify_greedy(
                            text.executable,
                            &seat,
                            &inputs(SIDE),
                            &flags,
                            &mut views,
                            &mut picks,
                        )
                        .expect("verify_greedy")
                };
                assert_eq!(answered, total as u64, "round {round}: every verified row");
                let picked = hold(
                    &format!("round {round} verify_greedy {chosen:?}"),
                    &reference,
                    &per_row,
                    &rows,
                    &picks,
                );
                picks_held += picked;
                rows_held += per_row.len() - picked;
                // each pair keeps what its rows confirm, both twins alike
                let mut commits = Vec::new();
                let mut row = 0;
                for (index, run) in chosen.iter().zip(&runs) {
                    let mut kept = 0;
                    let correction = loop {
                        let best = GreedyPickRepr::of_row(&reference[row + kept]).token;
                        if kept + 1 < run.len() && run[kept + 1] == best {
                            kept += 1;
                            continue;
                        }
                        break best;
                    };
                    row += run.len();
                    for slot in [*index, index + SIDE] {
                        commits.push(CommitVerifiedRepr {
                            struct_size: std::mem::size_of::<CommitVerifiedRepr>(),
                            slot,
                            reserved: 0,
                            kept: kept as u64 + 1,
                        });
                    }
                    next[*index as usize] = correction;
                    at[*index as usize] += kept as u64 + 1;
                }
                host.adapter
                    .commit_verified(&seat, &commits)
                    .expect("both twins commit");
            }
            // the chosen pairs' prompts read again from nothing, packed when several
            _ => {
                let (picked, rows) =
                    prompt_pairs(&mut host, &chosen, &mut draw, &mut next, &mut at);
                picks_held += picked;
                rows_held += rows;
            }
        }
    }
    assert!(
        picks_held > 0 && rows_held > 0,
        "the plan mixed picks and rows"
    );
    println!(
        "greedy-card rounds={ROUNDS} picks_held={picks_held} rows_held={rows_held} verdict=pass"
    );
    executor::reset();
}

/// **A tensor pair's greedy decode steps answer `of_row` of the ordinary word's rows** (ADR-0063 on
/// an in-process tensor group, the first card scanning each picked row on the card): `side` twin
/// pairs of seats hold the same prompt, the ordinary seats step with `step_rows` and the twins with
/// `step_greedy` under a random mix of flags, in batches of each size in `sizes` (a batch of one is
/// the lone step, which takes the group's split head's single-row scan). Every record is
/// `GreedyPickRepr::of_row` of the ordinary row, every unflagged row is the ordinary row bit for
/// bit, and the seats then move alike, so each next step starts from the same state.
fn tensor_pair_picks(qwen: &std::path::Path, side: u32, sizes: &[usize], rounds: usize) {
    let _lock = executor::plugin_lock();
    executor::reset();
    let mut host = Host::open_pair();
    let (text, vocabulary, prompts) = try_load_qwen_spanning(
        &mut host,
        qwen,
        2 * side,
        512,
        true,
        crate::kernels::working::CHUNK_TOKENS as u64,
    )
    .unwrap_or_else(|(refusal, detail)| panic!("sealed: {refusal:?}: {detail}"));
    let mut draw = Draw(0x2545_f491_4f6c_dd1d);
    let mut next = vec![0_u32; side as usize];
    let mut at = vec![0_u64; side as usize];
    let prompt_of = |pair: u32| &prompts[pair as usize % prompts.len()];
    for pair in 0..side {
        for slot in [pair, pair + side] {
            host.fresh_seat(&text, slot, prompt_of(pair).len() as u64 + 256);
        }
    }
    // every seat's prompt in one call each: the ordinary seats, then the twins
    let seat = host.seat(&text, 0);
    for offset in [0, side] {
        let chunks: Vec<PrefillChunkInput<'_>> = (0..side)
            .map(|pair| PrefillChunkInput {
                slot: pair + offset,
                decides: true,
                decode_row: false,
                first_position: 0,
                tokens: prompt_of(pair),
                prompt_end: prompt_of(pair).len() as u64,
            })
            .collect();
        let mut rows = vec![vec![0.0_f32; vocabulary]; chunks.len()];
        {
            let mut views: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
            host.adapter
                .prefill_rows(text.executable, &seat, &chunks, &mut views)
                .expect("the prompts");
        }
        for (pair, row) in rows.iter().enumerate() {
            if offset == 0 {
                next[pair] = GreedyPickRepr::of_row(row).token;
                at[pair] = prompt_of(pair as u32).len() as u64;
            }
        }
    }
    let (mut picks_held, mut rows_held) = (0_usize, 0_usize);
    for round in 0..rounds {
        for &size in sizes {
            // the first `size` pairs from a random start, in a random order
            let start = (draw.next() % u64::from(side)) as u32;
            let mut chosen: Vec<u32> = (0..size as u32).map(|k| (start + k) % side).collect();
            if draw.next().is_multiple_of(2) {
                chosen.reverse();
            }
            let seat = host.seat(&text, 0);
            let ordinary: Vec<BatchedStepRepr> = chosen
                .iter()
                .map(|&index| step(index, next[index as usize], at[index as usize]))
                .collect();
            let twins: Vec<BatchedStepRepr> = chosen
                .iter()
                .map(|&index| step(index + side, next[index as usize], at[index as usize]))
                .collect();
            let mut reference = vec![vec![0.0_f32; vocabulary]; ordinary.len()];
            let mut presence = vec![0_u8; ordinary.len()];
            {
                let mut views: Vec<&mut [f32]> =
                    reference.iter_mut().map(Vec::as_mut_slice).collect();
                host.adapter
                    .step_rows(text.executable, &seat, &ordinary, &mut views, &mut presence)
                    .expect("step_rows");
            }
            // every flag set on the first round of a size, none on the second, a mix after
            let flags: Vec<u8> = twins
                .iter()
                .map(|_| match round {
                    0 => 1,
                    1 => 0,
                    _ => u8::from(!draw.next().is_multiple_of(3)),
                })
                .collect();
            let (mut rows, mut picks) = destinations(&flags, vocabulary);
            let mut marks = vec![0_u8; twins.len()];
            let answered = {
                let mut views: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
                host.adapter
                    .step_greedy(
                        text.executable,
                        &seat,
                        &twins,
                        &flags,
                        &mut views,
                        &mut picks,
                        &mut marks,
                    )
                    .expect("step_greedy")
            };
            assert_eq!(answered, twins.len() as u64, "round {round}: every step");
            assert!(
                marks.iter().all(|mark| *mark == 1),
                "round {round}: presence"
            );
            let picked = hold(
                &format!("round {round} size {size} {chosen:?}"),
                &reference,
                &flags,
                &rows,
                &picks,
            );
            picks_held += picked;
            rows_held += flags.len() - picked;
            for (index, row) in chosen.iter().zip(&reference) {
                next[*index as usize] = GreedyPickRepr::of_row(row).token;
                at[*index as usize] += 1;
            }
            // **A verify round between the steps** (the speculative rounds of a DFlash run): a verify
            // pass of the group leaves the lead card's rows unread, and the next plain step_greedy
            // must still be answered, picks and rows (the regression of the deferred-rows flag).
            let verified: Vec<u32> = chosen.iter().copied().take(8).collect();
            let runs: Vec<Vec<u32>> = verified
                .iter()
                .map(|index| {
                    let length = (draw.next() % 4) as usize;
                    std::iter::once(next[*index as usize])
                        .chain((0..length).map(|_| (draw.next() % 1_000) as u32 + 100))
                        .collect()
                })
                .collect();
            let inputs = |offset: u32| -> Vec<VerifyRunInput<'_>> {
                verified
                    .iter()
                    .zip(&runs)
                    .map(|(index, tokens)| VerifyRunInput {
                        slot: index + offset,
                        first_position: at[*index as usize],
                        tokens,
                    })
                    .collect()
            };
            let total: usize = runs.iter().map(Vec::len).sum();
            let mut reference = vec![vec![0.0_f32; vocabulary]; total];
            {
                let mut views: Vec<&mut [f32]> =
                    reference.iter_mut().map(Vec::as_mut_slice).collect();
                host.adapter
                    .verify_rows(text.executable, &seat, &inputs(0), &mut views)
                    .expect("verify_rows");
            }
            let flags: Vec<u8> = runs
                .iter()
                .map(|_| u8::from(!draw.next().is_multiple_of(3)))
                .collect();
            let per_row: Vec<u8> = runs
                .iter()
                .zip(&flags)
                .flat_map(|(run, flag)| std::iter::repeat_n(*flag, run.len()))
                .collect();
            let (mut rows, mut picks) = destinations(&per_row, vocabulary);
            {
                let mut views: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
                host.adapter
                    .verify_greedy(
                        text.executable,
                        &seat,
                        &inputs(side),
                        &flags,
                        &mut views,
                        &mut picks,
                    )
                    .expect("verify_greedy");
            }
            hold(
                &format!("round {round} size {size} verify_greedy"),
                &reference,
                &per_row,
                &rows,
                &picks,
            );
            let mut commits = Vec::new();
            let mut row = 0;
            for (index, run) in verified.iter().zip(&runs) {
                let mut kept = 0;
                let correction = loop {
                    let best = GreedyPickRepr::of_row(&reference[row + kept]).token;
                    if kept + 1 < run.len() && run[kept + 1] == best {
                        kept += 1;
                        continue;
                    }
                    break best;
                };
                row += run.len();
                for slot in [*index, index + side] {
                    commits.push(CommitVerifiedRepr {
                        struct_size: std::mem::size_of::<CommitVerifiedRepr>(),
                        slot,
                        reserved: 0,
                        kept: kept as u64 + 1,
                    });
                }
                next[*index as usize] = correction;
                at[*index as usize] += kept as u64 + 1;
            }
            host.adapter
                .commit_verified(&seat, &commits)
                .expect("both twins commit");
        }
    }
    eprintln!("tensor pair greedy: {picks_held} picks and {rows_held} rows held");
    assert!(
        picks_held > 0 && rows_held > 0,
        "both kinds of answer were exercised"
    );
}

/// The 27B hybrid model on the pair: batches of 1, 2, 3, 8 and 13 seats (the 27B's seat pool holds
/// 27 seats, twin pairs use 26).
#[test]
#[ignore = "opens /dev/kfd on both cards and needs the 19 GB Qwen 3.8 27B Q4_K_M file (TENTA_QWEN38)"]
fn the_tensor_pairs_greedy_steps_answer_the_ordinary_rows_picks() {
    let qwen = super::vision_card_tests::path(
        "TENTA_QWEN38",
        tenta_test_models::path("bench/qwen38-27b-Q4_K_M.gguf"),
    );
    tensor_pair_picks(&qwen, 13, &[1, 2, 3, 8, 13], 8);
}

/// The 27B MXFP4 W4A4 file on the pair (the served configuration of the 2 x R9700 cells).
#[test]
#[ignore = "opens /dev/kfd on both cards and needs qwen38-27b-mxfp4-w4a4.gguf (TENTA_QWEN38_MXFP4)"]
fn the_tensor_pairs_greedy_steps_answer_the_ordinary_rows_picks_mxfp4() {
    let qwen = super::vision_card_tests::path(
        "TENTA_QWEN38_MXFP4",
        tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf"),
    );
    tensor_pair_picks(&qwen, 13, &[1, 2, 8, 13], 8);
}

/// A small hybrid file on the pair, where the seat pool holds 64 seats: batches of 1, 8 and 32.
#[test]
#[ignore = "opens /dev/kfd on both cards and needs Qwen3.5-0.8B-Q4_K_M.gguf (TENTA_QWEN_SMALL)"]
fn the_tensor_pairs_greedy_steps_answer_the_ordinary_rows_picks_in_32_seats() {
    let qwen = super::vision_card_tests::path(
        "TENTA_QWEN_SMALL",
        tenta_test_models::path("bench/Qwen3.5-0.8B-Q4_K_M.gguf"),
    );
    tensor_pair_picks(&qwen, 32, &[1, 8, 32], 6);
}

/// **A tensor pair's verify picks are the host's scan of the same rows** (L12, ADR-0063 on an
/// in-process tensor group): `side` twin pairs of seats hold the same prompt; each round the ordinary
/// seats of `size` pairs run `verify_rows` and their twins `verify_greedy` over the same runs, of 1
/// to 8 rows (at most the pass's 64 rows over the runs), with every run flagged on the first round
/// of a size, none on the second and a random mix after, so one call carries flagged and unflagged
/// runs. Every record is `GreedyPickRepr::of_row` of the ordinary row, the first card's on-card
/// scan of the split head's whole row; every unflagged row is the ordinary row bit for bit; and the
/// twins then commit alike, so each next round starts from the same state.
///
/// **The no-token rule** (as on the plain road, on every road since the ADR-0063 amendment of
/// 2026-11-08: the MXFP4 W4A4 quantizers carry a NaN): a further seat holding the first pair's prompt is
/// poisoned with `NaN` on both cards and its run rides, flagged, in a mixed call of the twins:
/// its every record is the no-token record, every other answer of the call is held as above, and
/// nothing is fenced (the rounds after it answer as before). Its run unflagged would be a word
/// nothing vouches for, refused as on the plain road.
fn tensor_pair_verify_picks(qwen: &std::path::Path, side: u32, sizes: &[usize], rounds: usize) {
    let _lock = executor::plugin_lock();
    executor::reset();
    let mut host = Host::open_pair();
    // the twin pairs, then one more seat for the poisoned run
    let poisoned = 2 * side;
    let (text, vocabulary, prompts) = try_load_qwen_spanning(
        &mut host,
        qwen,
        2 * side + 1,
        1_024,
        true,
        crate::kernels::working::CHUNK_TOKENS as u64,
    )
    .unwrap_or_else(|(refusal, detail)| panic!("sealed: {refusal:?}: {detail}"));
    let mut draw = Draw(0x9e6c_63d0_676a_9a99);
    let mut next = vec![0_u32; side as usize];
    let mut at = vec![0_u64; side as usize];
    let prompt_of = |pair: u32| &prompts[pair as usize % prompts.len()];
    let rounds_room = (rounds * sizes.len() * 9) as u64;
    for pair in 0..side {
        for slot in [pair, pair + side] {
            host.fresh_seat(&text, slot, prompt_of(pair).len() as u64 + rounds_room);
        }
    }
    host.fresh_seat(&text, poisoned, prompt_of(0).len() as u64 + 16);
    let seat = host.seat(&text, 0);
    // every seat's prompt in one call each: the ordinary seats, then the twins and the poisoned seat
    for offset in [0, side] {
        let mut chunks: Vec<PrefillChunkInput<'_>> = (0..side)
            .map(|pair| PrefillChunkInput {
                slot: pair + offset,
                decides: true,
                decode_row: false,
                first_position: 0,
                tokens: prompt_of(pair),
                prompt_end: prompt_of(pair).len() as u64,
            })
            .collect();
        if offset == side {
            chunks.push(PrefillChunkInput {
                slot: poisoned,
                decides: true,
                decode_row: false,
                first_position: 0,
                tokens: prompt_of(0),
                prompt_end: prompt_of(0).len() as u64,
            });
        }
        let mut rows = vec![vec![0.0_f32; vocabulary]; chunks.len()];
        {
            let mut views: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
            host.adapter
                .prefill_rows(text.executable, &seat, &chunks, &mut views)
                .expect("the prompts");
        }
        if offset == 0 {
            for (pair, row) in rows.iter().enumerate() {
                next[pair] = GreedyPickRepr::of_row(row).token;
                at[pair] = prompt_of(pair as u32).len() as u64;
            }
        }
    }
    let no_token = GreedyPickRepr::of_row(&vec![f32::NAN; vocabulary]);
    assert_eq!(
        no_token.token,
        GreedyPickRepr::NONE_TOKEN,
        "the no-token record"
    );
    let mut poison_pending = true;
    let (mut picks_held, mut rows_held, mut sizes_held) = (0_usize, 0_usize, Vec::new());
    for round in 0..rounds {
        for &size in sizes {
            let start = (draw.next() % u64::from(side)) as u32;
            let mut chosen: Vec<u32> = (0..size as u32).map(|k| (start + k) % side).collect();
            if draw.next().is_multiple_of(2) {
                chosen.reverse();
            }
            // runs of 1 to 8 rows, the pass's 64 rows over them
            let longest = (64 / size).clamp(1, 8) as u64;
            let runs: Vec<Vec<u32>> = chosen
                .iter()
                .enumerate()
                .map(|(index, pair)| {
                    // the first round of a size holds a run of the longest length and one of one row
                    let length = match (round, index) {
                        (0, 0) => longest,
                        (0, 1) => 1,
                        _ => draw.next() % longest + 1,
                    } as usize;
                    std::iter::once(next[*pair as usize])
                        .chain((1..length).map(|_| (draw.next() % 1_000) as u32 + 100))
                        .collect()
                })
                .collect();
            let inputs = |offset: u32| -> Vec<VerifyRunInput<'_>> {
                chosen
                    .iter()
                    .zip(&runs)
                    .map(|(index, tokens)| VerifyRunInput {
                        slot: index + offset,
                        first_position: at[*index as usize],
                        tokens,
                    })
                    .collect()
            };
            let total: usize = runs.iter().map(Vec::len).sum();
            let seat = host.seat(&text, 0);
            let mut reference = vec![vec![0.0_f32; vocabulary]; total];
            {
                let mut views: Vec<&mut [f32]> =
                    reference.iter_mut().map(Vec::as_mut_slice).collect();
                host.adapter
                    .verify_rows(text.executable, &seat, &inputs(0), &mut views)
                    .expect("verify_rows");
            }
            let mut flags: Vec<u8> = runs
                .iter()
                .map(|_| match round {
                    0 => 1,
                    1 => 0,
                    _ => u8::from(!draw.next().is_multiple_of(3)),
                })
                .collect();
            // **The poisoned run rides once, flagged, in a call that also answers rows**
            let mut twins = inputs(side);
            let poison_tokens = [next[0], 101, 102, 103];
            let poisons = poison_pending && round == 2;
            if poisons {
                executor::poison_seat_state_for_a_test(text.model.0.raw, poisoned as usize)
                    .expect("the seat's state poisoned");
                if let Some(first) = flags.first_mut() {
                    *first = 0;
                }
                twins.push(VerifyRunInput {
                    slot: poisoned,
                    first_position: prompt_of(0).len() as u64,
                    tokens: &poison_tokens,
                });
                flags.push(1);
            }
            let per_row: Vec<u8> = twins
                .iter()
                .zip(&flags)
                .flat_map(|(run, flag)| std::iter::repeat_n(*flag, run.tokens.len()))
                .collect();
            let (mut rows, mut picks) = destinations(&per_row, vocabulary);
            let answered = {
                let mut views: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
                host.adapter
                    .verify_greedy(
                        text.executable,
                        &seat,
                        &twins,
                        &flags,
                        &mut views,
                        &mut picks,
                    )
                    .unwrap_or_else(|refusal| {
                        panic!("round {round} size {size}: verify_greedy: {refusal:?}")
                    })
            };
            assert_eq!(answered, per_row.len() as u64, "round {round}: every row");
            if poisons {
                // the poisoned run's records are the last ones, each the no-token record
                let tail = picks.split_off(picks.len() - poison_tokens.len());
                assert!(
                    tail.iter().all(|record| *record == no_token),
                    "round {round} size {size}: the poisoned run answers the no-token record \
                     on every row: {tail:?}"
                );
                poison_pending = false;
            }
            let picked = hold(
                &format!("round {round} size {size} {chosen:?} pair verify_greedy"),
                &reference,
                &per_row[..total],
                &rows,
                &picks,
            );
            picks_held += picked;
            rows_held += total - picked;
            let mut commits = Vec::new();
            let mut row = 0;
            for (index, run) in chosen.iter().zip(&runs) {
                let mut kept = 0;
                let correction = loop {
                    let best = GreedyPickRepr::of_row(&reference[row + kept]).token;
                    if kept + 1 < run.len() && run[kept + 1] == best {
                        kept += 1;
                        continue;
                    }
                    break best;
                };
                row += run.len();
                for slot in [*index, index + side] {
                    commits.push(CommitVerifiedRepr {
                        struct_size: std::mem::size_of::<CommitVerifiedRepr>(),
                        slot,
                        reserved: 0,
                        kept: kept as u64 + 1,
                    });
                }
                next[*index as usize] = correction;
                at[*index as usize] += kept as u64 + 1;
            }
            if poisons {
                commits.push(CommitVerifiedRepr {
                    struct_size: std::mem::size_of::<CommitVerifiedRepr>(),
                    slot: poisoned,
                    reserved: 0,
                    kept: 1,
                });
            }
            host.adapter
                .commit_verified(&seat, &commits)
                .expect("the twins commit");
            if !sizes_held.contains(&size) {
                sizes_held.push(size);
            }
        }
    }
    assert!(!poison_pending, "the poisoned run rode in a call");
    eprintln!(
        "tensor pair verify picks: sizes {sizes_held:?}, {picks_held} picks and {rows_held} rows held"
    );
    assert!(
        picks_held > 0 && rows_held > 0,
        "both kinds of answer were exercised"
    );
    executor::reset();
}

/// L12 on the served configuration of the 2 x R9700 cells, the 27B MXFP4 W4A4 file: 1, 4 and 8
/// seats (twin pairs and the poisoned seat take 17 of the 27B's 27 seats); the poisoned seat answers
/// the no-token record through the MX quantizers (ADR-0063 amendment of 2026-11-08).
#[test]
#[ignore = "opens /dev/kfd on both cards and needs qwen38-27b-mxfp4-w4a4.gguf (TENTA_QWEN38_MXFP4)"]
fn the_tensor_pairs_verify_picks_are_the_host_scan_of_its_rows_mxfp4() {
    let qwen = super::vision_card_tests::path(
        "TENTA_QWEN38_MXFP4",
        tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf"),
    );
    tensor_pair_verify_picks(&qwen, 8, &[1, 4, 8], 6);
}

/// L12 at 16 seats, on the small hybrid file whose seat pool holds 64: 1, 4, 8 and 16 seats.
#[test]
#[ignore = "opens /dev/kfd on both cards and needs Qwen3.5-0.8B-Q4_K_M.gguf (TENTA_QWEN_SMALL)"]
fn the_tensor_pairs_verify_picks_are_the_host_scan_of_its_rows_in_16_seats() {
    let qwen = super::vision_card_tests::path(
        "TENTA_QWEN_SMALL",
        tenta_test_models::path("bench/Qwen3.5-0.8B-Q4_K_M.gguf"),
    );
    tensor_pair_verify_picks(&qwen, 16, &[1, 4, 8, 16], 6);
}

/// **A NaN state reaches the head through the MXFP4 W4A4 quantizers on one card** (ADR-0063 amendment
/// of 2026-11-08): the 27B MXFP4 file on one card, three twin pairs holding the same prompts, the
/// middle twin's recurrent state poisoned with `NaN`. A `step_greedy` of the three twins answers the
/// no-token record for the poisoned one and `GreedyPickRepr::of_row` of the ordinary seats' rows for
/// the others; a `verify_greedy` of runs of three, four and two rows, every run flagged, answers the
/// no-token record on every row of the poisoned run and the ordinary rows' picks on the others; nothing
/// is refused or fenced, and the untouched twins step on bit-equal with their ordinary seats.
///
/// **Mutation caught:** an MX quantizer's maximum or clamp put back to a `_num_` form (the poisoned
/// seat answers finite picks), or a no-token row that fails the pass for the other seats.
#[test]
#[ignore = "opens /dev/kfd and needs qwen38-27b-mxfp4-w4a4.gguf (TENTA_QWEN38_MXFP4)"]
fn a_poisoned_seat_answers_the_no_token_pick_on_one_card_mxfp4() {
    let _lock = executor::plugin_lock();
    executor::reset();
    let qwen = super::vision_card_tests::path(
        "TENTA_QWEN38_MXFP4",
        tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf"),
    );
    let mut host = Host::open();
    let (text, vocabulary, prompts) =
        super::async_card_tests::load_qwen_file(&mut host, &qwen, 2 * SIDE, 1_024);
    let mut next = vec![0_u32; SIDE as usize];
    let mut at = vec![0_u64; SIDE as usize];
    for pair in 0..SIDE {
        for slot in [pair, pair + SIDE] {
            host.fresh_seat(&text, slot, prompts[pair as usize].len() as u64 + 64);
        }
    }
    let seat = host.seat(&text, 0);
    for offset in [0, SIDE] {
        let chunks: Vec<PrefillChunkInput<'_>> = (0..SIDE)
            .map(|pair| PrefillChunkInput {
                slot: pair + offset,
                decides: true,
                decode_row: false,
                first_position: 0,
                tokens: &prompts[pair as usize],
                prompt_end: prompts[pair as usize].len() as u64,
            })
            .collect();
        let mut rows = vec![vec![0.0_f32; vocabulary]; chunks.len()];
        {
            let mut views: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
            host.adapter
                .prefill_rows(text.executable, &seat, &chunks, &mut views)
                .expect("the prompts");
        }
        if offset == 0 {
            for (pair, row) in rows.iter().enumerate() {
                next[pair] = GreedyPickRepr::of_row(row).token;
                at[pair] = prompts[pair].len() as u64;
            }
        }
    }
    let poisoned = 1_u32;
    executor::poison_seat_state_for_a_test(text.model.0.raw, (poisoned + SIDE) as usize)
        .expect("the seat's state poisoned");
    let no_token = GreedyPickRepr::of_row(&vec![f32::NAN; vocabulary]);
    // a step of the three twins, every row a pick, against the ordinary seats' rows
    let ordinary: Vec<BatchedStepRepr> = (0..SIDE)
        .map(|pair| step(pair, next[pair as usize], at[pair as usize]))
        .collect();
    let twins: Vec<BatchedStepRepr> = (0..SIDE)
        .map(|pair| step(pair + SIDE, next[pair as usize], at[pair as usize]))
        .collect();
    let mut reference = vec![vec![0.0_f32; vocabulary]; ordinary.len()];
    let mut presence = vec![0_u8; ordinary.len()];
    {
        let mut views: Vec<&mut [f32]> = reference.iter_mut().map(Vec::as_mut_slice).collect();
        host.adapter
            .step_rows(text.executable, &seat, &ordinary, &mut views, &mut presence)
            .expect("step_rows");
    }
    let flags = vec![1_u8; twins.len()];
    let mut picks = vec![GreedyPickRepr::default(); twins.len()];
    let mut marks = vec![0_u8; twins.len()];
    host.adapter
        .step_greedy(
            text.executable,
            &seat,
            &twins,
            &flags,
            &mut [],
            &mut picks,
            &mut marks,
        )
        .expect("step_greedy answers beside a no-token row");
    for pair in 0..SIDE as usize {
        if pair as u32 == poisoned {
            assert_eq!(picks[pair], no_token, "the poisoned twin's step pick");
        } else {
            assert_eq!(
                picks[pair],
                GreedyPickRepr::of_row(&reference[pair]),
                "pair {pair}"
            );
            next[pair] = picks[pair].token;
        }
        at[pair] += 1;
    }
    // a verify of runs of three, four and two rows, every run flagged
    let lengths = [3_usize, 4, 2];
    let runs: Vec<Vec<u32>> = (0..SIDE as usize)
        .map(|pair| {
            std::iter::once(next[pair])
                .chain((1..lengths[pair]).map(|k| 100 + k as u32))
                .collect()
        })
        .collect();
    let others: Vec<u32> = (0..SIDE).filter(|pair| *pair != poisoned).collect();
    let ordinary_runs: Vec<VerifyRunInput<'_>> = others
        .iter()
        .map(|pair| VerifyRunInput {
            slot: *pair,
            first_position: at[*pair as usize],
            tokens: &runs[*pair as usize],
        })
        .collect();
    let total: usize = others.iter().map(|pair| runs[*pair as usize].len()).sum();
    let mut reference = vec![vec![0.0_f32; vocabulary]; total];
    {
        let mut views: Vec<&mut [f32]> = reference.iter_mut().map(Vec::as_mut_slice).collect();
        host.adapter
            .verify_rows(text.executable, &seat, &ordinary_runs, &mut views)
            .expect("verify_rows");
    }
    let twin_runs: Vec<VerifyRunInput<'_>> = (0..SIDE)
        .map(|pair| VerifyRunInput {
            slot: pair + SIDE,
            first_position: at[pair as usize],
            tokens: &runs[pair as usize],
        })
        .collect();
    let rows_total: usize = runs.iter().map(Vec::len).sum();
    let mut picks = vec![GreedyPickRepr::default(); rows_total];
    host.adapter
        .verify_greedy(
            text.executable,
            &seat,
            &twin_runs,
            &[1, 1, 1],
            &mut [],
            &mut picks,
        )
        .expect("verify_greedy answers beside a no-token run");
    let (mut row, mut held) = (0, 0);
    for (pair, run) in runs.iter().enumerate() {
        for _ in 0..run.len() {
            if pair as u32 == poisoned {
                assert_eq!(picks[row], no_token, "the poisoned twin's verify row {row}");
            } else {
                assert_eq!(
                    picks[row],
                    GreedyPickRepr::of_row(&reference[held]),
                    "pair {pair}, verify row {row}"
                );
                held += 1;
            }
            row += 1;
        }
    }
    let mut commits = Vec::new();
    for pair in 0..SIDE {
        let slots: &[u32] = if pair == poisoned {
            &[pair + SIDE]
        } else {
            &[pair, pair + SIDE]
        };
        for &slot in slots {
            commits.push(CommitVerifiedRepr {
                struct_size: std::mem::size_of::<CommitVerifiedRepr>(),
                slot,
                reserved: 0,
                kept: 1,
            });
        }
    }
    host.adapter
        .commit_verified(&seat, &commits)
        .expect("every twin commits");
    // the untouched twins step on bit-equal with their ordinary seats
    for &pair in &others {
        at[pair as usize] += 1;
        next[pair as usize] =
            GreedyPickRepr::of_row(&reference[if pair == 0 { 0 } else { runs[0].len() }]).token;
    }
    let rows = |host: &mut Host, offset: u32| -> Vec<Vec<f32>> {
        let steps: Vec<BatchedStepRepr> = others
            .iter()
            .map(|pair| step(pair + offset, next[*pair as usize], at[*pair as usize]))
            .collect();
        let mut rows = vec![vec![0.0_f32; vocabulary]; steps.len()];
        let mut presence = vec![0_u8; steps.len()];
        let seat = host.seat(&text, 0);
        {
            let mut views: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
            host.adapter
                .step_rows(text.executable, &seat, &steps, &mut views, &mut presence)
                .expect("a step after the poisoned rows");
        }
        rows
    };
    let after_ordinary = rows(&mut host, 0);
    let after_twins = rows(&mut host, SIDE);
    for (ordinary, twin) in after_ordinary.iter().zip(&after_twins) {
        assert!(
            bits(ordinary) == bits(twin),
            "the untouched twins stay bit-equal"
        );
    }
    println!("mxfp4 one-card no-token: step and verify of the poisoned seat answered no token");
    executor::reset();
}

/// **NaN left in a pass's scratch reaches no real row and fences nothing on the pair** (ADR-0063
/// amendment of 2026-11-08; the served check of window a32-nan2 fenced the 27B MXFP4 pair at its
/// first sixteen-seat prompt pass): `side` twin pairs hold the same prompts; before every call of the
/// twins, every scratch buffer of a pass on both cards is filled with NaN
/// (`executor::fill_scratch_for_a_test`), so the padding rows of a packed prompt pass and of a
/// batched step read nothing but NaN past the real rows. The twins' packed prompt rows, their
/// batched steps (rows, and picks of `step_greedy`) and a verify round must equal the ordinary
/// seats', which ran on the scratch the passes themselves left, bit for bit and finite; no call is
/// refused and nothing is fenced.
///
/// **Mutation caught:** a cache writer that stores a NaN code (`head_norm_rotary_fp8` with the
/// NaN-carrying forms), a reader that leaks a padding row into a real one, or a readback that
/// refuses a no-token word answered as a row.
fn tensor_pair_scratch_garbage(qwen: &std::path::Path, side: u32, steps: usize) {
    let _lock = executor::plugin_lock();
    executor::reset();
    let mut host = Host::open_pair();
    let (text, vocabulary, prompts) = try_load_qwen_spanning(
        &mut host,
        qwen,
        2 * side,
        1_024,
        true,
        crate::kernels::working::CHUNK_TOKENS as u64,
    )
    .unwrap_or_else(|(refusal, detail)| panic!("sealed: {refusal:?}: {detail}"));
    let raw = text.model.0.raw;
    let poison =
        || executor::fill_scratch_for_a_test(raw, None, 0xff).expect("the scratch poisoned");
    let prompt_of = |pair: u32| &prompts[pair as usize % prompts.len()];
    for pair in 0..side {
        for slot in [pair, pair + side] {
            host.fresh_seat(&text, slot, prompt_of(pair).len() as u64 + 64);
        }
    }
    let finite = |rows: &[Vec<f32>], what: &str| {
        for (index, row) in rows.iter().enumerate() {
            assert!(
                row.iter().all(|value| value.is_finite()),
                "{what}: row {index} is finite"
            );
        }
    };
    // every prompt in one packed call a side, the twins' over poisoned scratch
    let mut next = vec![0_u32; side as usize];
    let mut at = vec![0_u64; side as usize];
    let mut prompt_rows = Vec::new();
    for offset in [0, side] {
        let chunks: Vec<PrefillChunkInput<'_>> = (0..side)
            .map(|pair| PrefillChunkInput {
                slot: pair + offset,
                decides: true,
                decode_row: false,
                first_position: 0,
                tokens: prompt_of(pair),
                prompt_end: prompt_of(pair).len() as u64,
            })
            .collect();
        let mut rows = vec![vec![0.0_f32; vocabulary]; chunks.len()];
        if offset == side {
            poison();
        }
        let seat = host.seat(&text, 0);
        {
            let mut views: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
            host.adapter
                .prefill_rows(text.executable, &seat, &chunks, &mut views)
                .expect("the packed prompts");
        }
        finite(
            &rows,
            if offset == side {
                "a twin's prompt row over NaN scratch"
            } else {
                "an ordinary prompt row"
            },
        );
        prompt_rows.push(rows);
    }
    for pair in 0..side as usize {
        assert!(
            bits(&prompt_rows[0][pair]) == bits(&prompt_rows[1][pair]),
            "pair {pair}: the twin's prompt row is the ordinary seat's"
        );
        next[pair] = GreedyPickRepr::of_row(&prompt_rows[0][pair]).token;
        at[pair] = prompt_of(pair as u32).len() as u64;
    }
    // batched steps of every pair: rows for the ordinary seats, picks for the twins
    for round in 0..steps {
        let ordinary: Vec<BatchedStepRepr> = (0..side)
            .map(|pair| step(pair, next[pair as usize], at[pair as usize]))
            .collect();
        let twins: Vec<BatchedStepRepr> = (0..side)
            .map(|pair| step(pair + side, next[pair as usize], at[pair as usize]))
            .collect();
        let seat = host.seat(&text, 0);
        let mut reference = vec![vec![0.0_f32; vocabulary]; ordinary.len()];
        let mut presence = vec![0_u8; ordinary.len()];
        {
            let mut views: Vec<&mut [f32]> = reference.iter_mut().map(Vec::as_mut_slice).collect();
            host.adapter
                .step_rows(text.executable, &seat, &ordinary, &mut views, &mut presence)
                .expect("step_rows");
        }
        finite(&reference, "a step row");
        poison();
        let flags = vec![1_u8; twins.len()];
        let mut picks = vec![GreedyPickRepr::default(); twins.len()];
        let mut marks = vec![0_u8; twins.len()];
        host.adapter
            .step_greedy(
                text.executable,
                &seat,
                &twins,
                &flags,
                &mut [],
                &mut picks,
                &mut marks,
            )
            .unwrap_or_else(|refusal| panic!("round {round}: step_greedy: {refusal:?}"));
        for (pair, row) in reference.iter().enumerate() {
            assert_eq!(
                picks[pair],
                GreedyPickRepr::of_row(row),
                "round {round}, pair {pair}"
            );
            next[pair] = picks[pair].token;
            at[pair] += 1;
        }
    }
    // a verify round of every pair (runs of up to three, the pass's 64 rows over them), the twins
    // over poisoned scratch
    let length = (64 / side as usize).clamp(1, 3);
    let runs: Vec<Vec<u32>> = (0..side as usize)
        .map(|pair| {
            std::iter::once(next[pair])
                .chain((1..length).map(|k| 100 + k as u32))
                .collect()
        })
        .collect();
    let inputs = |offset: u32| -> Vec<VerifyRunInput<'_>> {
        (0..side)
            .map(|pair| VerifyRunInput {
                slot: pair + offset,
                first_position: at[pair as usize],
                tokens: &runs[pair as usize],
            })
            .collect()
    };
    let total = runs.len() * length;
    let seat = host.seat(&text, 0);
    let mut reference = vec![vec![0.0_f32; vocabulary]; total];
    {
        let mut views: Vec<&mut [f32]> = reference.iter_mut().map(Vec::as_mut_slice).collect();
        host.adapter
            .verify_rows(text.executable, &seat, &inputs(0), &mut views)
            .expect("verify_rows");
    }
    finite(&reference, "a verify row");
    poison();
    let mut twin_rows = vec![vec![0.0_f32; vocabulary]; total];
    {
        let mut views: Vec<&mut [f32]> = twin_rows.iter_mut().map(Vec::as_mut_slice).collect();
        host.adapter
            .verify_rows(text.executable, &seat, &inputs(side), &mut views)
            .expect("the twins' verify_rows over poisoned scratch");
    }
    for (index, (want, got)) in reference.iter().zip(&twin_rows).enumerate() {
        assert!(bits(want) == bits(got), "verify row {index}");
    }
    let commits: Vec<CommitVerifiedRepr> = (0..2 * side)
        .map(|slot| CommitVerifiedRepr {
            struct_size: std::mem::size_of::<CommitVerifiedRepr>(),
            slot,
            reserved: 0,
            kept: 1,
        })
        .collect();
    host.adapter
        .commit_verified(&seat, &commits)
        .expect("every seat commits");
    println!(
        "pair scratch garbage: {side} pairs, {steps} steps and a verify round, every row equal"
    );
    executor::reset();
}

/// The served failure's shape: the 27B MXFP4 file on the pair, twelve twin pairs (24 of its 27
/// seats), a packed prompt pass with padding past its runs.
#[test]
#[ignore = "opens /dev/kfd on both cards and needs qwen38-27b-mxfp4-w4a4.gguf (TENTA_QWEN38_MXFP4)"]
fn nan_scratch_reaches_no_real_row_on_the_tensor_pair_mxfp4() {
    let qwen = super::vision_card_tests::path(
        "TENTA_QWEN38_MXFP4",
        tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf"),
    );
    tensor_pair_scratch_garbage(&qwen, 12, 4);
}

/// The same at thirty-two pairs on the small hybrid file, whose seat pool holds 64.
#[test]
#[ignore = "opens /dev/kfd on both cards and needs Qwen3.5-0.8B-Q4_K_M.gguf (TENTA_QWEN_SMALL)"]
fn nan_scratch_reaches_no_real_row_on_the_tensor_pair_in_32_seats() {
    let qwen = super::vision_card_tests::path(
        "TENTA_QWEN_SMALL",
        tenta_test_models::path("bench/Qwen3.5-0.8B-Q4_K_M.gguf"),
    );
    tensor_pair_scratch_garbage(&qwen, 32, 4);
}

/// **Which scratch buffer a packed prompt pass reads past what it writes** (the bisection of the
/// a32-nan3 failure): for each scratch buffer alone, fresh twin seats prefill their prompts in one
/// packed call after that buffer was filled with NaN, against the same prompts on fresh ordinary seats
/// over the scratch the passes left. Prints one line a buffer (`leaks=` the twin rows that are not
/// finite or not the ordinary rows' bits) and fails naming every buffer that leaks.
fn scratch_bisection(qwen: &std::path::Path, side: u32, pair: bool) {
    let _lock = executor::plugin_lock();
    executor::reset();
    let mut host = if pair {
        Host::open_pair()
    } else {
        Host::open()
    };
    let (text, vocabulary, prompts) = if pair {
        try_load_qwen_spanning(
            &mut host,
            qwen,
            2 * side,
            1_024,
            true,
            crate::kernels::working::CHUNK_TOKENS as u64,
        )
    } else {
        super::async_card_tests::try_load_qwen_file(&mut host, qwen, 2 * side, 1_024)
    }
    .unwrap_or_else(|(refusal, detail)| panic!("sealed: {refusal:?}: {detail}"));
    let raw = text.model.0.raw;
    let prompt_of = |seat: u32| &prompts[seat as usize % prompts.len()];
    let prefill = |host: &mut Host, offset: u32| -> Vec<Vec<f32>> {
        for seat in 0..side {
            host.fresh_seat(&text, seat + offset, prompt_of(seat).len() as u64 + 16);
        }
        let chunks: Vec<PrefillChunkInput<'_>> = (0..side)
            .map(|seat| PrefillChunkInput {
                slot: seat + offset,
                decides: true,
                decode_row: false,
                first_position: 0,
                tokens: prompt_of(seat),
                prompt_end: prompt_of(seat).len() as u64,
            })
            .collect();
        let mut rows = vec![vec![0.0_f32; vocabulary]; chunks.len()];
        let seat = host.seat(&text, 0);
        {
            let mut views: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
            host.adapter
                .prefill_rows(text.executable, &seat, &chunks, &mut views)
                .expect("the packed prompts");
        }
        rows
    };
    // **One reference, and every buffer alone**: the ordinary seats' rows once, over the scratch the
    // load left; before each buffer the whole scratch is cleared, so what one buffer's NaN left in
    // another (a pass writes NaN rows out of what it read) is not blamed on the next buffer
    let reference = prefill(&mut host, 0);
    let mut leaking = Vec::new();
    for name in crate::kernels::schedule::ScheduleEngine::SCRATCH_NAMES {
        executor::fill_scratch_for_a_test(raw, None, 0).expect("the scratch cleared");
        executor::fill_scratch_for_a_test(raw, Some(name), 0xff).expect("the buffer poisoned");
        let twins = prefill(&mut host, side);
        let leaks: Vec<usize> = (0..side as usize)
            .filter(|seat| {
                !twins[*seat].iter().all(|value| value.is_finite())
                    || bits(&twins[*seat]) != bits(&reference[*seat])
            })
            .collect();
        println!("scratch-bisection pair={pair} side={side} buffer={name} leaks={leaks:?}");
        if !leaks.is_empty() {
            leaking.push(name);
        }
    }
    assert!(
        leaking.is_empty(),
        "scratch read past what the pass writes: {leaking:?}"
    );
    executor::reset();
}

/// The bisection on the pair, the small hybrid file (no MX quantizer), sixteen prompts packed.
#[test]
#[ignore = "opens /dev/kfd on both cards and needs Qwen3.5-0.8B-Q4_K_M.gguf (TENTA_QWEN_SMALL)"]
fn no_scratch_buffer_is_read_past_what_a_packed_prompt_pass_writes_on_the_pair() {
    let qwen = super::vision_card_tests::path(
        "TENTA_QWEN_SMALL",
        tenta_test_models::path("bench/Qwen3.5-0.8B-Q4_K_M.gguf"),
    );
    scratch_bisection(&qwen, 16, true);
}

/// The bisection on one card, the small hybrid file, sixteen prompts packed.
#[test]
#[ignore = "opens /dev/kfd and needs Qwen3.5-0.8B-Q4_K_M.gguf (TENTA_QWEN_SMALL)"]
fn no_scratch_buffer_is_read_past_what_a_packed_prompt_pass_writes_on_one_card() {
    let qwen = super::vision_card_tests::path(
        "TENTA_QWEN_SMALL",
        tenta_test_models::path("bench/Qwen3.5-0.8B-Q4_K_M.gguf"),
    );
    scratch_bisection(&qwen, 16, false);
}

/// The bisection on the pair, the 27B MXFP4 file (FP8 cache, FP8 prompt mode), twelve prompts.
#[test]
#[ignore = "opens /dev/kfd on both cards and needs qwen38-27b-mxfp4-w4a4.gguf (TENTA_QWEN38_MXFP4)"]
fn no_scratch_buffer_is_read_past_what_a_packed_prompt_pass_writes_on_the_pair_mxfp4() {
    let qwen = super::vision_card_tests::path(
        "TENTA_QWEN38_MXFP4",
        tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf"),
    );
    scratch_bisection(&qwen, 12, true);
}

/// **The served tests' prefill chunk: the server's** (`tenta serve` on the 27B MXFP4 file plans the
/// FP8 prompt mode, whose chunk is its 2,048-token pass, `precision::FP8_PROMPT_PASS`): a prompt of up
/// to 2,048 tokens is one pass of its own padded width, as the server runs it, not cut into the exact
/// path's 256-token chunks (window a32-probe: at 256 the 665-token prompt ran as three passes the
/// server never runs).
const SERVED_CHUNK: u64 = crate::kernels::precision::FP8_PROMPT_PASS as u64;

/// The served tests' window a seat: room for the longest served prompt and its 400 tokens.
const SERVED_WINDOW: u64 = 2_048;

/// **The served sequence of levels, every row a number** (window a32-nan4: the served check fenced
/// nothing but answered six of the sixteen-client level's first requests a prompt row with no number):
/// levels of 1, 8 and 16 seats in turn, as the pool check runs them — each level's prompts in one
/// packed call, then `steps` batched `step_greedy` rounds of every seat, then every seat cut to
/// nothing — on one loaded model, so each level reads what the levels before it left in the scratch,
/// the state pages and the cache blocks. Every prompt row must be finite and every pick a token.
/// `poison` fills, between two levels while no seat holds a position, the cache (`"cache"`) or one
/// named scratch buffer (`ScheduleEngine::SCRATCH_NAMES`) with NaN, and then the next level must still
/// answer the bits it answers without the fill: a row reads no cache position past its own reach and
/// no scratch it does not write.
fn served_sequence(qwen: &std::path::Path, steps: usize, poison: Option<&str>, chained: bool) {
    let _lock = executor::plugin_lock();
    executor::reset();
    let mut host = Host::open_pair();
    let (text, vocabulary, prompts) =
        try_load_qwen_spanning(&mut host, qwen, 16, SERVED_WINDOW, true, SERVED_CHUNK)
            .unwrap_or_else(|(refusal, detail)| panic!("sealed: {refusal:?}: {detail}"));
    let raw = text.model.0.raw;
    // longer prompts, as the pool check sends (74 to 108 tokens): each one twice over
    let prompts: Vec<Vec<u32>> = prompts
        .iter()
        .map(|prompt| prompt.iter().chain(prompt.iter()).copied().collect())
        .collect();
    let prompt_of = |seat: u32| &prompts[seat as usize % prompts.len()];
    let level = |host: &mut Host, seats: u32| -> Vec<Vec<GreedyPickRepr>> {
        for seat in 0..seats {
            host.fresh_seat(
                &text,
                seat,
                prompt_of(seat).len() as u64 + steps as u64 + 16,
            );
        }
        let chunks: Vec<PrefillChunkInput<'_>> = (0..seats)
            .map(|seat| PrefillChunkInput {
                slot: seat,
                decides: true,
                decode_row: false,
                first_position: 0,
                tokens: prompt_of(seat),
                prompt_end: prompt_of(seat).len() as u64,
            })
            .collect();
        let mut rows = vec![vec![0.0_f32; vocabulary]; chunks.len()];
        let seat_context = host.seat(&text, 0);
        {
            let mut views: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
            host.adapter
                .prefill_rows(text.executable, &seat_context, &chunks, &mut views)
                .unwrap_or_else(|refusal| panic!("level {seats}: the prompts: {refusal:?}"));
        }
        for (seat, row) in rows.iter().enumerate() {
            assert!(
                row.iter().all(|value| value.is_finite()),
                "level {seats} (poison {poison:?}): seat {seat}'s prompt row holds a value that is \
                 not a number"
            );
        }
        let mut next: Vec<u32> = rows
            .iter()
            .map(|row| GreedyPickRepr::of_row(row).token)
            .collect();
        let mut at: Vec<u64> = (0..seats)
            .map(|seat| prompt_of(seat).len() as u64)
            .collect();
        let mut answers = vec![
            rows.iter()
                .map(|row| GreedyPickRepr::of_row(row))
                .collect::<Vec<_>>(),
        ];
        if chained {
            // **The road a server without speculation decodes by** (ABI 44 group 41): each round
            // enqueued behind the one in flight, its tokens the device's own picks of the round before
            let check = |host: &mut Host, ticket: u64, round: usize| -> Vec<GreedyPickRepr> {
                let mut picks = vec![GreedyPickRepr::default(); seats as usize];
                host.adapter
                    .collect_step_greedy(text.executable, ticket, &mut picks)
                    .unwrap_or_else(|refusal| panic!("level {seats} round {round}: {refusal:?}"));
                for (seat, pick) in picks.iter().enumerate() {
                    assert_ne!(
                        pick.token,
                        GreedyPickRepr::NONE_TOKEN,
                        "level {seats} chained round {round} (poison {poison:?}): seat {seat} \
                         answered no token"
                    );
                }
                picks
            };
            let mut live: Option<u64> = None;
            for round in 0..steps {
                let batch: Vec<ChainedStepRepr> = (0..seats)
                    .map(|seat| ChainedStepRepr {
                        struct_size: std::mem::size_of::<ChainedStepRepr>(),
                        slot: seat,
                        token: if live.is_some() {
                            0
                        } else {
                            next[seat as usize]
                        },
                        position: at[seat as usize],
                        token_source: if live.is_some() {
                            CHAINED_TOKEN_PREVIOUS_PICK
                        } else {
                            CHAINED_TOKEN_GIVEN
                        },
                        reserved: 0,
                    })
                    .collect();
                let ticket = 1 + round as u64;
                host.adapter
                    .enqueue_step_greedy(text.executable, &seat_context, &batch, ticket)
                    .unwrap_or_else(|refusal| panic!("level {seats} round {round}: {refusal:?}"));
                for position in &mut at {
                    *position += 1;
                }
                if let Some(before) = live.replace(ticket) {
                    answers.push(check(host, before, round));
                }
            }
            if let Some(before) = live {
                answers.push(check(host, before, steps));
            }
            return answers;
        }
        for round in 0..steps {
            let batch: Vec<BatchedStepRepr> = (0..seats)
                .map(|seat| step(seat, next[seat as usize], at[seat as usize]))
                .collect();
            let flags = vec![1_u8; batch.len()];
            let mut picks = vec![GreedyPickRepr::default(); batch.len()];
            let mut marks = vec![0_u8; batch.len()];
            host.adapter
                .step_greedy(
                    text.executable,
                    &seat_context,
                    &batch,
                    &flags,
                    &mut [],
                    &mut picks,
                    &mut marks,
                )
                .unwrap_or_else(|refusal| panic!("level {seats} round {round}: {refusal:?}"));
            for (seat, pick) in picks.iter().enumerate() {
                assert_ne!(
                    pick.token,
                    GreedyPickRepr::NONE_TOKEN,
                    "level {seats} round {round} (poison {poison:?}): seat {seat} answered no token"
                );
                next[seat] = pick.token;
                at[seat] += 1;
            }
            answers.push(picks);
        }
        answers
    };
    let mut reference = Vec::new();
    for seats in [1_u32, 8, 16] {
        reference.push(level(&mut host, seats));
    }
    if let Some(name) = poison {
        // the same levels again, each over what the fill left: the answers must be the clean run's
        for (index, seats) in [1_u32, 8, 16].into_iter().enumerate() {
            for seat in 0..16 {
                host.fresh_seat(&text, seat, 16);
            }
            match name {
                "cache" => executor::poison_cache_for_a_test(raw).expect("the cache poisoned"),
                buffer => executor::fill_scratch_for_a_test(raw, Some(buffer), 0xff)
                    .expect("the buffer poisoned"),
            }
            let answers = level(&mut host, seats);
            assert_eq!(
                answers, reference[index],
                "level {seats}: the answers moved with what the {name} held"
            );
        }
    }
    println!("served-sequence poison={poison:?} steps={steps}: every row a number");
    executor::reset();
}

/// The served sequence on the 27B MXFP4 pair, 400 tokens a level, as the pool check runs it.
#[test]
#[ignore = "opens /dev/kfd on both cards and needs qwen38-27b-mxfp4-w4a4.gguf (TENTA_QWEN38_MXFP4)"]
fn the_served_sequence_answers_numbers_on_the_tensor_pair_mxfp4() {
    let qwen = super::vision_card_tests::path(
        "TENTA_QWEN38_MXFP4",
        tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf"),
    );
    served_sequence(&qwen, 400, None, false);
}

/// The served sequence on the 27B MXFP4 pair through chained greedy rounds, the road the pool
/// check's server takes with speculation off.
#[test]
#[ignore = "opens /dev/kfd on both cards and needs qwen38-27b-mxfp4-w4a4.gguf (TENTA_QWEN38_MXFP4)"]
fn the_chained_served_sequence_answers_numbers_on_the_tensor_pair_mxfp4() {
    let qwen = super::vision_card_tests::path(
        "TENTA_QWEN38_MXFP4",
        tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf"),
    );
    served_sequence(&qwen, 400, None, true);
}

/// The served sequence with the cache full of NaN between the levels: a row must read no cache
/// position past its own reach (blocks are given back holding what their holder left).
#[test]
#[ignore = "opens /dev/kfd on both cards and needs qwen38-27b-mxfp4-w4a4.gguf (TENTA_QWEN38_MXFP4)"]
fn a_reused_cache_block_reaches_no_row_on_the_tensor_pair_mxfp4() {
    let qwen = super::vision_card_tests::path(
        "TENTA_QWEN38_MXFP4",
        tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf"),
    );
    served_sequence(&qwen, 64, Some("cache"), false);
    served_sequence(&qwen, 64, Some("cache"), true);
}

/// The served sequence with each scratch buffer alone full of NaN between the levels (the small
/// hybrid file, fast): batched steps and prompts after earlier levels read no scratch they do not
/// write. Prints one line a buffer and fails on the first that moves an answer.
#[test]
#[ignore = "opens /dev/kfd on both cards and needs Qwen3.5-0.8B-Q4_K_M.gguf (TENTA_QWEN_SMALL)"]
fn the_served_sequence_reads_no_scratch_it_does_not_write_on_the_pair() {
    let qwen = super::vision_card_tests::path(
        "TENTA_QWEN_SMALL",
        tenta_test_models::path("bench/Qwen3.5-0.8B-Q4_K_M.gguf"),
    );
    for chained in [false, true] {
        served_sequence(&qwen, 64, Some("cache"), chained);
        for name in crate::kernels::schedule::ScheduleEngine::SCRATCH_NAMES {
            served_sequence(&qwen, 64, Some(name), chained);
        }
    }
}

/// The pool check's corpus (window a32-nan6), one prompt a line, each in the chat template the 27B
/// declares, as the server renders a user turn with an empty thought.
pub(super) fn corpus_prompts(qwen: &std::path::Path) -> Vec<Vec<u32>> {
    use tenta_serving::model::{AdmittedModel, ModelAdmissionBody};
    use tenta_serving::ports::PromptEncoder;
    use tenta_serving::{ChatTemplateRenderer, ModelDeclaredTemplate};
    let corpus = std::fs::read_to_string(tenta_test_models::path("a32/fp8dec-corpus.txt"))
        .expect("the corpus");
    let mut original = ModelAdmissionBody::prepare();
    assert!(
        AdmittedModel::admit(&mut original, qwen),
        "{:?}",
        original.refusal()
    );
    let model = std::rc::Rc::clone(original.model().expect("the admitted model"));
    // **The server's road, word for word** (`tenta serve --framing none-added --chat-template
    // as-model-declares`, `POST /v1/serve`): the pool check's body read by the native wire reader,
    // the turns rendered by the model's declared template with the request's own context, as
    // `ServingEntry` renders them, and the text encoded with no framing added.
    let template = ModelDeclaredTemplate::of(&model).expect("the model's declared template");
    let encoder = model.encoder_without_framing().expect("an encoder");
    let json = |text: &str| -> String {
        let mut out = String::with_capacity(text.len() + 2);
        out.push('"');
        for c in text.chars() {
            match c {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                c if u32::from(c) < 0x20 => out.push_str(&format!("\\u{:04x}", u32::from(c))),
                c => out.push(c),
            }
        }
        out.push('"');
        out
    };
    corpus
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|question| {
            let body = format!(
                "{{\"service\":\"generation\",\"model\":\"default\",\"messages\":[{{\"role\":\"user\",\"content\":{}}}],\"max_tokens\":400}}",
                json(question)
            );
            let request = tenta_serving::wire::read_request(
                body.as_bytes(),
                tenta_serving::auth::PresentedCredential::presented("pool-check"),
                &tenta_structured_output::limits::GrammarLimits::strict(),
            )
            .expect("the pool check's body");
            let rendered = template
                .render_with(request.turns(), &request.render_context())
                .expect("rendered");
            encoder.encode(&rendered).expect("encoded")
        })
        .collect()
}

/// **The pool check's prompts on the 27B MXFP4 pair, every row a number** (window a32-nan6: the
/// sixteen-client level's six new prompts answered a row with no number on the served road, which
/// main answered as finite text). Each of the corpus's first sixteen prompts, rendered as the server
/// renders them, is prefilled alone on a fresh seat, then all sixteen packed in one call; every row
/// must be a number.
#[test]
#[ignore = "opens /dev/kfd on both cards and needs qwen38-27b-mxfp4-w4a4.gguf and <test models>/a32/fp8dec-corpus.txt"]
fn the_pool_checks_prompts_answer_numbers_on_the_tensor_pair_mxfp4() {
    let _lock = executor::plugin_lock();
    executor::reset();
    let qwen = super::vision_card_tests::path(
        "TENTA_QWEN38_MXFP4",
        tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf"),
    );
    let prompts: Vec<Vec<u32>> = corpus_prompts(&qwen).into_iter().take(16).collect();
    let mut host = Host::open_pair();
    let (text, vocabulary, _) =
        try_load_qwen_spanning(&mut host, &qwen, 16, SERVED_WINDOW, true, SERVED_CHUNK)
            .unwrap_or_else(|(refusal, detail)| panic!("sealed: {refusal:?}: {detail}"));
    let prefill = |host: &mut Host, seats: &[u32]| -> Vec<Vec<f32>> {
        for &seat in seats {
            host.fresh_seat(&text, seat, prompts[seat as usize].len() as u64 + 16);
        }
        let chunks: Vec<PrefillChunkInput<'_>> = seats
            .iter()
            .map(|&seat| PrefillChunkInput {
                slot: seat,
                decides: true,
                decode_row: false,
                first_position: 0,
                tokens: &prompts[seat as usize],
                prompt_end: prompts[seat as usize].len() as u64,
            })
            .collect();
        let mut rows = vec![vec![0.0_f32; vocabulary]; chunks.len()];
        let context = host.seat(&text, 0);
        {
            let mut views: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
            host.adapter
                .prefill_rows(text.executable, &context, &chunks, &mut views)
                .expect("the prompts");
        }
        rows
    };
    let finite = |row: &[f32]| row.iter().all(|value| value.is_finite());
    let mut broken = Vec::new();
    for seat in 0..prompts.len() as u32 {
        let row = prefill(&mut host, &[seat]).remove(0);
        println!(
            "pool-prompt {seat} tokens={} alone finite={}",
            prompts[seat as usize].len(),
            finite(&row)
        );
        if !finite(&row) {
            broken.push(seat);
        }
    }
    let all: Vec<u32> = (0..prompts.len() as u32).collect();
    let packed = prefill(&mut host, &all);
    for (seat, row) in packed.iter().enumerate() {
        if !finite(row) {
            println!("pool-prompt {seat} packed finite=false");
            if !broken.contains(&(seat as u32)) {
                broken.push(seat as u32);
            }
        }
    }
    assert!(
        broken.is_empty(),
        "prompts answering a row that is not a number: {broken:?}"
    );
    executor::reset();
}

/// **The pool check's own sequence, ended as the server ends a request** (window a32-poolnan: the
/// six first arrivals of the sixteen-client level, on seats 0 to 5 that the eight-client level had
/// held, answered a prompt row with no number; the same prompts had answered at level 8). Levels of
/// 1, 8 and then the first six of 16 requests, the server's prompt lengths (74 to 108 tokens, the
/// corpus's prompts cut or repeated to them), each level's prompts in one packed call and 400 chained
/// greedy rounds; a request then ends as `execute.rs` ends one that stands ahead: the round behind
/// the last is collected (adopted) and the seat released (`release_seat`), not cut by the test.
/// Every prompt row of every level must be a number.
#[test]
#[ignore = "opens /dev/kfd on both cards and needs qwen38-27b-mxfp4-w4a4.gguf and <test models>/a32/fp8dec-corpus.txt"]
fn the_pool_checks_sequence_answers_numbers_on_reused_seats_on_the_tensor_pair_mxfp4() {
    let _lock = executor::plugin_lock();
    executor::reset();
    let qwen = super::vision_card_tests::path(
        "TENTA_QWEN38_MXFP4",
        tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf"),
    );
    let corpus = corpus_prompts(&qwen);
    let shaped = |index: usize, length: usize| -> Vec<u32> {
        let source = &corpus[index % corpus.len()];
        (0..length).map(|at| source[at % source.len()]).collect()
    };
    let levels: [Vec<Vec<u32>>; 3] = [
        vec![shaped(0, 74)],
        [74, 82, 108, 75, 83, 78, 79, 77]
            .iter()
            .enumerate()
            .map(|(index, length)| shaped(index, *length))
            .collect(),
        [74, 82, 108, 75, 83, 79]
            .iter()
            .enumerate()
            .map(|(index, length)| shaped(index, *length))
            .collect(),
    ];
    let mut host = Host::open_pair();
    let (text, vocabulary, _) =
        try_load_qwen_spanning(&mut host, &qwen, 16, SERVED_WINDOW, true, SERVED_CHUNK)
            .unwrap_or_else(|(refusal, detail)| panic!("sealed: {refusal:?}: {detail}"));
    for (level, prompts) in levels.iter().enumerate() {
        let seats = prompts.len() as u32;
        for seat in 0..seats {
            host.fresh_seat(&text, seat, prompts[seat as usize].len() as u64 + 420);
        }
        let chunks: Vec<PrefillChunkInput<'_>> = (0..seats)
            .map(|seat| PrefillChunkInput {
                slot: seat,
                decides: true,
                decode_row: false,
                first_position: 0,
                tokens: &prompts[seat as usize],
                prompt_end: prompts[seat as usize].len() as u64,
            })
            .collect();
        let mut rows = vec![vec![0.0_f32; vocabulary]; chunks.len()];
        let context = host.seat(&text, 0);
        {
            let mut views: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
            host.adapter
                .prefill_rows(text.executable, &context, &chunks, &mut views)
                .unwrap_or_else(|refusal| panic!("level {level}: the prompts: {refusal:?}"));
        }
        for (seat, row) in rows.iter().enumerate() {
            let bad = row.iter().filter(|value| !value.is_finite()).count();
            assert_eq!(
                bad, 0,
                "level {level}: seat {seat}'s prompt row holds {bad} values that are not numbers"
            );
        }
        if level == 2 {
            break;
        }
        let mut at: Vec<u64> = prompts.iter().map(|prompt| prompt.len() as u64).collect();
        let first: Vec<u32> = rows
            .iter()
            .map(|row| GreedyPickRepr::of_row(row).token)
            .collect();
        let round = |host: &mut Host, given: bool, at: &[u64], ticket: u64| {
            let batch: Vec<ChainedStepRepr> = (0..seats)
                .map(|seat| ChainedStepRepr {
                    struct_size: std::mem::size_of::<ChainedStepRepr>(),
                    slot: seat,
                    token: if given { first[seat as usize] } else { 0 },
                    position: at[seat as usize],
                    token_source: if given {
                        CHAINED_TOKEN_GIVEN
                    } else {
                        CHAINED_TOKEN_PREVIOUS_PICK
                    },
                    reserved: 0,
                })
                .collect();
            host.adapter
                .enqueue_step_greedy(text.executable, &context, &batch, ticket)
                .unwrap_or_else(|refusal| panic!("level {level} ticket {ticket}: {refusal:?}"));
        };
        let collect = |host: &mut Host, ticket: u64| {
            let mut picks = vec![GreedyPickRepr::default(); seats as usize];
            host.adapter
                .collect_step_greedy(text.executable, ticket, &mut picks)
                .unwrap_or_else(|refusal| panic!("level {level} ticket {ticket}: {refusal:?}"));
            picks
        };
        // 400 rounds, two in flight, then the round behind the last one collected as adopted
        round(&mut host, true, &at, 1);
        for position in &mut at {
            *position += 1;
        }
        for ticket in 2..=401_u64 {
            round(&mut host, false, &at, ticket);
            for position in &mut at {
                *position += 1;
            }
            let _ = collect(&mut host, ticket - 1);
        }
        let _ = collect(&mut host, 401);
        for seat in 0..seats {
            let context = host.seat(&text, seat);
            host.adapter
                .release_seat(&context)
                .unwrap_or_else(|refusal| {
                    panic!("level {level}: seat {seat} released: {refusal:?}")
                });
        }
    }
    println!("pool-check sequence on reused seats: every prompt row a number");
    executor::reset();
}

/// **A prompt longer than one 256-row tile beside short ones, its padding read by no real row**
/// (window a32-nnr: every row with no number the server met was the deciding row of a prompt longer
/// than 256 tokens, `nan=248320 of 248320`, in the FP8 prompt mode of the 27B MXFP4 pair: the call
/// `[75 76 77 78 79 79 82 83 108 387]` and `[665]` alone). Both calls are run over cleared scratch
/// for the reference; then, for a fill of NaN (`0xff`) and of a large finite value (`0x7b`: about
/// `1.3e36` in single precision, 61,280 in half, 352 in E4M3), over the whole scratch, each named
/// buffer alone (`ScheduleEngine::SCRATCH_NAMES`, the W4A8 operands, scales and maxima and the
/// exchange's partial among them) and the cache, every row must keep the reference's bits. A real row
/// that depends on what a padding row or a stale buffer held is a row whose bits are not a function
/// of its own prompt (window a32-longpad: no fill moved a row, so main has no such dependence on
/// these shapes either: for every input that is not a NaN its programs are this branch's).
#[test]
#[ignore = "opens /dev/kfd on both cards and needs qwen38-27b-mxfp4-w4a4.gguf and <test models>/a32/fp8dec-corpus.txt"]
fn a_long_prompts_padding_reaches_no_real_row_on_the_tensor_pair_mxfp4() {
    let _lock = executor::plugin_lock();
    executor::reset();
    let qwen = super::vision_card_tests::path(
        "TENTA_QWEN38_MXFP4",
        tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf"),
    );
    let corpus = corpus_prompts(&qwen);
    let shaped = |index: usize, length: usize| -> Vec<u32> {
        let source = &corpus[index % corpus.len()];
        (0..length).map(|at| source[at % source.len()]).collect()
    };
    let mixed: Vec<Vec<u32>> = [75, 76, 77, 78, 79, 79, 82, 83, 108, 387]
        .iter()
        .enumerate()
        .map(|(index, length)| shaped(index, *length))
        .collect();
    let alone = vec![shaped(11, 665)];
    let mut host = Host::open_pair();
    let (text, vocabulary, _) =
        try_load_qwen_spanning(&mut host, &qwen, 16, SERVED_WINDOW, true, SERVED_CHUNK)
            .unwrap_or_else(|(refusal, detail)| panic!("sealed: {refusal:?}: {detail}"));
    let raw = text.model.0.raw;
    let prefill = |host: &mut Host, prompts: &[Vec<u32>]| -> Vec<Vec<f32>> {
        for (seat, prompt) in prompts.iter().enumerate() {
            host.fresh_seat(&text, seat as u32, prompt.len() as u64 + 16);
        }
        let chunks: Vec<PrefillChunkInput<'_>> = prompts
            .iter()
            .enumerate()
            .map(|(seat, prompt)| PrefillChunkInput {
                slot: seat as u32,
                decides: true,
                decode_row: false,
                first_position: 0,
                tokens: prompt,
                prompt_end: prompt.len() as u64,
            })
            .collect();
        let mut rows = vec![vec![0.0_f32; vocabulary]; chunks.len()];
        let context = host.seat(&text, 0);
        {
            let mut views: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
            host.adapter
                .prefill_rows(text.executable, &context, &chunks, &mut views)
                .expect("the prompts");
        }
        rows
    };
    let fill = |target: &str, byte: u8| {
        executor::fill_scratch_for_a_test(raw, None, 0).expect("the scratch cleared");
        match target {
            "clean" => {}
            "all" => {
                executor::fill_scratch_for_a_test(raw, None, byte).expect("the scratch filled")
            }
            "cache" => executor::fill_cache_for_a_test(raw, byte).expect("the cache filled"),
            name => {
                executor::fill_scratch_for_a_test(raw, Some(name), byte).expect("the buffer filled")
            }
        }
    };
    fill("clean", 0);
    let reference = [prefill(&mut host, &mixed), prefill(&mut host, &alone)];
    fill("clean", 0);
    let again = [prefill(&mut host, &mixed), prefill(&mut host, &alone)];
    for (call, (rows, twins)) in reference.iter().zip(&again).enumerate() {
        for (seat, (row, twin)) in rows.iter().zip(twins).enumerate() {
            assert!(
                row.iter().all(|value| value.is_finite()),
                "call {call} seat {seat}: the clean row is not all numbers"
            );
            assert_eq!(
                bits(row),
                bits(twin),
                "call {call} seat {seat}: two clean runs differ"
            );
        }
    }
    let targets: Vec<&str> = std::iter::once("all")
        .chain(crate::kernels::schedule::ScheduleEngine::SCRATCH_NAMES)
        .chain(std::iter::once("cache"))
        .collect();
    let mut leaking: Vec<(String, u8)> = Vec::new();
    for byte in [0xff_u8, 0x7b] {
        for &target in &targets {
            fill(target, byte);
            let mixed_rows = prefill(&mut host, &mixed);
            fill(target, byte);
            let alone_rows = prefill(&mut host, &alone);
            let leaks: Vec<String> = [mixed_rows, alone_rows]
                .iter()
                .zip(&reference)
                .enumerate()
                .flat_map(|(call, (rows, clean))| {
                    rows.iter()
                        .zip(clean)
                        .enumerate()
                        .filter(|(_, (row, clean))| bits(row) != bits(clean))
                        .map(move |(seat, (row, _))| {
                            let nan = row.iter().filter(|value| value.is_nan()).count();
                            format!("call{call}/seat{seat}(nan={nan})")
                        })
                        .collect::<Vec<_>>()
                })
                .collect();
            println!("long-prompt-padding fill={byte:#04x} target={target} leaks={leaks:?}");
            if !leaks.is_empty() {
                leaking.push((target.to_owned(), byte));
            }
        }
    }
    assert!(
        leaking.is_empty(),
        "fills that reached a real row: {leaking:?}"
    );
    executor::reset();
}

/// **The server's own prompts of more than 256 tokens, in the server's call shapes, every row a
/// number** (window a32-longpad: padding and stale memory were cleared of blame, so the served NaN
/// is a function of the tokens). The corpus is rendered as `tenta serve --framing none-added
/// --chat-template as-model-declares` renders `POST /v1/serve` (`corpus_prompts`), and prompts 10 to
/// 15 must come out at the server's counts, 387 to 665 tokens. The server's three calls are run
/// (`[75 76 77 78 79 79 82 83 108 387]`, `[407 417 459 482]`, `[665]`), and `[665]` alone; every
/// row must be a number.
#[test]
#[ignore = "opens /dev/kfd on both cards and needs qwen38-27b-mxfp4-w4a4.gguf and <test models>/a32/fp8dec-corpus.txt"]
fn the_servers_long_prompts_answer_numbers_on_the_tensor_pair_mxfp4() {
    let _lock = executor::plugin_lock();
    executor::reset();
    let qwen = super::vision_card_tests::path(
        "TENTA_QWEN38_MXFP4",
        tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf"),
    );
    let corpus: Vec<Vec<u32>> = corpus_prompts(&qwen).into_iter().take(16).collect();
    let lengths: Vec<usize> = corpus.iter().map(Vec::len).collect();
    println!("server-prompts lengths={lengths:?}");
    let mut long: Vec<usize> = lengths[10..16].to_vec();
    long.sort_unstable();
    assert_eq!(
        long,
        [387, 407, 417, 459, 482, 665],
        "the corpus is not rendered at the server's counts: {lengths:?}"
    );
    let mut used = vec![false; corpus.len()];
    let mut by_length = |length: usize| -> usize {
        let index = (0..corpus.len())
            .find(|index| !used[*index] && corpus[*index].len() == length)
            .unwrap_or_else(|| panic!("no unused prompt of {length} tokens: {lengths:?}"));
        used[index] = true;
        index
    };
    let calls: Vec<Vec<usize>> = [
        &[75, 76, 77, 78, 79, 79, 82, 83, 108, 387][..],
        &[407, 417, 459, 482],
        &[665],
    ]
    .iter()
    .map(|shape| shape.iter().map(|length| by_length(*length)).collect())
    .collect();
    let mut host = Host::open_pair();
    let (text, vocabulary, _) =
        try_load_qwen_spanning(&mut host, &qwen, 16, SERVED_WINDOW, true, SERVED_CHUNK)
            .unwrap_or_else(|(refusal, detail)| panic!("sealed: {refusal:?}: {detail}"));
    let prefill = |host: &mut Host, prompts: &[usize]| -> Vec<Vec<f32>> {
        for (seat, prompt) in prompts.iter().enumerate() {
            host.fresh_seat(&text, seat as u32, corpus[*prompt].len() as u64 + 16);
        }
        let chunks: Vec<PrefillChunkInput<'_>> = prompts
            .iter()
            .enumerate()
            .map(|(seat, prompt)| PrefillChunkInput {
                slot: seat as u32,
                decides: true,
                decode_row: false,
                first_position: 0,
                tokens: &corpus[*prompt],
                prompt_end: corpus[*prompt].len() as u64,
            })
            .collect();
        let mut rows = vec![vec![0.0_f32; vocabulary]; chunks.len()];
        let context = host.seat(&text, 0);
        {
            let mut views: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
            host.adapter
                .prefill_rows(text.executable, &context, &chunks, &mut views)
                .expect("the prompts");
        }
        rows
    };
    let nan = |row: &[f32]| row.iter().filter(|value| !value.is_finite()).count();
    let mut broken: Vec<usize> = Vec::new();
    for call in &calls {
        let rows = prefill(&mut host, call);
        for (prompt, row) in call.iter().zip(&rows) {
            println!(
                "server-prompts call={:?} prompt={prompt} tokens={} not_numbers={}",
                call.iter()
                    .map(|index| corpus[*index].len())
                    .collect::<Vec<_>>(),
                corpus[*prompt].len(),
                nan(row)
            );
            if nan(row) > 0 && !broken.contains(prompt) {
                broken.push(*prompt);
            }
        }
    }
    for &prompt in &calls[2] {
        let alone = prefill(&mut host, &[prompt]);
        println!(
            "server-prompts alone prompt={prompt} tokens={} not_numbers={}",
            corpus[prompt].len(),
            nan(&alone[0])
        );
    }
    assert!(
        broken.is_empty(),
        "the server's prompts answering a row that is not all numbers: {broken:?}"
    );
    executor::reset();
}
