// =============================================================================
// File: stream_store_card_tests.rs
// Description: The permanent card tests of the Stream engine's host key/value store read in place (plan role 19):
//              Qwen4-35B-A3B sealed with a store, seats whose oldest blocks the host's spill word moved into it, and
//              their decode steps, verify passes, drafts and prompt passes (staged or read in place) held bit for bit to
//              seats of the same prompts whose blocks all stayed on the card: alone, through the replayed decode graph,
//              several in one batch, drafted, a 2,048-row chunk run and a new turn. Hardware, run by hand.
// Example: cargo test -p tenta-backend-nvidia --lib --features nvidia stream_store_card_tests -- --ignored --nocapture
// =============================================================================

use super::stream_chunk_run_card_tests::{chunks_of, keys_of, tokens, with_sealed_qwen4};
use super::stream_cut_card_tests::{Served, step, write};
use super::stream_dflash_card_tests::qwen4_drafter;
use crate::plugin::error::NvidiaResult;
use crate::plugin::serving::RunIn;
use tenta_device::plugin::repr::{BatchedStepRepr, GreedyPickRepr, SideRowKey};
use tenta_pool_runtime::side_rows::NgramSideRows;

use crate::plugin::serving::chunk_run::JOINED_PASSES;
use crate::stream::step::STAGED_PASSES;
use std::sync::atomic::Ordering;

/// The served window: a prompt past the indexer's budget (2,048 positions) and its decode steps.
const POSITIONS: u64 = 8_192;
/// The host store of the plan (role 19): about 3,100 slots of the 10 QSA layers' keys, values and indexer lanes.
pub(super) const HOST_STORE: u64 = 1 << 30;
/// One `prefill_rows` word a chunk of the floor's 128 rows.
const CHUNK: usize = 128;
/// The spill word's ask: every block past the seat's keep tail.
const EVERY_BLOCK: u64 = 1 << 20;

/// A row's values as their bits.
fn bits(row: &[f32]) -> Vec<u32> {
    row.iter().map(|v| v.to_bits()).collect()
}

/// **`text[..prompt]` written on `slot`**, one `prefill_rows` word a chunk of [`CHUNK`] rows (`prompt` a multiple of it),
/// its side rows staged as the host stages them.
pub(super) fn prompt_on(
    model: &mut Served,
    side: &mut NgramSideRows,
    slot: u32,
    text: &[u32],
    prompt: usize,
) -> NvidiaResult<()> {
    for chunk in chunks_of(slot, text, 0, &vec![CHUNK; prompt / CHUNK], false, prompt) {
        assert!(write(model, side, &chunk, None, 0)?, "a whole pass");
    }
    Ok(())
}

/// **`slot`'s oldest blocks spilled into the host store on the host's word** (ABI 56, the shared room road): every
/// block past its keep tail; the blocks moved, each now a store id of the seat's table row.
pub(super) fn spill(model: &mut Served, slot: u32) -> NvidiaResult<u64> {
    let moved = model.spill_seat(slot, EVERY_BLOCK)?;
    let engine = model.stream_engine();
    let (pool, max_blocks) = (engine.limits.pool_blocks as u32, engine.limits.max_blocks);
    let row = &engine.tables[slot as usize * max_blocks..(slot as usize + 1) * max_blocks];
    let stored = row.iter().filter(|block| **block >= pool).count() as u64;
    assert!(moved > 0, "seat {slot}: the word spilled a block");
    assert_eq!(
        stored, moved,
        "seat {slot}: every moved block is a store id"
    );
    eprintln!("stream store: seat {slot} spilled {moved} blocks into the host store");
    Ok(moved)
}

/// **One decode pass of `steps`** (`(slot, token, position)`, one row a seat), its side rows staged as the host stages
/// them: each row.
fn decode(
    model: &mut Served,
    side: &mut NgramSideRows,
    vocabulary: usize,
    steps: &[(u32, u32, usize)],
) -> NvidiaResult<Vec<Vec<f32>>> {
    let steps: Vec<BatchedStepRepr> = steps
        .iter()
        .map(|&(slot, token, position)| BatchedStepRepr {
            struct_size: std::mem::size_of::<BatchedStepRepr>(),
            slot,
            token,
            position: position as u64,
        })
        .collect();
    let keys: Vec<SideRowKey> = steps
        .iter()
        .map(|step| SideRowKey {
            slot: step.slot,
            token: step.token,
            position: step.position,
        })
        .collect();
    let staged = side.stage(&keys).expect("the pass's side rows");
    model.stage_side_rows(0, staged.rows)?;
    let mut rows = vec![vec![0.0_f32; vocabulary]; steps.len()];
    let mut presence = vec![0_u8; steps.len()];
    {
        let mut outs: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
        model.decode_rows(&steps, &mut presence, &mut outs)?;
    }
    assert!(presence.iter().all(|p| *p == 1), "every row answered");
    side.commit(staged.histories);
    Ok(rows)
}

/// **One verify pass of `runs`** (`(slot, first, tokens)`), its side rows staged as the host stages them: every row, in
/// run order then token order.
fn verify(
    model: &mut Served,
    side: &mut NgramSideRows,
    vocabulary: usize,
    runs: &[(u32, usize, Vec<u32>)],
) -> NvidiaResult<Vec<f32>> {
    let inputs: Vec<RunIn> = runs
        .iter()
        .map(|(slot, first, tokens)| RunIn {
            slot: *slot,
            first: *first as u64,
            tokens: tokens.clone(),
        })
        .collect();
    let keys: Vec<SideRowKey> = inputs
        .iter()
        .flat_map(|run| {
            run.tokens
                .iter()
                .zip(run.first..)
                .map(|(&token, position)| SideRowKey {
                    slot: run.slot,
                    token,
                    position,
                })
        })
        .collect();
    let rows = side.stage_verify(&keys).expect("the verify's side rows");
    model.stage_side_rows(0, rows)?;
    let total: usize = runs.iter().map(|(_, _, tokens)| tokens.len()).sum();
    model.verify_rows(&inputs, total * vocabulary * 4)
}

/// **A seat whose oldest blocks lie in the host store answers the resident seat's rows bit for bit** (role 19 read in
/// place on the Stream engine: the QSA attention's selected builds and the indexer's scores over the store's mapped
/// chunk).
///
/// Qwen4-35B-A3B is sealed with a host store of 1 GiB. One prompt of 4,096 tokens (past the indexer's budget, so the
/// selection is sparse) is written on seats 0, 1 and 2, one `prefill_rows` word a chunk; then seats 1 and 2 spill every
/// block past their keep tail into the store on the host's word. Seat 0 decodes the next nine tokens one plain step at a
/// time with the decode graphs off: the reference. Seat 1 decodes them through the replayed decode graph (its recorded
/// arguments the store's bases). Seat 2 verifies the first eight in one pass alone, commits them, and steps the ninth.
///
/// **Held bit for bit:** each of seat 1's decode rows, each of seat 2's verify rows and its step after the commit against
/// the reference's row of the same position; every row finite. **Mutations caught** (reasoned): a store slot read over the
/// pool's base (the pool's copy of a moved block is what the card holds there, another seat's or stale), the lane read at
/// a side's offset, or the store's bases of another layer: a stored block's keys, values or indexer key differ, and so do
/// the rows.
#[test]
#[ignore = "a GPU process: opens card 0 and loads the whole Qwen4-35B-A3B Q4_K_M file (21 GB)"]
fn a_stream_seat_whose_oldest_blocks_spilled_answers_the_resident_rows() {
    const PROMPT: usize = 4_096;
    const STEPS: usize = 9;
    let Some(()) = with_sealed_qwen4((POSITIONS, 3, HOST_STORE), |served, model, vocabulary| {
        let mut side = tenta_serving::side_rows::side_rows_of(model, None)
            .expect("the side rows")
            .expect("a qwen4exp model reads side rows");
        let text = tokens(64_019, PROMPT + STEPS, vocabulary as u64);
        served
            .with(|model| {
                assert!(model.stream_engine().kv.streams(), "the seal made the store");
                for slot in 0..3_u32 {
                    let acquired = model.acquire_seat()?;
                    assert_eq!(acquired.exhausted, 0, "a seat id is free");
                    model.reserve_seat(acquired.seat, POSITIONS)?;
                    prompt_on(model, &mut side, slot, &text, PROMPT)?;
                }
                spill(model, 1)?;
                spill(model, 2)?;
                model.stream_engine().set_decode_graphs(false);
                let mut reference = Vec::with_capacity(STEPS);
                for (at, &token) in text.iter().enumerate().skip(PROMPT).take(STEPS) {
                    reference.push(step(model, &mut side, vocabulary, 0, token, at)?);
                }
                model.stream_engine().set_decode_graphs(true);
                for (row, at) in (PROMPT..PROMPT + STEPS).enumerate() {
                    let got = step(model, &mut side, vocabulary, 1, text[at], at)?;
                    assert!(got.iter().all(|v| v.is_finite()), "a finite row");
                    assert_eq!(
                        bits(&got),
                        bits(&reference[row]),
                        "seat 1's decode row at position {at}"
                    );
                }
                let rows = verify(
                    model,
                    &mut side,
                    vocabulary,
                    &[(2, PROMPT, text[PROMPT..PROMPT + 8].to_vec())],
                )?;
                for (row, got) in rows.chunks(vocabulary).enumerate() {
                    assert_eq!(
                        bits(got),
                        bits(&reference[row]),
                        "seat 2's verify row at position {}",
                        PROMPT + row
                    );
                }
                model.commit_verified(&[(2, 8)])?;
                side.commit_kept(2, 8);
                let next = step(model, &mut side, vocabulary, 2, text[PROMPT + 8], PROMPT + 8)?;
                assert_eq!(bits(&next), bits(&reference[8]), "seat 2's step after its commit");
                eprintln!("stream store: {STEPS} decode rows and 8 verify rows over stored blocks, bit for bit");
                Ok(())
            })
            .expect("the passes run");
    }) else {
        return;
    };
}

/// **Several seats with stored blocks in one pass answer each seat's resident rows bit for bit** (role 19 read in place,
/// a batch of the Stream engine).
///
/// Qwen4-35B-A3B is sealed with a host store of 1 GiB. Three prompts of 3,072, 3,584 and 4,096 tokens are written on
/// seats 0 to 2 and again on seats 3 to 5, one `prefill_rows` word a chunk; seats 3 to 5 then spill every block past
/// their keep tail into the store. Four decode passes of seats 0 to 2 together and of seats 3 to 5 together, each seat
/// given its prompt's next tokens; then one verify pass of runs of three, one and five rows over each trio (the verify's
/// tile kernel over the store), each run committed whole.
///
/// **Held bit for bit:** every row of the stored seats' passes against its resident seat's row in the resident pass.
#[test]
#[ignore = "a GPU process: opens card 0 and loads the whole Qwen4-35B-A3B Q4_K_M file (21 GB)"]
fn stream_seats_with_stored_blocks_answer_their_resident_rows_in_one_batch() {
    const PROMPTS: [usize; 3] = [3_072, 3_584, 4_096];
    const ROUNDS: usize = 4;
    const RUNS: [usize; 3] = [3, 1, 5];
    let Some(()) = with_sealed_qwen4((POSITIONS, 6, HOST_STORE), |served, model, vocabulary| {
        let mut side = tenta_serving::side_rows::side_rows_of(model, None)
            .expect("the side rows")
            .expect("a qwen4exp model reads side rows");
        let texts: Vec<Vec<u32>> = PROMPTS
            .iter()
            .enumerate()
            .map(|(at, &prompt)| tokens(12_007 + at as u64, prompt + ROUNDS + 8, vocabulary as u64))
            .collect();
        served
            .with(|model| {
                for slot in 0..6_u32 {
                    let acquired = model.acquire_seat()?;
                    assert_eq!(acquired.exhausted, 0, "a seat id is free");
                    model.reserve_seat(acquired.seat, POSITIONS)?;
                    let text = slot as usize % 3;
                    prompt_on(model, &mut side, slot, &texts[text], PROMPTS[text])?;
                }
                for slot in 3..6 {
                    spill(model, slot)?;
                }
                let steps_of = |first: u32, round: usize| -> Vec<(u32, u32, usize)> {
                    (0..3)
                        .map(|seat| {
                            let at = PROMPTS[seat] + round;
                            (first + seat as u32, texts[seat][at], at)
                        })
                        .collect()
                };
                for round in 0..ROUNDS {
                    let resident = decode(model, &mut side, vocabulary, &steps_of(0, round))?;
                    let stored = decode(model, &mut side, vocabulary, &steps_of(3, round))?;
                    for (seat, (got, want)) in stored.iter().zip(&resident).enumerate() {
                        assert!(got.iter().all(|v| v.is_finite()), "a finite row");
                        assert_eq!(
                            bits(got),
                            bits(want),
                            "round {round}: seat {}'s row in the stored batch",
                            3 + seat
                        );
                    }
                }
                let runs_of = |first: u32| -> Vec<(u32, usize, Vec<u32>)> {
                    (0..3)
                        .map(|seat| {
                            let at = PROMPTS[seat] + ROUNDS;
                            (first + seat as u32, at, texts[seat][at..at + RUNS[seat]].to_vec())
                        })
                        .collect()
                };
                let resident = verify(model, &mut side, vocabulary, &runs_of(0))?;
                let stored = verify(model, &mut side, vocabulary, &runs_of(3))?;
                for (row, (got, want)) in stored
                    .chunks(vocabulary)
                    .zip(resident.chunks(vocabulary))
                    .enumerate()
                {
                    assert_eq!(bits(got), bits(want), "the stored batch's verify row {row}");
                }
                // each run kept whole: a run of one keeps its token (group 22's rule), so none commits to nothing
                for slot in 0..6_u32 {
                    let kept = RUNS[slot as usize % 3];
                    model.commit_verified(&[(slot, kept as u64)])?;
                    side.commit_kept(slot, kept);
                }
                eprintln!(
                    "stream store: {ROUNDS} decode passes of three stored seats and a verify of {} rows, bit for bit",
                    RUNS.iter().sum::<usize>()
                );
                Ok(())
            })
            .expect("the passes run");
    }) else {
        return;
    };
}

/// A speculative round of one seat: its proposals, its verify rows' bits and the tokens it kept.
type Round = (Vec<u32>, Vec<u32>, usize);

/// **A drafted seat over a stored context answers the resident seat's drafts and rows bit for bit** (role 19 read in
/// place beside the Stream engine's DFlash 2 drafter).
///
/// Qwen4-35B-A3B is sealed with a host store of 1 GiB and RadixArk's drafter attached. One prompt of 4,096 tokens is
/// written on seats 0 and 1, one `prefill_rows` word a chunk (the drafter captures their taps); seat 1 then spills every
/// block past its keep tail into the store. Six speculative rounds on each seat as the host runs one at T=0: the seat
/// drafts seven tokens after its anchor, a verify pass checks the anchor and the seven, the run is committed to the
/// proposals the verify's greedy picks match plus one, and the next anchor is the pick past them.
///
/// **Held bit for bit:** each round's proposals, verify rows and kept count of seat 1 against seat 0's.
#[test]
#[ignore = "a GPU process: opens card 0, loads the whole Qwen4-35B-A3B Q4_K_M file (21 GB) and the drafter"]
fn a_drafted_stream_seat_over_a_stored_context_answers_the_resident_rows() {
    const PROMPT: usize = 4_096;
    const ROUNDS: usize = 6;
    let Some(image) = qwen4_drafter() else {
        return;
    };
    let Some(()) = with_sealed_qwen4((POSITIONS, 2, HOST_STORE), |served, model, vocabulary| {
        let mut side = tenta_serving::side_rows::side_rows_of(model, None)
            .expect("the side rows")
            .expect("a qwen4exp model reads side rows");
        let text = tokens(27_113, PROMPT + 1, vocabulary as u64);
        served
            .with(|model| {
                model
                    .stream_engine()
                    .attach_shared_drafter(&image.shape, &image.bytes)
                    .expect("the drafter attaches");
                for slot in 0..2_u32 {
                    let acquired = model.acquire_seat()?;
                    model.reserve_seat(acquired.seat, POSITIONS)?;
                    prompt_on(model, &mut side, slot, &text, PROMPT)?;
                }
                spill(model, 1)?;
                // each seat's rounds: (proposals, verify rows, kept)
                let mut rounds: [Vec<Round>; 2] = [Vec::new(), Vec::new()];
                for (slot, record) in rounds.iter_mut().enumerate() {
                    let (mut at, mut anchor) = (PROMPT, text[PROMPT]);
                    for _ in 0..ROUNDS {
                        let proposals = model
                            .stream_engine()
                            .stream_draft(slot, at, anchor, 7)
                            .expect("a draft");
                        let mut run = vec![anchor];
                        run.extend(&proposals);
                        let rows = verify(model, &mut side, vocabulary, &[(slot as u32, at, run)])?;
                        let picks: Vec<u32> = rows
                            .chunks(vocabulary)
                            .map(|row| GreedyPickRepr::of_row(row).token)
                            .collect();
                        let matched = proposals
                            .iter()
                            .zip(&picks)
                            .take_while(|(proposed, pick)| proposed == pick)
                            .count();
                        let kept = matched + 1;
                        model.commit_verified(&[(slot as u32, kept as u64)])?;
                        side.commit_kept(slot as u32, kept);
                        record.push((proposals, bits(&rows), kept));
                        anchor = picks[matched];
                        at += kept;
                    }
                }
                for (round, (stored, resident)) in rounds[1].iter().zip(&rounds[0]).enumerate() {
                    assert_eq!(stored.0, resident.0, "round {round}: the stored seat's proposals");
                    assert!(
                        stored.1 == resident.1,
                        "round {round}: the stored seat's verify rows"
                    );
                    assert_eq!(stored.2, resident.2, "round {round}: the kept count");
                }
                let kept: usize = rounds[0].iter().map(|round| round.2).sum();
                eprintln!("stream store: {ROUNDS} drafted rounds over a stored context, {kept} tokens kept, bit for bit");
                Ok(())
            })
            .expect("the rounds run");
    }) else {
        return;
    };
}

/// **`slot`'s page after its prompt, and the blocks written from `from` through `positions`** (every arena's, each a card
/// block), the card waited for.
fn written(model: &mut Served, slot: u32, from: usize, positions: usize) -> Vec<Vec<u8>> {
    model.stream_seat_state(slot as usize, from, positions)
}

/// **A lone prompt past its card's blocks, run as a 2,048-row chunk run over a stored history, answers the resident
/// 128-row grid bit for bit** (the staged pass: `engine::staged_reads`'s one window of a whole history, every QSA layer's
/// stored keys, values and indexer lanes copied once a layer and read by each of the pass's sixteen pieces).
///
/// Qwen4-35B-A3B is sealed with a host store of 1 GiB. One prompt of 6,656 tokens: its first 4,096 written on seats 0
/// and 1, one `prefill_rows` word a chunk of 128; seat 0 then spills every block past its keep tail into the store and is
/// staged as a seat promised past the card is (its windows mapped for its promise). The prompt's last 2,560 tokens: on
/// seat 0 one chunk run of twenty chunks of 128 (passes of 2,048 and 512 rows, each staging the seat's stored history),
/// the last deciding; on seat 1 one word a chunk. Then two decode steps on both.
///
/// **Held bit for bit:** the deciding row; every block the run wrote (each QSA layer's keys, values and indexer lane) and
/// the seat's page after it (GDN states, convolution windows, n-gram history, indexer ring); each decode row. The staged
/// road is proven taken (both wide passes staged, both joined). **Mutations caught** (reasoned): the staged table naming a
/// block's store slot over the window's base (another block's keys), the lanes left at the store's base with the staged
/// table (a stored block scored from another slot's lane, so the selection moves past the indexer's budget), a window
/// staged once a pass instead of once a layer (the second layer reads the first layer's keys).
#[test]
#[ignore = "a GPU process: opens card 0 and loads the whole Qwen4-35B-A3B Q4_K_M file (21 GB)"]
fn a_staged_chunk_run_over_a_stored_history_answers_the_resident_grid() {
    const HISTORY: usize = 4_096;
    const RUN: usize = 2_560;
    const STEPS: usize = 2;
    let Some(()) = with_sealed_qwen4((POSITIONS, 2, HOST_STORE), |served, model, vocabulary| {
        let mut side = tenta_serving::side_rows::side_rows_of(model, None)
            .expect("the side rows")
            .expect("a qwen4exp model reads side rows");
        let prompt = HISTORY + RUN;
        let text = tokens(71_313, prompt + STEPS, vocabulary as u64);
        served
            .with(|model| {
                for slot in 0..2_u32 {
                    let acquired = model.acquire_seat()?;
                    assert_eq!(acquired.exhausted, 0, "a seat id is free");
                    model.reserve_seat(acquired.seat, POSITIONS)?;
                    prompt_on(model, &mut side, slot, &text, HISTORY)?;
                }
                spill(model, 0)?;
                let windows = model.stage_prompt_of(0, HISTORY)?;
                assert!(windows > 0, "the staging windows are mapped");
                let lengths = vec![CHUNK; RUN / CHUNK];
                let mut rows = vec![vec![0.0_f32; vocabulary]; 2];
                // seat 0: one chunk run, staged as one payload
                let chunks = chunks_of(0, &text, HISTORY, &lengths, true, prompt);
                let keys: Vec<Vec<SideRowKey>> = chunks.iter().map(keys_of).collect();
                let staged = side
                    .stage_run(&keys.iter().map(Vec::as_slice).collect::<Vec<_>>())
                    .expect("the run's side rows");
                model.stage_side_rows(0, staged.rows.clone())?;
                let (joined, stages) = (
                    JOINED_PASSES.load(Ordering::Relaxed),
                    STAGED_PASSES.load(Ordering::Relaxed),
                );
                let (completed, stopped) =
                    model.prefill_chunk_run(&chunks, &mut [rows[0].as_mut_slice()]);
                assert!(stopped.is_none(), "the run answers OK: {stopped:?}");
                assert_eq!(completed as usize, chunks.len(), "every chunk written");
                side.commit(staged.through(chunks.len()));
                assert_eq!(
                    JOINED_PASSES.load(Ordering::Relaxed) - joined,
                    2,
                    "passes of 2,048 and 512 rows"
                );
                assert_eq!(
                    STAGED_PASSES.load(Ordering::Relaxed) - stages,
                    2,
                    "both wide passes staged the stored history"
                );
                // seat 1: one word a chunk
                for chunk in chunks_of(1, &text, HISTORY, &lengths, true, prompt) {
                    let row = chunk.decides.then_some(rows[1].as_mut_slice());
                    assert!(write(model, &mut side, &chunk, row, 0)?, "a whole pass");
                }
                assert!(rows[0].iter().all(|v| v.is_finite()), "a finite row");
                assert_eq!(bits(&rows[0]), bits(&rows[1]), "the deciding row");
                let states = [
                    written(model, 0, HISTORY, prompt),
                    written(model, 1, HISTORY, prompt),
                ];
                let differing = states[0]
                    .iter()
                    .zip(&states[1])
                    .filter(|(staged, resident)| staged != resident)
                    .count();
                assert_eq!(
                    differing, 0,
                    "{differing} of {} written blocks' arenas and the page differ",
                    states[0].len()
                );
                for (at, &token) in text.iter().enumerate().skip(prompt).take(STEPS) {
                    let got = decode(
                        model,
                        &mut side,
                        vocabulary,
                        &[(0, token, at), (1, token, at)],
                    )?;
                    assert_eq!(bits(&got[0]), bits(&got[1]), "the decode row at {at}");
                }
                eprintln!(
                    "stream store: a {RUN}-row run over a stored history of {HISTORY} staged through {windows} bytes \
                     of windows, bit for bit"
                );
                Ok(())
            })
            .expect("the passes run");
    }) else {
        return;
    };
}

/// **A new turn on a seat whose blocks were spilled answers the resident seat's bit for bit**, its prompt passes staged
/// by either road that maps the windows.
///
/// Qwen4-35B-A3B is sealed with a host store of 1 GiB. A first turn of 4,096 tokens is written on seats 0, 1 and 2, one
/// `prefill_rows` word a chunk of 128; seats 1 and 2 spill every block past their keep tail into the store. A new turn of
/// 512 tokens (four words of 128, the last deciding) is written on seat 0 (resident), then on seat 2 with no staging
/// windows mapped before its turn (its words map them: a seat promised past what it holds whose history lies in the store
/// stages its prompt, `stages_its_prompt`), then on seat 1 named a staging prompt as a seat promised past the card is.
/// Then two decode steps of the three together.
///
/// **Held bit for bit:** each seat's deciding row, the new turn's blocks and the page after it, and each decode row, seats
/// 1 and 2 against seat 0. Every one of seat 2's and seat 1's four passes stages. **Mutations caught** (reasoned): as
/// [`a_staged_chunk_run_over_a_stored_history_answers_the_resident_grid`], and a seat whose history lies in the store
/// left out of the staging rule (seat 2 stages nothing).
#[test]
#[ignore = "a GPU process: opens card 0 and loads the whole Qwen4-35B-A3B Q4_K_M file (21 GB)"]
fn a_new_turn_on_a_spilled_seat_answers_the_resident_seat() {
    const FIRST: usize = 4_096;
    const TURN: usize = 512;
    const STEPS: usize = 2;
    let Some(()) = with_sealed_qwen4((POSITIONS, 3, HOST_STORE), |served, model, vocabulary| {
        let mut side = tenta_serving::side_rows::side_rows_of(model, None)
            .expect("the side rows")
            .expect("a qwen4exp model reads side rows");
        let prompt = FIRST + TURN;
        let text = tokens(52_711, prompt + STEPS, vocabulary as u64);
        served
            .with(|model| {
                for slot in 0..3_u32 {
                    let acquired = model.acquire_seat()?;
                    assert_eq!(acquired.exhausted, 0, "a seat id is free");
                    model.reserve_seat(acquired.seat, POSITIONS)?;
                    prompt_on(model, &mut side, slot, &text, FIRST)?;
                }
                spill(model, 1)?;
                spill(model, 2)?;
                let lengths = vec![CHUNK; TURN / CHUNK];
                let mut rows = vec![vec![0.0_f32; vocabulary]; 3];
                let mut turn = |model: &mut Served, slot: u32, row: &mut [f32]| -> NvidiaResult<usize> {
                    let before = STAGED_PASSES.load(Ordering::Relaxed);
                    let mut row = Some(row);
                    for chunk in chunks_of(slot, &text, FIRST, &lengths, true, prompt) {
                        let into = if chunk.decides { row.take() } else { None };
                        assert!(write(model, &mut side, &chunk, into, 0)?, "a whole pass");
                    }
                    Ok(STAGED_PASSES.load(Ordering::Relaxed) - before)
                };
                let [resident, named, promised] = &mut rows[..] else {
                    unreachable!("three rows");
                };
                assert_eq!(turn(model, 0, resident)?, 0, "a resident seat stages nothing");
                assert_eq!(crate::plugin::serving::StepEngine::staging_windows_mapped(model.engine()), 0, "no windows before the turn");
                assert_eq!(
                    turn(model, 2, promised)?,
                    TURN / CHUNK,
                    "a stored history stages its prompt"
                );
                assert!(model.stage_prompt_of(1, FIRST)? > 0, "the windows are mapped");
                assert_eq!(turn(model, 1, named)?, TURN / CHUNK, "every pass staged");
                for (slot, row) in [(1, &*named), (2, &*promised)] {
                    assert!(row.iter().all(|v| v.is_finite()), "a finite row");
                    assert_eq!(bits(row), bits(resident), "seat {slot}'s deciding row");
                }
                let reference = written(model, 0, FIRST, prompt);
                for slot in [1, 2] {
                    assert!(
                        written(model, slot, FIRST, prompt) == reference,
                        "seat {slot}'s new turn's blocks and page"
                    );
                }
                for (at, &token) in text.iter().enumerate().skip(prompt).take(STEPS) {
                    let got = decode(
                        model,
                        &mut side,
                        vocabulary,
                        &[(0, token, at), (1, token, at), (2, token, at)],
                    )?;
                    for slot in [1, 2] {
                        assert_eq!(
                            bits(&got[slot]),
                            bits(&got[0]),
                            "seat {slot}'s decode row at {at}"
                        );
                    }
                }
                eprintln!("stream store: a {TURN}-token turn over {FIRST} stored positions, staged by both roads, bit for bit");
                Ok(())
            })
            .expect("the passes run");
    }) else {
        return;
    };
}
