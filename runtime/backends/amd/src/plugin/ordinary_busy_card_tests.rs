// =============================================================================
// File: ordinary_busy_card_tests.rs
// Description: The ordinary BUSY contract of the step, prefill and verify words on the card (plugin::error): a room
//              shortfall forced on one card (or on the last rank of the in-process pair) answers BUSY with nothing
//              moved, and the retried word answers the rows a roomy first try answers, bit for bit; a position-zero
//              step refused for room keeps the seat's old state; a prefill_rows call refused before any chunk ran
//              answers BUSY; a prompt word refused after one of its passes was written answers PARTIAL.
// Example: cargo test --release -p tenta-backend-amd --lib plugin::ordinary_busy_card_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

//! **In-process hosting**, through the adapter's own admission of every word, on the small hybrid file (the 0.8B
//! Qwen 3.5, the mixed engine: recurrent state, key/value blocks of sixteen positions, prompt passes of 256 rows).
//! The shortfall is forced by `room_short_for_tests` at the card's room making (`ScheduleEngine::card_room_for`), the
//! very point a pool short of room refuses a mapping; on the pair it is armed on the last rank, so the first rank has
//! mapped its rows when the second refuses (the rehearsal's case). Every reference row comes from a twin seat that ran
//! the same words with no shortfall. Every test opens `/dev/kfd` and is `#[ignore]`d.

use super::async_card_tests::try_load_qwen_spanning;
use super::executor;
use super::vision_card_tests::{Host, Resident, argmax, path};
use crate::kernels::schedule::room_short_for_tests;
use tenta_device::plugin::hosting::TrustedModelTransport;
use tenta_device::plugin::repr::{BatchedStepRepr, PrefillChunkInput, SeatImageRepr};
use tenta_device::plugin::status::Status;

/// The small hybrid file.
fn qwen_small() -> std::path::PathBuf {
    path(
        "TENTA_QWEN_SMALL",
        tenta_test_models::path("bench/Qwen3.5-0.8B-Q4_K_M.gguf"),
    )
}

/// The prompt every seat writes: 512 tokens, two passes of 256 a call of 512.
const LONG: usize = 512;
/// The short prompts a packed `prefill_rows` group carries.
const SHORT: usize = 100;
/// The decode steps each seat takes.
const STEPS: usize = 20;

/// A batched step of `(slot, token, position)` rows, answering every row or the refusal's status.
fn batch(
    host: &mut Host,
    text: &Resident,
    rows: &[(u32, u32, u64)],
    vocabulary: usize,
) -> Result<Vec<Vec<f32>>, Status> {
    let seat = host.seat(text, 0);
    let entries: Vec<BatchedStepRepr> = rows
        .iter()
        .map(|&(slot, token, position)| BatchedStepRepr {
            struct_size: std::mem::size_of::<BatchedStepRepr>(),
            slot,
            token,
            position,
        })
        .collect();
    let mut answered = vec![vec![0.0_f32; vocabulary]; rows.len()];
    let mut presence = vec![0_u8; rows.len()];
    {
        let mut views: Vec<&mut [f32]> = answered.iter_mut().map(Vec::as_mut_slice).collect();
        host.adapter
            .step_rows(text.executable, &seat, &entries, &mut views, &mut presence)
            .map_err(|refusal| refusal.status())?;
    }
    Ok(answered)
}

/// One `prefill_rows` call of `chunks` (`(slot, tokens)`, each from position zero and deciding).
fn packed(
    host: &mut Host,
    text: &Resident,
    chunks: &[(u32, &[u32])],
    vocabulary: usize,
) -> Result<Vec<Vec<f32>>, Status> {
    let seat = host.seat(text, 0);
    let inputs: Vec<PrefillChunkInput<'_>> = chunks
        .iter()
        .map(|&(slot, tokens)| PrefillChunkInput {
            slot,
            decides: true,
            decode_row: false,
            first_position: 0,
            tokens,
            prompt_end: tokens.len() as u64,
        })
        .collect();
    let mut answered = vec![vec![0.0_f32; vocabulary]; chunks.len()];
    {
        let mut views: Vec<&mut [f32]> = answered.iter_mut().map(Vec::as_mut_slice).collect();
        host.adapter
            .prefill_rows(text.executable, &seat, &inputs, &mut views)
            .map_err(|refusal| refusal.status())?;
    }
    Ok(answered)
}

/// The size of `slot`'s whole image standing at `positions` (group 43's query), zero for a miss.
fn image_size(host: &mut Host, text: &Resident, slot: u32, positions: u64) -> u64 {
    let image = SeatImageRepr {
        struct_size: std::mem::size_of::<SeatImageRepr>(),
        seat: host.seat(text, slot),
        start: 0,
        len: positions,
        offset: 0,
        image_bytes: 0,
        flags: 0,
        reserved: 0,
    };
    host.adapter
        .export_seat(&image, &mut [])
        .expect("the seat image query")
}

fn bit_equal(reference: &[f32], row: &[f32], what: &str) {
    assert!(
        reference.iter().all(|value| value.is_finite()),
        "{what}: the reference row is finite"
    );
    let first = reference
        .iter()
        .zip(row)
        .position(|(a, b)| a.to_bits() != b.to_bits());
    assert!(
        first.is_none(),
        "{what}: the row differs from the roomy reference's at element {first:?}"
    );
}

/// **The script, on one card (`pair` false) or on the in-process pair.** The shortfall is armed on `rank`.
fn ordinary_busy(pair: bool) {
    let lock = executor::plugin_lock();
    executor::reset();
    room_short_for_tests::disarm();
    let rank = usize::from(pair);
    let mut host = if pair {
        Host::open_pair()
    } else {
        Host::open()
    };
    let (text, vocabulary, prompts) = try_load_qwen_spanning(
        &mut host,
        &qwen_small(),
        8,
        2_048,
        pair,
        crate::kernels::working::CHUNK_TOKENS as u64,
    )
    .unwrap_or_else(|(refusal, detail)| panic!("sealed: {refusal:?}: {detail}"));
    let long: Vec<u32> = prompts
        .iter()
        .flatten()
        .copied()
        .cycle()
        .take(LONG)
        .collect();
    let short: Vec<u32> = prompts
        .iter()
        .flatten()
        .copied()
        .cycle()
        .skip(3)
        .take(SHORT)
        .collect();
    let label = if pair { "pair" } else { "one card" };

    // ---- the references, with room: like for like with every word below ------------------------
    // a packed group of two short chunks (seats 6 and 7), then seats 6 and 7 cut again
    for slot in [6, 7] {
        host.fresh_seat(&text, slot, SHORT as u64 + 16);
    }
    let short_reference = packed(&mut host, &text, &[(6, &short), (7, &short)], vocabulary)
        .expect("the packed reference");
    // the long prompt in one call of two passes on seat 0, then one step alone
    host.fresh_seat(&text, 0, (LONG + STEPS + 16) as u64);
    let long_reference = host
        .prompt(&text, 0, &long, LONG, vocabulary)
        .expect("the long reference");
    let first = argmax(&long_reference);
    let single_reference = host
        .step(&text, 0, first, LONG as u64, vocabulary)
        .expect("a reference step");
    // seats 6 and 7 write it and decode together, a batch of two a step
    for slot in [6, 7] {
        host.fresh_seat(&text, slot, (LONG + STEPS + 16) as u64);
        let row = host
            .prompt(&text, slot, &long, LONG, vocabulary)
            .expect("a reference twin's prompt");
        bit_equal(
            &long_reference,
            &row,
            &format!("{label}: seat {slot}'s prompt"),
        );
    }
    let mut reference = Vec::with_capacity(STEPS);
    let mut token = first;
    for step in 0..STEPS {
        let rows = batch(
            &mut host,
            &text,
            &[
                (6, token, (LONG + step) as u64),
                (7, token, (LONG + step) as u64),
            ],
            vocabulary,
        )
        .expect("a reference batch");
        token = argmax(&rows[0]);
        reference.push(rows);
    }

    // ---- a prefill_rows call refused before any chunk ran: BUSY, then the roomy rows --------------
    // seat 1 writes the long prompt in one call of two passes: the whole reach's room is made before
    // the first pass, and that is where the shortfall lands
    host.fresh_seat(&text, 1, (LONG + STEPS + 16) as u64);
    let armed = room_short_for_tests::arm(&lock, rank, 0);
    let refused = host.prefill(&text, 1, 0, &long, true, vocabulary);
    drop(armed);
    eprintln!("{label}: a prompt of two passes over a short pool answered {refused:?}");
    assert_eq!(refused, Err(Status::BUSY), "{label}: the prompt waits");
    let retried = host
        .prompt(&text, 1, &long, LONG, vocabulary)
        .expect("the retried prompt");
    bit_equal(
        &long_reference,
        &retried,
        &format!("{label}: the retried prompt"),
    );

    // ---- a packed group refused before it ran: BUSY, then the roomy rows ------------------------
    host.fresh_seat(&text, 4, SHORT as u64 + 16);
    host.fresh_seat(&text, 5, SHORT as u64 + 16);
    let armed = room_short_for_tests::arm(&lock, rank, 0);
    let refused = packed(&mut host, &text, &[(4, &short), (5, &short)], vocabulary);
    drop(armed);
    assert_eq!(
        refused.as_ref().err(),
        Some(&Status::BUSY),
        "{label}: the packed group waits"
    );
    let retried = packed(&mut host, &text, &[(4, &short), (5, &short)], vocabulary)
        .expect("the retried packed group");
    for (index, (expected, row)) in short_reference.iter().zip(&retried).enumerate() {
        bit_equal(
            expected,
            row,
            &format!("{label}: the retried packed chunk {index}"),
        );
    }
    eprintln!("{label}: a packed group over a short pool waited and then answered the roomy rows");

    // ---- one card: a prompt refused after its first pass was written answers PARTIAL ------------
    if !pair {
        host.fresh_seat(&text, 2, (LONG + STEPS + 16) as u64);
        // the whole reach's room (call 0) and the first pass's mapping (call 1) pass, the second
        // pass's mapping is refused
        let armed = room_short_for_tests::arm(&lock, rank, 2);
        let refused = host.prefill(&text, 2, 0, &long, true, vocabulary);
        drop(armed);
        eprintln!("{label}: a prompt refused at its second pass answered {refused:?}");
        assert_eq!(
            refused,
            Err(Status::PARTIAL),
            "{label}: a prompt that wrote a pass never answers BUSY"
        );
    }

    // ---- seats 2 and 3 write the long prompt and decode together, every batch refused once ------
    for slot in [2, 3] {
        host.fresh_seat(&text, slot, (LONG + STEPS + 16) as u64);
        let row = host
            .prompt(&text, slot, &long, LONG, vocabulary)
            .expect("a twin's prompt");
        bit_equal(
            &long_reference,
            &row,
            &format!("{label}: seat {slot}'s prompt"),
        );
    }
    let mut token = first;
    for (step, expected) in reference.iter().enumerate() {
        let at = (LONG + step) as u64;
        // the first row maps (its block through its reach, a new one at a block's first position),
        // the second's mapping is refused
        let armed = room_short_for_tests::arm(&lock, rank, 1);
        let refused = batch(
            &mut host,
            &text,
            &[(2, token, at), (3, token, at)],
            vocabulary,
        );
        drop(armed);
        assert_eq!(
            refused.as_ref().err(),
            Some(&Status::BUSY),
            "{label}: step {step}'s batch waits"
        );
        if step == 0 && !pair {
            // seat 2 holds the block its next position writes in, unwritten: its image is still its
            // positions' blocks
            assert!(
                image_size(&mut host, &text, 2, at) > 0,
                "{label}: a seat with a block past its positions moves as an image"
            );
        }
        let answered = batch(
            &mut host,
            &text,
            &[(2, token, at), (3, token, at)],
            vocabulary,
        )
        .expect("the retried batch");
        for ((slot, expected), row) in [2, 3].iter().zip(expected).zip(&answered) {
            bit_equal(
                expected,
                row,
                &format!("{label}: seat {slot}'s retried step {step}"),
            );
        }
        token = argmax(&expected[0]);
    }
    eprintln!("{label}: {STEPS} batches waited once each and then answered the roomy rows");

    // ---- a position-zero step refused for room keeps the seat's old state -----------------------
    host.fresh_seat(&text, 1, (LONG + STEPS + 16) as u64);
    let row = host
        .prompt(&text, 1, &long, LONG, vocabulary)
        .expect("seat 1's prompt");
    bit_equal(
        &long_reference,
        &row,
        &format!("{label}: seat 1's prompt again"),
    );
    let armed = room_short_for_tests::arm(&lock, rank, 0);
    let refused = batch(&mut host, &text, &[(1, 17, 0)], vocabulary);
    drop(armed);
    assert_eq!(
        refused.as_ref().err(),
        Some(&Status::BUSY),
        "{label}: the sequence's restart waits"
    );
    let continued = host
        .step(&text, 1, first, LONG as u64, vocabulary)
        .unwrap_or_else(|status| {
            panic!("{label}: the old sequence continues after the refused restart: {status:?}")
        });
    bit_equal(
        &single_reference,
        &continued,
        &format!("{label}: the step after a refused restart"),
    );
    eprintln!("{label}: a refused restart at position zero kept the seat's state");
    drop(host);
    executor::reset();
}

/// **A prompt of two passes over a pool with no host store whose free blocks hold its first pass and not its
/// second** (the review's M1, no forced refusal): the pool's block limit is held to the blocks the seats hold and
/// twenty more on card `card` (the last rank on the pair), so the prompt's 32 blocks cannot all be mapped. The word
/// answers `BUSY` before its first pass, with nothing written; the limit given back, the retry answers the roomy row.
fn whole_reach_without_a_store(pair: bool) {
    let _lock = executor::plugin_lock();
    executor::reset();
    room_short_for_tests::disarm();
    let card = usize::from(pair);
    let mut host = if pair {
        Host::open_pair()
    } else {
        Host::open()
    };
    let (text, vocabulary, prompts) = try_load_qwen_spanning(
        &mut host,
        &qwen_small(),
        2,
        1_024,
        pair,
        crate::kernels::working::CHUNK_TOKENS as u64,
    )
    .unwrap_or_else(|(refusal, detail)| panic!("sealed: {refusal:?}: {detail}"));
    let long: Vec<u32> = prompts
        .iter()
        .flatten()
        .copied()
        .cycle()
        .take(LONG)
        .collect();
    let label = if pair { "pair" } else { "one card" };
    host.fresh_seat(&text, 0, LONG as u64 + 16);
    let reference = host
        .prompt(&text, 0, &long, LONG, vocabulary)
        .expect("the long reference");
    // seat 0 cut to nothing and its promise given back; seat 1 promised one block
    let zero = host.seat(&text, 0);
    host.adapter
        .truncate_seat(&zero, 0)
        .expect("cut to nothing");
    host.adapter
        .reserve_seat(&zero, 0)
        .expect("the promise given back");
    host.fresh_seat(&text, 1, 16);
    let raw = text.model.0.raw;
    let (limit, held) = executor::limit_kv_for_a_test(raw, card, None).expect("the limit");
    executor::limit_kv_for_a_test(raw, card, Some(held + 20)).expect("the limit held");
    let refused = host.prefill(&text, 1, 0, &long, true, vocabulary);
    let reason = host.refusal_detail();
    executor::limit_kv_for_a_test(raw, card, Some(limit)).expect("the limit given back");
    eprintln!(
        "{label}: a prompt of two passes over a pool holding twenty free blocks answered {refused:?}: {reason}"
    );
    assert_eq!(refused, Err(Status::BUSY), "{label}: the prompt waits");
    let retried = host
        .prompt(&text, 1, &long, LONG, vocabulary)
        .expect("the retried prompt");
    bit_equal(
        &reference,
        &retried,
        &format!("{label}: the retried prompt"),
    );
    eprintln!("{label}: the retry over the limit given back answered the roomy row");
    drop(host);
    executor::reset();
}

/// A seat cut to nothing with no promise left, so the pool's limit may be held to the blocks the seats hold.
fn cut_unpromised(host: &mut Host, text: &Resident, slot: u32) {
    let seat = host.seat(text, slot);
    host.adapter
        .truncate_seat(&seat, 0)
        .expect("cut to nothing");
    host.adapter.reserve_seat(&seat, 0).expect("no promise");
}

/// **One word of a store-less pool held at its extent on card `card`**: the limit held to the blocks the seats
/// hold, `word` asked, the limit given back; answers what the word answered.
fn at_the_extent<T>(
    raw: u64,
    card: usize,
    word: impl FnOnce() -> Result<T, Status>,
) -> Result<T, Status> {
    let (limit, held) = executor::limit_kv_for_a_test(raw, card, None).expect("the limit");
    executor::limit_kv_for_a_test(raw, card, Some(held)).expect("the limit held at the extent");
    let answered = word();
    executor::limit_kv_for_a_test(raw, card, Some(limit)).expect("the limit given back");
    answered
}

/// **A single pass whose own mapping finds no free block, on a pool with no host store** (no forced refusal):
/// card `card`'s block limit (the last rank on the pair) is held at the blocks its seats hold for one word, so a
/// lone prompt chunk and a packed group of two find no free block and must answer `BUSY`; each batched step of two
/// and each single step is asked at the extent and either answers or (where it needs a new block) answers `BUSY`,
/// at least one batch and one single step waiting. Every word asked again with the limit given back, and every
/// step answered at the extent, answers the rows a twin seat's roomy words answered, bit for bit.
fn no_free_block_without_a_store(model: &std::path::Path, pair: bool) {
    let _lock = executor::plugin_lock();
    executor::reset();
    room_short_for_tests::disarm();
    let card = usize::from(pair);
    let mut host = if pair {
        Host::open_pair()
    } else {
        Host::open()
    };
    let (text, vocabulary, prompts) = try_load_qwen_spanning(
        &mut host,
        model,
        4,
        1_024,
        pair,
        crate::kernels::working::CHUNK_TOKENS as u64,
    )
    .unwrap_or_else(|(refusal, detail)| panic!("sealed: {refusal:?}: {detail}"));
    let short: Vec<u32> = prompts
        .iter()
        .flatten()
        .copied()
        .cycle()
        .take(SHORT)
        .collect();
    let label = if pair { "pair" } else { "one card" };
    let raw = text.model.0.raw;
    let batched = 40_usize;
    let single = 20_usize;

    // ---- the references, with room, on seats 0 and 1 ---------------------------------------------
    for slot in [0, 1] {
        cut_unpromised(&mut host, &text, slot);
    }
    let lone_reference = packed(&mut host, &text, &[(0, &short)], vocabulary)
        .expect("the lone chunk's reference")
        .remove(0);
    cut_unpromised(&mut host, &text, 0);
    let packed_reference = packed(&mut host, &text, &[(0, &short), (1, &short)], vocabulary)
        .expect("the packed reference");
    let first = argmax(&packed_reference[0]);
    let mut batch_reference = Vec::with_capacity(batched);
    let mut token = first;
    for step in 0..batched {
        let at = (SHORT + step) as u64;
        let rows = batch(
            &mut host,
            &text,
            &[(0, token, at), (1, token, at)],
            vocabulary,
        )
        .expect("a reference batch");
        token = argmax(&rows[0]);
        batch_reference.push(rows);
    }
    let mut single_reference = Vec::with_capacity(single);
    for step in 0..single {
        let row = host
            .step(&text, 0, token, (SHORT + batched + step) as u64, vocabulary)
            .expect("a reference step");
        token = argmax(&row);
        single_reference.push(row);
    }
    for slot in [0, 1] {
        cut_unpromised(&mut host, &text, slot);
    }

    // ---- the same words on seats 2 and 3, each first at the extent ------------------------------
    for slot in [2, 3] {
        cut_unpromised(&mut host, &text, slot);
    }
    let refused = at_the_extent(raw, card, || {
        packed(&mut host, &text, &[(2, &short)], vocabulary)
    });
    eprintln!(
        "{label}: a lone prompt chunk over a pool with no free block answered {:?}: {}",
        refused.as_ref().err(),
        host.refusal_detail()
    );
    assert_eq!(
        refused.err(),
        Some(Status::BUSY),
        "{label}: the lone chunk waits"
    );
    let retried = packed(&mut host, &text, &[(2, &short)], vocabulary).expect("the lone chunk");
    bit_equal(
        &lone_reference,
        &retried[0],
        &format!("{label}: the retried lone chunk"),
    );
    cut_unpromised(&mut host, &text, 2);
    let refused = at_the_extent(raw, card, || {
        packed(&mut host, &text, &[(2, &short), (3, &short)], vocabulary)
    });
    assert_eq!(
        refused.err(),
        Some(Status::BUSY),
        "{label}: the packed group waits"
    );
    let retried = packed(&mut host, &text, &[(2, &short), (3, &short)], vocabulary)
        .expect("the packed group");
    for (index, (expected, row)) in packed_reference.iter().zip(&retried).enumerate() {
        bit_equal(
            expected,
            row,
            &format!("{label}: the retried packed chunk {index}"),
        );
    }
    let mut waited = 0_usize;
    let mut token = first;
    for (step, expected) in batch_reference.iter().enumerate() {
        let at = (SHORT + step) as u64;
        let rows = [(2, token, at), (3, token, at)];
        let answered = match at_the_extent(raw, card, || batch(&mut host, &text, &rows, vocabulary))
        {
            Ok(answered) => answered,
            Err(Status::BUSY) => {
                waited += 1;
                batch(&mut host, &text, &rows, vocabulary).expect("the retried batch")
            }
            Err(status) => panic!("{label}: batch {step} at the extent answered {status:?}"),
        };
        for ((slot, expected), row) in [2, 3].iter().zip(expected).zip(&answered) {
            bit_equal(
                expected,
                row,
                &format!("{label}: seat {slot}'s batch {step}"),
            );
        }
        token = argmax(&expected[0]);
    }
    let batches_waited = waited;
    waited = 0;
    for (step, expected) in single_reference.iter().enumerate() {
        let at = (SHORT + batched + step) as u64;
        let answered = match at_the_extent(raw, card, || host.step(&text, 2, token, at, vocabulary))
        {
            Ok(answered) => answered,
            Err(Status::BUSY) => {
                waited += 1;
                host.step(&text, 2, token, at, vocabulary)
                    .expect("the retried step")
            }
            Err(status) => panic!("{label}: step {step} at the extent answered {status:?}"),
        };
        bit_equal(expected, &answered, &format!("{label}: step {step}"));
        token = argmax(expected);
    }
    eprintln!(
        "{label}: at the extent {batches_waited} of {batched} batches and {waited} of {single} single steps \
         waited (each a new block) and every row is the roomy one's"
    );
    assert!(
        batches_waited >= 1 && waited >= 1,
        "{label}: the steps that needed a new block waited"
    );
    drop(host);
    executor::reset();
}

/// **One card, no host store**: a single pass that finds no free block waits.
#[test]
#[ignore = "opens /dev/kfd and needs Qwen3.5-0.8B-Q4_K_M.gguf"]
fn a_pass_with_no_free_block_answers_busy_and_the_retry_answers_the_roomy_rows() {
    no_free_block_without_a_store(&qwen_small(), false);
}

/// **The pair, no host store, the second card at its extent**: the rehearsal is the group's `BUSY`.
#[test]
#[ignore = "opens /dev/kfd on both cards and needs Qwen3.5-0.8B-Q4_K_M.gguf"]
fn a_pass_with_no_free_block_answers_busy_and_the_retry_answers_the_roomy_rows_on_the_pair() {
    no_free_block_without_a_store(&qwen_small(), true);
}

/// **The dense engine, one card, no host store** (Bielik 7B Q4_K_M): a lone chunk (the dense prompt pass), a packed
/// pair (two chunks in one 256-row pass), batched steps and single steps that find no free block wait, and the
/// retries answer the roomy rows.
#[test]
#[ignore = "opens /dev/kfd and needs bielik-7b-Q4_K_M.gguf (TENTA_DENSE)"]
fn a_dense_pass_with_no_free_block_answers_busy_and_the_retry_answers_the_roomy_rows() {
    no_free_block_without_a_store(
        &path(
            "TENTA_DENSE",
            tenta_test_models::path("bench/bielik-7b-Q4_K_M.gguf"),
        ),
        false,
    );
}

/// **One card, no host store**: a prompt whose whole reach the pool cannot map now waits.
#[test]
#[ignore = "opens /dev/kfd and needs Qwen3.5-0.8B-Q4_K_M.gguf"]
fn a_prompt_past_a_storeless_pools_room_answers_busy_before_its_first_pass() {
    whole_reach_without_a_store(false);
}

/// **The pair, no host store, the second card short**: the rehearsal's whole-reach check is the group's `BUSY`.
#[test]
#[ignore = "opens /dev/kfd on both cards and needs Qwen3.5-0.8B-Q4_K_M.gguf"]
fn a_prompt_past_a_storeless_pools_room_answers_busy_before_its_first_pass_on_the_pair() {
    whole_reach_without_a_store(true);
}

/// **One card**: every ordinary `BUSY` moved nothing, and the retry answered the roomy rows.
#[test]
#[ignore = "opens /dev/kfd and needs Qwen3.5-0.8B-Q4_K_M.gguf"]
fn a_room_shortfall_answers_busy_and_the_retry_answers_the_roomy_rows() {
    ordinary_busy(false);
}

/// **The in-process pair**, the shortfall on its second card: every refusal is the group's `BUSY` before any card
/// met, and the model is not fenced.
#[test]
#[ignore = "opens /dev/kfd on both cards and needs Qwen3.5-0.8B-Q4_K_M.gguf"]
fn a_room_shortfall_on_one_rank_answers_busy_and_the_retry_answers_the_roomy_rows_on_the_pair() {
    ordinary_busy(true);
}
