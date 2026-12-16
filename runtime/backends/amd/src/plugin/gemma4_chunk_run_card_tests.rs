// =============================================================================
// File: gemma4_chunk_run_card_tests.rs
// Description: Gemma 4's prompt chunk run on the card (ABI 72 group 48, ADR-0013 amendment of 2026-12-08): a lone
// prompt's whole words joined into one wide pass answer the bits of the same prompt run a word a call, its last row and
// the decode steps after it: both 31B files on the FP8 prompt, on one card and on a tensor pair, and the 12B's BF16
// release on the exact products (2026-12-16), on one card in wide waves and on its pair, cut in sequence slices, in
// words, and the QAT `Q4_0` files of the 12B, E4B and E2B on the exact products.
// Example: cargo test --release -p tenta-backend-amd --lib plugin::gemma4_chunk_run_card_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

use super::executor;
use super::vision_card_tests::Host;
use tenta_core_types::encoding_code::PLAN_FP8_E4M3;
use tenta_device::plugin::hosting::TrustedModelTransport;
use tenta_device::plugin::repr::{PrecisionRoleRepr, PrefillChunkInput, precision_role as role};

/// The host's prompt word.
const WORD: usize = crate::kernels::gemma4::GEMMA4_WAVE_ROWS;

/// Decode steps compared after the prompt.
const STEPS: usize = 8;

fn bits(row: &[f32]) -> Vec<u32> {
    row.iter().map(|value| value.to_bits()).collect()
}

fn argmax(row: &[f32]) -> u32 {
    let mut best = 0;
    for (at, value) in row.iter().enumerate() {
        if *value > row[best] {
            best = at;
        }
    }
    best as u32
}

/// **One file**: seat 0 runs a prompt of three words and a part in one `prefill_chunk_run` word (two joined pairs: a
/// wide wave of two words, then a word and the part), seat 1 the same prompt a word a `prefill_rows` call; the last
/// rows and [`STEPS`] greedy steps after them are the same bits. Where `tensor`, the model is a tensor pair over cards 0
/// and 1, every rank running the wide wave (its exchange slots hold it). Where `fp8`, the plan names the FP8 prompt.
/// Where `wide`, the joined run took a wide wave (a layer zero ran past one word's rows,
/// [`crate::kernels::gemma4::WIDE_WAVES_RUN`]); otherwise it ran none (a group cut in sequence slices).
fn joined_words_answer_a_word_a_call(name: &str, tensor: bool, fp8: bool, wide: bool) {
    let file = std::path::PathBuf::from(tenta_test_models::path(name));
    if !file.exists() {
        eprintln!("SKIPPED: {} is absent", file.display());
        return;
    }
    let _lock = executor::plugin_lock();
    executor::reset();
    let mut host = if tensor {
        Host::open_pair()
    } else {
        Host::open()
    };
    host.plan = fp8.then(|| {
        vec![PrecisionRoleRepr::request(
            role::PROMPT_ACTIVATION,
            PrecisionRoleRepr::PREFERRED,
            PLAN_FP8_E4M3,
            [0; 4],
        )]
    });
    let (text, vocabulary, prompts) = super::exchange_bf16_card_tests::try_load_gemma4_spanning(
        &mut host, &file, 2, 2048, tensor,
    )
    .unwrap_or_else(|(refusal, detail)| panic!("sealed: {refusal:?}: {detail}"));
    let length = 3 * WORD + 40;
    let prompt: Vec<u32> = prompts
        .iter()
        .flatten()
        .copied()
        .cycle()
        .take(length)
        .collect();
    for slot in [0, 1] {
        host.fresh_seat(&text, slot, (length + STEPS + 16) as u64);
    }
    let chunks: Vec<PrefillChunkInput<'_>> = prompt
        .chunks(WORD)
        .scan(0_usize, |first, piece| {
            let chunk = PrefillChunkInput {
                slot: 0,
                decides: *first + piece.len() == length,
                decode_row: false,
                first_position: *first as u64,
                tokens: piece,
                prompt_end: length as u64,
            };
            *first += piece.len();
            Some(chunk)
        })
        .collect();
    // (the word road first: a run that fails is then the joined road's)
    let alone = host
        .prompt(&text, 1, &prompt, WORD, vocabulary)
        .expect("the prompt a word a call");
    let mut joined = vec![0.0_f32; vocabulary];
    let mut completed = 0_u64;
    let waves =
        || crate::kernels::gemma4::WIDE_WAVES_RUN.load(std::sync::atomic::Ordering::Relaxed);
    let before = waves();
    {
        let seat = host.seat(&text, 0);
        host.adapter
            .prefill_chunk_run(
                text.executable,
                &seat,
                &chunks,
                &mut [joined.as_mut_slice()],
                &mut completed,
            )
            .expect("the run");
    }
    assert_eq!(
        completed,
        chunks.len() as u64,
        "{name}: every chunk written"
    );
    // (one wide wave on one card; on a pair each rank's layer zero counts it)
    let ran = waves() - before;
    if wide {
        assert!(ran >= 1, "{name}: the run took no wide wave");
    } else {
        assert_eq!(
            ran, 0,
            "{name}: a wide wave on a group cut in sequence slices"
        );
    }
    assert!(
        joined.iter().all(|value| value.is_finite()),
        "{name}: a row of numbers"
    );
    assert_eq!(bits(&joined), bits(&alone), "{name}: the prompt's last row");
    let (mut token, mut position) = (argmax(&alone), length as u64);
    for step in 0..STEPS {
        let one = host
            .step(&text, 0, token, position, vocabulary)
            .expect("the joined seat's step");
        let two = host
            .step(&text, 1, token, position, vocabulary)
            .expect("the word seat's step");
        assert_eq!(bits(&one), bits(&two), "{name}: step {step}");
        token = argmax(&two);
        position += 1;
    }
    drop(host);
    executor::reset();
}

/// **The official QAT `Q4_0` file**: its products run the `Q4_0` W4A8 split by token tile.
#[test]
#[ignore = "opens /dev/kfd and needs gemma-4-31B_q4_0-it.gguf"]
fn a_wide_waves_rows_are_its_pieces_rows_bit_for_bit_q4_0() {
    joined_words_answer_a_word_a_call("bench/gemma-4-31B_q4_0-it.gguf", false, true, true);
}

/// **AMD's MXFP4 release**: its products run the MXFP4 W4A8 tile.
#[test]
#[ignore = "opens /dev/kfd and needs hf/gemma-4-31B-it-MXFP4"]
fn a_wide_waves_rows_are_its_pieces_rows_bit_for_bit_mxfp4() {
    joined_words_answer_a_word_a_call("hf/gemma-4-31B-it-MXFP4", false, true, true);
}

/// **The `Q4_0` file on a tensor pair** (2026-12-08): each rank's wide wave answers its words' bits.
#[test]
#[ignore = "opens /dev/kfd on two cards and needs gemma-4-31B_q4_0-it.gguf"]
fn a_pairs_wide_waves_rows_are_its_pieces_rows_bit_for_bit_q4_0() {
    joined_words_answer_a_word_a_call("bench/gemma-4-31B_q4_0-it.gguf", true, true, true);
}

/// **The MXFP4 release on a tensor pair**.
#[test]
#[ignore = "opens /dev/kfd on two cards and needs hf/gemma-4-31B-it-MXFP4"]
fn a_pairs_wide_waves_rows_are_its_pieces_rows_bit_for_bit_mxfp4() {
    joined_words_answer_a_word_a_call("hf/gemma-4-31B-it-MXFP4", true, true, true);
}

/// **Google's 12B `BF16` release on the exact products** (2026-12-16): its layers narrowed to the `F16` half copy, a lone
/// prompt's wide wave of 512 rows runs the 128-token tile four times over, and answers its words' bits.
#[test]
#[ignore = "opens /dev/kfd and needs hf-new/google__gemma-4-12b-it"]
fn a_wide_waves_rows_are_its_pieces_rows_bit_for_bit_bf16() {
    joined_words_answer_a_word_a_call("hf-new/google__gemma-4-12b-it", false, false, true);
}

/// **The 12B's `BF16` release on a tensor pair** (Astra's High on the series of 2026-12-16): its full layers are cut in
/// sequence slices, whose attention runs one piece of at most a word's rows, so its lone prompt runs no wide wave (one
/// predicate at the engine, the placement and the seat lanes, `gemma4_wide_prompt`) and its joined words answer a word a
/// call's bits, never a lost device.
#[test]
#[ignore = "opens /dev/kfd on two cards and needs hf-new/google__gemma-4-12b-it"]
fn a_sliced_pairs_joined_words_run_no_wide_wave_bf16() {
    joined_words_answer_a_word_a_call("hf-new/google__gemma-4-12b-it", true, false, false);
}

/// **The exact `Q4_0` products** (2026-12-16): the QAT files of the 12B, E4B and E2B, whose lone prompt runs wide waves
/// on the 128-token `Q4_0` tile (and E2B's and E4B's per-layer inputs and shared caches over the wave's rows), each joined
/// run its words' bits.
#[test]
#[ignore = "opens /dev/kfd and needs the 12B, E4B and E2B QAT Q4_0 files"]
fn a_wide_waves_rows_are_its_pieces_rows_bit_for_bit_exact_q4_0() {
    for name in [
        "bench/gemma-4-12b-it-qat-q4_0.gguf",
        "bench/gemma-4-E4B_q4_0-it.gguf",
        "bench/gemma-4-E2B_q4_0-it.gguf",
    ] {
        joined_words_answer_a_word_a_call(name, false, false, true);
    }
}

/// **The 31B's exact `Q4_0` products on a tensor pair** (Astra's Medium on the series of 2026-12-16): the 31B's full
/// layers are not cut in sequence slices, so with the FP8 prompt off each rank runs its 512-row waves on the exact
/// 128-token `Q4_0` tile, and the joined words answer a word a call's bits.
#[test]
#[ignore = "opens /dev/kfd on two cards and needs gemma-4-31B_q4_0-it.gguf"]
fn a_pairs_wide_waves_rows_are_its_pieces_rows_bit_for_bit_exact_q4_0() {
    joined_words_answer_a_word_a_call("bench/gemma-4-31B_q4_0-it.gguf", true, false, true);
}
