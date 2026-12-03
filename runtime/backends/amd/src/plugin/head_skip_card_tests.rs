// =============================================================================
// File: head_skip_card_tests.rs
// Description: A prompt chunk that decides no token asks its engine for no head (group 31's `decides`), on card 1:
//              Gemma 4 E2B, Bielik 7B (the dense engine) and Qwen 3.5 0.8B (the mixed engine) write the same cache
//              and answer the same rows and greedy tokens as a prompt whose every chunk decides, alone and in a batch.
// Example: cargo test --release -p tenta-backend-amd --lib plugin::head_skip_card_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

//! **What the test holds.** Before 2026-12-03 every chunk of group 31's `prefill_rows` ran its
//! engine's head, and a chunk that decided nothing answered into a scratch row nothing read: on
//! Gemma 4 E2B the rows past its last key/value layer and a product over 262,144 words, about 5 ms
//! a served chunk. Such a chunk now asks for no head. The head writes no cache, so a seat's later
//! rows cannot tell the two apart; this test holds that on the card.
//!
//! One prompt of 845 tokens (three chunks of 256 and one of 77) is written four times:
//!
//! - seat 0, every chunk deciding (a head a chunk, the rows read and dropped but the last);
//! - seat 1, only the last chunk deciding, a chunk a call;
//! - seats 2 and 3 together, one call a chunk round: seat 2 deciding only at its last chunk, seat 3
//!   at every chunk.
//!
//! Every seat then steps eight greedy tokens alone. Every seat's prompt row and every step's row
//! are seat 0's bit for bit, and so are its tokens.

use super::async_card_tests::load_qwen_file;
use super::executor;
use super::vision_card_tests::{Host, Resident, argmax};
use tenta_device::plugin::hosting::TrustedModelTransport;
use tenta_device::plugin::repr::PrefillChunkInput;

/// The prompt: three chunks of the dense engine's pass and a short last one.
const PASS: usize = crate::kernels::working::CHUNK_TOKENS;
const PROMPT: usize = 3 * PASS + 77;
const STEPS: usize = 8;
const SEATS: u32 = 4;
const WINDOW: u64 = 2_048;

pub(super) fn bits(row: &[f32]) -> Vec<u32> {
    row.iter().map(|value| value.to_bits()).collect()
}

/// `count` tokens of a vocabulary of `vocabulary`, away from its first and last thousand.
pub(super) fn tokens(count: usize, vocabulary: usize) -> Vec<u32> {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let span = (vocabulary - 2_000) as u64;
    (0..count)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            1_000 + (state % span) as u32
        })
        .collect()
}

/// The chunks of [`PROMPT`]: (first position, tokens).
fn chunks(prompt: &[u32]) -> Vec<(usize, &[u32])> {
    prompt
        .chunks(PASS)
        .scan(0, |first, piece| {
            let at = *first;
            *first += piece.len();
            Some((at, piece))
        })
        .collect()
}

/// One `prefill_rows` call of `chunks` (slot, first, tokens, decides), answering the deciding
/// chunks' rows in order.
pub(super) fn prefill_call(
    host: &mut Host,
    text: &Resident,
    vocabulary: usize,
    chunks: &[(u32, usize, &[u32], bool)],
) -> Vec<Vec<f32>> {
    let seat = host.seat(text, 0);
    let inputs: Vec<PrefillChunkInput<'_>> = chunks
        .iter()
        .map(|&(slot, first, tokens, decides)| PrefillChunkInput {
            slot,
            decides,
            decode_row: false,
            first_position: first as u64,
            tokens,
            prompt_end: (first + tokens.len()) as u64,
        })
        .collect();
    let deciding = chunks.iter().filter(|chunk| chunk.3).count();
    let mut rows = vec![vec![0.0_f32; vocabulary]; deciding];
    {
        let mut views: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
        let answered = host
            .adapter
            .prefill_rows(text.executable, &seat, &inputs, &mut views)
            .expect("the prefill");
        assert_eq!(answered, deciding as u64, "the deciding chunks");
    }
    rows
}

/// Every seat's prompt row and greedy steps against seat 0's, for the model `text` of `vocabulary`
/// words on `host`, every seat acquired.
fn hold(what: &str, host: &mut Host, text: &Resident, vocabulary: usize) {
    let workspace = host.seat(text, 0);
    for slot in 0..SEATS {
        assert_eq!(
            host.adapter
                .acquire_seat(&workspace)
                .expect("an answer")
                .seat,
            slot
        );
        host.fresh_seat(text, slot, (PROMPT + STEPS + 64) as u64);
    }
    let prompt = tokens(PROMPT, vocabulary);
    let pieces = chunks(&prompt);
    let last = pieces.len() - 1;
    let mut answers: Vec<Vec<f32>> = vec![Vec::new(); SEATS as usize];
    for (index, &(first, piece)) in pieces.iter().enumerate() {
        // seat 0: every chunk decides (its rows but the last dropped)
        let mut every = prefill_call(host, text, vocabulary, &[(0, first, piece, true)]);
        // seat 1: only the last chunk decides
        let mut lone = prefill_call(host, text, vocabulary, &[(1, first, piece, index == last)]);
        // seats 2 and 3 in one call: 2 deciding only at the last chunk, 3 at every chunk
        let mut batch = prefill_call(
            host,
            text,
            vocabulary,
            &[(2, first, piece, index == last), (3, first, piece, true)],
        );
        if index == last {
            answers[0] = every.pop().expect("seat 0's row");
            answers[1] = lone.pop().expect("seat 1's row");
            answers[3] = batch.pop().expect("seat 3's row");
            answers[2] = batch.pop().expect("seat 2's row");
        } else {
            assert!(lone.is_empty() && batch.len() == 1, "{what}: rows asked");
        }
    }
    for (slot, row) in answers.iter().enumerate() {
        assert!(
            bits(row) == bits(&answers[0]),
            "{what}: seat {slot}'s prompt row is seat 0's bit for bit"
        );
    }
    let mut spoken = Vec::new();
    for slot in 0..SEATS {
        let (mut token, mut tokens) = (argmax(&answers[slot as usize]), Vec::new());
        let mut rows = Vec::new();
        for step in 0..STEPS {
            let row = host
                .step(text, slot, token, (PROMPT + step) as u64, vocabulary)
                .expect("a step");
            tokens.push(token);
            token = argmax(&row);
            rows.push(bits(&row));
        }
        spoken.push((tokens, rows));
    }
    for (slot, (tokens, rows)) in spoken.iter().enumerate() {
        assert_eq!(tokens, &spoken[0].0, "{what}: seat {slot}'s greedy tokens");
        assert!(
            rows == &spoken[0].1,
            "{what}: seat {slot}'s step rows are seat 0's bit for bit"
        );
    }
    println!(
        "head_skip model={what} prompt={PROMPT} steps={STEPS} tokens={:?}",
        spoken[0].0
    );
}

/// **Gemma 4 E2B** (the dense engine's Gemma program): its non-deciding chunks stop at its last
/// key/value layer and run no head.
///
/// **Mutation caught (run on the card, 2026-12-03):** a non-deciding chunk answered with no
/// write (`step_chunk` returning before its engine runs) leaves seat 1 behind, and its next chunk
/// is refused as starting past what the seat holds.
#[test]
#[ignore = "opens /dev/kfd on card 1 and needs gemma-4-E2B_q4_0-it.gguf"]
fn a_gemma4_chunk_that_decides_nothing_runs_no_head_and_answers_the_same_bits() {
    let _lock = executor::plugin_lock();
    executor::reset();
    let mut host = Host::open_card(crate::discovery::Device::Second);
    let (text, vocabulary) =
        super::host_tier_card_tests::gemma4_roads::load_gemma4(&mut host, SEATS, WINDOW)
            .unwrap_or_else(|(refusal, detail)| panic!("sealed: {refusal:?}: {detail}"));
    hold("gemma4-e2b", &mut host, &text, vocabulary);
}

/// **Bielik 7B** (the dense engine): a full chunk runs alone, the short last chunks of seats 2
/// and 3 pack into one pass.
#[test]
#[ignore = "opens /dev/kfd on card 1 and needs bielik-7b-Q4_K_M.gguf"]
fn a_dense_chunk_that_decides_nothing_runs_no_head_and_answers_the_same_bits() {
    let _lock = executor::plugin_lock();
    executor::reset();
    let mut host = Host::open_card(crate::discovery::Device::Second);
    let file = std::path::Path::new(tenta_test_models::path("bench/bielik-7b-Q4_K_M.gguf"));
    let (text, vocabulary, _) = load_qwen_file(&mut host, file, SEATS, WINDOW);
    hold("bielik-7b", &mut host, &text, vocabulary);
}

/// **Qwen 3.5 0.8B** (the mixed engine, a hybrid of delta-rule and attention layers).
#[test]
#[ignore = "opens /dev/kfd on card 1 and needs Qwen3.5-0.8B-Q4_K_M.gguf"]
fn a_mixed_chunk_that_decides_nothing_runs_no_head_and_answers_the_same_bits() {
    let _lock = executor::plugin_lock();
    executor::reset();
    let mut host = Host::open_card(crate::discovery::Device::Second);
    let file = std::path::Path::new(tenta_test_models::path("bench/Qwen3.5-0.8B-Q4_K_M.gguf"));
    let (text, vocabulary, _) = load_qwen_file(&mut host, file, SEATS, WINDOW);
    hold("qwen35-0.8b", &mut host, &text, vocabulary);
}
