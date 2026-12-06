// =============================================================================
// File: prompt_tail_card_tests.rs
// Description: A prompt chunk of one token is a prompt token (group 31), on card 1: Gemma 4 E2B, Bielik 7B (the dense
//              engine) and Qwen 3.5 0.8B (the mixed engine) answer a 257-token prompt written as 256 + 1 with the bits
//              of the same prompt written as one chunk, its row and every later step's.
// Example: cargo test --release -p tenta-backend-amd --lib plugin::prompt_tail_card_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

//! **What the test holds.** Before 2026-12-03 AMD's plugin ran any request of one token on its
//! engine's decode road, a prompt's last chunk of one token included. A served prompt of 2,049 or
//! 8,193 tokens ends in such a chunk on the 256 grid, and its last token was computed as a decode
//! token: on Bielik 7B every logit of its row moved (largest 0.0037) and every later step's, on
//! Qwen 3.5 0.8B the delta rule's decode form wrote the state. A token is a prompt token or a
//! decode token, never both: a prompt's chunk now runs the prompt road at any length.
//!
//! Seat 0 writes a prompt of [`PROMPT`] tokens as one chunk; seat 1 writes it as a chunk of 256
//! that decides nothing and a chunk of one that decides (Gemma 4: [`RING_PROMPT`], 255 and one).
//! Both answer the same prompt row bit for bit, then step eight greedy tokens alone with the same
//! rows and tokens.

use super::async_card_tests::load_qwen_file;
use super::executor;
use super::head_skip_card_tests::{bits, prefill_call, tokens};
use super::vision_card_tests::{Host, Resident, argmax};
use tenta_device::plugin::hosting::TrustedModelTransport;

const PASS: usize = crate::kernels::working::CHUNK_TOKENS;
/// A pass and one token: the served tail of a prompt one past the chunk grid.
const PROMPT: usize = PASS + 1;
/// **A ring's prompt is one piece** (ADR-0069 amendment of 2026-12-05, decision 4): Gemma 4's rings refuse a word wider
/// than a piece by name, and the host never sends one, so seat 0's whole prompt there is one pass and seat 1 writes it
/// as `PASS - 1` tokens and a chunk of one.
const RING_PROMPT: usize = PASS;
const STEPS: usize = 8;
const SEATS: u32 = 2;
const WINDOW: u64 = 1_024;

/// Seat 1's `length - 1` + 1 (256 + 1, or 255 + 1 on a ring) against seat 0's one chunk, the prompt row and every step's row and token.
fn hold(what: &str, host: &mut Host, text: &Resident, vocabulary: usize, length: usize) {
    let head = length - 1;
    let workspace = host.seat(text, 0);
    for slot in 0..SEATS {
        assert_eq!(
            host.adapter
                .acquire_seat(&workspace)
                .expect("an answer")
                .seat,
            slot
        );
        host.fresh_seat(text, slot, (length + STEPS + 64) as u64);
    }
    let prompt = tokens(length, vocabulary);
    let whole = prefill_call(host, text, vocabulary, &[(0, 0, &prompt, true)])
        .pop()
        .expect("seat 0's row");
    let none = prefill_call(host, text, vocabulary, &[(1, 0, &prompt[..head], false)]);
    assert!(none.is_empty(), "{what}: no row asked of the first chunk");
    let tail = prefill_call(host, text, vocabulary, &[(1, head, &prompt[head..], true)])
        .pop()
        .expect("seat 1's row");
    let row_differing = bits(&whole)
        .iter()
        .zip(bits(&tail))
        .filter(|(a, b)| **a != *b)
        .count();
    let mut spoken = Vec::new();
    for (slot, row) in [(0_u32, &whole), (1, &tail)] {
        let (mut token, mut tokens, mut rows) = (argmax(row), Vec::new(), Vec::new());
        for step in 0..STEPS {
            let row = host
                .step(text, slot, token, (length + step) as u64, vocabulary)
                .expect("a step");
            tokens.push(token);
            token = argmax(&row);
            rows.push(bits(&row));
        }
        spoken.push((tokens, rows));
    }
    let steps_differing = spoken[0]
        .1
        .iter()
        .zip(&spoken[1].1)
        .filter(|(a, b)| a != b)
        .count();
    println!(
        "prompt_tail model={what} prompt={length} row_differing={row_differing} \
         steps_differing={steps_differing} tokens={:?}",
        spoken[0].0
    );
    assert_eq!(
        (row_differing, steps_differing),
        (0, 0),
        "{what}: a one-token prompt chunk answers the bits of that token inside one chunk"
    );
    assert_eq!(spoken[0].0, spoken[1].0, "{what}: the greedy tokens");
}

/// **Gemma 4 E2B** (the dense engine's Gemma program). Its decode is a wave of one row, so the decode road answered
/// the prompt's bits here before the fix too: the mutation below does not move it. Its prompt is one ring piece
/// ([`RING_PROMPT`]): a whole prompt of 257 is a word its rings refuse by name.
#[test]
#[ignore = "opens /dev/kfd on card 1 and needs gemma-4-E2B_q4_0-it.gguf"]
fn a_gemma4_prompt_tail_of_one_token_is_a_prompt_token() {
    let _lock = executor::plugin_lock();
    executor::reset();
    let mut host = Host::open_card(crate::discovery::Device::Second);
    let (text, vocabulary) =
        super::host_tier_card_tests::gemma4_roads::load_gemma4(&mut host, SEATS, WINDOW)
            .unwrap_or_else(|(refusal, detail)| panic!("sealed: {refusal:?}: {detail}"));
    hold("gemma4-e2b", &mut host, &text, vocabulary, RING_PROMPT);
}

/// **Bielik 7B** (the dense engine).
///
/// **Mutation caught (run on the card, 2026-12-03):** a prompt's chunk marked as a decode step
/// (`prompt: false` in `prefill_admitted`) moves the tail's row and every later step's.
#[test]
#[ignore = "opens /dev/kfd on card 1 and needs bielik-7b-Q4_K_M.gguf"]
fn a_dense_prompt_tail_of_one_token_is_a_prompt_token() {
    let _lock = executor::plugin_lock();
    executor::reset();
    let mut host = Host::open_card(crate::discovery::Device::Second);
    let file = std::path::Path::new(tenta_test_models::path("bench/bielik-7b-Q4_K_M.gguf"));
    let (text, vocabulary, _) = load_qwen_file(&mut host, file, SEATS, WINDOW);
    hold("bielik-7b", &mut host, &text, vocabulary, PROMPT);
}

/// **Qwen 3.5 0.8B** (the mixed engine: the delta rule's prompt form for the tail's row).
///
/// **Mutation caught (run on the card, 2026-12-03):** as Bielik's.
#[test]
#[ignore = "opens /dev/kfd on card 1 and needs Qwen3.5-0.8B-Q4_K_M.gguf"]
fn a_mixed_prompt_tail_of_one_token_is_a_prompt_token() {
    let _lock = executor::plugin_lock();
    executor::reset();
    let mut host = Host::open_card(crate::discovery::Device::Second);
    let file = std::path::Path::new(tenta_test_models::path("bench/Qwen3.5-0.8B-Q4_K_M.gguf"));
    let (text, vocabulary, _) = load_qwen_file(&mut host, file, SEATS, WINDOW);
    hold("qwen35-0.8b", &mut host, &text, vocabulary, PROMPT);
}
