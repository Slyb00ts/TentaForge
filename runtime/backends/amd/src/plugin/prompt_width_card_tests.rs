// =============================================================================
// File: prompt_width_card_tests.rs
// Description: A prompt's last pass computes the rows that hold a token and leaves its padding out, on card 1 and on the
//              pair: every length a pass rounds up answers the bits of the pass with its padding, its row and every later
//              step's (Qwen3.8 27B and Qwen3.5 0.8B), and what the pass takes by its rows.
// Example: cargo test --release -p tenta-backend-amd --lib plugin::prompt_width_card_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

use super::async_card_tests::try_load_qwen_spanning;
use super::executor;
use super::head_skip_card_tests::{bits, prefill_call, tokens};
use super::vision_card_tests::{Host, argmax};
use crate::kernels::working::KEEPS_PADDING;
use std::sync::atomic::Ordering;
use std::time::Instant;
use tenta_device::plugin::hosting::TrustedModelTransport;

const PASS: usize = crate::kernels::working::CHUNK_TOKENS;
const STEPS: usize = 4;
const WINDOW: u64 = 1_024;
/// The lengths: about every sixteenth row between two powers of two, a tile's first and last row, and a whole pass before.
const LENGTHS: [usize; 20] = [
    15,
    17,
    33,
    40,
    48,
    49,
    65,
    80,
    96,
    97,
    129,
    144,
    145,
    160,
    161,
    177,
    192,
    200,
    225,
    PASS + 160,
];

/// Each length on seat 0 with its padding computed and on seat 1 without: the same row, then the same steps; with `pair`
/// on a tensor group of the host's two cards.
fn hold(what: &str, file: &str, pair: bool) {
    let _lock = executor::plugin_lock();
    executor::reset();
    let mut host = if pair {
        Host::open_pair()
    } else {
        Host::open_card(crate::discovery::Device::Second)
    };
    let file = std::path::Path::new(tenta_test_models::path(file));
    let (text, vocabulary, _) =
        try_load_qwen_spanning(&mut host, file, 2, WINDOW, pair, PASS as u64)
            .unwrap_or_else(|(refusal, detail)| panic!("sealed: {refusal:?}: {detail}"));
    let workspace = host.seat(&text, 0);
    for slot in 0..2 {
        let answer = host.adapter.acquire_seat(&workspace).expect("an answer");
        assert_eq!(answer.seat, slot);
    }
    let mut moved = Vec::new();
    for length in LENGTHS {
        let prompt = tokens(length, vocabulary);
        let (mut answers, mut least) = (Vec::new(), [f64::MAX; 2]);
        // (the second round of the two is timed as well: the first may map the seat's blocks)
        for round in 0..2 {
            for (slot, keeps) in [(0_u32, true), (1, false)] {
                KEEPS_PADDING.store(keeps, Ordering::Relaxed);
                host.fresh_seat(&text, slot, (length + STEPS + 64) as u64);
                let began = Instant::now();
                let row = prefill_call(&mut host, &text, vocabulary, &[(slot, 0, &prompt, true)])
                    .pop()
                    .expect("the prompt's row");
                let took = began.elapsed().as_secs_f64() * 1e3;
                least[slot as usize] = least[slot as usize].min(took);
                assert!(
                    row.iter().all(|value| value.is_finite()),
                    "a row of numbers"
                );
                let (mut token, mut rows) = (argmax(&row), vec![bits(&row)]);
                for step in 0..STEPS {
                    let row = { host.step(&text, slot, token, (length + step) as u64, vocabulary) }
                        .expect("a step");
                    token = argmax(&row);
                    rows.push(bits(&row));
                }
                answers.push((round, keeps, rows));
            }
        }
        KEEPS_PADDING.store(false, Ordering::Relaxed);
        println!(
            "prompt_width model={what} rows={length} padded_ms={:.1} live_ms={:.1}",
            least[0], least[1]
        );
        if answers.iter().any(|(.., rows)| *rows != answers[0].2) {
            moved.push(length);
        }
    }
    assert!(moved.is_empty(), "{what}: another bit at {moved:?} rows");
}

/// **Qwen3.8 27B** (`Q4_K_M`: `Q4_K`, `Q5_K` and `Q6_K` planes under the recurrence and the attention).
///
/// **Mutation.** One tile too few for the tokens (`computed_rows` less a block): the last row moves.
#[test]
#[ignore = "opens /dev/kfd on card 1 and needs qwen38-27b-Q4_K_M.gguf"]
fn a_prompts_last_pass_leaves_its_padding_out_on_the_27b() {
    hold("qwen38-27b", "bench/qwen38-27b-Q4_K_M.gguf", false);
}

/// **Qwen3.5 0.8B** (the same engine, narrow planes that take the 32-token tile at every width).
#[test]
#[ignore = "opens /dev/kfd on card 1 and needs Qwen3.5-0.8B-Q4_K_M.gguf"]
fn a_prompts_last_pass_leaves_its_padding_out_on_the_small_model() {
    hold("qwen35-0.8b", "bench/Qwen3.5-0.8B-Q4_K_M.gguf", false);
}

/// **Qwen3.8 27B on the pair**: each rank's products leave the padding out part by part, the exchanged ones too.
///
/// **Mutation.** `split_padded_products` leaving a part's mirror rows where the whole product had them: the last row moves.
#[test]
#[ignore = "opens /dev/kfd on both cards and needs qwen38-27b-Q4_K_M.gguf"]
fn a_prompts_last_pass_leaves_its_padding_out_on_a_pair() {
    hold("qwen38-27b-pair", "bench/qwen38-27b-Q4_K_M.gguf", true);
}
