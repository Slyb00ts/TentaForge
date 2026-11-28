// =============================================================================
// File: olmoe_oracle.rs
// Description: ADR-0066 section 9 test 8's oracle side: the OLMoE-1B-7B CPU oracle over the real
//              Q4_K_M file, a fixed five-token prompt, its first logits, its argmax and eight greedy
//              tokens, against the tokens llama.cpp (a forensic reference only) chose on the same prompt.
// Example: cargo test --release -p tenta-reference --test olmoe_oracle -- --ignored --nocapture
// =============================================================================

//! The prompt is `"The capital of France is"` as llama.cpp b12102's `/tokenize` writes it in
//! OLMoE's `gpt2`/`olmo` vocabulary (the file says `add_bos_token = false`). llama.cpp's greedy
//! answer on its CPU backend, `" Paris.\n\nThe currency of France"`, is [`LLAMA_CPP_GREEDY`]. Its
//! K-quant products quantise the activations to `Q8_K`, so its logits are looser than the oracle's:
//! the comparison is token-level (ADR-0066 §3), and the assertion is that the greedy tokens agree,
//! not that any logit is equal.

use std::num::NonZeroUsize;
use std::path::Path;
use std::time::Instant;

use tenta_reference::gguf::ReferenceGguf;
use tenta_reference::olmoe::OlmoeModel;

fn model_file() -> &'static str {
    tenta_test_models::path("olmoe/olmoe-1b-7b-0924-instruct-q4_k_m.gguf")
}
const PROMPT: [u32; 5] = [510, 5347, 273, 6181, 310];
/// llama.cpp b12102 (CPU, `top_k = 1`): `" Paris" "." "\n" "\n" "The" " currency" " of" " France"`.
const LLAMA_CPP_GREEDY: [u32; 8] = [7785, 15, 187, 187, 510, 14731, 273, 6181];

/// The largest logit's token, the lowest index on a tie.
fn argmax(row: &[f32]) -> usize {
    let mut best = 0;
    for (token, logit) in row.iter().enumerate() {
        if *logit > row[best] {
            best = token;
        }
    }
    best
}

#[test]
#[ignore = "reads the 4.2 GB OLMoE file and runs about 5.5 GiB of CPU oracle; run with --ignored --release"]
fn the_oracle_answers_the_real_file_as_llama_cpp_does() {
    if !Path::new(model_file()).exists() {
        eprintln!(
            "olmoe_oracle skipped: {model_file} is not on this machine",
            model_file = model_file()
        );
        return;
    }
    // three threads, the budget a shared machine leaves; the count moves no bit
    let workers = NonZeroUsize::new(3).expect("three is not zero");
    let started = Instant::now();
    let file = ReferenceGguf::open(model_file()).expect("the model file opens");
    let model = OlmoeModel::load(&file, workers).expect("the oracle loads the model");
    let shape = *model.shape();
    println!(
        "olmoe_oracle shape layers={} hidden={} heads={} head_dim={} experts={} top_k={} \
         expert_width={} vocabulary={} rope_base={} epsilon={:e} load_s={:.1}",
        shape.layers,
        shape.hidden,
        shape.heads,
        shape.head_dim,
        shape.router.expert_count,
        shape.router.top_k,
        shape.expert_width,
        shape.vocabulary,
        shape.rope_base,
        shape.epsilon,
        started.elapsed().as_secs_f64()
    );
    let mut session = model.session();
    let prompt_started = Instant::now();
    let mut row = session.feed(&model, &PROMPT).expect("the prompt feeds");
    println!(
        "olmoe_oracle prompt={PROMPT:?} prompt_s={:.1}",
        prompt_started.elapsed().as_secs_f64()
    );
    println!("olmoe_oracle first_logits={:?}", &row[..8]);
    let mut greedy = Vec::new();
    for (step, llama_cpp) in LLAMA_CPP_GREEDY.iter().enumerate() {
        let top = argmax(&row);
        let mut ranked: Vec<usize> = (0..row.len()).collect();
        ranked.sort_by(|a, b| row[*b].total_cmp(&row[*a]).then(a.cmp(b)));
        let top_five: Vec<(usize, f32)> = ranked[..5].iter().map(|&t| (t, row[t])).collect();
        println!(
            "olmoe_oracle step={step} argmax={top} logit={:.6} top5={top_five:?} \
             margin_to_second={:.6} llama_cpp={}",
            row[top],
            row[top] - row[ranked[1]],
            llama_cpp
        );
        greedy.push(top as u32);
        if step + 1 < LLAMA_CPP_GREEDY.len() {
            row = session.feed(&model, &[top as u32]).expect("a step feeds");
        }
    }
    println!(
        "olmoe_oracle greedy={greedy:?} llama_cpp={LLAMA_CPP_GREEDY:?} total_s={:.1}",
        started.elapsed().as_secs_f64()
    );
    assert_eq!(greedy, LLAMA_CPP_GREEDY.to_vec());
}
