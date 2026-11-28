// =============================================================================
// File: qwen4_exp_transformers.rs
// Description: The qwen4_exp f32 oracle against the Hugging Face `transformers` 5.22.2 modelling
//              code on a tiny random model (4 layers, hidden 32, 8 experts top 2, a sparse-attention
//              budget of 2 blocks under a 24-token prompt, a 16-head n-gram table): prefill logits,
//              six cached decode steps, the MTP module over the prompt and two chained MTP steps.
// Example: cargo test -p tenta-reference --test qwen4_exp_transformers -- --nocapture
// =============================================================================

//! **The fixture** (`tests/fixtures/qwen4-exp-tiny`, 0.5 MB) is written by
//! `evidence/TF-P02-138/scripts/qwen4_exp_tiny_fixture.py`: `transformers` 5.22.2 and torch 2.15.0
//! (CPU) build `Qwen4ExpForCausalLM` from `config.json` with seed 20261111, every parameter drawn
//! afresh and rounded to BF16 values (so the BF16 file holds the model exactly), the model in
//! `f32` with eager attention. The MTP module, which `transformers` does not implement, is composed
//! from the same release's layer classes as SGLang's `qwen4_exp_mtp.py` composes it. The prompt
//! holds an end-of-text token and a repeated bigram; a decoded token is an end of text too.
//!
//! **The tolerance.** Both sides compute in `f32` with different reduction orders (BLAS blocking
//! against this oracle's 16-partial products), the prefill's chunked delta rule against the
//! oracle's per-token recurrence, and `f64`-evaluated rotary angles against PyTorch's `f32` ones.
//! Those are rounding differences of a few units in the last place per operation, compounding
//! through five residual blocks. `transformers` itself differs from itself by up to 8e-7 on the
//! logits and 3.3e-6 on the streams between its cached and its uncached path on this model
//! (`cases.json`); the oracle agrees with it to 2.5e-6 on the logits. A selection that went the
//! other way moves logits by the size of an expert or a block: attending every token instead of the
//! selected blocks moves them by 2.4e-2 here. The generator records every top-k's margin (the
//! closest router choice is 0.58 % apart, the closest indexer choice 1.6 %, both far above any
//! rounding), and every row's argmax must agree. The bound, [`LOGIT_TOLERANCE`] on logits of
//! magnitude below 2, is 40 times the agreement measured (the test prints it) and more than two
//! decades below a changed selection.

use std::path::Path;

use tenta_reference::qwen4_exp::{Qwen4ExpModel, Qwen4ExpStep};
use tenta_reference::safetensors::{Json, ReferenceSafetensors};

const FIXTURE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/qwen4-exp-tiny");

/// The largest absolute logit difference admitted (see the module note).
const LOGIT_TOLERANCE: f32 = 1e-4;
/// The residual stream before the final mixer, whose values reach about 1e1.
const STREAM_TOLERANCE: f32 = 2e-4;

struct Fixture {
    file: ReferenceSafetensors,
    prompt: Vec<u32>,
    decode: Vec<u32>,
    drafts: Vec<u32>,
}

fn tokens(cases: &Json, key: &str) -> Vec<u32> {
    match cases.get(key) {
        Some(Json::Array(values)) => values
            .iter()
            .map(|value| {
                value
                    .as_usize()
                    .and_then(|value| u32::try_from(value).ok())
                    .expect("a token id")
            })
            .collect(),
        _ => panic!("cases.json has no `{key}`"),
    }
}

fn fixture() -> Fixture {
    let directory = Path::new(FIXTURE);
    let file = ReferenceSafetensors::open(directory)
        .and_then(|file| file.with_file(&directory.join("expected.safetensors")))
        .expect("the fixture opens");
    let cases = Json::parse(
        &std::fs::read_to_string(directory.join("cases.json")).expect("cases.json reads"),
    )
    .expect("cases.json parses");
    Fixture {
        file,
        prompt: tokens(&cases, "prompt"),
        decode: tokens(&cases, "decode"),
        drafts: tokens(&cases, "mtp_drafts"),
    }
}

/// The lowest index of the largest value.
fn argmax(row: &[f32]) -> usize {
    let mut best = 0;
    for (index, value) in row.iter().enumerate() {
        if *value > row[best] {
            best = index;
        }
    }
    best
}

/// Holds `ours` to the stored rows `name` and answers the largest absolute difference.
fn agree(
    file: &ReferenceSafetensors,
    name: &str,
    ours: &[Vec<f32>],
    tolerance: f32,
    argmax_too: bool,
) -> f32 {
    let width = ours[0].len();
    let theirs = file
        .read(name, &[ours.len(), width])
        .expect("the expected rows read");
    let mut worst = 0.0_f32;
    for (row, (ours, theirs)) in ours.iter().zip(theirs.chunks_exact(width)).enumerate() {
        for (column, (left, right)) in ours.iter().zip(theirs).enumerate() {
            let difference = (left - right).abs();
            assert!(
                difference <= tolerance,
                "{name} row {row} column {column}: oracle {left} against transformers {right}"
            );
            worst = worst.max(difference);
        }
        if argmax_too {
            assert_eq!(
                argmax(ours),
                argmax(theirs),
                "{name} row {row}: the argmax differs"
            );
        }
    }
    let scale = theirs
        .iter()
        .fold(0.0_f32, |peak, value| peak.max(value.abs()));
    println!(
        "qwen4_exp {name}: rows={} max_abs_difference={worst:.3e} max_abs_value={scale:.3}",
        ours.len()
    );
    worst
}

fn logits(steps: &[Qwen4ExpStep]) -> Vec<Vec<f32>> {
    steps.iter().map(|step| step.logits.clone()).collect()
}

fn streams(steps: &[Qwen4ExpStep]) -> Vec<Vec<f32>> {
    steps.iter().map(|step| step.stream.clone()).collect()
}

#[test]
fn the_oracle_answers_the_transformers_model_in_prefill_decode_and_mtp() {
    let fixture = fixture();
    let model = Qwen4ExpModel::load(&fixture.file).expect("the oracle loads the fixture");
    let config = model.config();
    assert!(
        fixture.prompt.len() / config.block_tokens > config.token_budget / config.block_tokens,
        "the prompt must hold more complete blocks than the budget, so the selection is sparse"
    );

    let mut session = model.session();
    let prefill = session
        .feed(&model, &fixture.prompt)
        .expect("the prefill runs");
    agree(
        &fixture.file,
        "prefill_logits",
        &logits(&prefill),
        LOGIT_TOLERANCE,
        true,
    );
    agree(
        &fixture.file,
        "prefill_streams",
        &streams(&prefill),
        STREAM_TOLERANCE,
        false,
    );

    let mut decode = Vec::new();
    for &token in &fixture.decode {
        decode.extend(session.feed(&model, &[token]).expect("a decode step runs"));
    }
    agree(
        &fixture.file,
        "decode_logits",
        &logits(&decode),
        LOGIT_TOLERANCE,
        true,
    );
    agree(
        &fixture.file,
        "decode_streams",
        &streams(&decode),
        STREAM_TOLERANCE,
        false,
    );

    // slot i: the main stream at position i and the token at i + 1 (the first decoded token last)
    let mut mtp = model.mtp_session().expect("the fixture has an MTP module");
    let next: Vec<u32> = fixture.prompt[1..]
        .iter()
        .chain(&fixture.decode[..1])
        .copied()
        .collect();
    let over_prompt = mtp
        .feed(&model, &streams(&prefill), &next)
        .expect("the MTP runs over the prompt");
    agree(
        &fixture.file,
        "mtp_prefill_logits",
        &logits(&over_prompt),
        LOGIT_TOLERANCE,
        true,
    );
    // two chained draft steps, each on the module's own stream from the step before
    let mut chained = Vec::new();
    let mut stream = over_prompt.last().expect("a prompt slot").stream.clone();
    for &draft in &fixture.drafts {
        let step = mtp
            .feed(&model, &[stream], &[draft])
            .expect("an MTP step runs");
        stream = step[0].stream.clone();
        chained.extend(step);
    }
    agree(
        &fixture.file,
        "mtp_step_logits",
        &logits(&chained),
        LOGIT_TOLERANCE,
        true,
    );
}

/// **One path**: a token's bits do not depend on how the sequence is cut into calls.
#[test]
fn a_token_answers_the_same_bits_however_the_sequence_is_cut() {
    let fixture = fixture();
    let model = Qwen4ExpModel::load(&fixture.file).expect("the oracle loads the fixture");
    let sequence: Vec<u32> = fixture
        .prompt
        .iter()
        .chain(&fixture.decode)
        .copied()
        .collect();
    let whole = model.session().feed(&model, &sequence).expect("one call");
    for cut in [1, 5, 11, 24] {
        let mut session = model.session();
        let mut pieces = session
            .feed(&model, &sequence[..cut])
            .expect("the first part");
        pieces.extend(session.feed(&model, &sequence[cut..]).expect("the rest"));
        assert_eq!(pieces, whole, "cut at {cut}");
    }
}
