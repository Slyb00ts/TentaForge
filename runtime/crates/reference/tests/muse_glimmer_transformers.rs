// =============================================================================
// File: muse_glimmer_transformers.rs
// Description: The Muse Glimmer f32 oracle against the Hugging Face `transformers` 5.26 modelling code on a tiny
//              random model (8 layers, three sliding under a window of 6 then one full NoPE layer, twice; hidden 64,
//              4 query heads and 2 key/value heads of 16, the output gate): the prompt's logits and every layer's
//              residual, and six cached decode steps.
// Example: cargo test -p tenta-reference --test muse_glimmer_transformers -- --nocapture
// =============================================================================

//! **The fixture** (`tests/fixtures/muse-glimmer-tiny`, 0.7 MB) is written by
//! `evidence/TF-P02-141/scripts/muse_glimmer_tiny_fixture.py`: `transformers` 5.26.0 and torch 2.14.1 build
//! `MuseGlimmerForConditionalGeneration` from a tiny text configuration with seed 20261219, every parameter drawn
//! afresh and rounded to BF16 values (so the BF16 file holds the model exactly; the centred norms' weights are drawn
//! too, which the release's init zeroes), the model in `f32` with eager attention. The prompt of 20 tokens passes the
//! window of 6, holds an end of text and a repeated bigram; a decoded token is an end of text too.
//!
//! **The tolerance.** Both sides compute in `f32` with different reduction orders (BLAS blocking against this
//! oracle's 16-partial products) and `f64`-evaluated rotary angles against PyTorch's `f32` ones: rounding
//! differences of a few units in the last place per operation, compounding through eight blocks. `transformers`
//! differs from itself between its cached and uncached decode by the figure `cases.json` records. A delta of the
//! definition (the gate, NoPE, the centred norms, ε, the scale) moves logits by far more than the bound, as the
//! test's printed agreement shows against [`LOGIT_TOLERANCE`].

use std::path::Path;

use tenta_reference::muse_glimmer::MuseGlimmerModel;
use tenta_reference::safetensors::{Json, ReferenceSafetensors};

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/muse-glimmer-tiny"
);

/// The largest absolute logit difference admitted (logits of magnitude below 2).
const LOGIT_TOLERANCE: f32 = 1e-4;
/// The residual streams, whose values reach about 1e1.
const STREAM_TOLERANCE: f32 = 2e-4;

fn tokens(cases: &Json, key: &str) -> Vec<u32> {
    match cases.get(key) {
        Some(Json::Array(items)) => items
            .iter()
            .map(|item| u32::try_from(item.as_usize().expect("a token")).expect("a token"))
            .collect(),
        _ => panic!("`{key}` is absent"),
    }
}

fn worst(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

/// **The oracle answers `transformers`' logits and residuals** on the prompt and six cached decode steps.
///
/// **Mutation caught.** The output gate left out, a full layer rotated, the sandwich norms without their `1 +`,
/// the post-norms' ε at 1e-5, the scores unscaled, q not times `qk_scale_factor`, the cap or the multiplier left out.
#[test]
fn the_oracle_answers_transformers_on_the_tiny_model() {
    let directory = Path::new(FIXTURE);
    let file = ReferenceSafetensors::open(directory).expect("the fixture");
    let model = MuseGlimmerModel::load(&file).expect("the model");
    let cases = Json::parse(&std::fs::read_to_string(directory.join("cases.json")).expect("cases"))
        .expect("json");
    let expected = ReferenceSafetensors::open(directory)
        .expect("the fixture")
        .with_file(&directory.join("expected.safetensors"))
        .expect("the expected values");
    let (prompt, decode) = (tokens(&cases, "prompt"), tokens(&cases, "decode"));
    let config = model.config().clone();
    let vocabulary = config.vocabulary;
    let hidden = config.hidden;

    let mut session = model.session();
    let steps = session.feed(&model, &prompt).expect("the prompt");
    let prefill = expected
        .read("prefill_logits", &[prompt.len(), vocabulary])
        .expect("prefill");
    let streams = expected
        .read("streams", &[config.layers + 1, prompt.len(), hidden])
        .expect("streams");
    let (mut logit_gap, mut stream_gap) = (0.0_f32, 0.0_f32);
    for (row, step) in steps.iter().enumerate() {
        logit_gap = logit_gap.max(worst(
            &step.logits,
            &prefill[row * vocabulary..(row + 1) * vocabulary],
        ));
        // transformers' hidden states: the embedding, then each layer's output (the last after the final norm)
        for (layer, stream) in step.streams.iter().enumerate().take(config.layers - 1) {
            let at = ((layer + 1) * prompt.len() + row) * hidden;
            stream_gap = stream_gap.max(worst(stream, &streams[at..at + hidden]));
        }
        let argmax = |row: &[f32]| {
            row.iter()
                .enumerate()
                .fold((0, f32::NEG_INFINITY), |best, (i, v)| {
                    if *v > best.1 { (i, *v) } else { best }
                })
                .0
        };
        assert_eq!(
            argmax(&step.logits),
            argmax(&prefill[row * vocabulary..(row + 1) * vocabulary]),
            "row {row}'s greedy token"
        );
    }
    let decode_expected = expected
        .read("decode_logits", &[decode.len(), vocabulary])
        .expect("decode");
    let mut decode_gap = 0.0_f32;
    for (row, token) in decode.iter().enumerate() {
        let step = session.feed(&model, &[*token]).expect("a decode step");
        decode_gap = decode_gap.max(worst(
            &step[0].logits,
            &decode_expected[row * vocabulary..(row + 1) * vocabulary],
        ));
    }
    eprintln!(
        "prefill logits within {logit_gap:.2e}, streams within {stream_gap:.2e}, decode logits within {decode_gap:.2e} (bounds {LOGIT_TOLERANCE:e}, {STREAM_TOLERANCE:e})"
    );
    assert!(logit_gap <= LOGIT_TOLERANCE, "prefill logits {logit_gap:e}");
    assert!(stream_gap <= STREAM_TOLERANCE, "streams {stream_gap:e}");
    assert!(
        decode_gap <= LOGIT_TOLERANCE,
        "decode logits {decode_gap:e}"
    );
}
