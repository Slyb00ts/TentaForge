// =============================================================================
// File: step19-cost.rs
// Description: What one decode step pays for chapter 21's step 19, per program, at the vocabulary
//              sizes this tree's three frozen models actually have.
// Example: cargo run --release -p tenta-serving --example step19-cost
// =============================================================================

//! `ADR-0004` puts step 19 on the measured path, so its cost is a component of ITL and a number
//! this tree owes rather than an argument it can make. This harness times
//! `OrderedSampling::apply` for both of chapter 21's programs over a row of the right size.
//!
//! **Diagnostic, and declared as such.** It is a microbenchmark of one call, not a measurement
//! through the serving entry, so nothing it prints is a production-path number. What it is for is
//! the decision recorded in `crates/serving/src/sampling.rs`: whether the greedy program can afford
//! to run through `tenta_processors::SamplingPipeline` like the sampled one does.
//!
//! ## Why there are three row shapes and not one
//!
//! Until 2026-08-26 there was one, `descending`, and the cell it produced was read as *the* cost of
//! sampling. It is not: it is the cost of sampling on a row that is **already sorted best first**
//! and **so flat that the nucleus is more than half the vocabulary**. Both of those are properties
//! of the fixture and neither is a property of a model's logits, and both of them decide the answer
//! by an order of magnitude. So the shape is now a column:
//!
//! - `descending` — `2.0 - 0.00001 * token`. The row every cell before 2026-08-26 was taken on,
//!   kept unchanged so those numbers stay comparable.
//! - `scrambled` — **the same values** in a fixed pseudo-random order. Identical distribution,
//!   identical nucleus, identical answer; the only thing that differs is that the row does not
//!   arrive sorted. It isolates what a sort costs when it cannot take a shortcut.
//! - `peaked` — a row whose softmax has a small nucleus, which is the shape a trained model's
//!   logits have. Synthetic and declared as such: no real logit row is checked in.

use std::hint::black_box;
use std::time::Instant;
use tenta_request_runtime::intake::GenerationParameters;
use tenta_request_runtime::sample::{OutputTransformStep, SelectionInput, StepLogits};
use tenta_serving::OrderedSampling;

/// The vocabularies of the three frozen models, from their own files.
///
/// `qwen38-27b-Q4_K_M` is `248 320`, counted out of the GGUF itself — see
/// `evidence/TF-P01-001/raw/qwen-gguf-metadata.txt`, `output.weight ne = (5120, 248320, 1, 1)`.
/// The upstream Qwen3 number `151 936` belongs to no model in this tree and a cell taken at it was
/// withdrawn once already; it is not used here.
const VOCABULARIES: &[(&str, u32)] = &[
    ("bielik-11b-Q4_K_M", 32_128),
    ("bielik-7b-Q4_K_M", 32_000),
    ("qwen38-27b-Q4_K_M", 248_320),
];

const SHAPES: &[&str] = &["descending", "scrambled", "peaked"];

const STEPS: u32 = 200;

fn parameters(temperature: f32, top_p: f32) -> GenerationParameters {
    GenerationParameters {
        max_tokens: 8,
        temperature,
        top_p,
        top_k: 0,
        stop: Vec::new(),
        stop_tokens: Vec::new(),
        seed: 1,
        max_time_seconds: None,
        response_format: tenta_request_runtime::intake::ResponseFormat::Text,
    }
}

/// A deterministic stream, so every run of this harness measures the same rows.
fn next(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

fn row(shape: &str, vocabulary: u32) -> Vec<f32> {
    let descending: Vec<f32> = (0..vocabulary)
        .map(|token| 2.0 - 0.000_01 * token as f32)
        .collect();
    let mut state = 0x2545_f491_4f6c_dd1d_u64;
    match shape {
        "descending" => descending,
        "scrambled" => {
            let mut values = descending;
            for index in (1..values.len()).rev() {
                let pick = (next(&mut state) % (index as u64 + 1)) as usize;
                values.swap(index, pick);
            }
            values
        }
        // Wide enough that dividing by a temperature below one leaves a handful of candidates
        // carrying almost all of the mass, which is what a trained model's row does.
        _ => (0..vocabulary)
            .map(|_| (next(&mut state) >> 40) as f32 / 128.0 - 16.0)
            .collect(),
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let request = tenta_core_types::RequestId::new(1)?;
    println!("step19-cost measured_path=diagnostic steps_per_cell={STEPS}");
    for (model, vocabulary) in VOCABULARIES {
        for shape in SHAPES {
            let template = row(shape, *vocabulary);
            for (program, temperature, top_p) in [("greedy", 1.0, 1.0), ("sampled", 0.7, 0.9)] {
                let mut step =
                    OrderedSampling::for_request(&parameters(temperature, top_p), None, 0.0)?;
                // One untimed pass, so an allocator warming up is not counted as the program's
                // cost.
                let mut warm = StepLogits::of(template.clone())?;
                let input = SelectionInput::new(request, 0, &[], &[], &[]);
                let warmed = step.apply(input, &mut warm)?;

                // Only `apply` is timed. Building the row is the backend's, not step 19's: the flow
                // is handed a `StepLogits` and copies nothing, so a clone inside the timed region
                // would charge a megabyte of memcpy to the program under test.
                let mut spent = std::time::Duration::ZERO;
                for position in 0..u64::from(STEPS) {
                    let mut logits = StepLogits::of(template.clone())?;
                    let input = SelectionInput::new(request, position, &[], &[], &[]);
                    let started = Instant::now();
                    let selection = step.apply(input, &mut logits)?;
                    spent += started.elapsed();
                    black_box(selection.token());
                }
                let per_step = spent.as_secs_f64() * 1_000_000.0 / f64::from(STEPS);
                // The surviving candidate count says how much of the vocabulary the nucleus is,
                // which is the property of the row that decides most of the cost.
                println!(
                    "model={model} vocabulary={vocabulary} shape={shape} program={program} \
                     per_step_us={per_step:.3} candidates={}",
                    warmed.candidates()
                );
            }
        }
    }
    Ok(())
}
