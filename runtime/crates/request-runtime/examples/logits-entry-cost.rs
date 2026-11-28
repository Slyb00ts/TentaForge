// =============================================================================
// File: logits-entry-cost.rs
// Description: What the step-19 logits entry costs per decode step, measured under ADR-0003's
//              counting rules and reported as a diagnostic number.
// Example: cargo run -p tenta-request-runtime --release --example logits-entry-cost
// =============================================================================

//! `TF-P02-034` put a vector of logits across the flow boundary on every decode step, and
//! `ADR-0004` puts step 19 on the per-token side of the cost table. So the card measures it rather
//! than asserting it is small.
//!
//! **This is a diagnostic number and not a gate result.** It is diagnostic because it is a CPU
//! microbenchmark of two operations in isolation, not a measurement through the serving entry — not
//! because the crate is off the measured path. It is **on** it: `ADR-0004` revision 2 lists
//! `tenta-request-runtime` among the nineteen crates of the `tenta` binary's `normal` dependency
//! closure, so this per-token cost is an ITL term and the earlier sentence here claiming the
//! opposite is withdrawn. No GPU is involved. What is measured is the CPU cost of the two things
//! the entry adds:
//!
//! - **carrier** — `StepLogits::of`, the flow's bounds-checked read of the selected token's logit,
//!   and `into_values`. The vector is **moved**, never copied, so this is what the entry itself
//!   costs a backend that already holds its logits.
//! - **copy** — `values().to_vec()`, the copy a transform layer makes when it builds its own
//!   `tenta_processors::Logits` from the step's vector. It is charged separately because it is a
//!   consequence of two crates owning two logit types, not of the entry.
//!
//! Counting follows `ADR-0003`: one declared warm-up whose result is discarded, ten counted trials,
//! the arithmetic mean, the sample deviation over `n - 1`, the 95% Student interval at nine degrees
//! of freedom (`t = 2.262`), and the coefficient of variation. Nothing is discarded after the fact.

use std::time::Instant;
use tenta_request_runtime::StepLogits;

/// Ten counted trials, as `ADR-0003` fixes it.
const TRIALS: usize = 10;
/// Student's `t` for nine degrees of freedom at 95%.
const STUDENT_T: f64 = 2.262;
/// How many operations one trial of the carrier performs.
///
/// Large because the carrier is a move and costs tens of nanoseconds: at two thousand iterations a
/// trial is twenty microseconds and the coefficient of variation measures the scheduler rather than
/// the operation. `ADR-0003` says a cell above `CV = 3%` is not a result and must be taken again, so
/// the trial length is what was raised — first to two hundred thousand, then to this — until the
/// cells were results. The threshold was not touched.
const CARRIER_ITERATIONS: usize = 1_000_000;
/// How many operations one trial of the copy performs. Fewer, because a copy of a hundred and fifty
/// thousand floats is microseconds on its own.
const COPY_ITERATIONS: usize = 2_000;

/// Vocabulary sizes worth reporting: a small Llama-class one, and the two the frozen probes use.
///
/// The third row is `qwen38-27b-Q4_K_M`'s **own** vocabulary. It used to say `151_936`, which is
/// upstream Qwen3's number and belongs to no model in this tree: the GGUF this repository benchmarks
/// carries `output.weight` with `ne = (5120, 248320)` (`evidence/TF-P01-001/raw/qwen-gguf-metadata.txt`),
/// and `evidence/TF-P01-017/frozen-structure-and-reference.md` records the same 248 320. The copy is
/// linear in the vocabulary, so a row measured at 61 % of the model's size is not that model's row.
const VOCABULARIES: &[(&str, usize)] = &[
    ("llama-class", 32_000),
    ("bielik-class", 32_128),
    ("qwen38-27b", 248_320),
];

fn statistics(samples: &[f64]) -> (f64, f64, f64, f64) {
    let count = samples.len() as f64;
    let mean = samples.iter().sum::<f64>() / count;
    let variance = samples
        .iter()
        .map(|sample| (sample - mean).powi(2))
        .sum::<f64>()
        / (count - 1.0);
    let deviation = variance.sqrt();
    let interval = STUDENT_T * deviation / count.sqrt();
    let coefficient = if mean == 0.0 { 0.0 } else { deviation / mean };
    (mean, deviation, interval, coefficient)
}

fn carrier_trial(values: Vec<f32>, token: u32) -> (f64, Vec<f32>) {
    let mut held = values;
    let mut checked = 0.0_f32;
    let started = Instant::now();
    for _ in 0..CARRIER_ITERATIONS {
        let logits = StepLogits::of(held).expect("a logit vector");
        checked += logits.of_token(token).expect("a token inside the vector");
        held = logits.into_values();
    }
    let elapsed = started.elapsed().as_nanos() as f64 / CARRIER_ITERATIONS as f64;
    // Consumed so the reads are not optimized away.
    std::hint::black_box(checked);
    (elapsed, held)
}

fn copy_trial(values: &StepLogits) -> f64 {
    let started = Instant::now();
    for _ in 0..COPY_ITERATIONS {
        std::hint::black_box(values.values().to_vec());
    }
    started.elapsed().as_nanos() as f64 / COPY_ITERATIONS as f64
}

fn main() {
    println!("step-19 logits entry, CPU cost per decode step (diagnostic, no GPU)");
    println!(
        "trials={TRIALS} carrier_iterations={CARRIER_ITERATIONS} copy_iterations={COPY_ITERATIONS} \
         warm_up=1 (discarded) student_t={STUDENT_T}"
    );
    println!();
    println!(
        "{:<14} {:>9} {:>12} {:>12} {:>10} {:>8}",
        "vocabulary", "tokens", "what", "mean_ns", "ci95_ns", "cv"
    );

    for (name, tokens) in VOCABULARIES {
        let mut values: Vec<f32> = (0..*tokens)
            .map(|index| (index % 97) as f32 * 0.01)
            .collect();
        let token = (*tokens / 2) as u32;

        // The declared warm-up. Its result is discarded before any trial is counted.
        let (_, returned) = carrier_trial(values, token);
        values = returned;

        let mut carrier = Vec::with_capacity(TRIALS);
        for _ in 0..TRIALS {
            let (sample, returned) = carrier_trial(values, token);
            values = returned;
            carrier.push(sample);
        }
        let held = StepLogits::of(values).expect("a logit vector");
        // The copy's own declared warm-up, discarded for the same reason the carrier's is.
        std::hint::black_box(copy_trial(&held));
        let mut copy = Vec::with_capacity(TRIALS);
        for _ in 0..TRIALS {
            copy.push(copy_trial(&held));
        }

        for (what, samples) in [("carrier", &carrier), ("copy", &copy)] {
            let (mean, _, interval, coefficient) = statistics(samples);
            println!(
                "{name:<14} {tokens:>9} {what:>12} {mean:>12.1} {interval:>10.1} {:>7.2}%",
                coefficient * 100.0
            );
        }
    }
}
