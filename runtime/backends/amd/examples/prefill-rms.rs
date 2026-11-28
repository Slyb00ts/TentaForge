// =============================================================================
// File: prefill-rms.rs
// Description: Checks the gfx1201 batched RMS normalization against the exact CPU reference over a whole chunk of tokens.
// Example: cargo run -p tenta-backend-amd --features amd --example prefill-rms
// =============================================================================

use std::io;
use tenta_backend_amd::kernels::prefill::{NativeBatchedRmsRunner, RMS_COLUMNS};
use tenta_reference::rms_norm;

const TOKENS: usize = 128;
const EPSILON: f32 = 1.0e-5;

fn pseudo_random(seed: u64, index: usize) -> f32 {
    let mut value = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(index as u64)
        .wrapping_mul(1_442_695_040_888_963_407);
    value ^= value >> 33;
    ((value % 2_003) as f32 - 1_001.0) / 512.0
}

fn main() -> io::Result<()> {
    let weight: Vec<f32> = (0..RMS_COLUMNS)
        .map(|index| 1.0 + pseudo_random(0x7c31_a5d2, index) / 8.0)
        .collect();
    let mut values = Vec::with_capacity(TOKENS * RMS_COLUMNS);
    let mut expected = Vec::with_capacity(TOKENS * RMS_COLUMNS);
    for token in 0..TOKENS {
        let row: Vec<f32> = (0..RMS_COLUMNS)
            .map(|index| pseudo_random(0x2b8e_f091 + token as u64, index))
            .collect();
        expected.extend(rms_norm(&row, &weight, EPSILON).map_err(io::Error::other)?);
        values.extend(row);
    }

    let mut runner = NativeBatchedRmsRunner::new(&weight, EPSILON)?;
    let observed = runner.run(&values)?;
    let mut maximum = 0.0f32;
    let mut relative = 0.0f32;
    for (left, right) in observed.iter().zip(expected.iter()) {
        maximum = maximum.max((left - right).abs());
        if right.abs() > 1.0e-3 {
            relative = relative.max(((left - right) / right).abs());
        }
    }
    println!(
        "prefill_rms tokens={TOKENS} columns={RMS_COLUMNS} max_absolute_error={maximum} max_relative_error={relative}"
    );
    // Negated method rather than the opposite operator: a difference that is not a number has to fail this, and every comparison with one answers false.
    if !maximum.lt(&1.0e-4) {
        return Err(io::Error::other(
            "batched normalization disagrees with the CPU reference",
        ));
    }
    let dispatches = 512u32;
    let elapsed = runner.benchmark(&values, dispatches)?;
    println!(
        "prefill_rms_rate wall_ms={:.3} microseconds_per_dispatch={:.2}",
        elapsed.as_secs_f64() * 1.0e3,
        elapsed.as_secs_f64() * 1.0e6 / f64::from(dispatches),
    );
    Ok(())
}
