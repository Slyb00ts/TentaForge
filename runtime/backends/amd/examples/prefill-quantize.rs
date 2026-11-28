// =============================================================================
// File: prefill-quantize.rs
// Description: Checks the gfx1201 batched prefill quantizer against the exact CPU record encoder, byte for byte.
// Example: cargo run -p tenta-backend-amd --features amd --example prefill-quantize
// =============================================================================

use std::io;
use tenta_backend_amd::kernels::gemm::reference_quantize_prefill_activation;
use tenta_backend_amd::kernels::prefill::NativePrefillQuantizeRunner;

const COLUMNS: usize = 4_096;
const TOKENS: usize = 128;

fn pseudo_random(seed: u64, index: usize) -> f32 {
    let mut value = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(index as u64)
        .wrapping_mul(1_442_695_040_888_963_407);
    value ^= value >> 33;
    ((value % 2_003) as f32 - 1_001.0) / 512.0
}

fn main() -> io::Result<()> {
    let mut values = Vec::with_capacity(TOKENS * COLUMNS);
    let mut expected = Vec::with_capacity(TOKENS * COLUMNS / 32 * 48);
    for token in 0..TOKENS {
        let row: Vec<f32> = (0..COLUMNS)
            .map(|index| pseudo_random(0x51a9_3c7e + token as u64, index))
            .collect();
        expected.extend(reference_quantize_prefill_activation(&row)?);
        values.extend(row);
    }

    let mut runner = NativePrefillQuantizeRunner::new()?;
    let observed = runner.run(&values)?;
    let mismatches = observed
        .iter()
        .zip(expected.iter())
        .filter(|(left, right)| left != right)
        .count();
    println!(
        "prefill_quantize tokens={TOKENS} columns={COLUMNS} bytes={} mismatches={mismatches}",
        observed.len()
    );
    if mismatches != 0 {
        return Err(io::Error::other(
            "batched prefill quantizer disagrees with the exact CPU record encoder",
        ));
    }

    let dispatches = 512u32;
    let elapsed = runner.benchmark(&values, dispatches)?;
    let bytes = (values.len() * 4 + observed.len()) as f64 * f64::from(dispatches);
    println!(
        "prefill_quantize_rate wall_ms={:.3} gigabytes_per_second={:.1} microseconds_per_dispatch={:.2}",
        elapsed.as_secs_f64() * 1.0e3,
        bytes / elapsed.as_secs_f64() / 1.0e9,
        elapsed.as_secs_f64() * 1.0e6 / f64::from(dispatches),
    );
    Ok(())
}
