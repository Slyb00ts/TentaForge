// =============================================================================
// File: prefill-half.rs
// Description: Checks the gfx1201 prefill half-precision conversion against the exact CPU tile encoder, byte for byte.
// Example: cargo run -p tenta-backend-amd --features amd --example prefill-half
// =============================================================================

use std::io;
use tenta_backend_amd::kernels::gemm::reference_half_activation_tile;
use tenta_backend_amd::kernels::prefill::NativePrefillHalfRunner;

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
    let mut runner = NativePrefillHalfRunner::new()?;
    for columns in [4_096usize, 14_336] {
        let rows: Vec<Vec<f32>> = (0..TOKENS)
            .map(|token| {
                (0..columns)
                    .map(|index| pseudo_random(0x6d2b_79f5 + token as u64, index))
                    .collect()
            })
            .collect();
        let expected = reference_half_activation_tile(&rows, columns)?;
        let flat: Vec<f32> = rows.iter().flatten().copied().collect();
        let observed = runner.run(&flat, columns)?;
        let mismatches = observed
            .iter()
            .zip(expected.iter())
            .filter(|(left, right)| left != right)
            .count();
        println!(
            "prefill_half tokens={TOKENS} columns={columns} bytes={} mismatches={mismatches}",
            observed.len()
        );
        if mismatches != 0 || observed.len() != expected.len() {
            return Err(io::Error::other(
                "device half conversion disagrees with the exact CPU tile encoder",
            ));
        }
        let dispatches = 512u32;
        let elapsed = runner.benchmark(&flat, columns, dispatches)?;
        println!(
            "prefill_half_rate columns={columns} microseconds_per_dispatch={:.2} gigabytes_per_second={:.1}",
            elapsed.as_secs_f64() * 1.0e6 / f64::from(dispatches),
            (flat.len() * 6) as f64 * f64::from(dispatches) / elapsed.as_secs_f64() / 1.0e9,
        );
    }
    Ok(())
}
