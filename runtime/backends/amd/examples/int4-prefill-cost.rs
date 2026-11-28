// =============================================================================
// File: int4-prefill-cost.rs
// Description: What the four-bit key cache costs the prompt attention, measured on the card with the cache in device memory — one chunk at four depths, both key formats, repeated.
// Example: cargo run --release -p tenta-backend-amd --features amd --example int4-prefill-cost
// =============================================================================

//! **The other half of the ledger.** `int4-decode-cost.rs` measured what a narrow key cache buys the
//! continuation; this measures what it costs the prompt, which is the side the instruction count says
//! it loses on. A prompt runs once and a token runs every step, so neither number decides alone.
//!
//! What is measured is one stage — the prompt attention of one layer, dispatched by itself, over a
//! cache in **device memory**. A chunk of two hundred and fifty-six tokens is placed at a depth and
//! attends over everything before it, which is the shape a prompt's later chunks have and where the
//! history, not the chunk, is the work.
//!
//! **It is a diagnostic and it is labelled one.** The gate's numbers come down the mandated path
//! through HTTP; this is a stage harness.
//!
//! **One cache a format, filled once.** Opening a context, dropping it and opening another in the
//! same process fails in the ring allocation, so both runners are built up front and a depth is a
//! shorter history over the same cache.

use std::io;

use tenta_backend_amd::kernels::chunk::KV_ELEMENTS;
use tenta_backend_amd::kernels::gemm::half_bits;
use tenta_backend_amd::kernels::int4_attention::{
    CacheFormat, CachePlacement, NativePrefillAttentionRunner, QUERY_STRIDE,
};
use tenta_state::encoding::codec::{e4m3_from_f32, encode_int4_row};

/// Tokens one chunk holds, which is the tile count a workgroup grid is cut from.
const TOKENS: usize = 256;
/// Depths the chunk is placed at; the deepest is what the cache is allocated and filled for.
const DEPTHS: [usize; 4] = [512, 2_048, 8_192, 16_384];
/// Dispatches a depth is timed over, after a warm one that is thrown away.
const REPEATS: usize = 11;
/// The formats a run walks, the accepted one first so every gain is against a cache this tree
/// already reads.
const FORMATS: [(CacheFormat, &str); 3] = [
    (CacheFormat::Half, "half"),
    (CacheFormat::Int4, "int4"),
    (CacheFormat::Int4Fp8, "int4_fp8"),
];

fn stir(state: &mut u32) -> f32 {
    *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    let unit = (*state >> 8) as f32 / 16_777_216.0;
    (unit - 0.5) * 2.0
}

fn halves(values: &[f32]) -> Vec<u16> {
    values.iter().copied().map(half_bits).collect()
}

fn median(mut samples: Vec<f64>) -> f64 {
    samples.sort_by(|a, b| a.partial_cmp(b).expect("no NaN in a duration"));
    samples[samples.len() / 2]
}

/// Fills every position of a runner's cache with one row. What a position costs does not depend on
/// what it holds, and filling sixteen thousand distinct ones across the aperture would be the longest
/// part of the run by far.
fn fill(runner: &mut NativePrefillAttentionRunner, positions: usize) -> io::Result<()> {
    let mut state = 0x00c0_5701u32;
    let row: Vec<f32> = (0..KV_ELEMENTS).map(|_| stir(&mut state)).collect();
    let packed = match runner.format() {
        CacheFormat::Int4 | CacheFormat::Int4Fp8 => {
            encode_int4_row(&row).map_err(io::Error::other)?
        }
        CacheFormat::Half => {
            let mut bytes = Vec::with_capacity(KV_ELEMENTS * 2);
            for half in halves(&row) {
                bytes.extend_from_slice(&half.to_le_bytes());
            }
            bytes
        }
    };
    let values = halves(&row);
    let codes: Vec<u8> = row.iter().copied().map(e4m3_from_f32).collect();
    let narrow_values = runner.format() == CacheFormat::Int4Fp8;
    for position in 0..positions {
        runner.write_key_row(position, &packed)?;
        if narrow_values {
            runner.write_value_codes(position, &codes)?;
        } else {
            runner.write_value_row(position, &values)?;
        }
    }
    Ok(())
}

fn measure(runner: &mut NativePrefillAttentionRunner, depth: usize) -> io::Result<(f64, f64)> {
    runner.time_at(depth)?;
    let mut samples = Vec::with_capacity(REPEATS);
    for _ in 0..REPEATS {
        samples.push(runner.time_at(depth)?.as_secs_f64() * 1_000.0);
    }
    let held = median(samples.clone());
    let mean = samples.iter().sum::<f64>() / samples.len() as f64;
    let variance =
        samples.iter().map(|s| (s - mean).powi(2)).sum::<f64>() / (samples.len() - 1) as f64;
    Ok((held, variance.sqrt() / mean))
}

fn main() -> io::Result<()> {
    let mut state = 0x00c0_5711u32;
    let query: Vec<f32> = (0..TOKENS * QUERY_STRIDE)
        .map(|_| stir(&mut state))
        .collect();
    let deepest = DEPTHS[DEPTHS.len() - 1] + TOKENS;

    // Every runner built and filled before any is timed: a context dropped and reopened in the same
    // process fails in the ring allocation.
    let mut runners = Vec::with_capacity(FORMATS.len());
    for (format, _) in FORMATS {
        runners.push(NativePrefillAttentionRunner::new(
            format,
            TOKENS,
            deepest,
            CachePlacement::Device,
        )?);
    }
    for runner in &mut runners {
        fill(runner, deepest)?;
        runner.load_query(&query)?;
    }

    println!(
        "int4_prefill_cost columns=depth,format,position_bytes,ms,gain_vs_half,cv \
         tokens={TOKENS} repeats={REPEATS} placement=device note=diagnostic"
    );
    for depth in DEPTHS {
        let mut baseline = 0.0f64;
        for (index, (format, name)) in FORMATS.iter().enumerate() {
            let (held, cv) = measure(&mut runners[index], depth)?;
            if index == 0 {
                baseline = held;
            }
            println!(
                "int4_prefill_cost {depth} {name} {} {held:.4} {:.4} {cv:.4}",
                format.position_bytes(),
                baseline / held
            );
        }
    }
    Ok(())
}
