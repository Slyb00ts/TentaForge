// =============================================================================
// File: int4-decode-cost.rs
// Description: What the decode attention costs at four context depths over each cache format the card can read — half precision, four-bit keys, four-bit keys with eight-bit values — on the card, out of device memory, the stage alone, repeated, so the number is the loop and not the dispatch.
// Example: cargo run --release -p tenta-backend-amd --features amd --example int4-decode-cost
// =============================================================================

//! **What this measures and what it does not.**
//!
//! It measures one stage: the decode attention, dispatched by itself over a cache this runner owns,
//! in **device memory** — a cost run over a GTT cache would be measuring the bus and not the loop.
//! Nothing else of a decode step is here.
//!
//! `TF-P02-067`'s `what-reading-the-cache-costs.md` measured a `bielik-11b` decode step's *whole*
//! attention, over every layer, at `1.776 ms` at four thousand and `10.838 ms` at thirty-two
//! thousand, and the rest of the step at `12.43 ms`, flat, because it is the weights. This stage is
//! one layer's dispatch, so what this run contributes to a step-level figure is the **ratio**; the
//! milliseconds it scales are that probe's and not this one's. The lines that say `projection` say
//! so.
//!
//! **It is a diagnostic and it is labelled one.** The gate's numbers come down the mandated path
//! through HTTP; this is a stage harness and its answers are not gate results.
//!
//! **One cache a format, filled once.** Two runners are built and kept for the whole run: opening a
//! context, dropping it and opening another in the same process fails in the ring allocation, so a
//! depth is a shorter declared history over the same cache rather than a cache of its own.

use std::io;

use tenta_backend_amd::kernels::chunk::KV_ELEMENTS;
use tenta_backend_amd::kernels::gemm::half_bits;
use tenta_backend_amd::kernels::int4_attention::{
    CacheFormat, CachePlacement, HEAD_ELEMENTS, NativeDecodeAttentionRunner, QUERY_HEADS,
};
use tenta_state::encoding::codec::{e4m3_from_f32, encode_int4_row};

/// The rest of a `bielik-11b` decode step, measured by the stage probe in
/// `evidence/TF-P02-067/what-reading-the-cache-costs.md`. Flat in the context, because it is weights.
const STEP_WITHOUT_ATTENTION_MS: f64 = 12.43;
/// What the same probe measured the whole step's attention at, over every layer, at two depths.
const STEP_ATTENTION_MS: [(usize, f64); 2] = [(4_096, 1.776), (32_000, 10.838)];
/// Dispatches a depth is timed over, after a warm one that is thrown away.
const REPEATS: usize = 31;
/// The depths this walks; the deepest is what the cache is allocated and filled for.
const DEPTHS: [usize; 4] = [512, 4_096, 16_384, 32_000];
/// Positions a slice is worth cutting off, and the most slices a head is cut into. Both are
/// `chunk.rs`'s own numbers: a stage measured on fewer workgroups than the engine dispatches is a
/// stage measured on a fraction of the card.
const SLICE_POSITIONS: usize = 256;
const SPLIT: u32 = 4;

/// How many slices a depth is dispatched with, which is `chunk.rs`'s `attention_slices` rule.
fn slices_at(depth: usize) -> u32 {
    let wanted = (depth / SLICE_POSITIONS).max(1) as u32;
    SPLIT.min(1 << (31 - wanted.leading_zeros()))
}

fn stir(state: &mut u32) -> f32 {
    *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    let unit = (*state >> 8) as f32 / 16_777_216.0;
    (unit - 0.5) * 2.0
}

fn halves(values: &[f32]) -> Vec<u16> {
    values.iter().copied().map(half_bits).collect()
}

/// The median of a run's dispatches, which is what a stage this short is reported by.
fn median(mut samples: Vec<f64>) -> f64 {
    samples.sort_by(|a, b| a.partial_cmp(b).expect("no NaN in a duration"));
    samples[samples.len() / 2]
}

/// The formats a run walks, in the order the lines come out: the accepted one first, so every gain
/// below is against a cache this tree already reads.
const FORMATS: [(CacheFormat, &str); 3] = [
    (CacheFormat::Half, "half"),
    (CacheFormat::Int4, "int4"),
    (CacheFormat::Int4Fp8, "int4_fp8"),
];

/// Fills every position of a runner's cache with one row.
///
/// What a position costs does not depend on what it holds — the loop reads the same bytes and takes
/// the same instructions whatever the numbers are — so one row written everywhere is the cache this
/// measures, and filling thirty-two thousand distinct ones across the aperture would be the longest
/// part of the run by far.
fn fill(runner: &mut NativeDecodeAttentionRunner, positions: usize) -> io::Result<()> {
    let mut state = 0x0c05_7001u32;
    let cosine = vec![1.0f32; HEAD_ELEMENTS / 2];
    let sine = vec![0.0f32; HEAD_ELEMENTS / 2];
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
    let narrow_values = runner.format().value_element_bytes() == 1;
    for position in 0..positions {
        runner.write_rotary(position, &cosine, &sine)?;
        runner.write_key_row(position, &packed)?;
        if narrow_values {
            runner.write_value_codes(position, &codes)?;
        } else {
            runner.write_value_row(position, &values)?;
        }
    }
    Ok(())
}

/// One format at one depth, timed.
fn measure(
    runner: &mut NativeDecodeAttentionRunner,
    depth: usize,
    query: &[f32],
    step_key: &[f32],
    step_value: &[f32],
) -> io::Result<(f64, f64)> {
    let step = depth - 1;
    let slices = slices_at(depth);
    // One warm dispatch, thrown away: the first at a depth pays for the pages it has not touched.
    runner.run_sliced(step, query, step_key, step_value, slices)?;
    let mut samples = Vec::with_capacity(REPEATS);
    for _ in 0..REPEATS {
        let (_, elapsed) = runner.run_sliced(step, query, step_key, step_value, slices)?;
        samples.push(elapsed.as_secs_f64() * 1_000.0);
    }
    let held = median(samples.clone());
    // The coefficient of variation, which is what the gate's own criteria are written in. A stage
    // this short shares the card with whatever else is on it, so the spread is reported rather than
    // averaged away.
    let mean = samples.iter().sum::<f64>() / samples.len() as f64;
    let variance =
        samples.iter().map(|s| (s - mean).powi(2)).sum::<f64>() / (samples.len() - 1) as f64;
    Ok((held, variance.sqrt() / mean))
}

fn main() -> io::Result<()> {
    let mut state = 0x00c0_57edu32;
    let query: Vec<f32> = (0..QUERY_HEADS * HEAD_ELEMENTS)
        .map(|_| stir(&mut state))
        .collect();
    let step_key: Vec<f32> = (0..KV_ELEMENTS).map(|_| stir(&mut state)).collect();
    let step_value: Vec<f32> = (0..KV_ELEMENTS).map(|_| stir(&mut state)).collect();
    let deepest = DEPTHS[DEPTHS.len() - 1];

    // **Every runner is built and filled before any is timed.** Opening a context, dropping it and
    // opening another in the same process fails in the ring allocation, so the three caches are held
    // side by side for the whole run.
    let mut runners = Vec::with_capacity(FORMATS.len());
    for (format, _) in FORMATS {
        runners.push(NativeDecodeAttentionRunner::new(
            format,
            deepest,
            CachePlacement::Device,
        )?);
    }
    for runner in &mut runners {
        fill(runner, deepest)?;
    }

    println!(
        "int4_cost columns=positions,format,position_bytes,ms,gain_vs_half,cv,slices \
         repeats={REPEATS} placement=device note=diagnostic"
    );
    let mut ratios = Vec::new();
    for depth in DEPTHS {
        let mut baseline = 0.0f64;
        for (index, (format, name)) in FORMATS.iter().enumerate() {
            let (held, cv) = measure(&mut runners[index], depth, &query, &step_key, &step_value)?;
            if index == 0 {
                baseline = held;
            }
            ratios.push((depth, *name, baseline / held));
            println!(
                "int4_cost {depth} {name} {} {held:.4} {:.4} {cv:.4} slices={}",
                format.position_bytes(),
                baseline / held,
                slices_at(depth)
            );
        }
    }
    // **The step, projected and said to be projected.** This stage is one layer's dispatch and a step
    // runs every layer, so the whole step's attention is the probe's own measurement and what this
    // run contributes is the ratio to scale it by.
    for (depth, attention) in STEP_ATTENTION_MS {
        for (_, name) in FORMATS.iter().skip(1) {
            let Some((_, _, gain)) = ratios
                .iter()
                .copied()
                .find(|(at, which, _)| *at == depth && which == name)
            else {
                continue;
            };
            let step_half = STEP_WITHOUT_ATTENTION_MS + attention;
            let step_narrow = STEP_WITHOUT_ATTENTION_MS + attention / gain;
            println!(
                "int4_cost projection positions={depth} format={name} \
                 attention_half_ms={attention:.3} attention_narrow_ms={:.3} \
                 step_half_ms={step_half:.3} step_narrow_ms={step_narrow:.3} step_gain={:.4} \
                 note=projection_from_this_runs_ratio",
                attention / gain,
                step_half / step_narrow
            );
        }
    }
    Ok(())
}
