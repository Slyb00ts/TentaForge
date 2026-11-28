// =============================================================================
// File: verify-attention-cost.rs
// Description: What a dense verify pass's attention costs on the card, eight seats by one to sixteen rows at two depths, on the fused program's road (a workgroup a row) and on the multi-row program's (a workgroup a seat's run), with a plain batched step's attention beside them.
// Example: cargo run --release -p tenta-backend-amd --features amd --example verify-attention-cost
// =============================================================================

//! **A diagnostic, labelled one.** The stage alone, over random caches the bench owns: thirty-two
//! layers of attention a pass, walking `LAYERS` copies of the pool so the last-level cache holds no
//! more of it than a real step's would. Each figure is the median of `REPEATS` passes after a
//! warm one, device-inclusive wall clock of one submission. A dense verify pass's figure includes
//! the append-only dispatch it runs first on either road. Before any pricing, every row of the
//! deepest pass is held to its single step bit for bit on both roads. The second half prices the
//! hybrid engine's attention (`qwen38-27b`, sixteen layers) the same way.

use std::error::Error;
use std::time::Duration;

use tenta_backend_amd::kernels::chunk::AttentionRoad;
use tenta_backend_amd::kernels::verify_attention::VerifyAttentionBench;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

const SEATS: usize = 8;
const RUNS: [usize; 5] = [1, 2, 4, 8, 16];
const DEPTHS: [usize; 2] = [1_150, 4_000];
/// Layers a step attends, and copies of the pool they walk.
const STEP_LAYERS: usize = 32;
const LAYERS: usize = 4;
/// The hybrid model's attention layers.
const WIDE_LAYERS: usize = 16;
const REPEATS: usize = 9;

fn median(mut samples: Vec<Duration>) -> f64 {
    samples.sort();
    samples[samples.len() / 2].as_secs_f64() * 1e3
}

fn main() -> Result<()> {
    let deepest = DEPTHS.iter().max().copied().unwrap_or(0) + SEATS + 16;
    let mut bench = VerifyAttentionBench::open(SEATS, deepest, SEATS * 16, LAYERS)?;
    bench.fill(11)?;
    // Every seat stands at a depth of its own around the nominal one.
    let firsts_at = |depth: usize| -> Vec<usize> { (0..SEATS).map(|seat| depth + seat).collect() };
    {
        let firsts = firsts_at(DEPTHS[1]);
        let singles = bench.singles(&firsts, 16, 0)?;
        for road in [AttentionRoad::Fused, AttentionRoad::Rows] {
            let (rows, _) = bench.pass(&firsts, 16, true, road, 1)?;
            let equal = rows.iter().zip(&singles).all(|(row, single)| {
                row.iter()
                    .zip(single)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            });
            println!(
                "verify-attention bit_identity depth={} seats={SEATS} run=16 road={road:?} \
                 bit_identical={equal}",
                DEPTHS[1]
            );
            if !equal && std::env::var_os("TF_COST_PRICE_ANYWAY").is_none() {
                return Err("a verify row differs from its single step".into());
            }
        }
    }
    let mut price = |firsts: &[usize], run: usize, verify: bool, road: AttentionRoad| {
        let mut samples = Vec::with_capacity(REPEATS);
        bench.pass(firsts, run, verify, road, STEP_LAYERS)?;
        for _ in 0..REPEATS {
            samples.push(bench.pass(firsts, run, verify, road, STEP_LAYERS)?.1);
        }
        Ok::<f64, Box<dyn Error>>(median(samples))
    };
    let pick = |name: &str, all: &[usize]| -> Vec<usize> {
        std::env::var(name).ok().map_or_else(
            || all.to_vec(),
            |list| {
                list.split(',')
                    .filter_map(|word| word.parse().ok())
                    .collect()
            },
        )
    };
    for depth in pick("TF_COST_DEPTHS", &DEPTHS) {
        let firsts = firsts_at(depth);
        let plain = price(&firsts, 1, false, AttentionRoad::Fused)?;
        println!(
            "verify-attention depth={depth} seats={SEATS} plain_step_32_layers_ms={plain:.3} \
             diagnostic=true"
        );
        for run in pick("TF_COST_RUNS", &RUNS) {
            let fused = price(&firsts, run, true, AttentionRoad::Fused)?;
            let rows = price(&firsts, run, true, AttentionRoad::Rows)?;
            println!(
                "verify-attention depth={depth} seats={SEATS} run={run} rows={} \
                 fused_32_layers_ms={fused:.3} rows_32_layers_ms={rows:.3} speedup={:.2} \
                 diagnostic=true",
                SEATS * run,
                fused / rows
            );
        }
    }
    // **The hybrid engine's attention layers** (`qwen38-27b`: sixteen of them, twenty-four heads of
    // two hundred and fifty-six over four): the wide attention's fold, a workgroup a row, against
    // the multi-row program, a workgroup a run. No append rides in either; the hybrid engine's
    // append runs before its attention on both roads.
    {
        let firsts = firsts_at(DEPTHS[1]);
        let singles = bench.wide_singles(&firsts, 16, 0)?;
        for road in [AttentionRoad::Fused, AttentionRoad::Rows] {
            let (rows, _) = bench.wide_pass(&firsts, 16, road, 1)?;
            let equal = rows.iter().zip(&singles).all(|(row, single)| {
                row.iter()
                    .zip(single)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            });
            println!(
                "wide-attention bit_identity depth={} seats={SEATS} run=16 road={road:?} \
                 bit_identical={equal}",
                DEPTHS[1]
            );
            if !equal && std::env::var_os("TF_COST_PRICE_ANYWAY").is_none() {
                return Err("a hybrid verify row differs from its single step".into());
            }
        }
    }
    let mut wide_price = |firsts: &[usize], run: usize, road: AttentionRoad| {
        let mut samples = Vec::with_capacity(REPEATS);
        bench.wide_pass(firsts, run, road, WIDE_LAYERS)?;
        for _ in 0..REPEATS {
            samples.push(bench.wide_pass(firsts, run, road, WIDE_LAYERS)?.1);
        }
        Ok::<f64, Box<dyn Error>>(median(samples))
    };
    for depth in pick("TF_COST_DEPTHS", &DEPTHS) {
        let firsts = firsts_at(depth);
        for run in pick("TF_COST_RUNS", &RUNS) {
            let fused = wide_price(&firsts, run, AttentionRoad::Fused)?;
            let rows = wide_price(&firsts, run, AttentionRoad::Rows)?;
            println!(
                "wide-attention depth={depth} seats={SEATS} run={run} rows={} \
                 per_row_16_layers_ms={fused:.3} rows_16_layers_ms={rows:.3} speedup={:.2} \
                 diagnostic=true",
                SEATS * run,
                fused / rows
            );
        }
    }
    Ok(())
}
