// =============================================================================
// File: w4a8-bench.rs
// Description: A diagnostic micro-benchmark of the W4A8 int8 expert product on gfx1201 (TF-P02-138 F3a): microseconds a Flash-Next expert (gate-and-up, gated SiLU, Q8B32, down) at decode shapes (1-16 rows, 1, 10 and 64 experts a dispatch) and prefill shapes (256-2,048 rows), the achieved weight bandwidth and integer rate, cold units (more than the card's caches hold), and the W4A4 MXFP4 product of the gate-and-up plane's shape beside it. Nothing it prints is a gate number.
// Example: cargo run --release -p tenta-backend-amd --features amd --example w4a8-bench
// =============================================================================

//! **Diagnostic.** Wall time of whole submissions on one queue, the best of several, divided by the
//! steps a submission holds; a step is what a layer of a decode or a prompt pass dispatches for its
//! experts (the gate-and-up program over every slot, then the down program). Units rotate through
//! [`UNITS`] distinct copies (667 MiB), so a step reads its weights from memory, not from the
//! 64 MiB last-level cache. The W4A4 rows dispatch `kernels::product::matrix_product` over a
//! synthetic MXFP4 plane of the gate-and-up shape (1,280 x 2,560), cold the same way; the down
//! plane's 640-wide contraction is not a shape that product takes (ADR-0068 gap G1).

use std::io;
use std::time::Duration;

use tenta_backend_amd::kernels::product::{Product, matrix_product};
use tenta_backend_amd::kernels::program::Dispatch;
use tenta_backend_amd::kernels::qwen::DispatchRunner;
use tenta_backend_amd::kernels::resident::{Kind, Plane, kernel_block_bytes};
use tenta_backend_amd::kernels::w4a8::{
    ROWS_PER_PASS, TILE_PAIRS, W4a8Dispatch, W4a8Program, W4a8Runner, plane_bytes, slot_entry,
};

const H: usize = 2_560;
const I: usize = 640;
/// Distinct unit copies the steps rotate through.
const UNITS: usize = 256;
/// The R9700's memory bandwidth, the roofline the decode rows are read against.
const PEAK_BYTES_PER_SECOND: f64 = 640e9;
/// Multiply-adds of one expert a row.
const MACS_A_ROW: f64 = (2 * I * H + H * I) as f64;

fn le_u32(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// A plan's best time over `repeats` submissions, after one warm-up.
fn best_w4a8(runner: &mut W4a8Runner, plan: &[W4a8Dispatch], repeats: usize) -> io::Result<f64> {
    runner.submit(plan)?;
    let mut best = Duration::MAX;
    for _ in 0..repeats {
        best = best.min(runner.submit(plan)?);
    }
    Ok(best.as_secs_f64())
}

fn main() -> io::Result<()> {
    let mut runner = W4a8Runner::open()?;
    let unit = plane_bytes(2 * I, H) + plane_bytes(H, I);
    let stride = unit.next_multiple_of(4_096);
    // one unit's random codes and typical scales, copied UNITS times
    let mut state = 0x5eed_u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut bytes: Vec<u8> = (0..unit).map(|_| next() as u8).collect();
    for (plane_start, rows, columns) in [(0, 2 * I, H), (plane_bytes(2 * I, H), H, I)] {
        for tile in 0..rows.div_ceil(16) * (columns / 32) {
            for j in 0..16 {
                bytes[plane_start + tile * 272 + 256 + j] = 121 + (next() % 8) as u8;
            }
        }
    }
    let mut units = runner.allocate_device((stride * UNITS) as u64)?;
    for copy in 0..UNITS {
        units.write(copy * stride, &bytes)?;
    }
    // activations: 2,048 rows of Q8B32 codes and scales (their values do not move the time)
    let max_rows = 2_048;
    let mut x_codes = runner.allocate_device((max_rows * H) as u64)?;
    let codes: Vec<u8> = (0..max_rows * H).map(|_| next() as u8).collect();
    x_codes.write(0, &codes)?;
    let mut x_scales = runner.allocate_device((max_rows * H / 8) as u64)?;
    let scales: Vec<u8> = (0..max_rows * H / 32)
        .flat_map(|_| (1.0f32 / 127.0).to_le_bytes())
        .collect();
    x_scales.write(0, &scales)?;
    let max_pairs = 64 * 16;
    let pairs_cap = max_pairs.max(8 * max_rows);
    let a_codes = runner.allocate_device((pairs_cap * I) as u64)?;
    let a_scales = runner.allocate_device((pairs_cap * I / 8) as u64)?;
    let y = runner.allocate_device((pairs_cap * H * 4) as u64)?;
    let mut tables = runner.allocate_device(1 << 20)?;
    let x_layout_codes = runner.allocate_device((pairs_cap * H) as u64)?;
    let x_layout_scales = runner.allocate_device((pairs_cap * H / 8) as u64)?;
    let mut rows = runner.allocate_device(((pairs_cap + ROWS_PER_PASS) * 4) as u64)?;
    let row_list: Vec<u32> = (0..pairs_cap + ROWS_PER_PASS)
        .map(|p| (p % max_rows) as u32)
        .collect();
    rows.write(0, &le_u32(&row_list))?;

    // a step's plan: `experts` slots of `count` rows each, the units from `first_unit` on
    let mut table_at = 0_usize;
    let mut step = |experts: usize,
                    count: usize,
                    first_unit: usize,
                    tiles: usize|
     -> io::Result<Vec<W4a8Dispatch>> {
        let wmma = tiles > 0;
        let mut table = Vec::new();
        // a slot of the matrix programs starts at a multiple of 64 pairs
        let spacing = if wmma {
            count.next_multiple_of(16 * tiles)
        } else {
            count
        };
        for e in 0..experts {
            let unit_va = units.va() + (((first_unit + e) % UNITS) * stride) as u64;
            table.extend(slot_entry(unit_va, (e * spacing) as u32, count as u32));
        }
        let at = table_at;
        table_at = (table_at + table.len()).next_multiple_of(256) % (1 << 20);
        tables.write(at, &table)?;
        let table_va = tables.va() + at as u64;
        if wmma {
            return Ok(vec![
                W4a8Dispatch::tile_x(
                    rows.va(),
                    x_codes.va(),
                    x_scales.va(),
                    x_layout_codes.va(),
                    x_layout_scales.va(),
                    H as u32,
                    (experts * spacing).next_multiple_of(TILE_PAIRS) as u32,
                ),
                if tiles == 1 {
                    W4a8Dispatch::gate_up_wmma16
                } else {
                    W4a8Dispatch::gate_up_wmma
                }(
                    table_va,
                    x_layout_codes.va(),
                    x_layout_scales.va(),
                    a_codes.va(),
                    a_scales.va(),
                    H as u32,
                    I as u32,
                    experts as u32,
                    count as u32,
                ),
                if tiles == 1 {
                    W4a8Dispatch::down_wmma16
                } else {
                    W4a8Dispatch::down_wmma
                }(
                    table_va,
                    plane_bytes(2 * I, H) as u64,
                    a_codes.va(),
                    a_scales.va(),
                    y.va(),
                    H as u32,
                    I as u32,
                    experts as u32,
                    count as u32,
                ),
            ]);
        }
        Ok(vec![
            W4a8Dispatch::gate_up(
                table_va,
                rows.va(),
                x_codes.va(),
                x_scales.va(),
                a_codes.va(),
                a_scales.va(),
                H as u32,
                I as u32,
                experts as u32,
                count as u32,
            ),
            W4a8Dispatch::down(
                table_va,
                plane_bytes(2 * I, H) as u64,
                a_codes.va(),
                a_scales.va(),
                y.va(),
                H as u32,
                I as u32,
                experts as u32,
                count as u32,
            ),
        ])
    };

    println!("w4a8-bench decode (cold units; a step is gate-and-up then down over its experts)");
    for experts in [1_usize, 10, 64] {
        for (count, tiles) in [
            (1_usize, 0_usize),
            (2, 0),
            (4, 0),
            (8, 0),
            (16, 0),
            (4, 1),
            (8, 1),
            (16, 1),
            (16, 4),
        ] {
            let steps = (256 / experts).clamp(4, 64);
            let mut plan = Vec::new();
            for s in 0..steps {
                plan.extend(step(experts, count, s * experts, tiles)?);
            }
            let time = best_w4a8(&mut runner, &plan, 5)? / steps as f64;
            let gate_up: Vec<W4a8Dispatch> = plan
                .iter()
                .filter(|d| {
                    matches!(
                        d.program,
                        W4a8Program::GateUp | W4a8Program::GateUpWmma | W4a8Program::GateUpWmma16
                    )
                })
                .copied()
                .collect();
            let gate_up_time = best_w4a8(&mut runner, &gate_up, 5)? / steps as f64;
            let bytes = (experts * unit) as f64;
            println!(
                "w4a8-bench decode program={} experts={experts} rows={count} step_us={:.1} \
                 us_per_expert={:.2} weight_gb_s={:.0} of_peak={:.2} roofline_ratio={:.2} gate_up_us={:.1}",
                ["vector", "matrix16", "", "", "matrix64"][tiles],
                time * 1e6,
                time * 1e6 / experts as f64,
                bytes / time / 1e9,
                bytes / time / PEAK_BYTES_PER_SECOND,
                time / (bytes / PEAK_BYTES_PER_SECOND),
                gate_up_time * 1e6
            );
        }
    }
    println!("w4a8-bench prefill (rows a expert; integer rate as 2 x MACs)");
    for (experts, count, tiles) in [1_usize, 8]
        .into_iter()
        .flat_map(|e| [16_usize, 32, 64, 256, 512, 1_024, 2_048].map(move |c| (e, c)))
        .flat_map(|(e, c)| [(e, c, 0_usize), (e, c, 1), (e, c, 4)])
    {
        {
            let steps = 2;
            let mut plan = Vec::new();
            for s in 0..steps {
                plan.extend(step(
                    experts,
                    count.min(pairs_cap / experts),
                    s * experts,
                    tiles,
                )?);
            }
            let time = best_w4a8(&mut runner, &plan, 3)? / steps as f64;
            let gate_up: Vec<W4a8Dispatch> = plan
                .iter()
                .filter(|d| {
                    matches!(
                        d.program,
                        W4a8Program::GateUp | W4a8Program::GateUpWmma | W4a8Program::GateUpWmma16
                    )
                })
                .copied()
                .collect();
            let gate_up_time = best_w4a8(&mut runner, &gate_up, 3)? / steps as f64;
            let ops = 2.0 * MACS_A_ROW * (experts * count) as f64;
            println!(
                "w4a8-bench prefill program={} experts={experts} rows={count} step_ms={:.3} us_per_expert={:.1} \
                 tops={:.2} gate_up_ms={:.3} gate_up_tops={:.2}",
                ["vector", "matrix16", "", "", "matrix64"][tiles],
                time * 1e3,
                time * 1e6 / experts as f64,
                ops / time / 1e12,
                gate_up_time * 1e3,
                2.0 * (2 * I * H * experts * count) as f64 / gate_up_time / 1e12
            );
        }
    }
    drop(runner);

    // the W4A4 product of the gate-and-up plane's shape, cold
    let mut dispatch_runner = DispatchRunner::open()?;
    let stored = (2 * I).next_multiple_of(128);
    let plane_bytes_w4a4 = stored * H / 256 * kernel_block_bytes(Kind::Mxfp4);
    let copies = 64;
    let planes = dispatch_runner.allocate_device((plane_bytes_w4a4 * copies) as u64)?;
    let plane = Plane {
        offset: 0,
        scales: 0,
        rows: stored,
        groups: (2 * I).div_ceil(32),
        columns: H,
        kind: Kind::Mxfp4,
        bytes: plane_bytes_w4a4,
        block_bytes: kernel_block_bytes(Kind::Mxfp4),
        group_shift: 5,
        tensor_scale: 1.0,
    };
    println!("w4a8-bench w4a4 (MXFP4 x half, the gate-and-up plane 1280 x 2560, cold)");
    for tokens in [1_usize, 16, 256, 2_048] {
        let activation = dispatch_runner.allocate_device((tokens.max(16) * H * 2) as u64)?;
        let output = dispatch_runner.allocate_device((tokens.max(16) * 2 * I * 4) as u64)?;
        let repeats = if tokens >= 256 { 8 } else { 64 };
        let plan: Vec<Dispatch> = (0..repeats)
            .map(|k| {
                matrix_product(Product {
                    plane,
                    weights: planes.va() + ((k % copies) * plane_bytes_w4a4) as u64,
                    scales: 0,
                    output: output.va(),
                    activation: activation.va(),
                    tokens,
                    residual: 0,
                    accumulate: false,
                    narrow_long: false,
                })
            })
            .collect::<io::Result<_>>()?;
        dispatch_runner.submit(&plan)?;
        let mut best = Duration::MAX;
        for _ in 0..5 {
            best = best.min(dispatch_runner.submit(&plan)?);
        }
        let time = best.as_secs_f64() / repeats as f64;
        let w4a8_bytes = plane_bytes(2 * I, H) as f64;
        println!(
            "w4a8-bench w4a4 gate_up_plane tokens={tokens} program={:?} us={:.2} weight_gb_s={:.0} \
             tops={:.2}",
            plan[0].program,
            time * 1e6,
            w4a8_bytes / time / 1e9,
            2.0 * (2 * I * H * tokens) as f64 / time / 1e12
        );
    }
    Ok(())
}
