// =============================================================================
// File: q8_t1_ahead_device_tests.rs
// Description: The one-token Q8_0 product with its next stage's loads in flight (`Q8GemmF16T1Ahead`) answers the
// plain one-token product's bits on every plane shape it may be chosen for, and (diagnostic) how long each takes.
// Example: cargo test -p tenta-backend-amd --release --lib q8_t1_ahead_device_tests -- --ignored --test-threads=1 --nocapture
// =============================================================================

//! **The ahead form is the plain form's bits** (`kernel-forge`'s `gemm_q8::write_flat_ahead`): the same matrix steps
//! over the same operands in the same order, only the loads issued earlier. Run on one card over the `Q8_0` plane
//! shapes of Qwen3.5 0.8B and Qwen4-35B-A3B's launched one-token products, with pseudo-random weights and rows, each
//! plane's two products write the same words. The timing it prints is diagnostic: a chain of dispatches of one plane
//! a submission, the median of several, never a gate figure.

use super::*;
use crate::kernels::gemm::half_bits;
use crate::kernels::qwen::DispatchRunner;
use crate::kernels::resident::{Q8_STEP_BYTES, kernel_block_bytes};
use crate::memory::MemoryBuffer;

/// A deterministic word, a function of the seed and the index only.
fn word(seed: u64, index: usize) -> u64 {
    let mut value = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(index as u64)
        .wrapping_mul(1_442_695_040_888_963_407);
    value ^= value >> 33;
    value
}

fn upload(runner: &DispatchRunner, bytes: &[u8]) -> MemoryBuffer {
    let mut buffer = runner
        .allocate_device(bytes.len().max(4) as u64)
        .expect("a buffer");
    buffer.write(0, bytes).expect("written");
    buffer
}

/// A `Q8_0` plane of `rows` rows (in groups of 32, as the load re-lays an interleaved plane) and `columns` columns.
fn plane(rows: usize, columns: usize) -> Plane {
    let block_bytes = kernel_block_bytes(Kind::Q8);
    let groups = rows / 32;
    Plane {
        offset: 0,
        scales: 0,
        rows,
        groups,
        columns,
        kind: Kind::Q8,
        bytes: groups * 32 * (columns / 256) * block_bytes,
        block_bytes,
        group_shift: 5,
        tensor_scale: 1.0,
    }
}

/// Pseudo-random weights in that layout: every scale a finite half, every code any byte.
fn weights(bytes: usize) -> Vec<u8> {
    let mut plane = vec![0_u8; bytes];
    for (step, chunk) in plane.chunks_mut(Q8_STEP_BYTES).enumerate() {
        let (scales, codes) = chunk.split_at_mut(16);
        for (at, scale) in scales.chunks_mut(2).enumerate() {
            let value = 0.001 + (word(0x61, step * 8 + at) % 1_000) as f32 * 0.000_02;
            scale.copy_from_slice(&half_bits(value).to_le_bytes());
        }
        for (at, code) in codes.iter_mut().enumerate() {
            *code = word(0x62, step * 256 + at) as u8;
        }
    }
    plane
}

/// **Every launched one-token `Q8_0` shape answers the same bits through either program** (and, diagnostic, the
/// microseconds a dispatch each takes).
///
/// `(rows, columns)`: every plane the launched one-token `Q8_0` product reads serving Qwen3.5 0.8B and Qwen4-35B-A3B, on
/// one card and as a tensor pair's shares, as the load lays them out (merged projections, padded and split rows; logged
/// from a served start on 2026-12-18).
///
/// **Mutation caught:** an ahead form whose prefetch spends a stage before its loads land, reads the next
/// super-block's scales into the current one's, or runs past the plane's last super-block.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_ahead_one_token_product_is_the_plain_ones_bits() {
    const SHAPES: [(usize, usize); 27] = [
        // Qwen3.5 0.8B on one card: the merged gate and up, the merged in-projections, the down, the output, the
        // queries, a key's, the tied head
        (7_168, 1_024),
        (8_448, 1_024),
        (1_024, 3_584),
        (1_024, 2_048),
        (4_096, 1_024),
        (512, 1_024),
        (248_320, 1_024),
        // ... on the tensor pair, a rank's shares
        (1_792, 1_024),
        (1_024, 1_792),
        (2_048, 1_024),
        (1_024, 1_024),
        (256, 1_024),
        (128, 1_024),
        (124_160, 1_024),
        // Qwen4-35B-A3B on one card
        (12_288, 2_048),
        (8_192, 2_048),
        (2_048, 2_048),
        (2_048, 4_096),
        (2_048, 512),
        (512, 2_048),
        (384, 8_192),
        (8_192, 256),
        (248_320, 2_048),
        // ... on the tensor pair, a rank's shares
        (4_096, 2_048),
        (256, 2_048),
        (2_048, 256),
        (124_160, 2_048),
    ];
    const CHAIN: usize = 64;
    const SUBMITS: usize = 9;
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    for (rows, columns) in SHAPES {
        let plane = plane(rows, columns);
        let weights = upload(&runner, &weights(plane.bytes));
        let row: Vec<u8> = (0..columns)
            .flat_map(|at| (((word(0x63, at) % 2_003) as f32 - 1_001.0) / 1_024.0).to_le_bytes())
            .collect();
        let row = upload(&runner, &row);
        let activation = upload(&runner, &vec![0_u8; columns * 4]);
        runner
            .submit(&[half(activation.va(), row.va(), columns, 1)])
            .expect("the row converted");
        let plain = gemm(&plane, 0, activation.va(), weights.va(), 1);
        // the selection takes the ahead form on the table's planes alone (both programs then run below, forced)
        let listed = crate::kernels::product::Q8_T1_AHEAD.contains(&(rows, columns));
        let chosen = if listed {
            Program::Q8GemmF16T1Ahead
        } else {
            Program::Q8GemmF16T1
        };
        assert_eq!(plain.program, chosen, "{rows} x {columns}");
        let mut outputs = Vec::new();
        let mut micros = Vec::new();
        for program in [Program::Q8GemmF16T1, Program::Q8GemmF16T1Ahead] {
            let output = upload(&runner, &vec![0xff; rows * 4]);
            let mut product = gemm(&plane, output.va(), activation.va(), weights.va(), 1);
            product.program = program;
            runner
                .submit(std::slice::from_ref(&product))
                .expect("the product runs");
            outputs.push(output.read_f32(0, rows).expect("read"));
            let chain = vec![product; CHAIN];
            let mut times: Vec<f64> = (0..SUBMITS)
                .map(|_| {
                    runner.submit(&chain).expect("the chain runs").as_secs_f64() * 1e6
                        / CHAIN as f64
                })
                .collect();
            times.sort_by(f64::total_cmp);
            micros.push(times[SUBMITS / 2]);
        }
        let differing = outputs[0]
            .iter()
            .zip(&outputs[1])
            .filter(|(plain, ahead)| plain.to_bits() != ahead.to_bits())
            .count();
        println!(
            "q8 t1 rows={rows} columns={columns} plain_us={:.2} ahead_us={:.2} ratio={:.3} differing={differing} (diagnostic)",
            micros[0],
            micros[1],
            micros[1] / micros[0]
        );
        assert!(
            outputs[0].iter().all(|value| value.is_finite()),
            "{rows} x {columns}: every row a number"
        );
        assert_eq!(differing, 0, "{rows} x {columns}: the ahead form's bits");
    }
}
