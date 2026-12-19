// =============================================================================
// File: q4k_step_device_tests.rs
// Description: VoxCPM2's Q4_K step products on the card (kernel-forge's q4k_step, ADR-0071 amendment of 2026-12-19): every tile answers a row's bits at every pass width and alone, and holds the shared definition (tenta_voxcpm2::q4k_step) on noise and on telling activations, over VoxCPM2's product shapes.
// Example: cargo test -p tenta-backend-amd --release --lib q4k_step -- --ignored --nocapture --test-threads=1
// =============================================================================

//! **What VoxCPM2's engine relies on over the `Q4_K` release**: a `Q4_K` step plane's product through
//! `product::q4k_step_product` (`Q4kStepGemmF16T16`, `T32` and the wide tile) over the lane-major half tile the engine
//! writes. The codes enter the matrix instruction as exact integers, each sub-block's partial is scaled by `d · sc` and
//! its activation sum biased by `−dmin · m` in single precision (the shared definition's factored form,
//! `tenta_voxcpm2::q4k_step`), and a workgroup's two slices of the steps are added in one order, so a row's answer is
//! the same sub-blocks in the same order whatever the pass's width: a seat's row alone answers what it answers inside
//! any round.

use super::product::{q4k_step_product, q4k_step_rows_per_group};
use super::program::{Dispatch, Program};
use super::qwen::{DispatchRunner, GEMM_Q4_BLOCK_BYTES, gemm_arguments};
use super::resident::{Kind, Plane};
use crate::memory::MemoryBuffer;
use tenta_voxcpm2::q4k_step;

/// The widest pass: a prompt of 704 positions rounded to its power of two (`voxcpm2::token_pad`).
const WAVE: usize = 1_024;

/// VoxCPM2's `Q4_K` products (rows padded to whole 128-row groups as the engine pads them): (name, rows, columns).
const SHAPES: [(&str, usize, usize); 7] = [
    ("lm qkv", 2_560, 2_048),
    ("lm output", 2_048, 2_048),
    ("lm down", 2_048, 6_144),
    ("dit gate and up", 8_192, 1_024),
    ("dit output", 1_024, 2_048),
    ("fsq out", 2_048, 512),
    ("stop head padded", 128, 2_048),
];

fn mix(seed: u64, index: usize) -> u64 {
    let mut value = seed
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add(index as u64)
        .wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value ^= value >> 31;
    value = value.wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 29)
}

/// A deterministic value in about `[-2, 2]`.
fn pseudo_random(seed: u64, index: usize) -> f32 {
    ((mix(seed, index) % 4_001) as f32 - 2_000.0) / 1_000.0
}

fn half(value: f32) -> u16 {
    tenta_quant::f32_to_fp16(value)
}

/// **Where token `t`'s column `c` sits in the lane-major tile** (kernel-forge's `vox::tile_offset`), in bytes.
fn tile_at(t: usize, c: usize, columns: usize) -> usize {
    let slot = [0, 2, 1, 3, 4, 6, 5, 7][c % 8];
    (t / 16) * columns * 32
        + (t % 16) * 16
        + (c / 128) * 4_096
        + ((c / 16) % 8) * 512
        + ((c / 8) % 2) * 256
        + slot * 2
}

/// The lane-major half tile of `tokens` rows of `columns` activations.
fn tile(activation: &[f32], tokens: usize, columns: usize) -> Vec<u8> {
    let mut bytes = vec![0_u8; tokens * columns * 2];
    for t in 0..tokens {
        for c in 0..columns {
            let at = tile_at(t, c, columns);
            bytes[at..at + 2].copy_from_slice(&half(activation[t * columns + c]).to_le_bytes());
        }
    }
    bytes
}

fn upload(runner: &DispatchRunner, bytes: &[u8]) -> MemoryBuffer {
    let mut buffer = runner
        .allocate_device(bytes.len().max(4) as u64)
        .expect("a buffer");
    buffer.write(0, bytes).expect("written");
    buffer
}

fn differing(got: &[f32], want: &[f32]) -> usize {
    got.iter()
        .zip(want)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count()
}

/// **Every tile answers a row's bits at every width and alone, and holds the shared definition**: VoxCPM2's seven
/// product shapes over the shared `q4k_step::sample_plane`, at 16, 32, 64, 128, 256 and 1,024 tokens through
/// `q4k_step_product`, each pass's rows the bits of the 1,024-token pass; the micro and narrow tiles forced over the
/// 1,024 tokens; each of the first eight tokens alone in a one-row pass's sixteen-row tile (other values past it), that
/// token's row of the widest pass; every sampled row and token within `Q4kRowProduct::bound` of `row_product`; and
/// three rows of each shape against their own `telling_activations` (one token a row in one sixteen-row pass), which a
/// tile reading a weight rounded to half misses by two orders; and sixteen one-hot `probe` tokens over every row, within
/// their bound and the same bits inside a 64-token pass. Each worst figure prints as its share of the row's own bound.
/// A seat's row is then the same bits alone and inside any round.
///
/// **Mutation caught.** A sub-block's minimum added without its activation sum, a scale read from the next sub-block,
/// the high nibbles taken for the low or a weight rounded to half moves the products past the bound; a tile that summed
/// a row's sub-blocks or its slices in another order moves bits against the widest pass.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn q4k_step_tiles_answer_one_bits() {
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    for (shape, (name, rows, columns)) in SHAPES.into_iter().enumerate() {
        let seed = 0x4b_0000 + shape as u64;
        let steps = columns / 256;
        let bytes = q4k_step::sample_plane(rows, steps, seed);
        let weights = upload(&runner, &bytes);
        let plane = Plane {
            offset: 0,
            scales: 0,
            rows,
            groups: rows / 32,
            columns,
            kind: Kind::Q4,
            bytes: bytes.len(),
            block_bytes: GEMM_Q4_BLOCK_BYTES,
            group_shift: 5,
            tensor_scale: 1.0,
        };
        let input: Vec<f32> = (0..WAVE * columns)
            .map(|index| pseudo_random(seed ^ 0x33, index))
            .collect();
        let wave_tile = upload(&runner, &tile(&input, WAVE, columns));
        let pass = |runner: &mut DispatchRunner, tile: &MemoryBuffer, tokens: usize| {
            let output = runner
                .allocate_device((tokens * rows * 4) as u64)
                .expect("a buffer");
            runner
                .submit(&[
                    q4k_step_product(plane, weights.va(), output.va(), tile.va(), tokens)
                        .expect("an admitted width"),
                ])
                .expect("the pass runs");
            output.read_f32(0, tokens * rows).expect("read")
        };
        let widest = pass(&mut runner, &wave_tile, WAVE);
        // the shared definition on noise
        let mut worst = 0.0_f64;
        let mut missed = 0_usize;
        for row in (0..rows).step_by(61) {
            for token in (0..WAVE).step_by(53) {
                let x = &input[token * columns..(token + 1) * columns];
                let want = q4k_step::row_product(&bytes, steps, row, x).expect("a row");
                let got = widest[token * rows + row];
                worst = worst.max(want.error(got) / want.bound());
                missed += usize::from(!want.holds(got));
            }
        }
        // the shared definition on three rows' telling activations, one token a row
        let told: Vec<usize> = vec![0, rows / 2 + 7, rows - 1];
        let mut telling = Vec::with_capacity(16 * columns);
        for &row in &told {
            telling.extend(q4k_step::telling_activations(&bytes, steps, row).expect("a row"));
        }
        telling.extend(
            (0..(16 - told.len()) * columns).map(|index| pseudo_random(seed ^ 0x55, index)),
        );
        let told_tile = upload(&runner, &tile(&telling, 16, columns));
        let told_pass = pass(&mut runner, &told_tile, 16);
        let mut worst_telling = 0.0_f64;
        for (token, &row) in told.iter().enumerate() {
            let x = &telling[token * columns..(token + 1) * columns];
            let want = q4k_step::row_product(&bytes, steps, row, x).expect("a row");
            let got = told_pass[token * rows + row];
            worst_telling = worst_telling.max(want.error(got) / want.bound());
            missed += usize::from(!want.holds(got));
        }
        // sixteen one-hot probe tokens, a column each, over every row: through the sixteen-token tile, and as the first
        // sixteen tokens of a 64-token pass (noise past them) the same bits
        let probed: Vec<usize> = (0..16).map(|i| (i * 389 + 5) % columns).collect();
        let mut probes = Vec::with_capacity(64 * columns);
        for &col in &probed {
            probes.extend(q4k_step::probe(steps, col).expect("a column"));
        }
        let probe_tile_16 = upload(&runner, &tile(&probes, 16, columns));
        let probe_pass = pass(&mut runner, &probe_tile_16, 16);
        probes.extend((0..48 * columns).map(|index| pseudo_random(seed ^ 0x99, index)));
        let probe_tile_64 = upload(&runner, &tile(&probes, 64, columns));
        let probe_wide = pass(&mut runner, &probe_tile_64, 64);
        let probes_differing = differing(&probe_wide[..16 * rows], &probe_pass);
        let mut worst_probe = 0.0_f64;
        for (token, &col) in probed.iter().enumerate() {
            let x = &probes[token * columns..(token + 1) * columns];
            for row in 0..rows {
                let want = q4k_step::row_product(&bytes, steps, row, x).expect("a row");
                let got = probe_pass[token * rows + row];
                if want.size > 0.0 {
                    worst_probe = worst_probe.max(want.error(got) / want.bound());
                }
                assert!(
                    want.holds(got),
                    "{name}: row {row} probed at {col}: {got} against {} ({:.2e} of {:.2e})",
                    want.value,
                    want.error(got),
                    want.bound()
                );
            }
        }
        let finite = widest.iter().all(|value| value.is_finite());
        let mut widths_differing = 0_usize;
        for tokens in [16_usize, 32, 64, 128, 256] {
            widths_differing += differing(&pass(&mut runner, &wave_tile, tokens), &widest);
        }
        // the micro and narrow tiles forced over the widest pass
        let mut tiles_differing = 0_usize;
        for (program, tokens_per_tile) in [
            (Program::Q4kStepGemmF16T16, 16_usize),
            (Program::Q4kStepGemmF16T32, 32),
        ] {
            let output = runner
                .allocate_device((WAVE * rows * 4) as u64)
                .expect("a buffer");
            let tiles = WAVE / tokens_per_tile;
            runner
                .submit(&[Dispatch {
                    program,
                    workgroups: (rows / q4k_step_rows_per_group(program) * tiles) as u32,
                    barrier: true,
                    arguments: gemm_arguments(
                        output.va(),
                        weights.va(),
                        wave_tile.va(),
                        rows,
                        columns,
                        tiles,
                        0,
                        false,
                        5,
                    ),
                }])
                .expect("the forced tile runs");
            tiles_differing += differing(&output.read_f32(0, WAVE * rows).expect("read"), &widest);
        }
        // each of the first eight tokens alone in a one-row pass, other values past it
        let mut alone_differing = 0_usize;
        for token in 0..8 {
            let mut sixteen = input[token * columns..(token + 1) * columns].to_vec();
            sixteen.extend((0..15 * columns).map(|index| pseudo_random(seed ^ 0x77, index)));
            let one = upload(&runner, &tile(&sixteen, 16, columns));
            let got = pass(&mut runner, &one, 16);
            alone_differing += differing(&got[..rows], &widest[token * rows..(token + 1) * rows]);
        }
        println!(
            "q4k_step shape=\"{name}\" rows={rows} columns={columns} finite={finite} noise_of_a_rows_bound={worst:.4} \
             telling_of_a_rows_bound={worst_telling:.4} probes_of_theirs={worst_probe:.4} widest_bound={:.3e} \
             missed={missed} widths_against_the_widest={widths_differing} tiles_against_the_widest={tiles_differing} \
             row_alone_against_the_widest={alone_differing} probes_wide_against_alone={probes_differing}",
            q4k_step::widest_bound(columns)
        );
        assert!(finite, "{name}");
        assert_eq!(
            missed, 0,
            "{name}: worst {worst:e}, telling {worst_telling:e}"
        );
        assert_eq!(widths_differing, 0, "{name}: a width");
        assert_eq!(tiles_differing, 0, "{name}: a forced tile");
        assert_eq!(alone_differing, 0, "{name}: a token alone");
        assert_eq!(
            probes_differing, 0,
            "{name}: the probes inside a wider pass"
        );
    }
}

/// **Each `Q4_K` tile timed against the `Q8_0` product the engine runs** (a diagnostic, never a gate): VoxCPM2's
/// layer planes, eight of each in one submission (a model's layers in turn, so a plane is read from memory, not the
/// cache), best of five, at 16 to 1,024 tokens. The `Q8_0` product is `matrix_product`'s choice under the engine's
/// `narrow_long`; each `Q4_K` tile is forced at every width it covers. Prints a product's microseconds.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock; a diagnostic"]
fn q4k_step_tiles_timed() {
    use super::product::{Product, matrix_product};
    const LAYERS: usize = 8;
    const TIMED: [(&str, usize, usize); 7] = [
        ("lm qkv", 2_560, 2_048),
        ("lm gate|up", 12_288, 2_048),
        ("lm down", 2_048, 6_144),
        ("dit qkv", 2_560, 1_024),
        ("dit gate|up", 8_192, 1_024),
        ("dit down", 1_024, 4_096),
        ("dit output", 1_024, 2_048),
    ];
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let timed = |runner: &mut DispatchRunner, plan: &[Dispatch]| {
        runner.submit(plan).expect("warm");
        let mut best = f64::MAX;
        for _ in 0..5 {
            let took = runner.submit(plan).expect("the dispatches run");
            best = best.min(took.as_secs_f64() / plan.len() as f64);
        }
        best * 1e6
    };
    for (name, rows, columns) in TIMED {
        let steps = columns / 256;
        let mut q8 = vec![0_u8; rows * steps * 272];
        for (index, step) in q8.chunks_mut(272).enumerate() {
            for scale in 0..8 {
                step[2 * scale..2 * scale + 2].copy_from_slice(&half(0.002).to_le_bytes());
            }
            for (at, byte) in step[16..].iter_mut().enumerate() {
                *byte = mix(0x88, index * 256 + at) as u8;
            }
        }
        let q4k = q4k_step::sample_plane(rows, steps, 0x4c);
        let plane = |kind: Kind, bytes: usize, block_bytes: usize| Plane {
            offset: 0,
            scales: 0,
            rows,
            groups: rows / 32,
            columns,
            kind,
            bytes,
            block_bytes,
            group_shift: 5,
            tensor_scale: 1.0,
        };
        let q8_plane = plane(Kind::Q8, q8.len(), 272);
        let q8_layers: Vec<MemoryBuffer> = (0..LAYERS).map(|_| upload(&runner, &q8)).collect();
        let q4k_layers: Vec<MemoryBuffer> = (0..LAYERS).map(|_| upload(&runner, &q4k)).collect();
        let input: Vec<f32> = (0..1_024 * columns)
            .map(|index| pseudo_random(0x4d, index))
            .collect();
        let activation = upload(&runner, &tile(&input, 1_024, columns));
        let output = runner
            .allocate_device((1_024 * rows * 4) as u64)
            .expect("a buffer");
        for tokens in [16_usize, 32, 64, 128, 256, 512, 1_024] {
            let q8_plan: Vec<Dispatch> = q8_layers
                .iter()
                .map(|weights| {
                    matrix_product(Product {
                        plane: q8_plane,
                        weights: weights.va(),
                        scales: 0,
                        output: output.va(),
                        activation: activation.va(),
                        tokens,
                        residual: 0,
                        accumulate: false,
                        narrow_long: true,
                    })
                    .expect("a product")
                })
                .collect();
            let q8_us = timed(&mut runner, &q8_plan);
            let mut line = format!("q4k_step_timed plane=\"{name}\" tokens={tokens} q8={q8_us:.1}");
            for (label, program, tokens_per_tile) in [
                ("t16", Program::Q4kStepGemmF16T16, 16_usize),
                ("t32", Program::Q4kStepGemmF16T32, 32),
                ("t64", Program::Q4kStepGemmF16, 64),
            ] {
                if tokens < tokens_per_tile {
                    continue;
                }
                let tiles = tokens / tokens_per_tile;
                let plan: Vec<Dispatch> = q4k_layers
                    .iter()
                    .map(|weights| Dispatch {
                        program,
                        workgroups: (rows / q4k_step_rows_per_group(program) * tiles) as u32,
                        barrier: true,
                        arguments: gemm_arguments(
                            output.va(),
                            weights.va(),
                            activation.va(),
                            rows,
                            columns,
                            tiles,
                            0,
                            false,
                            5,
                        ),
                    })
                    .collect();
                line += &format!(" {label}={:.1}", timed(&mut runner, &plan));
            }
            println!("{line} (diagnostic, us)");
        }
    }
}
