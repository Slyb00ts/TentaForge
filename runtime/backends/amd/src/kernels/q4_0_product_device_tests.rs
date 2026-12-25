// =============================================================================
// File: q4_0_product_device_tests.rs
// Description: The Q4_0, Q4_K and F16 products (the Q4_K and BF16 program bodies over the file's own blocks and rows) on the card: every tile the product table chooses answers each row's bits, a row alone equal to every wider pass, within the stated bound of an exact reference over Gemma 4 E2B's shapes; and its tied Q6_K head's rows the same bits at every count of rows read.
// Example: cargo test -p tenta-backend-amd --release --lib q4_0_product -- --ignored --nocapture --test-threads=1
// =============================================================================

//! **What Gemma 4's engine relies on** (ADR-0016 amendment of 2026-12-02, slice 5, the dense engine's
//! numerics): a `Q4_0` or `F16` plane's product through `product::matrix_product` (`Q40GemmF16T16`,
//! `F16GemmF16T16`, their `T32` and wide tiles; a single token is the sixteen-token tile's column)
//! over the lane-major half-precision tile `PrefillHalf` writes. The value of a `Q4_0` weight is
//! `f16(d · (q − 8))`, of an `F16` weight its own bits, and the activation `f16(a)`; their products
//! are exact in binary32 and the matrix unit sums them, so a row's answer is the same column of the
//! same matrix steps whatever the pass's width.

use super::gemm::half_bits;
use super::product::{Product, batch_width, matrix_product, q6_tile_column};
use super::program::{Dispatch, Program};
use super::qwen::{DispatchRunner, gemm_arguments, half_arguments, sliced_workgroups};
use super::resident::{Kind, Plane, kernel_block_bytes};
use crate::memory::MemoryBuffer;

/// The widest pass the test runs: Gemma 4's wave.
const WIDEST: usize = 128;

/// Gemma 4 E2B's `Q4_0` and `F16` products: (name, encoding, output rows, input columns).
const SHAPES: [(&str, Kind, usize, usize); 10] = [
    ("sliding query", Kind::Q40, 2_048, 1_536),
    ("key", Kind::Q40, 256, 1_536),
    ("full attention key", Kind::Q40, 512, 1_536),
    ("full attention output", Kind::Q40, 1_536, 4_096),
    ("gate", Kind::Q40, 6_144, 1_536),
    ("down", Kind::Q40, 1_536, 6_144),
    ("shared down", Kind::Q40, 1_536, 12_288),
    ("per-layer branch projection", Kind::Q40, 1_536, 256),
    ("per-layer model projection", Kind::F16, 8_960, 1_536),
    // the 12B's sliding query: fifteen 256-column steps, an odd count past one, so the one-row form's walk a step
    // ahead ends on the register set it started on
    ("12b sliding query", Kind::Q40, 4_096, 3_840),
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

fn upload(runner: &DispatchRunner, bytes: &[u8]) -> MemoryBuffer {
    let mut buffer = runner
        .allocate_device(bytes.len().max(4) as u64)
        .expect("a buffer");
    buffer.write(0, bytes).expect("written");
    buffer
}

fn floats(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// A row-major plane as the file stores it: a `Q4_0` block a small finite half scale of either sign
/// and sixteen mixed code bytes; an `F16` weight a finite half of either sign up to about 0.06.
fn plane_bytes(kind: Kind, rows: usize, columns: usize, seed: u64) -> Vec<u8> {
    if kind == Kind::F16 {
        return (0..rows * columns)
            .flat_map(|index| half_bits(pseudo_random(seed, index) * 0.03).to_le_bytes())
            .collect();
    }
    if kind == Kind::Bf16 {
        return (0..rows * columns)
            .flat_map(|index| {
                (((pseudo_random(seed, index) * 0.03).to_bits() >> 16) as u16).to_le_bytes()
            })
            .collect();
    }
    let blocks = rows * columns / 32;
    let mut bytes = vec![0_u8; blocks * 18];
    for (index, block) in bytes.chunks_mut(18).enumerate() {
        let magnitude = 0.0005 + (mix(seed, 2 * index) % 1_000) as f32 * 0.000_02;
        let d = if mix(seed, 2 * index + 1).is_multiple_of(2) {
            magnitude
        } else {
            -magnitude
        };
        block[0..2].copy_from_slice(&half_bits(d).to_le_bytes());
        for (at, byte) in block[2..].iter_mut().enumerate() {
            *byte = mix(seed ^ 0x51, index * 18 + at) as u8;
        }
    }
    bytes
}

/// The weight of `row`, `column` as the operand holds it: `f16(d · (q − 8))`, or the half itself.
fn weight(kind: Kind, bytes: &[u8], columns: usize, row: usize, column: usize) -> f64 {
    if kind == Kind::F16 {
        let at = 2 * (row * columns + column);
        return f64::from(tenta_quant::fp16_to_f32(u16::from_le_bytes([
            bytes[at],
            bytes[at + 1],
        ])));
    }
    let block = (row * columns + column) / 32;
    let at = block * 18;
    let d = tenta_quant::fp16_to_f32(u16::from_le_bytes([bytes[at], bytes[at + 1]]));
    let within = column % 32;
    let byte = bytes[at + 2 + within % 16];
    let code = if within < 16 { byte & 15 } else { byte >> 4 };
    f64::from(tenta_quant::fp16_to_f32(half_bits(
        d * (f32::from(code) - 8.0),
    )))
}

/// One product of `tokens` tokens over the tile, through the product table.
fn dispatch(
    plane: Plane,
    weights: &MemoryBuffer,
    tile: &MemoryBuffer,
    output: &MemoryBuffer,
    tokens: usize,
) -> Dispatch {
    matrix_product(Product {
        plane,
        weights: weights.va(),
        scales: 0,
        output: output.va(),
        activation: tile.va(),
        tokens,
        residual: 0,
        accumulate: false,
        narrow_long: false,
    })
    .expect("a whole tile")
}

/// A plane's tiles: (program, tokens a tile, rows a workgroup).
fn tiles_of(kind: Kind) -> Vec<(Program, usize, usize)> {
    use super::qwen::{
        GEMM_BF16_ROWS_PER_GROUP, GEMM_BF16_TOKENS_PER_TILE, GEMM_F16_WIDE_TOKENS_PER_TILE,
        GEMM_MICRO_TOKENS_PER_TILE, GEMM_NARROW_TOKENS_PER_TILE, GEMM_Q4_NARROW_ROWS_PER_GROUP,
        GEMM_Q4_ROWS_PER_GROUP, GEMM_Q4_TOKENS_PER_TILE, GEMM_Q40_WIDE_TOKENS_PER_TILE,
    };
    if kind == Kind::Q4 {
        return vec![
            (
                Program::Q4GemmF16T16,
                GEMM_MICRO_TOKENS_PER_TILE,
                GEMM_Q4_NARROW_ROWS_PER_GROUP,
            ),
            (
                Program::Q4GemmF16T32,
                GEMM_NARROW_TOKENS_PER_TILE,
                GEMM_Q4_NARROW_ROWS_PER_GROUP,
            ),
            (
                Program::Q4GemmF16,
                GEMM_Q4_TOKENS_PER_TILE,
                GEMM_Q4_ROWS_PER_GROUP,
            ),
        ];
    }
    if kind == Kind::F16 {
        return vec![
            (
                Program::F16GemmF16T16,
                GEMM_MICRO_TOKENS_PER_TILE,
                GEMM_BF16_ROWS_PER_GROUP,
            ),
            (
                Program::F16GemmF16T32,
                GEMM_NARROW_TOKENS_PER_TILE,
                GEMM_BF16_ROWS_PER_GROUP,
            ),
            (
                Program::F16GemmF16,
                GEMM_BF16_TOKENS_PER_TILE,
                GEMM_BF16_ROWS_PER_GROUP,
            ),
            (
                Program::F16GemmF16T128,
                GEMM_F16_WIDE_TOKENS_PER_TILE,
                GEMM_BF16_ROWS_PER_GROUP,
            ),
        ];
    }
    vec![
        (
            Program::Q40GemmF16T16,
            GEMM_MICRO_TOKENS_PER_TILE,
            GEMM_Q4_NARROW_ROWS_PER_GROUP,
        ),
        (
            Program::Q40GemmF16T32,
            GEMM_NARROW_TOKENS_PER_TILE,
            GEMM_Q4_NARROW_ROWS_PER_GROUP,
        ),
        (
            Program::Q40GemmF16,
            GEMM_Q4_TOKENS_PER_TILE,
            GEMM_Q4_ROWS_PER_GROUP,
        ),
        (
            Program::Q40GemmF16T128,
            GEMM_Q40_WIDE_TOKENS_PER_TILE,
            GEMM_Q4_ROWS_PER_GROUP,
        ),
    ]
}

/// **Every tile answers a row's bits, alone and in every wider pass, within 2^-16 of the sum of the
/// terms' magnitudes of the exact reference** (the weights and activations the operand holds, summed
/// in `f64`; what is left is the matrix unit's binary32 sums): Gemma 4 E2B's eight `Q4_0` shapes,
/// the 12B's sliding query (fifteen column steps) and E2B's `F16` one at one token and 16, 32, 64 and 128 through the product table, each pass's rows the
/// bits of a pass of the engine's wave (256 tokens). **And the four tiles answer one another's bits
/// at the wave's width**: `T16`, `T32`, the wide tile and its 128-token form (staged through local memory, 2026-12-16),
/// each forced over the 256 tokens, answer the table's pass — which is what lets the table choose a `Q4_0` plane's tile by its shape
/// (`product::Q40_WIDE_TILE_ROWS`).
///
/// **Mutation caught.** Block `j`'s scale read from the other half of its dword (an odd block's `d`
/// taken as an even one's) moves every product past the bound; an `F16` lane's dword pair permuted
/// into `(0, 1)` order instead of `(0, 2)` does too.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn every_q4_0_and_f16_tile_answers_a_rows_bits_alone_and_in_a_batch() {
    const BOUND: f64 = 1.0 / (1 << 16) as f64;
    const WAVE: usize = crate::kernels::gemma4::GEMMA4_WAVE_ROWS;
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    for (shape, (name, kind, rows, columns)) in SHAPES.into_iter().enumerate() {
        let seed = 0x40_0000 + shape as u64;
        let bytes = plane_bytes(kind, rows, columns, seed);
        let weights = upload(&runner, &bytes);
        let plane = Plane::row_major(0, rows, columns, kind, kernel_block_bytes(kind));
        let input: Vec<f32> = (0..WAVE * columns)
            .map(|index| pseudo_random(seed ^ 0x33, index))
            .collect();
        let source = upload(&runner, &floats(&input));
        let tile = runner
            .allocate_device((WAVE * columns * 2) as u64)
            .expect("a buffer");
        runner
            .submit(&[Dispatch {
                program: Program::PrefillHalf,
                barrier: true,
                workgroups: sliced_workgroups(columns, WAVE),
                arguments: half_arguments(tile.va(), source.va(), columns),
            }])
            .expect("the activation tile is written");
        let widest = runner
            .allocate_device((WAVE * rows * 4) as u64)
            .expect("a buffer");
        // sixteen passes in one submission, so the figure is the products' and not the submission's
        let passes = vec![dispatch(plane, &weights, &tile, &widest, WAVE); 16];
        let took = runner.submit(&passes).expect("the widest pass runs") / 16;
        let widest = widest.read_f32(0, WAVE * rows).expect("read");
        let mut worst = 0.0_f64;
        for token in (0..WAVE).step_by(7) {
            for row in (0..rows).step_by(13) {
                let (mut sum, mut magnitude) = (0.0_f64, 0.0_f64);
                for column in 0..columns {
                    let a = f64::from(tenta_quant::fp16_to_f32(half_bits(
                        input[token * columns + column],
                    )));
                    let term = a * weight(kind, &bytes, columns, row, column);
                    sum += term;
                    magnitude += term.abs();
                }
                let got = f64::from(widest[token * rows + row]);
                // `f64::max` keeps the number beside a NaN, so a row that is no number is asserted here
                assert!(got.is_finite(), "token {token} row {row} answered {got}");
                worst = worst.max((got - sum).abs() / magnitude);
            }
        }
        let mut differing = 0_usize;
        for tokens in [1_usize, 16, 32, 64, 128] {
            let output = runner
                .allocate_device((WAVE * rows * 4) as u64)
                .expect("a buffer");
            let pass = dispatch(plane, &weights, &tile, &output, tokens);
            runner.submit(&[pass]).expect("the pass runs");
            let got = output.read_f32(0, tokens * rows).expect("read");
            differing += got
                .iter()
                .zip(&widest)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
        }
        let mut tiles_differing = 0_usize;
        for (program, tokens_per_tile, rows_per_group) in tiles_of(kind) {
            let output = runner
                .allocate_device((WAVE * rows * 4) as u64)
                .expect("a buffer");
            let mut pass = dispatch(plane, &weights, &tile, &output, WAVE);
            let token_tiles = WAVE / tokens_per_tile;
            pass.program = program;
            pass.workgroups = (rows / rows_per_group * token_tiles) as u32;
            pass.arguments = gemm_arguments(
                output.va(),
                weights.va(),
                tile.va(),
                rows,
                columns,
                token_tiles,
                0,
                false,
                0,
            );
            runner.submit(&[pass]).expect("the pass runs");
            let got = output.read_f32(0, WAVE * rows).expect("read");
            tiles_differing += got
                .iter()
                .zip(&widest)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
        }
        println!(
            "q4_0_product shape=\"{name}\" kind={kind:?} rows={rows} columns={columns} worst_relative={worst:.3e} \
             alone_against_batch={differing} tiles_against_the_table={tiles_differing} widest_us={:.1}",
            took.as_secs_f64() * 1e6
        );
        assert!(worst <= BOUND, "{name}: worst {worst:e}");
        assert_eq!(differing, 0, "{name}");
        assert_eq!(tiles_differing, 0, "{name}: a forced tile");
    }
}

/// **A `Q4_0` plane in the interleaved layout answers the row-major plane's bits in every program**: the planes of
/// [`SHAPES`], laid out by `resident::interleaved` (rows in groups of 32 whose 256-value steps lie together) and read
/// at a group shift of five, against the same plane row-major: the one-row form, every pass width the table chooses
/// and every forced tile, bit for bit with the row-major widest pass. A row's contraction runs in the same order in
/// both layouts; only the addresses it reads move (Gemma 4's planes are laid out so at the load, b1 of the one-client
/// decode plan).
///
/// **Mutation caught:** a program whose row offset ignores the shift, or a load that interleaves by another group.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn an_interleaved_q4_0_plane_answers_the_row_major_planes_bits_in_every_program() {
    use super::resident::{INTERLEAVE, interleaved};
    const WAVE: usize = crate::kernels::gemma4::GEMMA4_WAVE_ROWS;
    const SHIFT: u32 = INTERLEAVE.trailing_zeros();
    let block = kernel_block_bytes(Kind::Q40);
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    for (shape, (name, kind, rows, columns)) in SHAPES.into_iter().enumerate() {
        if kind != Kind::Q40 {
            continue;
        }
        assert!(rows.is_multiple_of(INTERLEAVE), "{name}");
        let seed = 0x41_0000 + shape as u64;
        let bytes = plane_bytes(kind, rows, columns, seed);
        let steps = columns / 256;
        let mut laid = vec![0_u8; bytes.len()];
        for row in 0..rows {
            for step in 0..steps {
                let from = (row * steps + step) * block;
                let to = interleaved(row, step, steps, block);
                laid[to..to + block].copy_from_slice(&bytes[from..from + block]);
            }
        }
        let row_major = upload(&runner, &bytes);
        let grouped = upload(&runner, &laid);
        let plane = Plane::row_major(0, rows, columns, kind, block);
        let mut shifted = plane;
        shifted.group_shift = SHIFT;
        let input: Vec<f32> = (0..WAVE * columns)
            .map(|index| pseudo_random(seed ^ 0x33, index))
            .collect();
        let source = upload(&runner, &floats(&input));
        let tile = runner
            .allocate_device((WAVE * columns * 2) as u64)
            .expect("a buffer");
        runner
            .submit(&[Dispatch {
                program: Program::PrefillHalf,
                barrier: true,
                workgroups: sliced_workgroups(columns, WAVE),
                arguments: half_arguments(tile.va(), source.va(), columns),
            }])
            .expect("the activation tile is written");
        let widest = runner
            .allocate_device((WAVE * rows * 4) as u64)
            .expect("a buffer");
        runner
            .submit(&[dispatch(plane, &row_major, &tile, &widest, WAVE)])
            .expect("the row-major pass runs");
        let widest = widest.read_f32(0, WAVE * rows).expect("read");
        let mut differing = 0_usize;
        for tokens in [1_usize, 16, 32, 64, 128] {
            let output = runner
                .allocate_device((WAVE * rows * 4) as u64)
                .expect("a buffer");
            runner
                .submit(&[dispatch(shifted, &grouped, &tile, &output, tokens)])
                .expect("the interleaved pass runs");
            let got = output.read_f32(0, tokens * rows).expect("read");
            differing += got
                .iter()
                .zip(&widest)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
        }
        let mut tiles_differing = 0_usize;
        for (program, tokens_per_tile, rows_per_group) in tiles_of(kind) {
            let output = runner
                .allocate_device((WAVE * rows * 4) as u64)
                .expect("a buffer");
            let mut pass = dispatch(shifted, &grouped, &tile, &output, WAVE);
            let token_tiles = WAVE / tokens_per_tile;
            pass.program = program;
            pass.workgroups = (rows / rows_per_group * token_tiles) as u32;
            pass.arguments = gemm_arguments(
                output.va(),
                grouped.va(),
                tile.va(),
                rows,
                columns,
                token_tiles,
                0,
                false,
                SHIFT,
            );
            runner.submit(&[pass]).expect("the pass runs");
            let got = output.read_f32(0, WAVE * rows).expect("read");
            tiles_differing += got
                .iter()
                .zip(&widest)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
        }
        println!(
            "q4_0_interleaved shape=\"{name}\" rows={rows} columns={columns} against_row_major={differing} \
             tiles_against_row_major={tiles_differing}"
        );
        assert_eq!(differing, 0, "{name}");
        assert_eq!(tiles_differing, 0, "{name}: a forced tile");
    }
}

/// Qwen3.8 27B's `Q4_K` products: (name, output rows, input columns).
const Q4_K_SHAPES: [(&str, usize, usize); 5] = [
    ("gate and up", 17_408, 5_120),
    ("down", 5_120, 17_408),
    ("attention output", 5_120, 6_144),
    ("key", 1_024, 5_120),
    ("small", 1_024, 512),
];

/// A row-major `Q4_K` plane as the file stores it: each 256-value super-block a small positive half `d` and `dmin`,
/// twelve mixed bytes of six-bit scales and minimums and 128 mixed code bytes.
fn q4_k_plane_bytes(rows: usize, columns: usize, seed: u64) -> Vec<u8> {
    let blocks = rows * columns / 256;
    let mut bytes = vec![0_u8; blocks * 144];
    for (index, block) in bytes.chunks_mut(144).enumerate() {
        let d = 0.0002 + (mix(seed, 2 * index) % 1_000) as f32 * 0.000_002;
        let dmin = 0.0001 + (mix(seed, 2 * index + 1) % 1_000) as f32 * 0.000_002;
        block[0..2].copy_from_slice(&half_bits(d).to_le_bytes());
        block[2..4].copy_from_slice(&half_bits(dmin).to_le_bytes());
        for (at, byte) in block[4..].iter_mut().enumerate() {
            *byte = mix(seed ^ 0x4b, index * 144 + at) as u8;
        }
    }
    bytes
}

/// The weight of `row`, `column` of a `Q4_K` plane as the operand holds it: `f16(q · s + m)`, one rounding, with the
/// sub-block's `s = f16(d · sc)` and `m = f16(−dmin · mn)` (`get_scale_min_k4`'s fields).
fn q4_k_weight(bytes: &[u8], columns: usize, row: usize, column: usize) -> f64 {
    let at = (row * columns + column) / 256 * 144;
    let block = &bytes[at..at + 144];
    let d = tenta_quant::fp16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let dmin = tenta_quant::fp16_to_f32(u16::from_le_bytes([block[2], block[3]]));
    let q = &block[4..16];
    let within = column % 256;
    let sub = within / 32;
    let (sc, mn) = if sub < 4 {
        (q[sub] & 63, q[sub + 4] & 63)
    } else {
        (
            (q[sub + 4] & 15) | ((q[sub - 4] >> 6) << 4),
            (q[sub + 4] >> 4) | ((q[sub] >> 6) << 4),
        )
    };
    let s = f64::from(tenta_quant::fp16_to_f32(half_bits(d * f32::from(sc))));
    let m = f64::from(tenta_quant::fp16_to_f32(half_bits(-dmin * f32::from(mn))));
    let pair = within / 64;
    let byte = block[16 + 32 * pair + within % 32];
    let code = if within % 64 < 32 {
        byte & 15
    } else {
        byte >> 4
    };
    let exact = f64::from(code) * s + m;
    f64::from(tenta_quant::fp16_to_f32(half_bits(exact as f32)))
}

/// **Every `Q4_K` tile answers a row's bits, alone and in every wider pass, row-major and interleaved, within 2^-16 of
/// the sum of the terms' magnitudes of the exact reference** (2026-12-16): Qwen3.8 27B's `Q4_K` shapes through the
/// product table at 16, 32, 64, 128 and 256 tokens, and the three tiles (`T16`, `T32` and the wide tile) each forced over
/// the 256 tokens, every pass's rows the bits of the table's 256-token pass over the row-major plane; the same over the
/// plane laid out by `resident::interleaved` at a group shift of five. A row's contraction runs in the same order in
/// every tile and both layouts, so the table may choose a `Q4_K` plane's tile by its width.
///
/// **Mutation caught.** The upper sub-blocks' scale built from the minimum's nibble, or a sub-block's scale and minimum
/// swapped, moves every product past the bound; a tile that sums a chunk out of order moves its rows off the table's.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn every_q4_k_tile_answers_a_rows_bits_alone_in_a_batch_and_interleaved() {
    use super::resident::{INTERLEAVE, interleaved};
    const BOUND: f64 = 1.0 / (1 << 16) as f64;
    const WAVE: usize = 256;
    const SHIFT: u32 = INTERLEAVE.trailing_zeros();
    let block = kernel_block_bytes(Kind::Q4);
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    for (shape, (name, rows, columns)) in Q4_K_SHAPES.into_iter().enumerate() {
        let seed = 0x4b_0000 + shape as u64;
        let bytes = q4_k_plane_bytes(rows, columns, seed);
        let steps = columns / 256;
        let mut laid = vec![0_u8; bytes.len()];
        for row in 0..rows {
            for step in 0..steps {
                let from = (row * steps + step) * block;
                let to = interleaved(row, step, steps, block);
                laid[to..to + block].copy_from_slice(&bytes[from..from + block]);
            }
        }
        let row_major = upload(&runner, &bytes);
        let grouped = upload(&runner, &laid);
        let plane = Plane::row_major(0, rows, columns, Kind::Q4, block);
        let mut shifted = plane;
        shifted.group_shift = SHIFT;
        let input: Vec<f32> = (0..WAVE * columns)
            .map(|index| pseudo_random(seed ^ 0x33, index))
            .collect();
        let source = upload(&runner, &floats(&input));
        let tile = runner
            .allocate_device((WAVE * columns * 2) as u64)
            .expect("a buffer");
        runner
            .submit(&[Dispatch {
                program: Program::PrefillHalf,
                barrier: true,
                workgroups: sliced_workgroups(columns, WAVE),
                arguments: half_arguments(tile.va(), source.va(), columns),
            }])
            .expect("the activation tile is written");
        let flat = runner
            .allocate_device((columns * 2) as u64)
            .expect("a buffer");
        runner
            .submit(&[Dispatch {
                program: Program::HalfFlat,
                barrier: true,
                workgroups: columns.div_ceil(2_048) as u32,
                arguments: half_arguments(flat.va(), source.va(), columns),
            }])
            .expect("the flat half row is written");
        let widest = runner
            .allocate_device((WAVE * rows * 4) as u64)
            .expect("a buffer");
        let table = dispatch(plane, &row_major, &tile, &widest, WAVE);
        let chosen = table.program;
        let passes = vec![table; 16];
        let took = runner.submit(&passes).expect("the widest pass runs") / 16;
        let widest = widest.read_f32(0, WAVE * rows).expect("read");
        let mut worst = 0.0_f64;
        for token in (0..WAVE).step_by(11) {
            for row in (0..rows).step_by(97) {
                let (mut sum, mut magnitude) = (0.0_f64, 0.0_f64);
                for column in 0..columns {
                    let a = f64::from(tenta_quant::fp16_to_f32(half_bits(
                        input[token * columns + column],
                    )));
                    let term = a * q4_k_weight(&bytes, columns, row, column);
                    sum += term;
                    magnitude += term.abs();
                }
                let got = f64::from(widest[token * rows + row]);
                // `f64::max` keeps the number beside a NaN, so a row that is no number is asserted here
                assert!(got.is_finite(), "token {token} row {row} answered {got}");
                worst = worst.max((got - sum).abs() / magnitude);
            }
        }
        let (mut differing, mut tiles_differing) = (0_usize, 0_usize);
        for (weights, laid_plane, shift) in [(&row_major, plane, 0), (&grouped, shifted, SHIFT)] {
            // A lone row's pass is the production road on the interleaved layout every served `Q4_K` plane
            // is laid in (`Q4GemmF16T1`); a row-major plane's one-token form is the scalar product only
            // `gemv_probe` reaches, the one place `choose_program` lets the layouts disagree.
            let widths: &[usize] = if shift == 0 {
                &[16, 32, 64, 128, 256]
            } else {
                &[1, 16, 32, 64, 128, 256]
            };
            for &tokens in widths {
                let output = runner
                    .allocate_device((WAVE * rows * 4) as u64)
                    .expect("a buffer");
                // a lone row is read as the flat half row production converts it to (`lone_row_reads_flat`)
                let activation = if tokens == 1 { &flat } else { &tile };
                runner
                    .submit(&[dispatch(laid_plane, weights, activation, &output, tokens)])
                    .expect("the pass runs");
                let got = output.read_f32(0, tokens * rows).expect("read");
                differing += got
                    .iter()
                    .zip(&widest)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
            }
            for (program, tokens_per_tile, rows_per_group) in tiles_of(Kind::Q4) {
                let output = runner
                    .allocate_device((WAVE * rows * 4) as u64)
                    .expect("a buffer");
                let mut pass = dispatch(laid_plane, weights, &tile, &output, WAVE);
                let token_tiles = WAVE / tokens_per_tile;
                pass.program = program;
                pass.workgroups = (rows / rows_per_group * token_tiles) as u32;
                pass.arguments = gemm_arguments(
                    output.va(),
                    weights.va(),
                    tile.va(),
                    rows,
                    columns,
                    token_tiles,
                    0,
                    false,
                    shift,
                );
                runner.submit(&[pass]).expect("the pass runs");
                let got = output.read_f32(0, WAVE * rows).expect("read");
                tiles_differing += got
                    .iter()
                    .zip(&widest)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
            }
        }
        println!(
            "q4_k_product shape=\"{name}\" rows={rows} columns={columns} chosen={chosen:?} worst_relative={worst:.3e} \
             alone_against_batch={differing} tiles_against_the_table={tiles_differing} widest_us={:.1}",
            took.as_secs_f64() * 1e6
        );
        assert!(worst <= BOUND, "{name}: worst {worst:e}");
        assert_eq!(differing, 0, "{name}");
        assert_eq!(tiles_differing, 0, "{name}: a forced tile");
    }
}

/// **The `Q4_K` tiles priced over Qwen3.8 27B's prompt shapes** (a diagnostic, never a gate): each forced tile over a
/// 256-token pass, sixteen passes a submission, beside the same shapes' `F16` tiles (2026-12-16: the 64-token `Q4_K`
/// tile ran the gate and up plane at 368 us, about 124 TFLOPs, ahead of every `F16` tile; a 128-token tile staged
/// through local memory took 407 us, and 370 us with its unpack removed, so the unpack was not what bounds it).
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock; a diagnostic"]
fn the_q4_k_tiles_priced_over_qwen_prompt_shapes() {
    const WAVE: usize = 256;
    let block = kernel_block_bytes(Kind::Q4);
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    for (shape, (name, rows, columns), kind) in Q4_K_SHAPES
        .into_iter()
        .enumerate()
        .flat_map(|(shape, at)| [(shape, at, Kind::Q4), (shape, at, Kind::F16)])
    {
        // (the same shapes' `F16` tiles: the products' time with no unpack at all)
        let bytes = if kind == Kind::Q4 {
            q4_k_plane_bytes(rows, columns, 0x4c_0000 + shape as u64)
        } else {
            plane_bytes(kind, rows, columns, 0x4c_0000 + shape as u64)
        };
        let weights = upload(&runner, &bytes);
        let block = if kind == Kind::Q4 {
            block
        } else {
            kernel_block_bytes(kind)
        };
        let plane = Plane::row_major(0, rows, columns, kind, block);
        let tile = runner
            .allocate_device((WAVE * columns * 2) as u64)
            .expect("a buffer");
        let output = runner
            .allocate_device((WAVE * rows * 4) as u64)
            .expect("a buffer");
        let mut line =
            format!("q4_k_price shape=\"{name}\" kind={kind:?} rows={rows} columns={columns}");
        for (program, tokens_per_tile, rows_per_group) in tiles_of(kind) {
            let mut pass = dispatch(plane, &weights, &tile, &output, WAVE);
            let token_tiles = WAVE / tokens_per_tile;
            pass.program = program;
            pass.workgroups = (rows / rows_per_group * token_tiles) as u32;
            pass.arguments = gemm_arguments(
                output.va(),
                weights.va(),
                tile.va(),
                rows,
                columns,
                token_tiles,
                0,
                false,
                0,
            );
            let took = runner.submit(&vec![pass; 16]).expect("the passes run") / 16;
            line.push_str(&format!(" {program:?}={:.1}us", took.as_secs_f64() * 1e6));
        }
        println!("{line}");
    }
}

/// **The 128-token tiles against the 64-token ones by the card's fill** (a diagnostic, never a gate): `Q4_0` and `F16`
/// planes of Gemma 4's prompt products, one card's and a tensor pair rank's share, at 256 and 512 tokens, each tile
/// forced, sixteen passes a submission, with the workgroups the 128-token tile's grid gives. A sequence-sliced pair runs
/// 256-row passes, where the 128-token tile leaves a rank's narrower planes under one workgroup a compute unit.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock; a diagnostic"]
fn the_wide_tiles_priced_by_the_cards_fill() {
    use super::qwen::{
        GEMM_BF16_ROWS_PER_GROUP, GEMM_BF16_TOKENS_PER_TILE, GEMM_F16_WIDE_TOKENS_PER_TILE,
        GEMM_Q4_ROWS_PER_GROUP, GEMM_Q4_TOKENS_PER_TILE, GEMM_Q40_WIDE_TOKENS_PER_TILE,
    };
    const WIDEST: usize = 512;
    const SHAPES: [(&str, usize, usize); 14] = [
        ("12B gate", 15_360, 3_840),
        ("12B down", 3_840, 15_360),
        ("12B sliding qkv", 8_192, 3_840),
        ("12B output", 3_840, 4_096),
        ("12B rank gate", 7_680, 3_840),
        ("12B rank down", 3_840, 7_680),
        ("12B rank qkv", 4_096, 3_840),
        ("12B rank output", 3_840, 2_048),
        ("31B rank gate", 10_752, 5_376),
        ("31B rank down", 5_376, 10_752),
        ("E4B gate", 10_240, 2_560),
        ("E4B down", 2_560, 10_240),
        ("E2B gate", 6_144, 1_536),
        ("E2B down", 1_536, 6_144),
    ];
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    for (shape, (name, rows, columns)) in SHAPES.into_iter().enumerate() {
        for (kind, narrow, wide, (narrow_tokens, wide_tokens), rows_per_group) in [
            (
                Kind::Q40,
                Program::Q40GemmF16,
                Program::Q40GemmF16T128,
                (GEMM_Q4_TOKENS_PER_TILE, GEMM_Q40_WIDE_TOKENS_PER_TILE),
                GEMM_Q4_ROWS_PER_GROUP,
            ),
            (
                Kind::F16,
                Program::F16GemmF16,
                Program::F16GemmF16T128,
                (GEMM_BF16_TOKENS_PER_TILE, GEMM_F16_WIDE_TOKENS_PER_TILE),
                GEMM_BF16_ROWS_PER_GROUP,
            ),
        ] {
            let weights = upload(
                &runner,
                &plane_bytes(kind, rows, columns, 0x51_0000 + shape as u64),
            );
            let plane = Plane::row_major(0, rows, columns, kind, kernel_block_bytes(kind));
            let tile = runner
                .allocate_device((WIDEST * columns * 2) as u64)
                .expect("a buffer");
            let output = runner
                .allocate_device((WIDEST * rows * 4) as u64)
                .expect("a buffer");
            for tokens in [256_usize, 512] {
                let mut line = format!(
                    "wide_tile_fill shape=\"{name}\" kind={kind:?} rows={rows} columns={columns} tokens={tokens} wide_groups={}",
                    rows / rows_per_group * (tokens / wide_tokens)
                );
                for (program, tokens_per_tile) in [(narrow, narrow_tokens), (wide, wide_tokens)] {
                    let mut pass = dispatch(plane, &weights, &tile, &output, tokens);
                    let token_tiles = tokens / tokens_per_tile;
                    pass.program = program;
                    pass.workgroups = (rows / rows_per_group * token_tiles) as u32;
                    pass.arguments = gemm_arguments(
                        output.va(),
                        weights.va(),
                        tile.va(),
                        rows,
                        columns,
                        token_tiles,
                        0,
                        false,
                        0,
                    );
                    let took = runner.submit(&vec![pass; 16]).expect("the passes run") / 16;
                    line.push_str(&format!(" {program:?}={:.1}us", took.as_secs_f64() * 1e6));
                }
                println!("{line}");
            }
        }
    }
}

/// Gemma 4 E2B's tied head: a `Q6_K` plane of the vocabulary's rows over the hidden width.
const HEAD: (usize, usize) = (262_144, 1_536);

/// A row-major `Q6_K` plane as the file stores it: each 210-byte block mixed code and scale bytes and
/// a small finite half scale `d` of either sign in its last two bytes.
fn q6_k_plane_bytes(rows: usize, columns: usize, seed: u64) -> Vec<u8> {
    let blocks = rows * columns / 256;
    let mut bytes = vec![0_u8; blocks * 210];
    for (index, block) in bytes.chunks_mut(210).enumerate() {
        for (at, byte) in block[..208].iter_mut().enumerate() {
            *byte = mix(seed, index * 210 + at) as u8;
        }
        let magnitude = 0.0002 + (mix(seed ^ 0x77, index) % 1_000) as f32 * 0.000_002;
        let d = if mix(seed ^ 0x99, index).is_multiple_of(2) {
            magnitude
        } else {
            -magnitude
        };
        block[208..].copy_from_slice(&half_bits(d).to_le_bytes());
    }
    bytes
}

/// A row-major `Q5_K` plane as the file stores it: the `Q4_K` header, thirty-two mixed bytes of fifth bits and 128 mixed
/// code bytes a 256-value super-block, its `d` and `dmin` small positive halves.
fn q5_k_plane_bytes(rows: usize, columns: usize, seed: u64) -> Vec<u8> {
    let blocks = rows * columns / 256;
    let mut bytes = vec![0_u8; blocks * 176];
    for (index, block) in bytes.chunks_mut(176).enumerate() {
        for (at, byte) in block.iter_mut().enumerate() {
            *byte = mix(seed, index * 176 + at) as u8;
        }
        let d = 0.0001 + (mix(seed ^ 0x77, index) % 1_000) as f32 * 0.000_001;
        let dmin = 0.0001 + (mix(seed ^ 0x99, index) % 1_000) as f32 * 0.000_002;
        block[0..2].copy_from_slice(&half_bits(d).to_le_bytes());
        block[2..4].copy_from_slice(&half_bits(dmin).to_le_bytes());
    }
    bytes
}

/// **A step of 33 to 48 rows answers the wide products' bits and computes no row past the forty-eighth** (2026-12-25):
/// each encoding whose pass of 64 tokens is one tile of 64 (`Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`), over a feed-forward's two
/// shapes and a plane of one step, in the row-major and the interleaved layout, at 33, 40 and 48 rows through
/// [`narrow_to_live_rows`]: the swap takes place, the first 48 rows are bit for bit the 64-token tile's and rows 48 to 63
/// keep the value written there before. The line prints both tiles' time over sixteen passes a submission.
///
/// **Mutation caught:** a tile whose tokens' offset is cut for 64 and its accumulators for 48, or a swap that leaves the
/// wide program in place.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn a_step_of_33_to_48_rows_answers_the_wide_products_bits() {
    use super::product::narrow_to_live_rows;
    use super::resident::{INTERLEAVE, interleaved};
    const WIDTH: usize = 64;
    const KEPT: f32 = -1234.5;
    const SHAPES: [(usize, usize); 3] = [(17_408, 5_120), (5_120, 17_408), (1_024, 256)];
    type PlaneBytes = fn(usize, usize, u64) -> Vec<u8>;
    let kinds: [(Kind, PlaneBytes); 4] = [
        (Kind::Q40, |rows, columns, seed| {
            plane_bytes(Kind::Q40, rows, columns, seed)
        }),
        (Kind::Q4, q4_k_plane_bytes),
        (Kind::Q5, q5_k_plane_bytes),
        (Kind::Q6, q6_k_plane_bytes),
    ];
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    for (at, (kind, write)) in kinds.into_iter().enumerate() {
        let block = kernel_block_bytes(kind);
        for (shape, (rows, columns)) in SHAPES.into_iter().enumerate() {
            let seed = 0x48_0000 + (at * 16 + shape) as u64;
            let bytes = write(rows, columns, seed);
            let steps = bytes.len() / rows / block;
            let mut laid = vec![0_u8; bytes.len()];
            for row in 0..rows {
                for step in 0..steps {
                    let from = (row * steps + step) * block;
                    let to = interleaved(row, step, steps, block);
                    laid[to..to + block].copy_from_slice(&bytes[from..from + block]);
                }
            }
            let input: Vec<f32> = (0..WIDTH * columns)
                .map(|index| pseudo_random(seed ^ 0x33, index))
                .collect();
            let source = upload(&runner, &floats(&input));
            let tile = runner
                .allocate_device((WIDTH * columns * 2) as u64)
                .expect("a buffer");
            runner
                .submit(&[Dispatch {
                    program: Program::PrefillHalf,
                    barrier: true,
                    workgroups: sliced_workgroups(columns, WIDTH),
                    arguments: half_arguments(tile.va(), source.va(), columns),
                }])
                .expect("the activation tile is written");
            for (layout, bytes, shift) in [
                ("row-major", &bytes, 0),
                ("interleaved", &laid, INTERLEAVE.trailing_zeros()),
            ] {
                let weights = upload(&runner, bytes);
                let mut plane = Plane::row_major(0, rows, columns, kind, block);
                plane.group_shift = shift;
                let output = runner
                    .allocate_device((WIDTH * rows * 4) as u64)
                    .expect("a buffer");
                let wide = dispatch(plane, &weights, &tile, &output, WIDTH);
                let wide_program = wide.program;
                let wide_us = runner
                    .submit(&vec![wide.clone(); 16])
                    .expect("the wide tile runs")
                    / 16;
                let expected = output.read_f32(0, WIDTH * rows).expect("read");
                assert!(expected.iter().all(|value| value.is_finite()), "{kind:?}");
                for live in [33_usize, 40, 48] {
                    let kept = upload(&runner, &floats(&vec![KEPT; WIDTH * rows]));
                    let mut narrow = dispatch(plane, &weights, &tile, &kept, WIDTH);
                    narrow_to_live_rows(&mut narrow, live);
                    let program = narrow.program;
                    assert_ne!(program, wide_program, "{kind:?} at {live} rows");
                    let took = runner
                        .submit(&vec![narrow; 16])
                        .expect("the 48-token tile runs")
                        / 16;
                    let got = kept.read_f32(0, WIDTH * rows).expect("read");
                    let differing = got[..48 * rows]
                        .iter()
                        .zip(&expected)
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count();
                    let written = got[48 * rows..]
                        .iter()
                        .filter(|value| value.to_bits() != KEPT.to_bits())
                        .count();
                    println!(
                        "forty_eight kind={kind:?} rows={rows} columns={columns} layout={layout} live={live} \
                         program={program:?} differing={differing} written_past={written} wide_us={:.1} narrow_us={:.1}",
                        wide_us.as_secs_f64() * 1e6,
                        took.as_secs_f64() * 1e6
                    );
                    assert_eq!(differing, 0, "{kind:?} {layout} at {live} rows");
                    assert_eq!(written, 0, "{kind:?} {layout} at {live} rows");
                }
            }
        }
    }
}

/// **The head answers a row's bits whatever the number of rows read** (the review of lever 3, 2026-12-03):
/// the engine hands the head `batch_width` of the rows a wave reads, so one read row runs `Q6GemmF16T16`,
/// seventeen to thirty-two `Q6GemmF16T32` and thirty-three or more the wide tile, and a lone decode row runs
/// `q6_tile_column` (`Q6GemmF16T1c`, 2026-12-06). Over Gemma 4 E2B's 262,144×1,536 head, every row read at 1, 16,
/// 17, 32, 33 and 128 rows, and the one-row form's row, is the bits of that row read alone.
/// Were they to differ, the head would have to run one tile for every count.
///
/// **The head laid out interleaved answers the same bits** (b3 of the one-client decode plan, the engine's layout of its
/// tied head): every read count and the one-row form over the plane laid out by `resident::interleaved` and read at a
/// group shift of five, against the row-major rows read alone. A mutation that reads the plane at a shift of four fails.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_heads_rows_are_their_bits_alone_at_every_count_read() {
    let (rows, columns) = HEAD;
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let seed = 0x46_0000;
    let weights = upload(&runner, &q6_k_plane_bytes(rows, columns, seed));
    let plane = Plane::row_major(0, rows, columns, Kind::Q6, kernel_block_bytes(Kind::Q6));
    // a micro tile's rows past the last token, so a token read alone takes a whole tile
    let micro = batch_width(1);
    let mut input: Vec<f32> = (0..WIDEST * columns)
        .map(|index| pseudo_random(seed ^ 0x33, index))
        .collect();
    input.resize((WIDEST + micro) * columns, 0.0);
    let source = upload(&runner, &floats(&input));
    let write_tile =
        |runner: &mut DispatchRunner, tile: &MemoryBuffer, first: usize, width: usize| {
            runner
                .submit(&[Dispatch {
                    program: Program::PrefillHalf,
                    barrier: true,
                    workgroups: sliced_workgroups(columns, width),
                    arguments: half_arguments(
                        tile.va(),
                        source.va() + (first * columns * 4) as u64,
                        columns,
                    ),
                }])
                .expect("the activation tile is written");
        };
    let output = runner
        .allocate_device((WIDEST * rows * 4) as u64)
        .expect("a buffer");
    // each token read alone: its own tile, one row read
    let alone_tile = runner
        .allocate_device((micro * columns * 2) as u64)
        .expect("a buffer");
    let mut alone = Vec::with_capacity(WIDEST * rows);
    for token in 0..WIDEST {
        write_tile(&mut runner, &alone_tile, token, micro);
        let pass = dispatch(plane, &weights, &alone_tile, &output, batch_width(1));
        runner.submit(&[pass]).expect("the pass runs");
        alone.extend(output.read_f32(0, rows).expect("read"));
    }
    assert!(alone.iter().all(|value| value.is_finite()), "a finite head");
    let tile = runner
        .allocate_device((WIDEST * columns * 2) as u64)
        .expect("a buffer");
    write_tile(&mut runner, &tile, 0, WIDEST);
    for read in [1_usize, 16, 17, 32, 33, 128] {
        let pass = dispatch(plane, &weights, &tile, &output, batch_width(read));
        let program = pass.program;
        runner.submit(&[pass]).expect("the pass runs");
        let got = output.read_f32(0, read * rows).expect("read");
        let differing = got
            .iter()
            .zip(&alone)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        println!("gemma4_head read={read} program={program:?} differing={differing}");
        assert_eq!(differing, 0, "{read} rows read through {program:?}");
    }
    // a lone decode row's head: the tile's column zero through the one-row form, against the row read alone
    let column = q6_tile_column(plane, weights.va(), output.va(), tile.va())
        .expect("a row-major Q6_K plane of whole workgroups has its one-row form");
    let program = column.program;
    runner.submit(&[column]).expect("the pass runs");
    let got = output.read_f32(0, rows).expect("read");
    let differing = got
        .iter()
        .zip(&alone[..rows])
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    println!("gemma4_head read=1 program={program:?} differing={differing}");
    assert_eq!(differing, 0, "one row read through {program:?}");
    // **the head laid out interleaved** (b3 of the one-client decode plan): every read, and the one-row form, at the
    // plane's group shift answers the row-major rows read alone
    let block = kernel_block_bytes(Kind::Q6);
    let steps = columns / 256;
    let row_major = q6_k_plane_bytes(rows, columns, seed);
    let mut laid = vec![0_u8; row_major.len()];
    for row in 0..rows {
        for step in 0..steps {
            let from = (row * steps + step) * block;
            let to = super::resident::interleaved(row, step, steps, block);
            laid[to..to + block].copy_from_slice(&row_major[from..from + block]);
        }
    }
    let grouped = upload(&runner, &laid);
    let mut shifted = plane;
    shifted.group_shift = super::resident::INTERLEAVE.trailing_zeros();
    for read in [1_usize, 16, 17, 32, 33, 128] {
        let pass = dispatch(shifted, &grouped, &tile, &output, batch_width(read));
        let program = pass.program;
        runner.submit(&[pass]).expect("the pass runs");
        let got = output.read_f32(0, read * rows).expect("read");
        let differing = got
            .iter()
            .zip(&alone)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        println!("gemma4_head interleaved read={read} program={program:?} differing={differing}");
        assert_eq!(
            differing, 0,
            "{read} rows read interleaved through {program:?}"
        );
    }
    let column = q6_tile_column(shifted, grouped.va(), output.va(), tile.va())
        .expect("an interleaved Q6_K plane of whole workgroups has its one-row form");
    let program = column.program;
    runner.submit(&[column]).expect("the pass runs");
    let got = output.read_f32(0, rows).expect("read");
    let differing = got
        .iter()
        .zip(&alone[..rows])
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    println!("gemma4_head interleaved read=1 program={program:?} differing={differing}");
    assert_eq!(differing, 0, "one row read interleaved through {program:?}");
}

/// **The one-row `Q4_0` product's time over Gemma 4 12B's and 31B's decode shapes** (a diagnostic, never a gate): each
/// shape's single-row product through the product table over four planes of random blocks, sixteen passes in one
/// submission cycling the planes, so every pass reads its weights from memory rather than from the card's cache; the
/// figure is a pass's microseconds and the weights' gigabytes a second.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock; a diagnostic"]
fn the_one_row_q4_0_product_priced_over_gemma4_decode_shapes() {
    const PLANES: usize = 4;
    const PASSES: usize = 16;
    let shapes: [(&str, usize, usize, u32); 27] = [
        ("12b gate", 15_360, 3_840, 0),
        ("12b down", 3_840, 15_360, 0),
        ("12b query key value", 8_192, 3_840, 0),
        ("12b output", 3_840, 4_096, 0),
        ("31b gate", 21_504, 5_376, 0),
        ("31b down", 5_376, 21_504, 0),
        ("31b query key value", 16_384, 5_376, 0),
        ("31b output", 5_376, 8_192, 0),
        ("12b full query key", 8_704, 3_840, 0),
        ("12b full output", 3_840, 8_192, 0),
        ("31b full query key", 18_432, 5_376, 0),
        ("31b full output", 5_376, 16_384, 0),
        // the full output with one 144-byte group more a row: its 9,216-byte stride, a multiple of 1,024, is what
        // slows the full output; a stride of 9,360 reads at the other shapes' rate
        ("31b full output padded", 5_376, 16_640, 0),
        // every shape again in the interleaved layout Gemma 4's planes take at the load (a group shift of five): the
        // full output's stride no longer meets the 1,024-byte slow road, and no shape reads slower
        ("12b gate s5", 15_360, 3_840, 5),
        ("12b down s5", 3_840, 15_360, 5),
        ("12b query key value s5", 8_192, 3_840, 5),
        ("12b output s5", 3_840, 4_096, 5),
        ("31b gate s5", 21_504, 5_376, 5),
        ("31b down s5", 5_376, 21_504, 5),
        ("31b query key value s5", 16_384, 5_376, 5),
        ("31b output s5", 5_376, 8_192, 5),
        ("12b full query key s5", 8_704, 3_840, 5),
        ("12b full output s5", 3_840, 8_192, 5),
        ("31b full query key s5", 18_432, 5_376, 5),
        ("31b full output s5", 5_376, 16_384, 5),
        // Gemma 4 E2B's feed-forward gate (and up beside it), its fifteen narrow and twenty wide layers
        ("e2b gate s5", 6_144, 1_536, 5),
        ("e2b wide gate s5", 12_288, 1_536, 5),
    ];
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    for (shape, (name, rows, columns, shift)) in shapes.into_iter().enumerate() {
        let planes: Vec<MemoryBuffer> = (0..PLANES)
            .map(|plane| {
                upload(
                    &runner,
                    &plane_bytes(Kind::Q40, rows, columns, (shape * PLANES + plane) as u64),
                )
            })
            .collect();
        let input: Vec<f32> = (0..16 * columns)
            .map(|index| pseudo_random(0x77, index))
            .collect();
        let source = upload(&runner, &floats(&input));
        let tile = runner
            .allocate_device((16 * columns * 2) as u64)
            .expect("a buffer");
        runner
            .submit(&[Dispatch {
                program: Program::PrefillHalf,
                barrier: true,
                workgroups: sliced_workgroups(columns, 16),
                arguments: half_arguments(tile.va(), source.va(), columns),
            }])
            .expect("the activation tile is written");
        let output = runner
            .allocate_device((16 * rows * 4) as u64)
            .expect("a buffer");
        let mut plane =
            Plane::row_major(0, rows, columns, Kind::Q40, kernel_block_bytes(Kind::Q40));
        plane.group_shift = shift;
        let passes: Vec<Dispatch> = (0..PASSES)
            .map(|pass| dispatch(plane, &planes[pass % PLANES], &tile, &output, 1))
            .collect();
        let mut best = f64::MAX;
        for _ in 0..5 {
            let took = runner.submit(&passes).expect("the passes run");
            best = best.min(took.as_secs_f64() / PASSES as f64);
        }
        let bytes = (rows * columns / 32 * 18) as f64;
        println!(
            "q4_0_one_row shape=\"{name}\" rows={rows} columns={columns} us={:.1} gb_s={:.0}",
            best * 1e6,
            bytes / best / 1e9
        );
        // a feed-forward's gate and up run as two products beside each other under one barrier (`Gemma4Engine::
        // beside`): priced so, a product's time is half the pair's
        if name.contains("gate") {
            let mut beside = passes.clone();
            for (pass, dispatch) in beside.iter_mut().enumerate() {
                dispatch.barrier = pass % 2 == 0;
            }
            let mut best_beside = f64::MAX;
            for _ in 0..5 {
                let took = runner.submit(&beside).expect("the passes run");
                best_beside = best_beside.min(took.as_secs_f64() / PASSES as f64);
            }
            println!(
                "q4_0_one_row_beside shape=\"{name}\" us={:.1} gb_s={:.0}",
                best_beside * 1e6,
                bytes / best_beside / 1e9
            );
        }
    }
}

/// **Gemma 4's tied `Q6_K` head through the one-row form, priced row-major and in the interleaved layout** (a
/// diagnostic, b3 of the one-client decode plan): the 12B's and the 31B's heads, 262,144 rows over their hidden widths,
/// one row read and eight (an eight-client decode step's tile), best of five over sixteen passes. Bits are the other
/// tests'; this prints the time and the rate.
#[test]
#[ignore = "opens /dev/kfd: the R9700 (card 0), under the card's lock; a diagnostic"]
fn the_one_row_q6_k_head_priced_row_major_and_interleaved() {
    const PASSES: usize = 16;
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    for (name, rows, columns) in [
        ("12b head", 262_144_usize, 3_840_usize),
        ("31b head", 262_144, 5_376),
    ] {
        let weights = upload(&runner, &q6_k_plane_bytes(rows, columns, 0x47_0000));
        let input: Vec<f32> = (0..16 * columns)
            .map(|index| pseudo_random(0x78, index))
            .collect();
        let source = upload(&runner, &floats(&input));
        let tile = runner
            .allocate_device((16 * columns * 2) as u64)
            .expect("a buffer");
        runner
            .submit(&[Dispatch {
                program: Program::PrefillHalf,
                barrier: true,
                workgroups: sliced_workgroups(columns, 16),
                arguments: half_arguments(tile.va(), source.va(), columns),
            }])
            .expect("the activation tile is written");
        // sixteen rows of logits: the tile eight read rows run writes its whole width
        let output = runner
            .allocate_device((16 * rows * 4) as u64)
            .expect("a buffer");
        let plane = Plane::row_major(0, rows, columns, Kind::Q6, kernel_block_bytes(Kind::Q6));
        let column =
            q6_tile_column(plane, weights.va(), output.va(), tile.va()).expect("the one-row form");
        for shift in [0_u32, 5] {
            let mut pass = column.clone();
            pass.arguments = gemm_arguments(
                output.va(),
                weights.va(),
                tile.va(),
                rows,
                columns,
                1,
                0,
                false,
                shift,
            );
            let passes = vec![pass; PASSES];
            let mut best = f64::MAX;
            for _ in 0..5 {
                let took = runner.submit(&passes).expect("the passes run");
                best = best.min(took.as_secs_f64() / PASSES as f64);
            }
            let bytes = (rows * columns / 256 * 210) as f64;
            println!(
                "q6_k_head shape=\"{name}\" read=1 shift={shift} us={:.1} gb_s={:.0}",
                best * 1e6,
                bytes / best / 1e9
            );
            // eight rows read, as eight clients' decode step reads the head: the tile the engine hands that count
            let mut shifted = plane;
            shifted.group_shift = shift;
            let wide = dispatch(shifted, &weights, &tile, &output, batch_width(8));
            let program = wide.program;
            let passes = vec![wide; PASSES];
            let mut best = f64::MAX;
            for _ in 0..5 {
                let took = runner.submit(&passes).expect("the passes run");
                best = best.min(took.as_secs_f64() / PASSES as f64);
            }
            println!(
                "q6_k_head shape=\"{name}\" read=8 program={program:?} shift={shift} us={:.1} gb_s={:.0}",
                best * 1e6,
                bytes / best / 1e9
            );
        }
    }
}

/// `value` rounded to BF16, nearest even, as the exchange's `round` does (a NaN the quiet NaN).
fn bf16_of(value: f32) -> u16 {
    if value.is_nan() {
        return 0x7fc0;
    }
    let bits = value.to_bits();
    (bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}

/// **Every `Q4_0` product mirrors its real rows into a pair's peer** (the pair scaling series of 2026-12-12,
/// `schedule::tensor::mirror_partial`): the one-row column form, the sixteen- and thirty-two-token tiles and the wide
/// tile (Gemma 4 12B's 3,840-row output, 512- and 256-row planes), at real rows below the pass's width, under the
/// exact and the BF16 exchange: the product's own rows are the bits of the same pass unmirrored, the mirror holds
/// those rows (`f32`, or each rounded to BF16 two bytes a value) for the real tokens and the sentinel past them; and a
/// product that mirrors nothing writes zero mirror tokens (the argument arena is reused, so no stale slot's address
/// and count is ever read).
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn every_q4_0_product_mirrors_its_real_rows() {
    const SENTINEL: u8 = 0xa5;
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let columns = 1_024;
    let mut total = 0_usize;
    for (rows, tokens, real) in [
        (3_840_usize, 1_usize, 1_usize),
        (3_840, 16, 5),
        (512, 32, 29),
        (256, 16, 16),
        (3_840, 64, 64),
        (3_840, 256, 200),
        (3_840, 256, 256),
    ] {
        let bytes = plane_bytes(Kind::Q40, rows, columns, 0x4d_0000 + rows as u64);
        let weights = upload(&runner, &bytes);
        let plane = Plane::row_major(0, rows, columns, Kind::Q40, kernel_block_bytes(Kind::Q40));
        let width = tokens.max(16);
        let input: Vec<f32> = (0..width * columns)
            .map(|index| pseudo_random(0x77, index))
            .collect();
        let source = upload(&runner, &floats(&input));
        let tile = runner
            .allocate_device((width * columns * 2) as u64)
            .expect("a buffer");
        runner
            .submit(&[Dispatch {
                program: Program::PrefillHalf,
                barrier: true,
                workgroups: sliced_workgroups(columns, width),
                arguments: half_arguments(tile.va(), source.va(), columns),
            }])
            .expect("the activation tile is written");
        let count = width * rows;
        let plain = upload(&runner, &vec![SENTINEL; count * 4]);
        let unmirrored = dispatch(plane, &weights, &tile, &plain, tokens);
        assert!(
            unmirrored
                .arguments
                .iter()
                .any(|(at, value)| *at == super::qwen::GEMM_MXFP4_SPLIT_ARGUMENT && *value == 0),
            "a product that mirrors nothing writes zero mirror tokens"
        );
        runner
            .submit(std::slice::from_ref(&unmirrored))
            .expect("the pass runs");
        let mut want = vec![0_u8; count * 4];
        plain.read(0, &mut want).expect("read");
        for bf16 in [false, true] {
            let own = upload(&runner, &vec![SENTINEL; count * 4]);
            let mirror = upload(&runner, &vec![SENTINEL; count * 4]);
            let mut mirrored = [dispatch(plane, &weights, &tile, &own, tokens)];
            assert!(
                super::schedule::tensor::mirror_partial(
                    &mut mirrored,
                    own.va(),
                    mirror.va(),
                    real,
                    None,
                    bf16
                )
                .is_some(),
                "{:?} mirrors",
                mirrored[0].program
            );
            runner.submit(&mirrored).expect("the pass runs");
            let mut got = vec![0_u8; count * 4];
            own.read(0, &mut got).expect("read");
            let mut mirror_got = vec![0_u8; count * 4];
            mirror.read(0, &mut mirror_got).expect("read");
            let mut expected = vec![SENTINEL; count * 4];
            let kept = &want[..real * rows * 4];
            if bf16 {
                for (at, value) in kept.chunks(4).enumerate() {
                    let value = f32::from_le_bytes(value.try_into().expect("a word"));
                    expected[2 * at..2 * at + 2].copy_from_slice(&bf16_of(value).to_le_bytes());
                }
            } else {
                expected[..kept.len()].copy_from_slice(kept);
            }
            let own_differing = got.iter().zip(&want).filter(|(a, b)| a != b).count();
            let mirror_differing = mirror_got
                .iter()
                .zip(&expected)
                .filter(|(a, b)| a != b)
                .count();
            let value_bytes = if bf16 { 2 } else { 4 };
            let mut differing_tokens: Vec<usize> = mirror_got
                .iter()
                .zip(&expected)
                .enumerate()
                .filter(|(_, (a, b))| a != b)
                .map(|(at, _)| at / value_bytes / rows)
                .collect();
            differing_tokens.dedup();
            differing_tokens.truncate(12);
            println!(
                "q4_0_mirror program={:?} rows={rows} tokens={tokens} real={real} bf16={bf16} own_differing={own_differing} mirror_differing={mirror_differing} tokens={differing_tokens:?}",
                mirrored[0].program
            );
            total += own_differing + mirror_differing;
        }
    }
    assert_eq!(total, 0, "every byte of every output and every mirror");
}

/// **Qwen4-35B-A3B's two index projections of one decode row** (a diagnostic, never a gate): the indexer's query
/// (4 heads of 128 over the hidden 2,048) and key (128 over 2,048) planes in the release's bf16, each one row through
/// the product table, sixteen passes over four planes in one submission, best of five; the engine runs the two beside
/// each other, so the pair is priced so too.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock; a diagnostic"]
fn the_qwen4_index_projections_priced_one_row() {
    const PLANES: usize = 4;
    const PASSES: usize = 16;
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let columns = 2_048;
    let input: Vec<f32> = (0..16 * columns)
        .map(|index| pseudo_random(0x79, index))
        .collect();
    let source = upload(&runner, &floats(&input));
    let tile = runner
        .allocate_device((16 * columns * 2) as u64)
        .expect("a buffer");
    runner
        .submit(&[Dispatch {
            program: Program::PrefillHalf,
            barrier: true,
            workgroups: sliced_workgroups(columns, 16),
            arguments: half_arguments(tile.va(), source.va(), columns),
        }])
        .expect("the activation tile is written");
    let mut pair = Vec::new();
    // the planes and outputs the pair's dispatches name, alive until it has run
    let mut held = Vec::new();
    for (shape, (name, rows)) in [("index query", 512_usize), ("index key", 128)]
        .into_iter()
        .enumerate()
    {
        let planes: Vec<MemoryBuffer> = (0..PLANES)
            .map(|plane| {
                upload(
                    &runner,
                    &plane_bytes(
                        Kind::Bf16,
                        rows,
                        columns,
                        (0x51 + shape * PLANES + plane) as u64,
                    ),
                )
            })
            .collect();
        let output = runner
            .allocate_device((16 * rows * 4) as u64)
            .expect("a buffer");
        let plane = Plane::row_major(0, rows, columns, Kind::Bf16, kernel_block_bytes(Kind::Bf16));
        let passes: Vec<Dispatch> = (0..PASSES)
            .map(|pass| dispatch(plane, &planes[pass % PLANES], &tile, &output, 1))
            .collect();
        let mut best = f64::MAX;
        for _ in 0..5 {
            let took = runner.submit(&passes).expect("the passes run");
            best = best.min(took.as_secs_f64() / PASSES as f64);
        }
        println!(
            "qwen4_index_projection shape=\"{name}\" rows={rows} columns={columns} program={:?} us={:.2}",
            passes[0].program,
            best * 1e6
        );
        pair.push(passes);
        held.push((planes, output));
    }
    let beside: Vec<Dispatch> = (0..PASSES)
        .flat_map(|pass| {
            let mut query = pair[0][pass].clone();
            let mut key = pair[1][pass].clone();
            query.barrier = true;
            key.barrier = false;
            [query, key]
        })
        .collect();
    let mut best = f64::MAX;
    for _ in 0..5 {
        let took = runner.submit(&beside).expect("the passes run");
        best = best.min(took.as_secs_f64() / PASSES as f64);
    }
    println!("qwen4_index_projection_pair us={:.2}", best * 1e6);
    drop(held);
}

/// Google's Gemma 4 12B `BF16` release's products: (name, output rows, input columns).
const BF16_SHAPES: [(&str, usize, usize); 4] = [
    ("12b sliding query, key and value", 8_192, 3_840),
    ("12b output", 3_840, 4_096),
    ("12b gate", 15_360, 3_840),
    ("12b down", 3_840, 15_360),
];

/// **A narrowed `BF16` plane answers the `BF16` products' bits** (the prompt lever of 2026-12-16): the 12B's four plane
/// shapes in the resident layout, their values to about 2 with a single-precision denormal, a value under half
/// precision's normal range at `2^8` and values whose significand half precision cannot hold at `2^8` among them (half
/// denormals of `2^-24` to `2^-21` with bits below `2^-24`, both ties and past them, both signs), read by the `BF16`
/// products under `GEMMA4_BF16_WIDEN`, and their half copy (each value as [`bf16_narrowed_half`] at `2^8`, in the `F16`
/// products' row-major step, the steps where the resident layout keeps them) read by the `F16` products at the same
/// scale: every row of every width the table chooses (a single row, 16, 32, 64, the 128-token tile at 128, the wave's
/// 256 and a wide wave's 512) the same bits.
///
/// **Mutation caught.** The `F16` products without the scale word answer every row `2^8` times larger; a copy narrowed
/// to nearest instead of toward zero moves the rows of the values that need rounding.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn a_narrowed_bf16_plane_answers_the_bf16_products_bits() {
    use super::gemma4::{GEMMA4_BF16_WIDEN, bf16_narrowed_half};
    use super::product::BF16_SCALE_ARGUMENT;
    use tenta_execution_artifact::{BF16_STEP_BYTES, INTERLEAVE_ROWS, bf16_resident_offset};
    const WAVE: usize = crate::kernels::gemma4::GEMMA4_WAVE_ROWS;
    const WIDE: usize = crate::kernels::gemma4::GEMMA4_WIDE_WAVE_ROWS;
    let scale = f32::from_bits(GEMMA4_BF16_WIDEN);
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    for (shape, (name, rows, columns)) in BF16_SHAPES.into_iter().enumerate() {
        let seed = 0x43_0000 + shape as u64;
        let value = |row: usize, column: usize| -> u16 {
            let index = row * columns + column;
            if index.is_multiple_of(5_003) {
                // a single-precision denormal
                return 0x0011;
            }
            if index.is_multiple_of(4_001) {
                // 2^-30: under half precision's normal range at 2^8
                return 0x3080;
            }
            if index.is_multiple_of(97) {
                // a half denormal at 2^8 whose bits pass 2^-24, toward zero and to nearest apart: 2^-22 times 1.875
                // (a tie), 1.9921875 (past it) and 1.3125 (under it), 2^-24 times 1.6015625, either sign
                const ROUNDED: [u16; 4] = [0x30f0, 0x30ff, 0x30a8, 0x2fcd];
                let sign = if (index / 97).is_multiple_of(2) {
                    0
                } else {
                    0x8000
                };
                return sign | ROUNDED[(index / 194) % 4];
            }
            let magnitude = if index.is_multiple_of(4_099) {
                1.0
            } else {
                0.01
            };
            ((pseudo_random(seed, index) * magnitude).to_bits() >> 16) as u16
        };
        let steps = columns / 256;
        let mut wide = vec![0_u8; rows * steps * BF16_STEP_BYTES];
        let mut narrow = vec![0_u8; rows * steps * BF16_STEP_BYTES];
        for row in 0..rows {
            let (group, within) = (row / INTERLEAVE_ROWS, row % INTERLEAVE_ROWS);
            for step in 0..steps {
                let base = (group * steps * INTERLEAVE_ROWS + step * INTERLEAVE_ROWS + within)
                    * BF16_STEP_BYTES;
                for element in 0..256 {
                    let bits = value(row, step * 256 + element);
                    let at = base + bf16_resident_offset(element);
                    wide[at..at + 2].copy_from_slice(&bits.to_le_bytes());
                    let at = base + 2 * element;
                    narrow[at..at + 2]
                        .copy_from_slice(&bf16_narrowed_half(bits, scale).to_le_bytes());
                }
            }
        }
        let (wide, narrow) = (upload(&runner, &wide), upload(&runner, &narrow));
        let mut bf16 =
            Plane::row_major(0, rows, columns, Kind::Bf16, kernel_block_bytes(Kind::Bf16));
        bf16.group_shift = INTERLEAVE_ROWS.trailing_zeros();
        let mut f16 = Plane::row_major(0, rows, columns, Kind::F16, kernel_block_bytes(Kind::F16));
        f16.group_shift = INTERLEAVE_ROWS.trailing_zeros();
        let input: Vec<f32> = (0..WIDE * columns)
            .map(|index| pseudo_random(seed ^ 0x33, index))
            .collect();
        let source = upload(&runner, &floats(&input));
        let tile = runner
            .allocate_device((WIDE * columns * 2) as u64)
            .expect("a buffer");
        runner
            .submit(&[Dispatch {
                program: Program::PrefillHalf,
                barrier: true,
                workgroups: sliced_workgroups(columns, WIDE),
                arguments: half_arguments(tile.va(), source.va(), columns),
            }])
            .expect("the activation tile is written");
        let mut differing = 0_usize;
        for tokens in [1_usize, 16, 32, 64, 128, WAVE, WIDE] {
            let mut outputs = Vec::new();
            for (plane, weights) in [(bf16, &wide), (f16, &narrow)] {
                let output = runner
                    .allocate_device((WIDE * rows * 4) as u64)
                    .expect("a buffer");
                // (a single row is the sixteen-token tile's column, as the engine asks it: the `BF16` single-token
                // form reads a decode step's flat tile, which Gemma's engine never runs)
                let asked = if plane.kind == Kind::Bf16 {
                    batch_width(tokens)
                } else {
                    tokens
                };
                let mut pass = dispatch(plane, weights, &tile, &output, asked);
                pass.arguments
                    .push((BF16_SCALE_ARGUMENT, u64::from(GEMMA4_BF16_WIDEN)));
                runner.submit(&[pass]).expect("the pass runs");
                outputs.push(output.read_f32(0, tokens * rows).expect("read"));
            }
            let moved = outputs[0]
                .iter()
                .zip(&outputs[1])
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            println!("bf16_narrowed shape=\"{name}\" tokens={tokens} against_bf16={moved}");
            differing += moved;
        }
        assert_eq!(differing, 0, "{name}");
    }
}

/// **Every `BF16` tile answers a row's bits under Gemma 4's widening, alone and in every wider pass, within 2^-16 of
/// the exact reference** (2026-12-15, a release's `BF16` layers): the 12B's planes in the resident layout
/// (`relay_bf16_step`, rows in groups of 32), their values up to about 4 in magnitude (the release's reach 4.125), read
/// under `GEMMA4_BF16_WIDEN` (`2^8`) at 16, 32, 64 and 128 through the product table (a single row is the sixteen-token
/// tile's column: the single-token form reads the flat tile of a decode step, not Gemma's lane-major one), each pass's rows the bits of the wave's pass (256 tokens), and the three tiles forced over the wave answering
/// the table's. The reference sums the release's own weights (exact under `2^8`) against the half activations in `f64`.
///
/// **Mutation caught.** No scale word (the heads' `2^16`) narrows every weight past one to 0.9995 and moves the products
/// past the bound.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn every_bf16_tile_answers_a_rows_bits_under_gemma4s_widening() {
    use super::product::BF16_SCALE_ARGUMENT;
    use super::qwen::{
        GEMM_BF16_ROWS_PER_GROUP, GEMM_BF16_TOKENS_PER_TILE, GEMM_MICRO_TOKENS_PER_TILE,
        GEMM_NARROW_TOKENS_PER_TILE,
    };
    use tenta_execution_artifact::{BF16_STEP_BYTES, INTERLEAVE_ROWS, bf16_resident_offset};
    const BOUND: f64 = 1.0 / (1 << 16) as f64;
    const WAVE: usize = crate::kernels::gemma4::GEMMA4_WAVE_ROWS;
    let widen = u64::from(crate::kernels::gemma4::GEMMA4_BF16_WIDEN);
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    for (shape, (name, rows, columns)) in BF16_SHAPES.into_iter().enumerate() {
        let seed = 0x42_0000 + shape as u64;
        // the release's values: about 2 · 10^-2, every 4,099th about 2 (a value past one in every plane)
        let value = |row: usize, column: usize| -> u16 {
            let index = row * columns + column;
            let scale = if index.is_multiple_of(4_099) {
                1.0
            } else {
                0.01
            };
            ((pseudo_random(seed, index) * scale).to_bits() >> 16) as u16
        };
        let steps = columns / 256;
        let mut bytes = vec![0_u8; rows * steps * BF16_STEP_BYTES];
        for row in 0..rows {
            let (group, within) = (row / INTERLEAVE_ROWS, row % INTERLEAVE_ROWS);
            for step in 0..steps {
                let base = (group * steps * INTERLEAVE_ROWS + step * INTERLEAVE_ROWS + within)
                    * BF16_STEP_BYTES;
                for element in 0..256 {
                    let at = base + bf16_resident_offset(element);
                    bytes[at..at + 2]
                        .copy_from_slice(&value(row, step * 256 + element).to_le_bytes());
                }
            }
        }
        let weights = upload(&runner, &bytes);
        let mut plane =
            Plane::row_major(0, rows, columns, Kind::Bf16, kernel_block_bytes(Kind::Bf16));
        plane.group_shift = INTERLEAVE_ROWS.trailing_zeros();
        let input: Vec<f32> = (0..WAVE * columns)
            .map(|index| pseudo_random(seed ^ 0x33, index))
            .collect();
        let source = upload(&runner, &floats(&input));
        let tile = runner
            .allocate_device((WAVE * columns * 2) as u64)
            .expect("a buffer");
        runner
            .submit(&[Dispatch {
                program: Program::PrefillHalf,
                barrier: true,
                workgroups: sliced_workgroups(columns, WAVE),
                arguments: half_arguments(tile.va(), source.va(), columns),
            }])
            .expect("the activation tile is written");
        let widened = |mut pass: Dispatch| {
            pass.arguments.push((BF16_SCALE_ARGUMENT, widen));
            pass
        };
        let widest = runner
            .allocate_device((WAVE * rows * 4) as u64)
            .expect("a buffer");
        runner
            .submit(&[widened(dispatch(plane, &weights, &tile, &widest, WAVE))])
            .expect("the widest pass runs");
        let widest = widest.read_f32(0, WAVE * rows).expect("read");
        let mut worst = 0.0_f64;
        for token in (0..WAVE).step_by(11) {
            for row in (0..rows).step_by(17) {
                let (mut sum, mut magnitude) = (0.0_f64, 0.0_f64);
                for column in 0..columns {
                    let a = f64::from(tenta_quant::fp16_to_f32(half_bits(
                        input[token * columns + column],
                    )));
                    let w = f64::from(f32::from_bits(u32::from(value(row, column)) << 16));
                    sum += a * w;
                    magnitude += (a * w).abs();
                }
                let got = f64::from(widest[token * rows + row]);
                // `f64::max` keeps the number beside a NaN, so a row that is no number is asserted here
                assert!(got.is_finite(), "token {token} row {row} answered {got}");
                worst = worst.max((got - sum).abs() / magnitude);
            }
        }
        let mut differing = 0_usize;
        for tokens in [16_usize, 32, 64, 128] {
            let output = runner
                .allocate_device((WAVE * rows * 4) as u64)
                .expect("a buffer");
            let pass = widened(dispatch(plane, &weights, &tile, &output, tokens));
            runner.submit(&[pass]).expect("the pass runs");
            let got = output.read_f32(0, tokens * rows).expect("read");
            let moved = got
                .iter()
                .zip(&widest)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            println!("bf16_product shape=\"{name}\" tokens={tokens} alone_against_wave={moved}");
            differing += moved;
        }
        let mut tiles_differing = 0_usize;
        for (program, tokens_per_tile) in [
            (Program::Bf16GemmF16T16, GEMM_MICRO_TOKENS_PER_TILE),
            (Program::Bf16GemmF16T32, GEMM_NARROW_TOKENS_PER_TILE),
            (Program::Bf16GemmF16, GEMM_BF16_TOKENS_PER_TILE),
        ] {
            let output = runner
                .allocate_device((WAVE * rows * 4) as u64)
                .expect("a buffer");
            let mut pass = dispatch(plane, &weights, &tile, &output, WAVE);
            let token_tiles = WAVE / tokens_per_tile;
            pass.program = program;
            pass.workgroups = (rows / GEMM_BF16_ROWS_PER_GROUP * token_tiles) as u32;
            pass.arguments = gemm_arguments(
                output.va(),
                weights.va(),
                tile.va(),
                rows,
                columns,
                token_tiles,
                0,
                false,
                plane.group_shift,
            );
            runner.submit(&[widened(pass)]).expect("the pass runs");
            let got = output.read_f32(0, WAVE * rows).expect("read");
            let moved = got
                .iter()
                .zip(&widest)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            println!("bf16_product shape=\"{name}\" program={program:?} against_wave={moved}");
            tiles_differing += moved;
        }
        println!(
            "bf16_product shape=\"{name}\" rows={rows} columns={columns} worst_relative={worst:.3e} \
             alone_against_batch={differing} tiles_against_the_table={tiles_differing}"
        );
        assert!(worst <= BOUND, "{name}: worst {worst:e}");
        assert_eq!(differing, 0, "{name}");
        assert_eq!(tiles_differing, 0, "{name}: a forced tile");
    }
}
