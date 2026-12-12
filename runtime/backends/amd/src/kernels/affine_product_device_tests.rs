// =============================================================================
// File: affine_product_device_tests.rs
// Description: The MLX affine products Gemma 4's engine runs over an MLX release (the dense engine's mlx-affine programs over the affine resident layout) on the card: every tile the product table chooses answers each row's bits, a row alone equal to every wider pass, the four tiles one another's bits, within a stated bound of an exact reference over Gemma 4 31B's shapes at 4 and 8 bits.
// Example: cargo test -p tenta-backend-amd --release --lib affine_product -- --ignored --nocapture --test-threads=1
// =============================================================================

//! **What Gemma 4's engine relies on over an MLX release** (the release door's ADR-0016 amendment of 2026-12-07, its note of 2026-12-11): an affine plane's
//! product through `product::matrix_product` (`MlxAffineQ{4,8}GemmF16T16`, `T32` and the wide tile) over the
//! lane-major half-precision tile `PrefillHalf` writes. The codes enter the matrix instruction as exact integers and
//! each group's partial is scaled and its activation sum biased in single precision, so a weight is the release's
//! `s · q + b` and a row's answer is the same column of the same matrix steps whatever the pass's width: the engine
//! runs a one-row pass as the sixteen-token tile's token zero and any wider one by the table's tile, and this test is
//! what lets it. The products' single-token form (`T1`) reduces in another order (measured here on 2026-12-11: every
//! row of it differed from the tile's column), so no Gemma 4 pass runs it.

use super::affine::{
    AffineTile, GEMM_AFFINE_NARROW_ROWS_PER_GROUP, GEMM_AFFINE_ROWS_PER_GROUP,
    affine_gemm_arguments, affine_program, affine_tile_column,
};
use super::gemm::half_bits;
use super::product::{Product, matrix_product};
use super::program::Dispatch;
use super::program::Program;
use super::qwen::{
    DispatchRunner, GEMM_MICRO_TOKENS_PER_TILE, GEMM_NARROW_TOKENS_PER_TILE, RESIDENT_ROW_GROUP,
    half_arguments, sliced_workgroups,
};
use super::resident::{Kind, Plane, kernel_block_bytes};
use crate::kernels::affine::GEMM_AFFINE_TOKENS_PER_TILE;
use crate::memory::MemoryBuffer;
use tenta_execution_artifact::{
    AffineResident, AffineScaleEncoding, AffineSource, read_affine_resident_row,
    write_affine_resident,
};

/// The engine's wave: the widest pass a prompt chunk runs.
const WAVE: usize = crate::kernels::gemma4::GEMMA4_WAVE_ROWS;

/// Gemma 4 31B's layer products and a slice of its tied head: (name, output rows, input columns).
const SHAPES: [(&str, usize, usize); 6] = [
    ("sliding query", 8_192, 5_376),
    ("full key and value", 2_048, 5_376),
    ("sliding output", 5_376, 8_192),
    ("gate", 21_504, 5_376),
    ("down", 5_376, 21_504),
    ("head slice", 4_096, 5_376),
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

/// A `BF16` of `value` (its `f32`'s high half, truncated: any `BF16` the release could store).
fn bf16(value: f32) -> [u8; 2] {
    let bits = (value.to_bits() >> 16) as u16;
    bits.to_le_bytes()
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

/// **An MLX release's matrix in the affine resident layout**: random code words, a group's `BF16` scale a small
/// value of either sign and its `BF16` bias about `-8 s` (MLX's own fit centres a group's codes), as the producer
/// writes it (`write_affine_resident`).
fn resident(layout: AffineResident, rows: usize, columns: usize, seed: u64) -> Vec<u8> {
    let words: Vec<u8> = (0..rows * columns * layout.bits() as usize / 32)
        .flat_map(|index| (mix(seed, index) as u32).to_le_bytes())
        .collect();
    let groups = rows * columns / layout.group();
    let levels = ((1_u32 << layout.bits()) - 1) as f32;
    let (mut scales, mut biases) = (
        Vec::with_capacity(groups * 2),
        Vec::with_capacity(groups * 2),
    );
    for group in 0..groups {
        let magnitude =
            (0.0005 + (mix(seed ^ 0x5c, group) % 1_000) as f32 * 0.000_02) * 15.0 / levels;
        let scale = if mix(seed ^ 0x5d, group).is_multiple_of(2) {
            magnitude
        } else {
            -magnitude
        };
        scales.extend(bf16(scale));
        biases.extend(bf16(
            -scale * levels / 2.0 + pseudo_random(seed ^ 0x5e, group) * 0.001,
        ));
    }
    let mut bytes = vec![0_u8; layout.tensor_bytes(rows, columns).expect("a whole plane")];
    write_affine_resident(
        &AffineSource {
            layout,
            rows,
            columns,
            words: &words,
            scales: &scales,
            biases: &biases,
            encoding: AffineScaleEncoding::Bf16,
        },
        &mut bytes,
    )
    .expect("the resident plane");
    bytes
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

/// **Every tile answers a row's bits, alone and in every wider pass, and the four tiles one another's, within
/// 2^-16 of the sum of the terms' magnitudes of the exact reference** (the release's weights `s · q + b` as the
/// layout reads them back and the activations the tile holds, summed in `f64`; what is left is the matrix unit's
/// binary32 sums and the group's single-precision scale and bias): Gemma 4 31B's five layer shapes and a slice of its
/// tied head at 4 and 8 bits, group 64, `BF16` scales and biases (the MLX releases' setting), at 16, 32, 64 and 128
/// tokens through the product table, each pass's rows the bits of a pass of the engine's wave (256 tokens); the micro,
/// narrow and wide tiles, each forced over the 256 tokens, the table's pass; the micro and narrow tiles forced over a
/// pass of 2, 3, 5 and 6 rows (other values past them in the tile), each row its row of the wave; and each of the
/// first eight tokens alone in a one-row pass's sixteen-row tile (other values past it), that token's row of the wave,
/// through the table's tile and through the column form a one-row pass runs (`affine_tile_column`). A one-row decode
/// pass and a prompt wave then read one definition, whatever the width.
///
/// **Mutation caught.** A group's bias added without its activation sum, or a scale read from the next group, moves
/// every product past the bound; a one-row pass on the single-token form moves every bit of its row against the
/// wave.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn gemma4_affine_tiles_answer_one_bits() {
    const BOUND: f64 = 1.0 / (1 << 16) as f64;
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    for bits in [4_u32, 8] {
        let layout = AffineResident::new(bits, 64).expect("the MLX releases' setting");
        let kind = Kind::Affine(layout);
        for (shape, (name, rows, columns)) in SHAPES.into_iter().enumerate() {
            let seed = 0xaf_0000 + u64::from(bits) * 0x100 + shape as u64;
            let bytes = resident(layout, rows, columns, seed);
            let weights = upload(&runner, &bytes);
            let mut plane = Plane::row_major(0, rows, columns, kind, kernel_block_bytes(kind));
            plane.group_shift = super::resident::INTERLEAVE.trailing_zeros();
            assert_eq!(plane.bytes, bytes.len(), "{name}");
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
                .submit(&[dispatch(plane, &weights, &tile, &widest, WAVE)])
                .expect("the widest pass runs");
            let widest = widest.read_f32(0, WAVE * rows).expect("read");
            // the reference: the layout's read-back weights against the tile's halves, in `f64`
            let mut worst = 0.0_f64;
            for row in (0..rows).step_by(97) {
                let weight = read_affine_resident_row(layout, &bytes, row, columns).expect("a row");
                for token in (0..WAVE).step_by(37) {
                    let (mut sum, mut magnitude) = (0.0_f64, 0.0_f64);
                    for (column, w) in weight.iter().enumerate() {
                        let a = f64::from(tenta_quant::fp16_to_f32(half_bits(
                            input[token * columns + column],
                        )));
                        let term = a * f64::from(*w);
                        sum += term;
                        magnitude += term.abs();
                    }
                    let got = f64::from(widest[token * rows + row]);
                    worst = worst.max((got - sum).abs() / magnitude);
                }
            }
            let finite = widest.iter().all(|value| value.is_finite());
            let mut differing = 0_usize;
            for tokens in [16_usize, 32, 64, 128] {
                let output = runner
                    .allocate_device((WAVE * rows * 4) as u64)
                    .expect("a buffer");
                runner
                    .submit(&[dispatch(plane, &weights, &tile, &output, tokens)])
                    .expect("the pass runs");
                let got = output.read_f32(0, tokens * rows).expect("read");
                differing += got
                    .iter()
                    .zip(&widest)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
            }
            // each tile forced over the wave, against the table's pass
            let mut tiles_differing = 0_usize;
            for (tile_kind, tokens_per_tile, rows_per_group) in [
                (
                    AffineTile::Micro,
                    GEMM_MICRO_TOKENS_PER_TILE,
                    GEMM_AFFINE_NARROW_ROWS_PER_GROUP,
                ),
                (
                    AffineTile::Narrow,
                    GEMM_NARROW_TOKENS_PER_TILE,
                    GEMM_AFFINE_NARROW_ROWS_PER_GROUP,
                ),
                (
                    AffineTile::Wide,
                    GEMM_AFFINE_TOKENS_PER_TILE,
                    GEMM_AFFINE_ROWS_PER_GROUP,
                ),
            ] {
                let output = runner
                    .allocate_device((WAVE * rows * 4) as u64)
                    .expect("a buffer");
                let token_tiles = WAVE / tokens_per_tile;
                let pass = Dispatch {
                    program: affine_program(layout, tile_kind),
                    barrier: true,
                    workgroups: (rows / rows_per_group * token_tiles) as u32,
                    arguments: affine_gemm_arguments(
                        output.va(),
                        weights.va(),
                        tile.va(),
                        rows,
                        columns,
                        token_tiles,
                        layout,
                    ),
                };
                runner.submit(&[pass]).expect("the pass runs");
                let got = output.read_f32(0, WAVE * rows).expect("read");
                tiles_differing += got
                    .iter()
                    .zip(&widest)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
            }
            // the micro and narrow tiles forced over a pass of 2, 3, 5 and 6 rows (the 32-row geometry's short passes),
            // each row against its row of the wave: the pass's tile holds the wave's first `width` rows and other values
            // past them, so a row that read past the width would move
            for width in [2_usize, 3, 5, 6] {
                for (tile_kind, tokens_per_tile) in [
                    (AffineTile::Micro, GEMM_MICRO_TOKENS_PER_TILE),
                    (AffineTile::Narrow, GEMM_NARROW_TOKENS_PER_TILE),
                ] {
                    let token_tiles = width.div_ceil(tokens_per_tile);
                    let tile_rows = token_tiles * tokens_per_tile;
                    let mut short = input[..width * columns].to_vec();
                    short.extend(
                        (0..(tile_rows - width) * columns)
                            .map(|index| pseudo_random(seed ^ 0x99 ^ width as u64, index)),
                    );
                    let short_source = upload(&runner, &floats(&short));
                    let short_tile = runner
                        .allocate_device((tile_rows * columns * 2) as u64)
                        .expect("a buffer");
                    runner
                        .submit(&[Dispatch {
                            program: Program::PrefillHalf,
                            barrier: true,
                            workgroups: sliced_workgroups(columns, tile_rows),
                            arguments: half_arguments(short_tile.va(), short_source.va(), columns),
                        }])
                        .expect("the short pass's tile is written");
                    let output = runner
                        .allocate_device((token_tiles * tokens_per_tile * rows * 4) as u64)
                        .expect("a buffer");
                    runner
                        .submit(&[Dispatch {
                            program: affine_program(layout, tile_kind),
                            barrier: true,
                            workgroups: (rows / GEMM_AFFINE_NARROW_ROWS_PER_GROUP * token_tiles)
                                as u32,
                            arguments: affine_gemm_arguments(
                                output.va(),
                                weights.va(),
                                short_tile.va(),
                                rows,
                                columns,
                                token_tiles,
                                layout,
                            ),
                        }])
                        .expect("the short pass runs");
                    let got = output.read_f32(0, width * rows).expect("read");
                    tiles_differing += got
                        .iter()
                        .zip(&widest)
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count();
                }
            }
            // each of the first eight tokens alone in a one-row pass, against that token's row of the wave
            let (mut single_differing, mut column_differing) = (0_usize, 0_usize);
            for token in 0..8 {
                // (a one-row pass's tile, as the engine writes it: sixteen rows, the row at token zero and other
                // values past it)
                let mut sixteen = input[token * columns..(token + 1) * columns].to_vec();
                sixteen.extend((0..15 * columns).map(|index| pseudo_random(seed ^ 0x77, index)));
                let one = upload(&runner, &floats(&sixteen));
                let one_tile = runner
                    .allocate_device((16 * columns * 2) as u64)
                    .expect("a buffer");
                runner
                    .submit(&[Dispatch {
                        program: Program::PrefillHalf,
                        barrier: true,
                        workgroups: sliced_workgroups(columns, 16),
                        arguments: half_arguments(one_tile.va(), one.va(), columns),
                    }])
                    .expect("the one-row tile is written");
                let output = runner
                    .allocate_device((16 * rows * 4) as u64)
                    .expect("a buffer");
                runner
                    .submit(&[dispatch(plane, &weights, &one_tile, &output, 16)])
                    .expect("the one-row pass runs");
                let got = output.read_f32(0, rows).expect("read");
                single_differing += got
                    .iter()
                    .zip(&widest[token * rows..(token + 1) * rows])
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                // and the column form a one-row pass runs (lever 2): the same tile's token zero
                let program = affine_tile_column(layout).expect("a column form at 4 and 8 bits");
                let column = runner
                    .allocate_device((16 * rows * 4) as u64)
                    .expect("a buffer");
                runner
                    .submit(&[Dispatch {
                        program,
                        barrier: true,
                        workgroups: (rows / RESIDENT_ROW_GROUP) as u32,
                        arguments: affine_gemm_arguments(
                            column.va(),
                            weights.va(),
                            one_tile.va(),
                            rows,
                            columns,
                            1,
                            layout,
                        ),
                    }])
                    .expect("the column form runs");
                let got = column.read_f32(0, rows).expect("read");
                column_differing += got
                    .iter()
                    .zip(&widest[token * rows..(token + 1) * rows])
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
            }
            println!(
                "affine_product bits={bits} shape=\"{name}\" rows={rows} columns={columns} finite={finite} \
                 worst_relative={worst:.3e} widths_against_the_wave={differing} \
                 tiles_against_the_table={tiles_differing} row_alone_against_the_wave={single_differing} \
                 column_against_the_wave={column_differing}"
            );
            assert!(finite, "{name} at {bits} bits");
            assert!(worst <= BOUND, "{name} at {bits} bits: worst {worst:e}");
            assert_eq!(differing, 0, "{name} at {bits} bits");
            assert_eq!(tiles_differing, 0, "{name} at {bits} bits: a forced tile");
            assert_eq!(single_differing, 0, "{name} at {bits} bits: a token alone");
            assert_eq!(
                column_differing, 0,
                "{name} at {bits} bits: the column form"
            );
        }
    }
}
