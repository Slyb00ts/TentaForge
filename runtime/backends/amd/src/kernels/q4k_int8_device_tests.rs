//! Card tests of Muse Glimmer's `Q4_K` product over per-token INT8 activations ([`super::q4k_int8`]) against the
//! shared definition, `tenta_quant::token_int8`.

use super::q4k_int8::{
    Int8Activations, q4k_int8_activation_bytes, q4k_int8_product, q4k_int8_quantize, q4k_int8_tile,
};
use super::qwen::{DispatchRunner, GEMM_Q4_BLOCK_BYTES};
use super::resident::{Kind, Plane};
use crate::memory::MemoryBuffer;
use tenta_quant::token_int8::{q4_k_one_run, q4_k_runs_int8_product, quantize_token_int8};
use tenta_quant::{K_QUANT_ELEMENTS, Q4_K_BLOCK_BYTES};

/// The widest pass; every narrower one is its first tokens.
const WIDEST: usize = 384;
/// The pass widths: each tile as the widest dividing a pass, and passes of several tiles of each.
const WIDTHS: [usize; 8] = [16, 32, 48, 64, 96, 128, 256, WIDEST];

/// `(name, rows, columns, the plane's row-group shift)`: Muse Glimmer's shapes on one card and on a rank of the pair
/// (the feed-forward's 78 units 39 a rank), and a narrow plane every row of which is checked.
const SHAPES: [(&str, usize, usize, u32); 5] = [
    ("narrow", 256, 2_048, 0),
    ("tp2 qkvg", 4_352, 6_656, 5),
    ("o", 6_656, 4_096, 5),
    ("tp2 down (39 superblocks)", 6_656, 9_984, 5),
    ("tp2 o", 6_656, 2_048, 0),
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

/// The value nearest `value` in half precision.
fn through_half(value: f32) -> f32 {
    tenta_quant::fp16_to_f32(tenta_quant::f32_to_fp16(value))
}

/// **A plane of one-run `Q4_K` superblocks, row major**: each superblock's `d` and `dmin` half values of about
/// `2^-9..2^-2`, one sub-block scale `1..=63` and minimum `0..=63` for all eight, and random codes.
fn one_run_plane(rows: usize, steps: usize, seed: u64) -> Vec<u8> {
    let mut bytes = vec![0_u8; rows * steps * Q4_K_BLOCK_BYTES];
    for (index, block) in bytes
        .as_chunks_mut::<Q4_K_BLOCK_BYTES>()
        .0
        .iter_mut()
        .enumerate()
    {
        let word = mix(seed, index);
        let half = |bits: u64| {
            let binade = (bits >> 10) % 8;
            let value = (1.0 + (bits % 1_024) as f32 / 1_024.0) / 512.0 * (1_u32 << binade) as f32;
            tenta_quant::f32_to_fp16(value)
        };
        block[0..2].copy_from_slice(&half(word & 0x1fff).to_le_bytes());
        block[2..4].copy_from_slice(&half((word >> 13) & 0x1fff).to_le_bytes());
        let sc = 1 + ((word >> 26) % 63) as u8;
        let m = ((word >> 32) % 64) as u8;
        for j in 0..4 {
            block[4 + j] = (sc & 63) | ((sc >> 4) << 6);
            block[8 + j] = (m & 63) | ((m >> 4) << 6);
            block[12 + j] = (sc & 15) | ((m & 15) << 4);
        }
        for (k, code) in block[16..].iter_mut().enumerate() {
            *code = mix(seed ^ 0x77, index * 128 + k) as u8;
        }
    }
    bytes
}

/// **The plane laid out in groups of `1 << shift` rows** (a group's superblocks together, step after step).
fn grouped(bytes: &[u8], rows: usize, steps: usize, shift: u32) -> Vec<u8> {
    let mut out = vec![0_u8; bytes.len()];
    let span = 1_usize << shift;
    for row in 0..rows {
        for step in 0..steps {
            let from = (row * steps + step) * Q4_K_BLOCK_BYTES;
            let to = ((row >> shift) * steps * span + step * span + row % span) * Q4_K_BLOCK_BYTES;
            out[to..to + Q4_K_BLOCK_BYTES].copy_from_slice(&bytes[from..from + Q4_K_BLOCK_BYTES]);
        }
    }
    out
}

/// **The pass's tokens** (half values): a token of zeros (the scale's floor), one holding a NaN, one an infinity, one
/// with an outlier of 60,000, one of values near half precision's least normal, then noise at magnitudes `2^-4..2^4`.
fn tokens(columns: usize, seed: u64) -> Vec<Vec<f32>> {
    (0..WIDEST)
        .map(|token| {
            let noise = |index: usize| pseudo_random(seed ^ token as u64, index);
            let values: Vec<f32> = match token {
                0 => vec![0.0; columns],
                1 => (0..columns)
                    .map(|c| if c == columns / 3 { f32::NAN } else { noise(c) })
                    .collect(),
                2 => (0..columns)
                    .map(|c| if c == 11 { f32::NEG_INFINITY } else { noise(c) })
                    .collect(),
                3 => (0..columns)
                    .map(|c| if c == 5 { -60_000.0 } else { noise(c) })
                    .collect(),
                4 => (0..columns).map(|c| noise(c) * 1.0e-5).collect(),
                _ => {
                    let scale = (2.0_f32).powi((token % 9) as i32 - 4);
                    (0..columns).map(|c| noise(c) * scale).collect()
                }
            };
            values.into_iter().map(through_half).collect()
        })
        .collect()
}

/// **Where token `t`'s column `c` sits in the lane-major half tile** (`gemm::reference_half_activation_tile`'s), in
/// bytes.
fn tile_at(t: usize, c: usize, columns: usize) -> usize {
    let slot = [0, 2, 1, 3, 4, 6, 5, 7][c % 8];
    (t / 16) * columns * 32
        + (t % 16) * 16
        + (c / 128) * 4_096
        + ((c / 16) % 8) * 512
        + ((c / 8) % 2) * 256
        + slot * 2
}

/// The lane-major half tile of the tokens, a NaN kept a NaN (`gemm::half_bits` writes it as an infinity).
fn tile(values: &[Vec<f32>], columns: usize) -> Vec<u8> {
    let mut bytes = vec![0_u8; values.len() * columns * 2];
    for (t, token) in values.iter().enumerate() {
        for (c, &value) in token.iter().enumerate() {
            let at = tile_at(t, c, columns);
            bytes[at..at + 2].copy_from_slice(&tenta_quant::f32_to_fp16(value).to_le_bytes());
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

fn zeros(runner: &DispatchRunner, bytes: usize) -> MemoryBuffer {
    upload(runner, &vec![0_u8; bytes])
}

/// The same bits, a NaN as any NaN.
fn same(a: f32, b: f32) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

/// **One pass on the card**: the tile of `values` quantized, then the product; the output, the scales and the sums.
struct Pass {
    output: Vec<f32>,
    scales: Vec<f32>,
    sums: Vec<f32>,
}

fn run_pass(
    runner: &mut DispatchRunner,
    (plane, weights): (Plane, &MemoryBuffer),
    values: &[Vec<f32>],
) -> Pass {
    let (rows, columns, count) = (plane.rows, plane.columns, values.len());
    let tile = upload(runner, &tile(values, columns));
    let [maxima, codes, scales, sums] = q4k_int8_activation_bytes(columns, count);
    let buffers = [maxima, codes, scales, sums].map(|bytes| zeros(runner, bytes));
    let activations = Int8Activations {
        maxima: buffers[0].va(),
        codes: buffers[1].va(),
        scales: buffers[2].va(),
        sums: buffers[3].va(),
    };
    let output = zeros(runner, count * rows * 4);
    let mut plan = q4k_int8_quantize(tile.va(), activations, columns, count).to_vec();
    plan.push(
        q4k_int8_product(
            plane,
            weights.va(),
            output.va(),
            activations,
            (count, count),
        )
        .expect("an admitted pass"),
    );
    runner.submit(&plan).expect("the pass runs");
    Pass {
        output: output.read_f32(0, count * rows).expect("read"),
        scales: buffers[2].read_f32(0, count).expect("read"),
        sums: buffers[3].read_f32(0, sums / 4).expect("read"),
    }
}

/// **Every tile answers the shared definition's bits, alone and inside any pass**: on Muse Glimmer's shapes (one
/// card's, a rank of the pair's, row major and in 32-row groups) and 384 tokens (zeros, a NaN, an infinity, an outlier
/// of 60,000, values near half precision's least normal, noise over eight binades), the quantizer's scales and
/// superblock sums are `quantize_token_int8`'s; every sampled row of every token is `q4_k_runs_int8_product`'s bits (a
/// NaN as a NaN); the passes of 16 to 256 tokens (each tile the widest of some width, several tiles of each) answer the
/// widest pass's bits on every row; and four tokens each alone at the head of a sixteen-token pass of other values
/// answer their bits in the widest pass. A seat's row is then the same bits alone and inside any round, which the exact
/// integer interior gives by construction and this test keeps.
///
/// **Mutation caught.** A superblock's minimum taken without its code sum, a code read from the other nibble, the chain
/// cut into parts, a scale left unrounded to half, an infinite token's scale taken as a NaN or a token's maximum taken
/// over a part of its values moves bits against the definition; a tile that summed a superblock in floating point
/// moves bits against the widest pass.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn q4k_int8_tiles_answer_the_definition() {
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    for (shape, (name, rows, columns, shift)) in SHAPES.into_iter().enumerate() {
        let seed = 0x5a_0000 + shape as u64;
        let steps = columns / K_QUANT_ELEMENTS;
        let bytes = one_run_plane(rows, steps, seed);
        assert!(
            bytes
                .as_chunks::<Q4_K_BLOCK_BYTES>()
                .0
                .iter()
                .all(|block| q4_k_one_run(block).is_some()),
            "{name}: the sample plane is one run a superblock"
        );
        let weights = upload(&runner, &grouped(&bytes, rows, steps, shift));
        let plane = Plane {
            offset: 0,
            scales: 0,
            rows,
            groups: rows >> shift,
            columns,
            kind: Kind::Q4,
            bytes: bytes.len(),
            block_bytes: GEMM_Q4_BLOCK_BYTES,
            group_shift: shift,
            tensor_scale: 1.0,
        };
        let values = tokens(columns, seed);
        let widest = run_pass(&mut runner, (plane, &weights), &values);
        // the quantizer's scales and sums
        for (token, row) in values.iter().enumerate() {
            let (_, sums, scale) = quantize_token_int8(row);
            assert!(
                same(widest.scales[token], scale),
                "{name}: token {token}'s scale {} against {scale}",
                widest.scales[token]
            );
            for (block, &sum) in sums.iter().enumerate() {
                let got = widest.sums[((token / 16) * steps + block) * 16 + token % 16];
                assert_eq!(
                    got, sum as f32,
                    "{name}: token {token}'s superblock {block} sum"
                );
            }
        }
        // the definition, on every token of sampled rows (every row of the narrow plane)
        let stride = if rows <= 256 { 1 } else { 37 };
        let sampled: Vec<usize> = (0..rows).step_by(stride).chain([rows - 1]).collect();
        let row_bytes = steps * Q4_K_BLOCK_BYTES;
        let sub_plane: Vec<u8> = sampled
            .iter()
            .flat_map(|&row| {
                bytes[row * row_bytes..(row + 1) * row_bytes]
                    .iter()
                    .copied()
            })
            .collect();
        let flat: Vec<f32> = values.iter().flatten().copied().collect();
        let want = q4_k_runs_int8_product(&sub_plane, sampled.len(), columns, &flat)
            .expect("one-run blocks");
        for (token, chunk) in want.chunks_exact(sampled.len()).enumerate() {
            for (&row, &want) in sampled.iter().zip(chunk) {
                let got = widest.output[token * rows + row];
                assert!(
                    same(got, want),
                    "{name}: row {row} token {token}: {got:e} ({:#010x}) against {want:e} ({:#010x})",
                    got.to_bits(),
                    want.to_bits()
                );
            }
        }
        // every narrower pass the widest pass's bits
        for width in WIDTHS.into_iter().filter(|&width| width < WIDEST) {
            let pass = run_pass(&mut runner, (plane, &weights), &values[..width]);
            let differing = (0..width * rows)
                .filter(|&at| !same(pass.output[at], widest.output[at]))
                .count();
            assert_eq!(
                differing,
                0,
                "{name}: {width} tokens (tile {:?}) against the widest pass",
                q4k_int8_tile(width)
            );
        }
        // tokens alone at the head of a pass of other values
        for token in [3, 7, 100, WIDEST - 1] {
            let mut alone = vec![values[token].clone()];
            alone.extend(values[WIDEST - 15..].iter().rev().cloned());
            let pass = run_pass(&mut runner, (plane, &weights), &alone);
            let differing = (0..rows)
                .filter(|&row| !same(pass.output[row], widest.output[token * rows + row]))
                .count();
            assert_eq!(
                differing, 0,
                "{name}: token {token} alone against the widest pass"
            );
        }
        eprintln!(
            "{name}: {rows} x {columns}, shift {shift}: {} values the definition's bits, {} passes the widest's",
            want.len(),
            WIDTHS.len() + 3
        );
    }
}
