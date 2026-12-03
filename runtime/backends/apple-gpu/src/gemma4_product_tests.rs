// =============================================================================
// File: gemma4_product_tests.rs
// Description: Gemma 4's planes as formats of the dense engine's products (ADR-0016 amendment of 2026-12-02,
//              slice 7): the file's Q4_0 matrices and its F16 per-layer projection through the matrix-unit prompt
//              product and the decode tile, held to the file's meaning, to one order for every pass and to bits a
//              row that no other row moves.
// Example: cargo test --release -p tenta-backend-apple-gpu --features apple-gpu gemma4_product -- --include-ignored
// =============================================================================

//! **What is compared.** A Q4_0 plane is laid as the file stores it (row-major, an 18-byte block of an fp16 scale `d`
//! and sixteen code bytes, the low nibbles elements 0-15 and the high nibbles 16-31); an F16 plane is row-major halves.
//! The expected weights are decoded here from those bytes by the published rule: a Q4_0 weight is `f16(d · (q − 8))`
//! (the product of an 11-bit mantissa and a 4-bit integer is exact in `f32` and then rounded to half once, as the
//! kernels' `half(q - 8) * d` rounds it), an F16 weight is itself. The products read the activations rounded to half.

use super::*;
use tenta_quant::{f32_to_fp16, fp16_to_f32};

/// Every Q4_0 matrix of Gemma 4 E2B, `(rows, columns)`: q, k/v and o of the sliding (heads of 256) and full (heads of
/// 512) layers, gate/up and down of both FFN widths, and the per-layer input gate and projection.
const E2B_Q4_0: [(u32, u32); 12] = [
    (2_048, 1_536),
    (4_096, 1_536),
    (256, 1_536),
    (512, 1_536),
    (1_536, 2_048),
    (1_536, 4_096),
    (6_144, 1_536),
    (12_288, 1_536),
    (1_536, 6_144),
    (1_536, 12_288),
    (256, 1_536),
    (1_536, 256),
];
/// The F16 per-layer model projection (1,536 → 35 x 256).
const E2B_F16: (u32, u32) = (8_960, 1_536);

/// A random Q4_0 plane as the file lays it and its weights by the published rule.
fn q4_0_plane(numbers: &mut Numbers, rows: u32, columns: u32) -> (Vec<u8>, Vec<f32>) {
    let blocks = rows as usize * columns as usize / 32;
    let mut bytes = vec![0_u8; blocks * 18];
    let mut weights = vec![0.0_f32; blocks * 32];
    for (block, values) in bytes
        .as_chunks_mut::<18>()
        .0
        .iter_mut()
        .zip(weights.as_chunks_mut::<32>().0.iter_mut())
    {
        numbers.bytes(block);
        // a scale of either sign: llama.cpp's quantizer writes `d = max / -8`, negative for a block whose largest
        // magnitude is positive
        let mut scale = u16::from_le_bytes(numbers.scale_half());
        if numbers.next() & 1 == 1 {
            scale |= 0x8000;
        }
        block[0..2].copy_from_slice(&scale.to_le_bytes());
        let d = fp16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        for j in 0..16 {
            let code = block[2 + j];
            values[j] = q4_0_weight(d, code & 15);
            values[j + 16] = q4_0_weight(d, code >> 4);
        }
    }
    (bytes, weights)
}

fn q4_0_weight(d: f32, code: u8) -> f32 {
    fp16_to_f32(f32_to_fp16((i32::from(code) - 8) as f32 * d))
}

/// A random F16 plane (normal halves of magnitude below one) and its weights.
fn f16_plane(numbers: &mut Numbers, rows: u32, columns: u32) -> (Vec<u8>, Vec<f32>) {
    let weights = round_half(
        &(0..rows as usize * columns as usize)
            .map(|_| numbers.signed_unit())
            .collect::<Vec<f32>>(),
    );
    let bytes = weights
        .iter()
        .flat_map(|value| f32_to_fp16(*value).to_le_bytes())
        .collect();
    (bytes, weights)
}

pub(super) fn plane(
    numbers: &mut Numbers,
    format: BlockFormat,
    rows: u32,
    columns: u32,
) -> (Vec<u8>, Vec<f32>) {
    match format {
        BlockFormat::Q40 => q4_0_plane(numbers, rows, columns),
        BlockFormat::F16 => f16_plane(numbers, rows, columns),
        other => unreachable!("{other:?} is not a Gemma 4 plane"),
    }
}

/// `tokens` rows of `columns` through the engines' product (the decode tile under [`crate::kernels::MPP_MIN_TOKENS`]
/// rows, the prompt product from it), row-major as the file stores the plane.
fn product(
    device: &MetalDevice,
    kernels: &KernelSet,
    format: BlockFormat,
    rows: u32,
    columns: u32,
    weights: &MetalBuffer,
    input: &[f32],
) -> Vec<f32> {
    let tokens = (input.len() / columns as usize) as u32;
    let shape = GemmShape::new(format, tokens, rows, columns).expect("a shape");
    let input = filled(device, &f32_bytes(input));
    let mut output = filled(device, &vec![0xff_u8; (tokens * rows) as usize * 4]);
    run_product(device, kernels, shape, weights, &input, &mut output).expect("it runs");
    read_f32s(&output)
}

/// **Each weight the products read is `f16(d · (q − 8))` bit for bit, and an F16 weight itself**: one-hot rows (token
/// `t` reads column `t` alone) make every output a staged weight times one, summed with zeros in `f32` from `+0`, so
/// exact (a weight of `-0` comes out `+0`). The
/// prompt product (256 tokens) and the decode tile (one and 31 tokens, the columns `0..` of the block) both.
///
/// **Mutation.** Take a Q4_0 element's nibble from the wrong half (`e0 >= 16` to `e0 > 16`), read `d` past the codes,
/// subtract 7, or multiply in `float` and round after: a weight differs and this fails.
#[test]
#[ignore = "opens the Metal device"]
fn the_gemma4_planes_are_read_as_the_file_means() {
    let Opened {
        device, kernels, ..
    } = &open!();
    if !kernels.mpp_gemm_serves(BlockFormat::Q40, 64, 256) {
        eprintln!("\n!!!!!! SKIPPED, NOT PASSED: no matrix-unit product on this device\n");
        return;
    }
    let mut numbers = Numbers(0x6e4a_0040);
    let (rows, columns) = (96_u32, 256_u32);
    for format in [BlockFormat::Q40, BlockFormat::F16] {
        let (bytes, weights) = plane(&mut numbers, format, rows, columns);
        let buffer = filled(device, &bytes);
        for tokens in [256_u32, 31, 1] {
            let mut input = vec![0.0_f32; (tokens * columns) as usize];
            for token in 0..tokens as usize {
                input[token * columns as usize + token] = 1.0;
            }
            let got = product(device, kernels, format, rows, columns, &buffer, &input);
            for token in 0..tokens as usize {
                for row in 0..rows as usize {
                    // the sum from a zero accumulator: a weight of -0 (code 8 under a negative scale) sums to +0
                    let want = 0.0_f32 + weights[row * columns as usize + token];
                    assert_eq!(
                        got[token * rows as usize + row].to_bits(),
                        want.to_bits(),
                        "{format:?} {tokens} tokens: row {row} column {token}"
                    );
                }
            }
        }
    }
}

/// **Every E2B plane's product agrees with an `f64` sum of the file's weights** to `2^-16` of `Σ|w x|`, and **a row's
/// bits do not depend on the pass around it**: the 1-, 16-, 31-, 32-, 33- and 64-row passes over the first rows of a
/// 128-row pass write the 128-row pass's bits, across the decode tile and the prompt product.
///
/// **Mutation.** Drop a Q4_0 block's scale, read the F16 plane at a step's wrong place, or let the decode tile sum its
/// K groups in another order than the prompt product: the sum or the bits differ and this fails.
#[test]
#[ignore = "opens the Metal device"]
fn the_gemma4_products_hold_every_e2b_shape() {
    let Opened {
        device, kernels, ..
    } = &open!();
    if !kernels.mpp_gemm_serves(BlockFormat::Q40, 64, 256) {
        eprintln!("\n!!!!!! SKIPPED, NOT PASSED: no matrix-unit product on this device\n");
        return;
    }
    let mut numbers = Numbers(0x6e4a_0041);
    let shapes = E2B_Q4_0
        .iter()
        .map(|&(rows, columns)| (BlockFormat::Q40, rows, columns))
        .chain([(BlockFormat::F16, E2B_F16.0, E2B_F16.1)]);
    for (format, rows, columns) in shapes {
        let (bytes, weights) = plane(&mut numbers, format, rows, columns);
        let buffer = filled(device, &bytes);
        let input = round_half(
            &(0..128 * columns)
                .map(|_| numbers.signed_unit())
                .collect::<Vec<f32>>(),
        );
        let whole = product(device, kernels, format, rows, columns, &buffer, &input);
        for token in 0..128_usize {
            let values = &input[token * columns as usize..(token + 1) * columns as usize];
            for row in 0..rows as usize {
                let (mut sum, mut magnitude) = (0.0_f64, 0.0_f64);
                for (weight, value) in weights[row * columns as usize..(row + 1) * columns as usize]
                    .iter()
                    .zip(values)
                {
                    let term = f64::from(*weight) * f64::from(*value);
                    sum += term;
                    magnitude += term.abs();
                }
                let got = f64::from(whole[token * rows as usize + row]);
                assert!(
                    (got - sum).abs() <= magnitude * 2f64.powi(-16),
                    "{format:?} {rows}x{columns} token {token} row {row}: got {got}, want {sum} (scale {magnitude})"
                );
            }
        }
        for tokens in [1_u32, 16, 31, 32, 33, 64] {
            let part = product(
                device,
                kernels,
                format,
                rows,
                columns,
                &buffer,
                &input[..(tokens * columns) as usize],
            );
            for (index, (got, want)) in part.iter().zip(&whole).enumerate() {
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "{format:?} {rows}x{columns}: element {index} of a {tokens}-row pass differs from the 128-row pass"
                );
            }
        }
    }
}
