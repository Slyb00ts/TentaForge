// =============================================================================
// File: q4k_step_tests.rs
// Description: The `Q4_K` step product's definition held: its weights the shared decode's, a tile in the factored form within its bound and a weight rounded to half past it.
// Example: cargo test -p tenta-voxcpm2 --lib q4k_step
// =============================================================================

use tenta_quant::{
    K_QUANT_ELEMENTS, Q4_K_BLOCK_BYTES, Q4_K_SUB_BLOCK_ELEMENTS, decode_q4_k_block, f32_to_fp16,
    fp16_to_f32, q4_k_block_terms, q4_k_code,
};

use super::{block_offset, plane_bytes, row_product, sample_plane, telling_activations, weight};

fn half(value: f64) -> f64 {
    f64::from(fp16_to_f32(f32_to_fp16(value as f32)))
}

/// **A tile in the GB10's factored form, emulated in `f32`**: a sub-block's dot and activations' sum ascending in `f32`,
/// the row's accumulator `fma(−m, Σ x, fma(dot, s, acc))`, the blocks ascending.
fn factored_tile(plane: &[u8], steps: usize, row: usize, x: &[f32]) -> f32 {
    let mut acc = 0.0_f32;
    for (step, x) in x.as_chunks::<256>().0.iter().enumerate() {
        let at = block_offset(row, step, steps);
        let block: &[u8; Q4_K_BLOCK_BYTES] = plane[at..at + Q4_K_BLOCK_BYTES].try_into().unwrap();
        let terms = q4_k_block_terms(block);
        for (j, x) in x
            .as_chunks::<Q4_K_SUB_BLOCK_ELEMENTS>()
            .0
            .iter()
            .enumerate()
        {
            let (mut dot, mut sum) = (0.0_f32, 0.0_f32);
            for (i, x) in x.iter().enumerate() {
                let x = fp16_to_f32(f32_to_fp16(*x));
                dot += f32::from(q4_k_code(block, j * 32 + i).unwrap()) * x;
                sum += x;
            }
            acc = (-terms.minima[j]).mul_add(sum, dot.mul_add(terms.scales[j], acc));
        }
    }
    acc
}

/// **A tile that reads a weight as `weight_of(s, m, q)`** (a half), the products and their sum in `f64`.
fn half_weight_tile(
    plane: &[u8],
    steps: usize,
    row: usize,
    x: &[f32],
    weight_of: impl Fn(f64, f64, f64) -> f64,
) -> f32 {
    let mut acc = 0.0_f64;
    for (col, x) in x.iter().enumerate() {
        let at = block_offset(row, col / 256, steps);
        let block: &[u8; Q4_K_BLOCK_BYTES] = plane[at..at + Q4_K_BLOCK_BYTES].try_into().unwrap();
        let terms = q4_k_block_terms(block);
        let j = (col % 256) / 32;
        let q = f64::from(q4_k_code(block, col % 256).unwrap());
        acc += weight_of(f64::from(terms.scales[j]), f64::from(terms.minima[j]), q)
            * f64::from(fp16_to_f32(f32_to_fp16(*x)));
    }
    acc as f32
}

/// **A plane's weights are the shared decode's**, block by block at the interleaved address, every row of a padded
/// group included.
#[test]
fn a_planes_weights_are_the_shared_decode() {
    let (rows, steps) = (40, 3);
    let plane = sample_plane(rows, steps, 7);
    assert_eq!(plane.len(), plane_bytes(rows, steps));
    assert_eq!(plane.len(), 64 * steps * Q4_K_BLOCK_BYTES);
    for row in 0..64 {
        for step in 0..steps {
            let at = block_offset(row, step, steps);
            let mut values = [0.0; K_QUANT_ELEMENTS];
            decode_q4_k_block(plane[at..at + 144].try_into().unwrap(), &mut values);
            for (i, value) in values.iter().enumerate() {
                let got = weight(&plane, steps, row, step * 256 + i).unwrap();
                assert_eq!(
                    got.to_bits(),
                    value.to_bits(),
                    "row {row} step {step} value {i}"
                );
                assert!(value.is_finite());
            }
        }
    }
    assert_eq!(weight(&plane, steps, 64, 0), None);
    assert_eq!(row_product(&plane, steps, 0, &[0.0; 256]), None);
}

/// **A tile in the factored form holds the bound** on VoxCPM2's widths, on noise and on the telling activations, at
/// an eighth of it, and **a weight rounded to half misses it**: rounded once (`half(s q − m)`) on every row's telling
/// activations, rounded twice (`half(q half(s) + half(−m))`, a generic `Q4_K` tile's fold) on noise or on the telling
/// activations on at least seven rows of eight.
///
/// **Mutation caught.** A sub-block's minimum applied to the dot, the high and low nibbles swapped in the definition,
/// a bound of `2^-12` (a weight rounded to half would pass it), the telling sign inverted.
#[test]
fn a_weight_rounded_to_half_misses_the_bound() {
    use super::Q4kRowProduct;
    for (steps, seed) in [(4usize, 1u64), (8, 2), (24, 3)] {
        let k = steps * 256;
        let plane = sample_plane(64, steps, seed);
        let noise: Vec<f32> = (0..k)
            .map(|i| ((i * 2_654_435_761 % 1_000_003) as f32 / 1_000_003.0 - 0.5) * 3.0)
            .collect();
        let (mut factored_worst, mut once_best, mut twice_missed) = (0.0_f64, f64::MAX, 0);
        for row in 0..64 {
            let telling = telling_activations(&plane, steps, row).unwrap();
            let mut twice_misses = false;
            for (name, x) in [("noise", &noise), ("telling", &telling)] {
                let product = row_product(&plane, steps, row, x).unwrap();
                let got = factored_tile(&plane, steps, row, x);
                assert!(
                    product.error(got) <= Q4kRowProduct::BOUND / 8.0,
                    "k {k} row {row}: {name} {:.2e}",
                    product.error(got)
                );
                factored_worst = factored_worst.max(product.error(got));
                let twice = half_weight_tile(&plane, steps, row, x, |s, m, q| {
                    half(q * half(s) + half(-m))
                });
                twice_misses |= !product.holds(twice);
                if name == "telling" {
                    let once = half_weight_tile(&plane, steps, row, x, |s, m, q| half(s * q - m));
                    assert!(
                        !product.holds(once),
                        "k {k} row {row}: rounded once {:.2e}",
                        product.error(once)
                    );
                    once_best = once_best.min(product.error(once));
                }
            }
            twice_missed += usize::from(twice_misses);
        }
        eprintln!(
            "k {k}: factored at most {factored_worst:.2e}, rounded once at least {once_best:.2e}, rounded twice \
             missed on {twice_missed} rows of 64"
        );
        assert!(
            twice_missed >= 56,
            "k {k}: rounded twice missed on {twice_missed} rows of 64"
        );
    }
}
