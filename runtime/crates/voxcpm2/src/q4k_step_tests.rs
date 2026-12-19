// =============================================================================
// File: q4k_step_tests.rs
// Description: The `Q4_K` step product's definition held: its weights the shared decode's, a tile in the factored form within its bound in either order of its chain (one running sum, or two halves added) even where its accumulator drops every later term, and a weight rounded to half past it.
// Example: cargo test -p tenta-voxcpm2 --lib q4k_step
// =============================================================================

use tenta_quant::{
    K_QUANT_ELEMENTS, Q4_K_BLOCK_BYTES, Q4_K_SUB_BLOCK_ELEMENTS, decode_q4_k_block, f32_to_fp16,
    fp16_to_f32, q4_k_block_terms, q4_k_code,
};

use super::{
    Q4kRowProduct, block_offset, plane_bytes, probe, row_product, sample_plane,
    telling_activations, weight, widest_bound,
};

fn half(value: f64) -> f64 {
    f64::from(fp16_to_f32(f32_to_fp16(value as f32)))
}

/// One step's chain over a row's sub-blocks from `acc`: a sub-block's dot and activations' sum ascending in `f32`, then
/// `fma(−m, Σ x, fma(dot, s, acc))`.
fn chain(plane: &[u8], steps: usize, row: usize, x: &[f32], range: std::ops::Range<usize>) -> f32 {
    let mut acc = 0.0_f32;
    for step in range {
        let at = block_offset(row, step, steps);
        let block: &[u8; Q4_K_BLOCK_BYTES] = plane[at..at + Q4_K_BLOCK_BYTES].try_into().unwrap();
        let terms = q4_k_block_terms(block);
        let x = &x[step * 256..(step + 1) * 256];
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

/// **The GB10's order, emulated in `f32`**: one running chain, the steps ascending.
fn running_tile(plane: &[u8], steps: usize, row: usize, x: &[f32]) -> f32 {
    chain(plane, steps, row, x, 0..steps)
}

/// **AMD's order, emulated in `f32`**: the steps cut in two, each half's chain from zero, `first + second`.
fn two_halves_tile(plane: &[u8], steps: usize, row: usize, x: &[f32]) -> f32 {
    let cut = steps.div_ceil(2);
    chain(plane, steps, row, x, 0..cut) + chain(plane, steps, row, x, cut..steps)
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
        if *x == 0.0 {
            continue;
        }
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

/// A weight rounded once, `half(s q − m)`.
fn once(s: f64, m: f64, q: f64) -> f64 {
    half(s * q - m)
}

/// A weight rounded twice, `half(q half(s) + half(−m))`: a generic `Q4_K` tile's fold (`gemm_q4`).
fn twice(s: f64, m: f64, q: f64) -> f64 {
    half(q * half(s) + half(-m))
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
    assert_eq!(probe(steps, steps * 256), None);
}

/// **An accumulator that drops every later term holds the bound** (the review's case of 2026-12-19 on the LM's down
/// shape): codes and scales 1, minima 0; step 0 at `d = 1` with `x[0] = 1`, steps 1 to 11 at `d = 2^-12` with one
/// activation of `2^-13` a sub-block, the rest zero. Every later term is `2^-25`, which an `f32` sum of 1 drops: both
/// orders answer 1 where the definition answers `1 + 88 · 2^-25`, `2.62e-6` of the size, within its `γ_89`.
///
/// **Mutation caught.** A flat bound of `2^-20` of the size (the one this replaces), the chain's terms counted
/// without their sub-blocks that hold a nonzero activation.
#[test]
fn an_accumulator_that_drops_its_later_terms_holds_the_bound() {
    let steps = 24;
    let mut plane = vec![0_u8; plane_bytes(32, steps)];
    let mut x = vec![0.0_f32; steps * 256];
    x[0] = 1.0;
    for step in 0..steps {
        let at = block_offset(0, step, steps);
        let block = &mut plane[at..at + Q4_K_BLOCK_BYTES];
        // d: 1 at step 0, 2^-12 to step 11, 0 past it; dmin 0
        let d: u16 = match step {
            0 => 0x3C00,
            1..=11 => 0x0C00,
            _ => 0,
        };
        block[..2].copy_from_slice(&d.to_le_bytes());
        // every sub-block's scale 1 and minimum 0; every code 1
        block[4..8].fill(1);
        block[8..12].fill(0);
        block[12..16].fill(0x01);
        block[16..].fill(0x11);
        if (1..=11).contains(&step) {
            for j in 0..8 {
                x[step * 256 + 32 * j] = 1.0 / 8192.0;
            }
        }
    }
    let product = row_product(&plane, steps, 0, &x).unwrap();
    assert_eq!(product.value, 1.0 + 88.0 / 33_554_432.0);
    assert_eq!((product.chain_terms, product.sub_block_additions), (89, 0));
    for (order, got) in [
        ("running", running_tile(&plane, steps, 0, &x)),
        ("two halves", two_halves_tile(&plane, steps, 0, &x)),
    ] {
        assert_eq!(got, 1.0, "{order}");
        assert!(
            product.holds(got),
            "{order}: {:.3e} against {:.3e}",
            product.error(got),
            product.bound()
        );
        eprintln!(
            "{order}: {:.3e} of the size, bound {:.3e}",
            product.error(got),
            product.bound()
        );
    }
    assert!(
        product.error(1.0) > 1.0 / 1_048_576.0,
        "the flat bound of 2^-20 refused it"
    );
}

/// **A tile in the factored form holds the bound** on VoxCPM2's widths in both orders, on noise, on the telling
/// activations and on probe columns, and **a weight rounded to half misses it**: rounded once (`half(s q − m)`) on every
/// row's telling activations by at least twice the bound, and on 90 % of the probe columns or more; rounded twice
/// (`half(q half(s) + half(−m))`, `gemm_q4`'s fold) on 90 % of the probe columns or more. Each shape's margins are
/// printed.
///
/// **Mutation caught.** A sub-block's minimum applied to the dot, the high and low nibbles swapped in the definition,
/// a bound of `2^-12` (a weight rounded to half would pass it), the telling sign inverted, the chain's terms counted as
/// one.
#[test]
fn a_weight_rounded_to_half_misses_the_bound() {
    for (steps, seed) in [(4usize, 1u64), (8, 2), (24, 3)] {
        let k = steps * 256;
        let plane = sample_plane(64, steps, seed);
        let noise: Vec<f32> = (0..k)
            .map(|i| ((i * 2_654_435_761 % 1_000_003) as f32 / 1_000_003.0 - 0.5) * 3.0)
            .collect();
        let (mut factored_worst, mut once_margin, mut twice_told) = (0.0_f64, f64::MAX, 0);
        let (mut probes, mut once_probed, mut twice_probed) = (0, 0, 0);
        for row in 0..64 {
            let telling = telling_activations(&plane, steps, row).unwrap();
            for (name, x) in [("noise", &noise), ("telling", &telling)] {
                let product = row_product(&plane, steps, row, x).unwrap();
                assert!(product.bound() <= widest_bound(k));
                for (order, got) in [
                    ("running", running_tile(&plane, steps, row, x)),
                    ("two halves", two_halves_tile(&plane, steps, row, x)),
                ] {
                    assert!(
                        product.holds(got),
                        "k {k} row {row} {order}: {name} {:.2e} against {:.2e}",
                        product.error(got),
                        product.bound()
                    );
                    factored_worst = factored_worst.max(product.error(got) / product.bound());
                }
                if name == "telling" {
                    let got = half_weight_tile(&plane, steps, row, x, once);
                    once_margin = once_margin.min(product.error(got) / product.bound());
                    twice_told +=
                        usize::from(!product.holds(half_weight_tile(&plane, steps, row, x, twice)));
                }
            }
            for col in (row * 7..k).step_by(61) {
                let x = probe(steps, col).unwrap();
                let product = row_product(&plane, steps, row, &x).unwrap();
                for got in [
                    running_tile(&plane, steps, row, &x),
                    two_halves_tile(&plane, steps, row, &x),
                ] {
                    assert!(
                        product.holds(got),
                        "k {k} row {row} col {col}: probe {:.2e}",
                        product.error(got)
                    );
                }
                probes += 1;
                once_probed +=
                    usize::from(!product.holds(half_weight_tile(&plane, steps, row, &x, once)));
                twice_probed +=
                    usize::from(!product.holds(half_weight_tile(&plane, steps, row, &x, twice)));
            }
        }
        eprintln!(
            "k {k}: widest bound {:.2e}; the factored orders at most {factored_worst:.3} of a row's bound; rounded once \
             at least {once_margin:.1} times it on the telling activations, missed on {once_probed} of {probes} probes; \
             rounded twice missed on {twice_told} rows of 64 telling, {twice_probed} of {probes} probes",
            widest_bound(k)
        );
        assert!(
            once_margin >= 2.0,
            "k {k}: rounded once only {once_margin:.2} times the bound"
        );
        assert!(
            once_probed * 10 >= probes * 9,
            "k {k}: rounded once missed {once_probed} of {probes}"
        );
        assert!(
            twice_probed * 10 >= probes * 9,
            "k {k}: rounded twice missed {twice_probed} of {probes}"
        );
    }
    assert_eq!(
        Q4kRowProduct {
            value: 0.0,
            size: 0.0,
            chain: 0.0,
            chain_terms: 0,
            sub_block_additions: 0
        }
        .bound(),
        0.0
    );
}
