// =============================================================================
// File: q4k_step.rs
// Description: The `Q4_K` step product's one definition (ADR-0071, TF-P02-082): a plane's block address, a row's product against a token's half activations over the blocks' factored terms, the bound a backend's tile is held to and the activations that tell a weight rounded to half.
// Example: let want = q4k_step::row_product(&plane, steps, row, &x)?; assert!(want.holds(got), "{}", want.error(got));
// =============================================================================

//! **What a `Q4kStep` tile computes** (ADR-0016 code 7 at group shift 5). The plane holds rows in groups of 32, a
//! group's 256-column steps side by side, each row's step one 144-byte `Q4_K` block ([`block_offset`]; a plane's rows
//! padded to a whole group). Sub-block `j` of a block, columns `32j..32j + 32`, has a scale `d · sc_j` and a minimum
//! `dmin · m_j`, each exact in `f32` ([`tenta_quant::q4_k_block_terms`]), so a row's product against a token's half
//! activations `x` is
//!
//! `Σ_blocks Σ_j (d · sc_j · Σ_i q_i x_i − dmin · m_j · Σ_i x_i)`
//!
//! and a tile computes it in that factored form, the GB10's (`evidence/TF-P02-082/gb10-voxcpm2-q4k-20261218.md`):
//! each code exact in half, a sub-block's dot `Σ q x` in an `f32` accumulator, its activations' sum `Σ x` in `f32`, and
//! the row's accumulator `fma(−dmin · m, Σ x, fma(dot, d · sc, acc))` in `f32`, the blocks ascending.
//!
//! **A weight is never rounded to half.** `half(d · sc · q − dmin · m)` (one rounding) or
//! `half(q · half(d · sc) + half(−dmin · m))` (two, the fold of a generic `Q4_K` tile) misses VoxCPM2's read-back bar
//! (`evidence/TF-P02-082/apple-voxcpm2-q4k-rejected-20261218.md`), and it misses [`Q4kRowProduct::holds`] on
//! [`telling_activations`] (`a_weight_rounded_to_half_misses_the_bound`). [`row_product`] is the sum in `f64` and the
//! size its error is judged by; a card test calls it on the rows it reads back.

use tenta_quant::{
    K_QUANT_ELEMENTS, Q4_K_BLOCK_BYTES, Q4_K_SUB_BLOCK_ELEMENTS, Q4kTerms, f32_to_fp16,
    fp16_to_f32, q4_k_block_terms, q4_k_code,
};

/// A step plane's rows a group (ADR-0016 group shift 5).
pub const GROUP_ROWS: usize = tenta_execution_artifact::INTERLEAVE_ROWS;

/// A step's columns: one `Q4_K` block of a row.
pub const STEP_COLUMNS: usize = K_QUANT_ELEMENTS;

/// **Where row `row`'s step `step` lies** in a plane of `steps` steps a row: its group's steps side by side, each the
/// group's 32 rows' blocks in row order.
pub const fn block_offset(row: usize, step: usize, steps: usize) -> usize {
    (((row / GROUP_ROWS) * steps + step) * GROUP_ROWS + row % GROUP_ROWS) * Q4_K_BLOCK_BYTES
}

/// A plane's bytes for `rows` rows of `steps` steps, its rows padded to a whole group.
pub const fn plane_bytes(rows: usize, steps: usize) -> usize {
    rows.div_ceil(GROUP_ROWS) * GROUP_ROWS * steps * Q4_K_BLOCK_BYTES
}

/// A value rounded to half and back, as a tile's activations hold it.
fn half(value: f32) -> f32 {
    fp16_to_f32(f32_to_fp16(value))
}

/// Row `row`'s block `step` and its factored terms, `None` past the plane.
fn block(
    plane: &[u8],
    steps: usize,
    row: usize,
    step: usize,
) -> Option<(&[u8; Q4_K_BLOCK_BYTES], Q4kTerms)> {
    let at = block_offset(row, step, steps);
    let block: &[u8; Q4_K_BLOCK_BYTES] = plane.get(at..at + Q4_K_BLOCK_BYTES)?.try_into().ok()?;
    Some((block, q4_k_block_terms(block)))
}

/// **One weight of a plane**, `d · sc · q − dmin · m` in `f32` as ggml's `dequantize_row_q4_K` writes it; `None` past
/// the plane.
pub fn weight(plane: &[u8], steps: usize, row: usize, col: usize) -> Option<f32> {
    let (block, terms) = block(plane, steps, row, col / STEP_COLUMNS)?;
    let i = col % STEP_COLUMNS;
    let j = i / Q4_K_SUB_BLOCK_ELEMENTS;
    Some(terms.scales.get(j)? * f32::from(q4_k_code(block, i)?) - terms.minima.get(j)?)
}

/// **A row's product by the definition**: its value in `f64` over the factored terms against the half activations and
/// the size its error is judged by.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Q4kRowProduct {
    /// `Σ_j (d · sc_j · Σ q x − dmin · m_j · Σ x)`, each term exact in `f64`.
    pub value: f64,
    /// `Σ_j (|d · sc_j| · Σ |q x| + |dmin · m_j| · Σ |x|)`: what every rounding of the factored form is a fraction of.
    pub size: f64,
}

impl Q4kRowProduct {
    /// **The error a tile in the factored form stays within**, relative to [`Self::size`]: `2^-20`. The form's own
    /// roundings are a few units of `f32`'s last place of the size: an `f32` emulation of the GB10's order answers
    /// VoxCPM2's widths within `6e-8` on noise and on [`telling_activations`], the GB10's tiles within `4.9e-8` of a
    /// smaller size (`evidence/TF-P02-082/gb10-voxcpm2-q4k-20261218.md`), so the bound leaves a card's own order of
    /// sums sixteen times that. A weight rounded to half misses it: rounded once by `1.1e-4` to `1.8e-4` on the telling
    /// activations, rounded twice (`half(q · half(d · sc) + half(−dmin · m))`) by `1e-6` to `7e-5` on 63 rows of 64 or more
    /// (`a_weight_rounded_to_half_misses_the_bound`).
    pub const BOUND: f64 = 1.0 / 1_048_576.0;

    /// A tile's answer `got`'s error relative to the size (`size` zero: the absolute error).
    pub fn error(&self, got: f32) -> f64 {
        (f64::from(got) - self.value).abs() / self.size.max(f64::MIN_POSITIVE)
    }

    /// Whether `got` is within [`Self::BOUND`] of the definition (a non-finite answer never is).
    pub fn holds(&self, got: f32) -> bool {
        got.is_finite() && self.error(got) <= Self::BOUND
    }
}

/// **Row `row`'s product against a token's activations `x`** (its `k` columns, rounded to half here as a tile reads
/// them), `k` the plane's `steps · 256`. `None` past the plane or where `x` is not `k` long.
pub fn row_product(plane: &[u8], steps: usize, row: usize, x: &[f32]) -> Option<Q4kRowProduct> {
    if x.len() != steps * STEP_COLUMNS {
        return None;
    }
    let (mut value, mut size) = (0.0_f64, 0.0_f64);
    for (step, x) in x.as_chunks::<STEP_COLUMNS>().0.iter().enumerate() {
        let (block, terms) = block(plane, steps, row, step)?;
        for (j, x) in x
            .as_chunks::<Q4_K_SUB_BLOCK_ELEMENTS>()
            .0
            .iter()
            .enumerate()
        {
            let (mut dot, mut dot_size, mut sum, mut sum_size) =
                (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
            for (i, x) in x.iter().enumerate() {
                let x = f64::from(half(*x));
                let q = f64::from(q4_k_code(block, j * Q4_K_SUB_BLOCK_ELEMENTS + i)?);
                (dot, dot_size, sum, sum_size) = (
                    dot + q * x,
                    dot_size + (q * x).abs(),
                    sum + x,
                    sum_size + x.abs(),
                );
            }
            let (scale, minimum) = (
                f64::from(*terms.scales.get(j)?),
                f64::from(*terms.minima.get(j)?),
            );
            value += scale * dot - minimum * sum;
            size += scale.abs() * dot_size + minimum.abs() * sum_size;
        }
    }
    Some(Q4kRowProduct { value, size })
}

/// **Activations that tell a weight rounded to half**: column `c` is `±(3/4 + c's share of 1/2)`, a half, its sign the
/// sign of `half(w_c) − w_c` for row `row`'s weight `w_c` (plus where the weight is a half), so every rounding of a
/// tile that reads `half(w)` adds up in the row's answer, about `2^-13` of its size, far past
/// [`Q4kRowProduct::BOUND`]; a tile in the factored form answers them as it answers any. `None` past the plane.
pub fn telling_activations(plane: &[u8], steps: usize, row: usize) -> Option<Vec<f32>> {
    (0..steps * STEP_COLUMNS)
        .map(|col| {
            let w = weight(plane, steps, row, col)?;
            let size = half(0.75 + 0.5 * ((col * 37) % 64) as f32 / 64.0);
            Some(if half(w) < w { -size } else { size })
        })
        .collect()
}

/// **A plane of `rows` rows of `steps` steps for a test**, its bytes drawn from `seed`: `d` between `2^-10` and `2^-7`,
/// `dmin` between `2^-11` and `2^-8` (both with random significands), the packed scales and minima and the codes over
/// all their bits; the rows padded to a whole group.
pub fn sample_plane(rows: usize, steps: usize, seed: u64) -> Vec<u8> {
    let mut state = seed | 1;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut plane = vec![0_u8; plane_bytes(rows, steps)];
    for block in plane.as_chunks_mut::<Q4_K_BLOCK_BYTES>().0 {
        block.fill_with(|| next() as u8);
        let bits = next();
        // a half's exponent field 5 to 8 (d) and 4 to 7 (dmin) over a random significand
        let d = ((5 + (bits & 3) as u16) << 10) | ((bits >> 8) as u16 & 0x3FF);
        let dmin = ((4 + ((bits >> 2) & 3) as u16) << 10) | ((bits >> 24) as u16 & 0x3FF);
        if let Some(head) = block.get_mut(..4) {
            head.copy_from_slice(&[d.to_le_bytes(), dmin.to_le_bytes()].concat());
        }
    }
    plane
}

#[cfg(test)]
#[path = "q4k_step_tests.rs"]
mod tests;
