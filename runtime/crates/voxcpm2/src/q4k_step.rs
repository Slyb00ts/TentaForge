// =============================================================================
// File: q4k_step.rs
// Description: The `Q4_K` step product's one definition (ADR-0071, TF-P02-082): a plane's block address, a row's product against a token's half activations over the blocks' factored terms, the bound of an `f32` accumulation of them in any order a backend's tile is held to, and the activations that tell a weight rounded to half.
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
//! (`evidence/TF-P02-082/apple-voxcpm2-q4k-rejected-20261218.md`), and it misses [`Q4kRowProduct::holds`]
//! (`a_weight_rounded_to_half_misses_the_bound`).
//!
//! [`row_product`] is the sum in `f64`, the sizes its error is judged by and the bound of an `f32` accumulation of its
//! terms in any order ([`Q4kRowProduct::bound`]).
//!
//! **A backend's card test runs both detectors**, each row's answer held by [`Q4kRowProduct::holds`]:
//! - [`telling_activations`] tell a weight rounded once, by 13 times a row's bound or more;
//! - [`probe`] columns (one-hot tokens) tell any weight rounded to half, `gemm_q4`'s fold included, on 97 % of the columns
//!   or more. The telling activations alone tell that fold on only 36 rows of 64 at 6,144 columns, since a bound that
//!   holds in any order grows with the row's terms.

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

/// The unit roundoff of `f32`, `2^-24`.
const UNIT: f64 = 1.0 / 16_777_216.0;

/// `γ_n = n u / (1 − n u)` at unit roundoff `u` (infinite where `n u` reaches one).
fn gamma(n: usize, unit: f64) -> f64 {
    let nu = n as f64 * unit;
    if nu < 1.0 {
        nu / (1.0 - nu)
    } else {
        f64::INFINITY
    }
}

/// **The bound of a row's error** (absolute), from its sizes and term counts; [`Q4kRowProduct::bound`]'s derivation.
fn error_bound(size: f64, chain: f64, chain_terms: usize, sub_block_additions: usize) -> f64 {
    let inner = gamma(sub_block_additions, 2.0 * UNIT);
    inner * size + gamma(chain_terms, UNIT) * (chain + inner * size) + size / 1_099_511_627_776.0
}

/// **A row's product by the definition**: its value in `f64` over the factored terms against the half activations, the
/// sizes its error is judged by and the counts of the terms that can round.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Q4kRowProduct {
    /// `Σ_j (d · sc_j · P_j − dmin · m_j · X_j)`, `P_j = Σ q x` and `X_j = Σ x` over sub-block `j`, each exact in `f64`.
    pub value: f64,
    /// `Σ_j (|d · sc_j| · Σ |q x| + |dmin · m_j| · Σ |x|)`: what a sub-block's sums round against, and the size
    /// [`Self::error`] is relative to.
    pub size: f64,
    /// `Σ_j (|d · sc_j · P_j| + |dmin · m_j · X_j|)`: the chain's terms, what the row's accumulation rounds against.
    pub chain: f64,
    /// The chain's terms that can round: `d · sc_j · P_j` and `dmin · m_j · X_j` of every sub-block with a nonzero
    /// activation and a nonzero scale or minimum (a term of zero adds nothing and rounds nothing).
    pub chain_terms: usize,
    /// The most additions one sub-block's sum takes: its nonzero activations less one.
    pub sub_block_additions: usize,
}

impl Q4kRowProduct {
    /// **The error a tile in the factored form stays within**, relative to [`Self::size`], in any order of its sums.
    ///
    /// A tile computes each sub-block's `P_j = Σ q x` and `X_j = Σ x` from products exact in `f32` (a code is a
    /// four-bit integer, an activation a half), in any tree of additions, each faithfully rounded (unit `2u`, `u =
    /// 2^-24`: a matrix unit need not round to nearest); a sum of `n` nonzero products takes `n − 1` of them, so
    /// `|P̂_j − P_j| ≤ γ'_a Σ |q x|` and `|X̂_j − X_j| ≤ γ'_a Σ |x|` with `a` [`Self::sub_block_additions`] and `γ'` at
    /// `2u`. The row is then the sum of the `2 s` terms `d · sc_j · P̂_j` and `−dmin · m_j · X̂_j` in any tree (one
    /// running chain, or slices summed apart and added: AMD's two halves), each term rounded once on entry or inside
    /// its `fma` and at each addition on its path, so at most `N` roundings a term for `N` [`Self::chain_terms`]
    /// (Higham, *Accuracy and Stability of Numerical Algorithms*, §4.2), at `u` (an `fma` rounds to nearest). So
    ///
    /// `|got − value| ≤ γ'_a · size + γ_N · (chain + γ'_a · size) + 2^-40 · size`,
    ///
    /// the last term the definition's own `f64` sums. A row whose every activation is nonzero takes `a = 31` and
    /// `N = 2 k / 32`; [`widest_bound`] is that row's bound, the most any row of a width is allowed. A one-hot row
    /// ([`probe`]) takes `a = 0` and `N` at most 2: its tile answers the weight within `γ_2` of `|d sc q| + |dmin m|`,
    /// where a weight rounded to half misses by about `2^-12` of it.
    pub fn bound(&self) -> f64 {
        if self.size == 0.0 {
            return 0.0;
        }
        error_bound(
            self.size,
            self.chain,
            self.chain_terms,
            self.sub_block_additions,
        ) / self.size
    }

    /// A tile's answer `got`'s error relative to the size (`size` zero: the absolute error).
    pub fn error(&self, got: f32) -> f64 {
        (f64::from(got) - self.value).abs() / self.size.max(f64::MIN_POSITIVE)
    }

    /// Whether `got` is within [`Self::bound`] of the definition (a non-finite answer never is).
    pub fn holds(&self, got: f32) -> bool {
        got.is_finite() && self.error(got) <= self.bound()
    }
}

/// **The most any row of `columns` columns is allowed**, relative to its size: [`Q4kRowProduct::bound`] of a row whose
/// every activation is nonzero and whose chain is as large as its size (`a = 31`, `N = 2 · columns / 32`). `1.1e-5` at
/// 2,048 columns and `2.7e-5` at 6,144.
pub fn widest_bound(columns: usize) -> f64 {
    error_bound(
        1.0,
        1.0,
        2 * columns / Q4_K_SUB_BLOCK_ELEMENTS,
        Q4_K_SUB_BLOCK_ELEMENTS - 1,
    )
}

/// **Row `row`'s product against a token's activations `x`** (its `k` columns, rounded to half here as a tile reads
/// them), `k` the plane's `steps · 256`. `None` past the plane or where `x` is not `k` long.
pub fn row_product(plane: &[u8], steps: usize, row: usize, x: &[f32]) -> Option<Q4kRowProduct> {
    if x.len() != steps * STEP_COLUMNS {
        return None;
    }
    let mut product = Q4kRowProduct {
        value: 0.0,
        size: 0.0,
        chain: 0.0,
        chain_terms: 0,
        sub_block_additions: 0,
    };
    for (step, x) in x.as_chunks::<STEP_COLUMNS>().0.iter().enumerate() {
        let (block, terms) = block(plane, steps, row, step)?;
        for (j, x) in x
            .as_chunks::<Q4_K_SUB_BLOCK_ELEMENTS>()
            .0
            .iter()
            .enumerate()
        {
            let (mut dot, mut dot_size, mut sum, mut sum_size, mut nonzero) =
                (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0);
            for (i, x) in x.iter().enumerate() {
                let x = f64::from(half(*x));
                let q = f64::from(q4_k_code(block, j * Q4_K_SUB_BLOCK_ELEMENTS + i)?);
                (dot, dot_size, sum, sum_size) = (
                    dot + q * x,
                    dot_size + (q * x).abs(),
                    sum + x,
                    sum_size + x.abs(),
                );
                nonzero += usize::from(x != 0.0);
            }
            let (scale, minimum) = (
                f64::from(*terms.scales.get(j)?),
                f64::from(*terms.minima.get(j)?),
            );
            product.value += scale * dot - minimum * sum;
            product.size += scale.abs() * dot_size + minimum.abs() * sum_size;
            product.chain += (scale * dot).abs() + (minimum * sum).abs();
            if nonzero > 0 {
                product.chain_terms += usize::from(scale != 0.0) + usize::from(minimum != 0.0);
            }
            product.sub_block_additions =
                product.sub_block_additions.max(nonzero.saturating_sub(1));
        }
    }
    Some(product)
}

/// **A one-hot token for column `col`** of a `steps`-step row: its tile answers the column's weight within `γ_2` of
/// `|d sc q| + |dmin m|` ([`Q4kRowProduct::bound`]), so a tile that reads any weight rounded to half misses on nearly
/// every column, in any order of its sums. `None` past the row.
pub fn probe(steps: usize, col: usize) -> Option<Vec<f32>> {
    let mut x = vec![0.0; steps * STEP_COLUMNS];
    *x.get_mut(col)? = 1.0;
    Some(x)
}

/// **Activations that tell a weight rounded to half**: column `c` is `±(3/4 + c's share of 1/2)`, a half, its sign the
/// sign of `half(w_c) − w_c` for row `row`'s weight `w_c` (plus where the weight is a half), so every rounding of a
/// tile that reads `half(w)` adds up in the row's answer, about `2^-13` of its size, past [`Q4kRowProduct::bound`]
/// (by 5.3 times at 6,144 columns, the widest; `a_weight_rounded_to_half_misses_the_bound`); a tile in the factored
/// form answers them as it answers any. `None` past the plane.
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
