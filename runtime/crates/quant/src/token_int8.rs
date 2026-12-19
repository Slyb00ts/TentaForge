// =============================================================================
// File: token_int8.rs
// Description: The one definition of int8 activations of one f16 scale a token (meta's `INT8a`, the owner's default of
//              2026-12-19 for Muse Glimmer) and of their product against a `Q4_K` plane whose every super-block is one
//              affine run of 256 (meta's QAT file): the quantiser, the run rule that admits a block and a plane (the
//              load rule every repack builds on), a run's exact integer dot, and the whole product. Every backend's kernels and the oracle are held to these bits.
// Example: let (codes, run_sums, scale) = quantize_token_int8(&row);
//          let out = q4_k_runs_int8_product(&plane, n, k, &tokens).expect("one runs");
// =============================================================================

//! **The definition** (ADR-0049 amendment of 2026-12-19 for a tensor group's scales; TF-P02-141).
//!
//! *Activations*, one row of `K` f32 a token ([`quantize_token_int8`]): `amax = max |x|` (a NaN anywhere makes it NaN),
//! `s = f32(f16(max(amax / 127, 2^-24)))` (the division rounded to nearest, then the half rounding to nearest even; an
//! `amax` past the half range gives an infinite `s`, a NaN `amax` a NaN `s`), each code `q = clamp(rne(x / s), -127,
//! 127)` (the division rounded to nearest; a NaN quotient codes 0), and `A_b` the exact integer sum of the 256 codes of
//! run `b`. A tensor group's row-parallel input quantises the rank's slice of the row as its own row.
//!
//! *Weights* ([`q4_k_one_run`]): a ggml `block_q4_K` whose eight sub-block scales `d · sc_j` are one `f32` and whose
//! eight minima `dmin · m_j` are one `f32` ([`crate::q4_k_block_terms`], each exact) is the affine run
//! `w = ws · q + wm` with `ws = d · sc` and `wm = -(dmin · m)`; any other block is refused.
//!
//! *Product*, an output `(row, token)` ([`q4_k_runs_int8_product`]): `acc = +0`, then for every run `b` in order, `S`
//! the exact integer sum of its 256 products `q · qa` ([`q4_k_run_dot`]), `acc = fma(ws, f32(S), acc)`, then
//! `acc = fma(wm, f32(A_b), acc)`; the output is `rn(acc · s)`. `|S| ≤ 256 · 15 · 127 < 2^22` and `|A_b| ≤ 256 · 127`,
//! so both conversions are exact, and the integer sum is the same in any order: a device's tiling and batch never move
//! a bit.

use crate::{K_QUANT_ELEMENTS, Q4_K_BLOCK_BYTES, f32_to_fp16, fp16_to_f32, q4_k_block_terms};

/// The least scale of a token, `2^-24` (the least half subnormal): a row of zeros codes zeros under it.
pub const TOKEN_INT8_SCALE_FLOOR: f32 = f32::from_bits(0x3380_0000);

/// The largest code magnitude.
pub const TOKEN_INT8_MOST: f32 = 127.0;

/// **A token's scale from its largest magnitude `amax`**: `f32(f16(max(amax / 127, 2^-24)))`, NaN for a NaN `amax`.
#[must_use]
pub fn token_int8_scale(amax: f32) -> f32 {
    let raw = amax / TOKEN_INT8_MOST;
    let raw = if raw.is_nan() {
        raw
    } else {
        raw.max(TOKEN_INT8_SCALE_FLOOR)
    };
    fp16_to_f32(f32_to_fp16(raw))
}

/// **One value's code under scale `s`**: `clamp(rne(x / s), -127, 127)`, 0 for a NaN quotient.
#[must_use]
pub fn token_int8_code(x: f32, s: f32) -> i8 {
    let y = x / s;
    if y.is_nan() {
        0
    } else {
        // the clamp keeps the value inside i8, so the cast is exact
        #[allow(clippy::cast_possible_truncation)]
        let code = y.round_ties_even().clamp(-TOKEN_INT8_MOST, TOKEN_INT8_MOST) as i8;
        code
    }
}

/// **One token's row quantised**: its codes in element order, the code sums of its whole runs of 256 (a tail past the
/// last whole run has none) and its scale.
#[must_use]
pub fn quantize_token_int8(x: &[f32]) -> (Vec<i8>, Vec<i32>, f32) {
    let amax = x.iter().fold(0.0_f32, |most, &value| {
        if most.is_nan() || value.is_nan() {
            f32::NAN
        } else {
            most.max(value.abs())
        }
    });
    let scale = token_int8_scale(amax);
    let codes: Vec<i8> = x
        .iter()
        .map(|&value| token_int8_code(value, scale))
        .collect();
    let sums = codes
        .as_chunks::<K_QUANT_ELEMENTS>()
        .0
        .iter()
        .map(|run| run.iter().map(|&q| i32::from(q)).sum())
        .collect();
    (codes, sums, scale)
}

/// **A `Q4_K` block's run** `(ws, wm)`: `ws = d · sc`, `wm = -(dmin · m)`, where its eight scales are one `f32` and its
/// eight minima one `f32` (compared by their bits); `None` otherwise, a block the run product refuses.
#[must_use]
pub fn q4_k_one_run(block: &[u8; Q4_K_BLOCK_BYTES]) -> Option<(f32, f32)> {
    let terms = q4_k_block_terms(block);
    let [scale, ..] = terms.scales;
    let [minimum, ..] = terms.minima;
    let one = |values: &[f32], first: f32| values.iter().all(|v| v.to_bits() == first.to_bits());
    (one(&terms.scales, scale) && one(&terms.minima, minimum)).then_some((scale, -minimum))
}

/// Why a `Q4_K` plane is not one-run weights ([`q4_k_plane_runs`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Q4kRunsRefusal {
    /// `k` is zero or not a multiple of 256.
    NotWholeRuns { k: usize },
    /// The plane's bytes are not `n · k / 256` blocks.
    PlaneSize { bytes: usize, want: usize },
    /// The first block (row-major) whose eight scales or eight minima are not one value.
    NotOneRun { row: usize, block: usize },
}

/// **A `Q4_K` plane's runs**, the one load rule every backend's repack builds its own layout from: `n` rows of `k` of
/// ggml `block_q4_K` (row-major, `k / 256` blocks a row), each block's [`q4_k_one_run`] `(ws, wm)` in the plane's order;
/// a block's codes stay its bytes `16..144`. Refused by the first block that is not one run, by its row and block.
///
/// # Errors
/// [`Q4kRunsRefusal`].
pub fn q4_k_plane_runs(raw: &[u8], n: usize, k: usize) -> Result<Vec<(f32, f32)>, Q4kRunsRefusal> {
    if k == 0 || !k.is_multiple_of(K_QUANT_ELEMENTS) {
        return Err(Q4kRunsRefusal::NotWholeRuns { k });
    }
    let blocks = k / K_QUANT_ELEMENTS;
    let want = n
        .checked_mul(blocks)
        .and_then(|b| b.checked_mul(Q4_K_BLOCK_BYTES))
        .unwrap_or(usize::MAX);
    if raw.len() != want {
        return Err(Q4kRunsRefusal::PlaneSize {
            bytes: raw.len(),
            want,
        });
    }
    raw.as_chunks::<Q4_K_BLOCK_BYTES>()
        .0
        .iter()
        .enumerate()
        .map(|(i, block)| {
            q4_k_one_run(block).ok_or(Q4kRunsRefusal::NotOneRun {
                row: i / blocks,
                block: i % blocks,
            })
        })
        .collect()
}

/// **A run's exact integer dot** `S = Σ q_i · qa_i` of a `Q4_K` block's 256 codes against a token's 256 codes of the
/// same run (code `i`: the low nibble of byte `16 + 32 (i / 64) + i % 32` where `i / 32` is even, the high one where it
/// is odd).
#[must_use]
pub fn q4_k_run_dot(block: &[u8; Q4_K_BLOCK_BYTES], codes: &[i8; K_QUANT_ELEMENTS]) -> i32 {
    let qs = block.get(16..).unwrap_or_default();
    qs.as_chunks::<32>()
        .0
        .iter()
        .zip(codes.as_chunks::<64>().0)
        .map(|(bytes, pair)| {
            let (low, high) = pair.split_at(32);
            bytes
                .iter()
                .zip(low)
                .zip(high)
                .map(|((byte, &l), &h)| {
                    i32::from(byte & 0xF) * i32::from(l) + i32::from(byte >> 4) * i32::from(h)
                })
                .sum::<i32>()
        })
        .sum()
}

/// **The product of a one-run `Q4_K` plane and int8 tokens**: `n` rows of `k` of ggml `block_q4_K` (row-major, `k / 256`
/// blocks a row) against the tokens of `x` (rows of `k` f32), `out[token · n + row]` by the module's definition. `None`
/// for a `k` that is not whole runs, an `x` that is not whole rows, a plane of another size, or a block that is not one
/// run.
#[must_use]
pub fn q4_k_runs_int8_product(raw: &[u8], n: usize, k: usize, x: &[f32]) -> Option<Vec<f32>> {
    if k == 0 || !k.is_multiple_of(K_QUANT_ELEMENTS) || !x.len().is_multiple_of(k) {
        return None;
    }
    let blocks = k / K_QUANT_ELEMENTS;
    let runs = q4_k_plane_runs(raw, n, k).ok()?;
    let plane = raw.as_chunks::<Q4_K_BLOCK_BYTES>().0;
    let mut out = Vec::with_capacity((x.len() / k).checked_mul(n)?);
    for token in x.chunks_exact(k) {
        let (codes, sums, scale) = quantize_token_int8(token);
        let token_runs = codes.as_chunks::<K_QUANT_ELEMENTS>().0;
        for (row, row_runs) in plane.chunks_exact(blocks).zip(runs.chunks_exact(blocks)) {
            let mut acc = 0.0_f32;
            for (((block, &(ws, wm)), qa), &sum) in
                row.iter().zip(row_runs).zip(token_runs).zip(&sums)
            {
                // |S| < 2^22 and |A_b| ≤ 256 · 127: both conversions are exact
                #[allow(clippy::cast_precision_loss)]
                let (dot, sum) = (q4_k_run_dot(block, qa) as f32, sum as f32);
                acc = ws.mul_add(dot, acc);
                acc = wm.mul_add(sum, acc);
            }
            out.push(acc * scale);
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::{
        Q4kRunsRefusal, TOKEN_INT8_SCALE_FLOOR, q4_k_one_run, q4_k_plane_runs, q4_k_run_dot,
        q4_k_runs_int8_product, quantize_token_int8, token_int8_scale,
    };
    use crate::{K_QUANT_ELEMENTS, Q4_K_BLOCK_BYTES, decode_q4_k_block, f32_to_fp16, fp16_to_f32};

    /// A ggml `Q4_K` block: `d`, `dmin` the given half bits, every `sc` = `sc`, every `m` = `m`, codes drawn.
    fn block(
        d: u16,
        dmin: u16,
        sc: u8,
        m: u8,
        codes: &mut impl FnMut() -> u8,
    ) -> [u8; Q4_K_BLOCK_BYTES] {
        let mut b = [0u8; Q4_K_BLOCK_BYTES];
        b[0..2].copy_from_slice(&d.to_le_bytes());
        b[2..4].copy_from_slice(&dmin.to_le_bytes());
        for j in 0..4 {
            b[4 + j] = (sc & 63) | ((sc >> 4) << 6);
            b[8 + j] = (m & 63) | ((m >> 4) << 6);
        }
        for j in 4..8 {
            b[8 + j] = (sc & 0x0f) | ((m & 0x0f) << 4);
        }
        for byte in &mut b[16..] {
            *byte = codes();
        }
        b
    }

    fn draw(seed: u32) -> impl FnMut() -> u8 {
        let mut state = seed;
        move || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 24) as u8
        }
    }

    /// A one-run block's run is its decoded values' affine form, its dot the decoded values' integer dot, and a block of
    /// two sub-scales is refused.
    #[test]
    fn a_runs_blocks_read_back_and_a_mixed_block_is_refused() {
        let mut codes = draw(7);
        for (sc, m) in [(1, 1), (1, 7), (63, 63), (37, 2), (5, 0)] {
            let b = block(0x2c00, 0x2400, sc, m, &mut codes);
            let (ws, wm) = q4_k_one_run(&b).expect("one run");
            let d = fp16_to_f32(0x2c00);
            let dmin = fp16_to_f32(0x2400);
            assert_eq!((ws, wm), (d * f32::from(sc), -(dmin * f32::from(m))));
            let mut values = [0.0; K_QUANT_ELEMENTS];
            decode_q4_k_block(&b, &mut values);
            let token: [i8; K_QUANT_ELEMENTS] =
                std::array::from_fn(|i| (i as i32 * 37 % 255 - 127) as i8);
            let mut want = 0i64;
            for (i, (value, &qa)) in values.iter().zip(&token).enumerate() {
                let code = ((value - wm) / ws).round() as i64;
                assert_eq!(ws * code as f32 + wm, *value, "value {i}");
                want += code * i64::from(qa);
            }
            assert_eq!(i64::from(q4_k_run_dot(&b, &token)), want);
        }
        let mut mixed = block(0x2c00, 0x2400, 1, 1, &mut codes);
        mixed[5] = 2;
        assert!(q4_k_one_run(&mixed).is_none());
        let good = block(0x2c00, 0x2400, 1, 1, &mut codes);
        let plane: Vec<u8> = [good, good, good, mixed].into_iter().flatten().collect();
        assert!(q4_k_runs_int8_product(&plane, 2, 512, &[0.0; 512]).is_none());
        assert_eq!(
            q4_k_plane_runs(&plane, 2, 512),
            Err(Q4kRunsRefusal::NotOneRun { row: 1, block: 1 })
        );
        assert_eq!(
            q4_k_plane_runs(&plane, 2, 500),
            Err(Q4kRunsRefusal::NotWholeRuns { k: 500 })
        );
        assert_eq!(
            q4_k_plane_runs(&plane[1..], 2, 512),
            Err(Q4kRunsRefusal::PlaneSize {
                bytes: 575,
                want: 576
            })
        );
        assert_eq!(
            q4_k_plane_runs(&plane[..288], 1, 512).map(|r| r.len()),
            Ok(2)
        );
    }

    /// The quantiser floors a zero row, keeps a NaN in the scale, rounds the scale to a half and the codes to even, and
    /// clamps at 127.
    #[test]
    fn the_quantiser_keeps_a_nan_and_floors_a_zero_row() {
        let (codes, sums, s) = quantize_token_int8(&[0.0; 256]);
        assert_eq!(s, TOKEN_INT8_SCALE_FLOOR);
        assert!(codes.iter().all(|&q| q == 0) && sums == [0]);
        let mut x = vec![1.0f32; 256];
        x[3] = f32::NAN;
        let (codes, _, s) = quantize_token_int8(&x);
        assert!(s.is_nan() && codes.iter().all(|&q| q == 0));
        let x: Vec<f32> = (0..512).map(|i| i as f32 - 128.0).collect();
        let (codes, sums, s) = quantize_token_int8(&x);
        assert_eq!(s, fp16_to_f32(f32_to_fp16(383.0 / 127.0)));
        assert_eq!(s, token_int8_scale(383.0));
        assert_eq!((codes[0], codes[511]), (-42, 127));
        assert_eq!(sums.len(), 2);
        assert_eq!(
            sums[1],
            codes[256..].iter().map(|&q| i32::from(q)).sum::<i32>()
        );
        assert!(token_int8_scale(1e9).is_infinite());
    }

    /// The product is the definition's chain over the runs, a token's outputs the same alone and beside others.
    #[test]
    fn the_product_is_the_runs_chain_alone_and_in_a_batch() {
        let mut codes = draw(11);
        let (n, k) = (3usize, 512usize);
        let plane: Vec<u8> = (0..n * k / 256)
            .flat_map(|i| block(0x2c00 + i as u16, 0x2400, 1 + i as u8, 3, &mut codes))
            .collect();
        let x: Vec<f32> = (0..2 * k)
            .map(|i| ((i * 7919 % 1000) as f32 - 500.0) / 37.0)
            .collect();
        let both = q4_k_runs_int8_product(&plane, n, k, &x).expect("product");
        let second = q4_k_runs_int8_product(&plane, n, k, &x[k..]).expect("alone");
        assert_eq!(both[n..], second[..]);
        let (qa, sums, s) = quantize_token_int8(&x[..k]);
        for (row, got) in both[..n].iter().enumerate() {
            let mut acc = 0.0f32;
            for b in 0..k / 256 {
                let at = (row * k / 256 + b) * Q4_K_BLOCK_BYTES;
                let blk: &[u8; Q4_K_BLOCK_BYTES] =
                    plane[at..at + Q4_K_BLOCK_BYTES].try_into().unwrap();
                let (ws, wm) = q4_k_one_run(blk).unwrap();
                let run: &[i8; 256] = qa[b * 256..][..256].try_into().unwrap();
                acc = ws.mul_add(q4_k_run_dot(blk, run) as f32, acc);
                acc = wm.mul_add(sums[b] as f32, acc);
            }
            assert_eq!(got.to_bits(), (acc * s).to_bits(), "row {row}");
        }
        assert!(q4_k_runs_int8_product(&plane, n, 300, &x).is_none());
    }
}
