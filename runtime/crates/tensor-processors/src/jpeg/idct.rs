// =============================================================================
// File: jpeg/idct.rs
// Description: `image-decode` v1's integer inverse DCT (annex §C): 12-bit fixed-point constants, a column pass rounded at 2^9 and shifted by 10, a row pass with the level shift folded into its rounding and shifted by 17, wrapping 32-bit arithmetic, clamped to 0–255; and its DC-only kernel and kernel selection.
// Example: idct_block(&coefficients, IdctKernel::Full, &mut band, 8 * x, stride);
// =============================================================================

//! **Exactness.** Every operation is a wrapping 32-bit add, subtract or multiply by a constant, or
//! an arithmetic shift, so any regrouping of the additions (and any vector width a later SIMD
//! kernel uses) gives the same bits; the shifts and the clamp happen exactly where the annex puts
//! them. The 4 × 4 kernel is the full kernel with the zero inputs left out, equal to it bit for
//! bit (tested).

/// The rounding of the row pass: `2^9` for the shift by 10 of the column pass already gone, the
/// rounding half of the shift by 17, and the level shift `128 << 17`.
pub(crate) const ROW_ROUND: i32 = 512 + 65536 + (128 << 17);
/// The rounding of the column pass.
pub(crate) const COLUMN_ROUND: i32 = 512;

/// Which kernel turns a block's coefficients into samples (annex §C.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum IdctKernel {
    /// Only the DC coefficient matters: every sample is `clamp((X₀ + 1028) >> 3)`.
    Dc,
    /// The full transform.
    Full,
    /// The full transform unless every AC coefficient is zero, then [`IdctKernel::Dc`].
    FullOrDc,
}

impl IdctKernel {
    /// A sequential block's kernel from its coefficient count `n`: the zig-zag position after the
    /// last coefficient its code sequence wrote (1 when an end-of-block follows the DC, 64 when the
    /// sequence runs to the end of the block).
    #[inline(always)]
    pub(crate) const fn for_sequential(n: u8) -> Self {
        if n <= 1 {
            Self::Dc
        } else if n <= 10 {
            Self::Full
        } else {
            Self::FullOrDc
        }
    }
}

/// One 1-D transform of eight values (a column or a row), shifted by `shift` after adding `round`.
#[inline(always)]
fn one(v: [i32; 8], round: i32, shift: u32) -> [i32; 8] {
    let [x0, x1, x2, x3, x4, x5, x6, x7] = v;
    let w = i32::wrapping_add;
    let s = i32::wrapping_sub;
    let m = i32::wrapping_mul;
    let p = m(w(x2, x6), 2217);
    let t2 = w(p, m(x6, -7567));
    let t3 = w(p, m(x2, 3135));
    let t0 = w(x0, x4).wrapping_shl(12);
    let t1 = s(x0, x4).wrapping_shl(12);
    let e0 = w(w(t0, t3), round);
    let e3 = w(s(t0, t3), round);
    let e1 = w(w(t1, t2), round);
    let e2 = w(s(t1, t2), round);
    let s73 = w(x7, x3);
    let s51 = w(x5, x1);
    let z = m(w(s73, s51), 4816);
    let q71 = w(z, m(w(x7, x1), -3685));
    let q53 = w(z, m(w(x5, x3), -10497));
    let q73 = m(s73, -8034);
    let q51 = m(s51, -1597);
    let o1 = w(m(x1, 6149), w(q71, q51));
    let o3 = w(m(x3, 12586), w(q53, q73));
    let o5 = w(m(x5, 8410), w(q53, q51));
    let o7 = w(m(x7, 1223), w(q71, q73));
    [
        w(e0, o1) >> shift,
        w(e1, o3) >> shift,
        w(e2, o5) >> shift,
        w(e3, o7) >> shift,
        s(e3, o7) >> shift,
        s(e2, o5) >> shift,
        s(e1, o3) >> shift,
        s(e0, o1) >> shift,
    ]
}

/// The DC kernel's one sample of a block whose DC coefficient is `x0` (annex §C.3).
#[inline(always)]
pub(crate) const fn dc_sample(x0: i32) -> u8 {
    sample(x0.wrapping_add(4 + 1024) >> 3)
}

/// Writes the 8 × 8 samples of a DC-kernel block, all `v`, at `at` with rows `stride` apart.
#[inline(always)]
pub(crate) fn fill_block(v: u8, out: &mut [u8], at: usize, stride: usize) {
    for r in 0..8 {
        let start = at + r * stride;
        if let Some(line) = out.get_mut(start..start + 8) {
            line.fill(v);
        }
    }
}

/// Clears a sequential block after its transform for the next band's decoding: the whole block
/// after [`IdctKernel::FullOrDc`], its top-left 4 × 4 otherwise (a block of at most ten
/// coefficients has none outside it).
#[inline(always)]
pub(crate) fn clear_block(x: &mut [i32; 64], kernel: IdctKernel) {
    if kernel == IdctKernel::FullOrDc {
        *x = [0; 64];
    } else {
        for row in x.as_chunks_mut::<8>().0.iter_mut().take(4) {
            if let Some(head) = row.get_mut(..4) {
                head.fill(0);
            }
        }
    }
}

/// `clamp(v, 0, 255)` as a sample.
#[inline(always)]
const fn sample(v: i32) -> u8 {
    if v < 0 {
        0
    } else if v > 255 {
        255
    } else {
        v as u8
    }
}

/// The 8 × 8 samples of a block's dequantised coefficients `x` (natural order), written into
/// `out` at `at` with rows `stride` apart.
#[inline]
pub(crate) fn idct_block(
    x: &[i32; 64],
    kernel: IdctKernel,
    out: &mut [u8],
    at: usize,
    stride: usize,
) {
    let dc_only = match kernel {
        IdctKernel::Dc => true,
        IdctKernel::Full => false,
        IdctKernel::FullOrDc => x.iter().skip(1).all(|v| *v == 0),
    };
    if dc_only {
        fill_block(dc_sample(x[0]), out, at, stride);
        return;
    }
    if kernel == IdctKernel::Full {
        sparse(x, out, at, stride);
        return;
    }
    // The column pass, column by column: `intermediate[k][c]` is column `c`'s `k`-th output.
    let mut intermediate = [[0_i32; 8]; 8];
    {
        let mut inputs = x.as_chunks::<8>().0.iter();
        let mut row = || inputs.next().unwrap_or(&[0; 8]);
        let (r0, r1, r2, r3, r4, r5, r6, r7) =
            (row(), row(), row(), row(), row(), row(), row(), row());
        let [o0, o1, o2, o3, o4, o5, o6, o7] = &mut intermediate;
        let columns = r0
            .iter()
            .zip(r1)
            .zip(r2)
            .zip(r3)
            .zip(r4)
            .zip(r5)
            .zip(r6)
            .zip(r7);
        let outputs = o0
            .iter_mut()
            .zip(o1.iter_mut())
            .zip(o2.iter_mut())
            .zip(o3.iter_mut())
            .zip(o4.iter_mut())
            .zip(o5.iter_mut())
            .zip(o6.iter_mut())
            .zip(o7.iter_mut());
        for ((((((((a0, a1), a2), a3), a4), a5), a6), a7), out) in columns.zip(outputs) {
            let (((((((y0, y1), y2), y3), y4), y5), y6), y7) = out;
            let [v0, v1, v2, v3, v4, v5, v6, v7] =
                one([*a0, *a1, *a2, *a3, *a4, *a5, *a6, *a7], COLUMN_ROUND, 10);
            *y0 = v0;
            *y1 = v1;
            *y2 = v2;
            *y3 = v3;
            *y4 = v4;
            *y5 = v5;
            *y6 = v6;
            *y7 = v7;
        }
    }
    // Each row of the intermediate through the row pass.
    for (r, lanes) in intermediate.iter().enumerate() {
        let start = at + r * stride;
        if let Some(line) = out.get_mut(start..start + 8) {
            let values = one(*lanes, ROW_ROUND, 17);
            for (o, v) in line.iter_mut().zip(values) {
                *o = sample(v);
            }
        }
    }
}

/// The full transform of a block whose non-zero coefficients all lie in its top-left 4 × 4
/// (a sequential block of at most ten coefficients): the same arithmetic with the zero inputs
/// left out, so columns 4–7 of the column pass are zero and the row pass reads four inputs.
#[inline]
fn sparse(x: &[i32; 64], out: &mut [u8], at: usize, stride: usize) {
    let mut intermediate = [[0_i32; 4]; 8];
    {
        let mut inputs = x.as_chunks::<8>().0.iter();
        let mut row = || inputs.next().unwrap_or(&[0; 8]);
        let (r0, r1, r2, r3) = (row(), row(), row(), row());
        let [o0, o1, o2, o3, o4, o5, o6, o7] = &mut intermediate;
        let columns = r0.iter().zip(r1).zip(r2).zip(r3).take(4);
        let outputs = o0
            .iter_mut()
            .zip(o1.iter_mut())
            .zip(o2.iter_mut())
            .zip(o3.iter_mut())
            .zip(o4.iter_mut())
            .zip(o5.iter_mut())
            .zip(o6.iter_mut())
            .zip(o7.iter_mut());
        for ((((a0, a1), a2), a3), out) in columns.zip(outputs) {
            let (((((((y0, y1), y2), y3), y4), y5), y6), y7) = out;
            let [v0, v1, v2, v3, v4, v5, v6, v7] =
                one([*a0, *a1, *a2, *a3, 0, 0, 0, 0], COLUMN_ROUND, 10);
            *y0 = v0;
            *y1 = v1;
            *y2 = v2;
            *y3 = v3;
            *y4 = v4;
            *y5 = v5;
            *y6 = v6;
            *y7 = v7;
        }
    }
    for (r, lanes) in intermediate.iter().enumerate() {
        let start = at + r * stride;
        if let Some(line) = out.get_mut(start..start + 8) {
            let [a0, a1, a2, a3] = *lanes;
            let values = one([a0, a1, a2, a3, 0, 0, 0, 0], ROW_ROUND, 17);
            for (o, v) in line.iter_mut().zip(values) {
                *o = sample(v);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The annex's scalar definition, written per element (the reference the lane form must
    /// equal): column `c` then row `r`.
    fn reference(x: &[i32; 64]) -> [u8; 64] {
        fn one(v: [i32; 8], round: i32, shift: u32) -> [i32; 8] {
            let w = |a: i32, b: i32| a.wrapping_add(b);
            let s = |a: i32, b: i32| a.wrapping_sub(b);
            let m = |a: i32, k: i32| a.wrapping_mul(k);
            let p = m(w(v[2], v[6]), 2217);
            let t2 = w(p, m(v[6], -7567));
            let t3 = w(p, m(v[2], 3135));
            let t0 = w(v[0], v[4]).wrapping_shl(12);
            let t1 = s(v[0], v[4]).wrapping_shl(12);
            let e0 = w(w(t0, t3), round);
            let e3 = w(s(t0, t3), round);
            let e1 = w(w(t1, t2), round);
            let e2 = w(s(t1, t2), round);
            let (a, b, c, d) = (v[7], v[5], v[3], v[1]);
            let p3 = w(a, c);
            let p4 = w(b, d);
            let p1 = w(a, d);
            let p2 = w(b, c);
            let p5 = m(w(p3, p4), 4816);
            let (a, b, c, d) = (m(a, 1223), m(b, 8410), m(c, 12586), m(d, 6149));
            let p1 = w(p5, m(p1, -3685));
            let p2 = w(p5, m(p2, -10497));
            let p3 = m(p3, -8034);
            let p4 = m(p4, -1597);
            let d = w(d, w(p1, p4));
            let c = w(c, w(p2, p3));
            let b = w(b, w(p2, p4));
            let a = w(a, w(p1, p3));
            [
                w(e0, d) >> shift,
                w(e1, c) >> shift,
                w(e2, b) >> shift,
                w(e3, a) >> shift,
                s(e3, a) >> shift,
                s(e2, b) >> shift,
                s(e1, c) >> shift,
                s(e0, d) >> shift,
            ]
        }
        let mut t = [0_i32; 64];
        for c in 0..8 {
            let col = one(std::array::from_fn(|r| x[8 * r + c]), 512, 10);
            for r in 0..8 {
                t[8 * r + c] = col[r];
            }
        }
        let mut out = [0_u8; 64];
        for r in 0..8 {
            let row = one(std::array::from_fn(|c| t[8 * r + c]), ROW_ROUND, 17);
            for c in 0..8 {
                out[8 * r + c] = row[c].clamp(0, 255) as u8;
            }
        }
        out
    }

    fn run(x: &[i32; 64], kernel: IdctKernel) -> [u8; 64] {
        let mut out = [0_u8; 64];
        idct_block(x, kernel, &mut out, 0, 8);
        out
    }

    #[test]
    fn the_lane_form_equals_the_scalar_definition_on_random_and_extreme_blocks() {
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for round in 0..20_000 {
            let mut x = [0_i32; 64];
            for v in &mut x {
                let r = next();
                *v = match round % 4 {
                    // Ordinary photographic magnitudes.
                    0 => ((r % 2048) as i32 - 1024) >> ((r >> 40) % 8),
                    // Dequantised 16-bit extremes, where the 32-bit arithmetic wraps.
                    1 => (r as i32) >> (r >> 59),
                    2 => ((r % 65536) as i32 - 32768) * ((r >> 32) % 256) as i32,
                    _ => {
                        if r % 5 == 0 {
                            (r >> 8) as i32
                        } else {
                            0
                        }
                    }
                };
            }
            assert_eq!(
                run(&x, IdctKernel::FullOrDc),
                reference(&x),
                "round {round}"
            );
        }
    }

    #[test]
    fn the_four_by_four_kernel_equals_the_full_kernel_on_its_blocks() {
        let mut state = 0x2545_F491_4F6C_DD1D_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for round in 0..20_000 {
            let mut x = [0_i32; 64];
            for r in 0..4 {
                for c in 0..4 {
                    let v = next();
                    x[8 * r + c] = if round % 2 == 0 {
                        ((v % 4096) as i32 - 2048) * ((v >> 20) % 64) as i32
                    } else {
                        v as i32
                    };
                }
            }
            assert_eq!(run(&x, IdctKernel::Full), reference(&x), "round {round}");
        }
    }

    #[test]
    fn the_dc_kernel_is_the_full_transform_of_a_dc_block_within_range() {
        for dc in -40_000..40_000 {
            let mut x = [0_i32; 64];
            x[0] = dc;
            assert_eq!(run(&x, IdctKernel::Dc), reference(&x), "{dc}");
            assert_eq!(run(&x, IdctKernel::FullOrDc), reference(&x), "{dc}");
        }
    }
}
