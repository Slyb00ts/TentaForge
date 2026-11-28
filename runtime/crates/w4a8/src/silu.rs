// =============================================================================
// File: silu.rs
// Description: The gated SiLU of one expert (§6 and §7.2 of the definition), `a = f32(silu(g) · u)` with `silu(g) = g / (1 + 2^t)` and the five-FMA `2^f` polynomial, vectorized on AVX-512, AVX2 with FMA3 and NEON, each body the definition's operations lane by lane.
// Example: gated_silu(Isa::detect(), &gate, &up, &mut a)?;
// =============================================================================

//! **Why a fused kernel.** The definition's `2^f` *is* five fused multiply-adds (§6, the
//! polynomial of ABI 45's sampled pick), so every body must fuse exactly those five and nothing
//! else. [`tenta_cpu_simd::Isa::dispatch_fused`] hands the AVX2 body a token proving FMA3 and the
//! AVX-512 and NEON bodies theirs; the scalar body (the definition itself, `f32::mul_add`) runs
//! where no fused level exists, and the tail of a row too. A fused kernel is documented as one
//! whose bits may differ between levels: not this one, because each body writes the same fused
//! operations, which round once wherever they run (`the_gated_silu_is_the_definition_on_every_level`).
//!
//! **The lanes.** `t = g · L2E`; `n = floor(t)`, `f = t − n`, `Q` the polynomial, `E = Q · 2^n`
//! with `2^n` built from `n + 127` in the exponent field; lanes with `t ≥ 128` take `+inf` and lanes
//! with `t < −32` take `+0.0` (both by an ordered compare, so a NaN lane keeps the polynomial's
//! value, which the division then turns into NaN); `D = 1 + E`, `g / D`, the NaN canonical, times
//! `u`, the NaN canonical again. Out-of-range lanes compute a meaningless `2^n` that a select
//! discards; nothing traps.

use tenta_cpu_simd::{FusedKernel, Isa};

use crate::definition::{SILU_L2E, SILU_POLYNOMIAL, gated};
use crate::{CANONICAL_NAN, W4a8Error};

/// **`out[j] = f32(silu(g[j]) · u[j])`**, NaN canonical, on the CPU's best fused level.
///
/// # Errors
///
/// Slices of different lengths.
pub fn gated_silu(isa: Isa, g: &[f32], u: &[f32], out: &mut [f32]) -> Result<(), W4a8Error> {
    crate::check_float_mode()?;
    if u.len() != g.len() || out.len() != g.len() {
        return Err(W4a8Error::Length {
            what: "the gated SiLU's operands",
            got: u.len().min(out.len()),
            needed: g.len(),
        });
    }
    isa.dispatch_fused(Gated { g, u, out });
    Ok(())
}

struct Gated<'a, 'o> {
    g: &'a [f32],
    u: &'a [f32],
    out: &'o mut [f32],
}

fn scalar_from(g: &[f32], u: &[f32], out: &mut [f32]) {
    for ((o, g), u) in out.iter_mut().zip(g).zip(u) {
        *o = gated(*g, *u);
    }
}

impl FusedKernel for Gated<'_, '_> {
    type Output = ();

    #[inline(always)]
    fn scalar(self) {
        scalar_from(self.g, self.u, self.out);
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx512(self, t: tenta_cpu_simd::Avx512) {
        let [c1, c2, c3, c4, c5] = SILU_POLYNOMIAL.map(|bits| t.f32x16_splat(f32::from_bits(bits)));
        let l2e = t.f32x16_splat(SILU_L2E);
        let one = t.f32x16_splat(1.0);
        let zero = t.f32x16_splat(0.0);
        let inf = t.f32x16_splat(f32::INFINITY);
        let high = t.f32x16_splat(128.0);
        let low = t.f32x16_splat(-32.0);
        let bias = t.i32x16_splat(127);
        let nan = t.f32x16_splat(f32::from_bits(CANONICAL_NAN));
        let (g_chunks, g_tail) = self.g.as_chunks::<16>();
        let (u_chunks, u_tail) = self.u.as_chunks::<16>();
        let (o_chunks, o_tail) = self.out.as_chunks_mut::<16>();
        for ((g, u), o) in g_chunks.iter().zip(u_chunks).zip(o_chunks) {
            let g = t.f32x16_load(g);
            let u = t.f32x16_load(u);
            let tt = g * l2e;
            let n = tt.floor();
            let f = tt - n;
            let q = c5
                .fused_mul_add(f, c4)
                .fused_mul_add(f, c3)
                .fused_mul_add(f, c2)
                .fused_mul_add(f, c1)
                .fused_mul_add(f, one);
            let power = (n.to_i32_truncated() + bias).shift_left(23).as_f32_bits();
            let e = q * power;
            let e = tt.ge_mask(high).select(inf, e);
            let e = tt.lt_mask(low).select(zero, e);
            let s = g / (one + e);
            let s = s.unordered(s).select(nan, s);
            let a = s * u;
            a.unordered(a).select(nan, a).store(o);
        }
        scalar_from(g_tail, u_tail, o_tail);
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx2_fma(self, fused: tenta_cpu_simd::Avx2Fma) {
        let t = fused.avx2();
        let [c1, c2, c3, c4, c5] = SILU_POLYNOMIAL.map(|bits| t.f32x8_splat(f32::from_bits(bits)));
        let l2e = t.f32x8_splat(SILU_L2E);
        let one = t.f32x8_splat(1.0);
        let zero = t.f32x8_splat(0.0);
        let inf = t.f32x8_splat(f32::INFINITY);
        let high = t.f32x8_splat(128.0);
        let low = t.f32x8_splat(-32.0);
        let bias = t.i32x8_splat(127);
        let nan = t.f32x8_splat(f32::from_bits(CANONICAL_NAN));
        let fma = |a, b, c| fused.f32x8_fused_mul_add(a, b, c);
        let (g_chunks, g_tail) = self.g.as_chunks::<8>();
        let (u_chunks, u_tail) = self.u.as_chunks::<8>();
        let (o_chunks, o_tail) = self.out.as_chunks_mut::<8>();
        for ((g, u), o) in g_chunks.iter().zip(u_chunks).zip(o_chunks) {
            let g = t.f32x8_load(g);
            let u = t.f32x8_load(u);
            let tt = g * l2e;
            let n = tt.floor();
            let f = tt - n;
            let q = fma(fma(fma(fma(fma(c5, f, c4), f, c3), f, c2), f, c1), f, one);
            let power = (n.to_i32_truncated() + bias).shift_left(23).as_f32_bits();
            let e = q * power;
            let e = tt.ge_mask(high).select(inf, e);
            let e = tt.lt_mask(low).select(zero, e);
            let s = g / (one + e);
            let s = s.unordered(s).select(nan, s);
            let a = s * u;
            a.unordered(a).select(nan, a).store(o);
        }
        scalar_from(g_tail, u_tail, o_tail);
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn neon(self, t: tenta_cpu_simd::Neon) {
        let [c1, c2, c3, c4, c5] = SILU_POLYNOMIAL.map(|bits| t.f32x4_splat(f32::from_bits(bits)));
        let l2e = t.f32x4_splat(SILU_L2E);
        let one = t.f32x4_splat(1.0);
        let zero = t.f32x4_splat(0.0);
        let inf = t.f32x4_splat(f32::INFINITY);
        let high = t.f32x4_splat(128.0);
        let low = t.f32x4_splat(-32.0);
        let bias = tenta_cpu_simd::neon::ByteDot::i32x4_splat(t, 127);
        let nan = t.f32x4_splat(f32::from_bits(CANONICAL_NAN));
        let fma = |a, b, c| t.f32x4_fused_mul_add(a, b, c);
        let (g_chunks, g_tail) = self.g.as_chunks::<4>();
        let (u_chunks, u_tail) = self.u.as_chunks::<4>();
        let (o_chunks, o_tail) = self.out.as_chunks_mut::<4>();
        for ((g, u), o) in g_chunks.iter().zip(u_chunks).zip(o_chunks) {
            let g = t.f32x4_load(g);
            let u = t.f32x4_load(u);
            let tt = g * l2e;
            let n = tt.floor();
            let f = tt - n;
            let q = fma(fma(fma(fma(fma(c5, f, c4), f, c3), f, c2), f, c1), f, one);
            let power = (n.to_i32_truncated() + bias)
                .shift_left::<23>()
                .as_f32_bits();
            let e = q * power;
            let e = tt.ge_mask(high).select(inf, e);
            let e = tt.lt_mask(low).select(zero, e);
            let s = g / (one + e);
            let s = s.unordered(s).select(nan, s);
            let a = s * u;
            a.unordered(a).select(nan, a).store(o);
        }
        scalar_from(g_tail, u_tail, o_tail);
    }
}
