// =============================================================================
// File: neon.rs
// Description: The aarch64 NEON lane types (stub for CG0): four f32 lanes with bounds-checked loads and stores and unfused arithmetic. Compiled on aarch64 only; run by the agent on that hardware.
// Example: let x = t.f32x4_load(chunk); (acc + x * w).store(out);
// =============================================================================

//! **Stub.** The readiness packet plans NEON variants for the M4 CPU cell (CG5, TF-P02-069
//! practice: compiled and tested on aarch64 by the agent with that hardware). CG0 provides the
//! token, the `#[target_feature]` entry and this minimal lane type so the shape is fixed; it is
//! cross-checked with `cargo check --target aarch64-unknown-linux-gnu` and has not run here.
//!
//! **Note for bit-exact kernels.** `vmaxq_f32`/`vminq_f32` propagate NaN, unlike x86 `MAXPS`;
//! neither is offered here until a consumer specifies which rule it needs.
#![cfg(target_arch = "aarch64")]

use std::arch::aarch64::{
    float32x4_t, uint16x8_t, vaddq_f32, vdupq_n_f32, vld1q_f32, vmaxvq_u32, vmulq_f32, vst1q_f32,
    vst1q_u16, vsubq_f32,
};

use crate::isa::Neon;

/// Four `f32` lanes in one NEON register.
///
/// Code outside the crate cannot make one from a register (only a token's methods can):
///
/// ```compile_fail,E0423
/// # use std::arch::aarch64::*;
/// let forged = tenta_cpu_simd::neon::F32x4(unsafe { vdupq_n_f32(0.0) });
/// ```
#[derive(Clone, Copy, Debug)]
pub struct F32x4(pub(crate) float32x4_t);

impl Neon {
    /// Every lane set to `value`.
    #[inline(always)]
    #[must_use]
    pub fn f32x4_splat(self, value: f32) -> F32x4 {
        // SAFETY: Advanced SIMD, which `self` proves.
        F32x4(unsafe { vdupq_n_f32(value) })
    }

    /// Four lanes from an array.
    #[inline(always)]
    #[must_use]
    pub fn f32x4_load(self, source: &[f32; 4]) -> F32x4 {
        // SAFETY: Advanced SIMD (`self`); `vld1q_f32` reads exactly the 16 bytes of `source` and
        // needs only element alignment, which `&[f32; 4]` has.
        F32x4(unsafe { vld1q_f32(source.as_ptr()) })
    }

    /// **Eight IEEE halves as `f32`, exactly**, the low four and the high four: the `FCVTL` and `FCVTL2` instructions. Every half converts to the `f32` of the same value
    /// (subnormals included, under the default `FPCR` of every aarch64 process the crate runs in); a NaN comes out quiet, as `VCVTPH2PS` answers it.
    #[inline(always)]
    #[must_use]
    pub fn f32x8_from_f16(self, source: &[u16; 8]) -> (F32x4, F32x4) {
        // SAFETY: Advanced SIMD (`self`); `vld1q_u16` reads exactly the 16 bytes of `source` and needs only element alignment, which `&[u16; 8]` has.
        let halves = unsafe { std::arch::aarch64::vld1q_u16(source.as_ptr()) };
        let (mut low, mut high): (float32x4_t, float32x4_t);
        // SAFETY: `FCVTL` and `FCVTL2` (written out: the half-precision vector types are not stable in Rust): base Advanced SIMD and floating point, proven by `self`; they
        // read one vector register and write two and touch no memory; a signalling NaN sets the cumulative invalid-operation bit of `FPSR`, so the flags are not declared preserved.
        unsafe {
            std::arch::asm!(
                "fcvtl {low:v}.4s, {halves:v}.4h",
                "fcvtl2 {high:v}.4s, {halves:v}.8h",
                halves = in(vreg) halves,
                // written before `halves` is read a second time: an early-clobber output, never `lateout`, which may share the input's register
                low = out(vreg) low,
                high = lateout(vreg) high,
                options(pure, nomem, nostack),
            );
        }
        (F32x4(low), F32x4(high))
    }

    /// **Eight `f32` as IEEE halves, round to nearest even**, bit for bit `tenta_quant::f32_to_fp16`: the `FCVTN` and `FCVTN2`
    /// instructions under the default `FPCR` of every aarch64 process the crate runs in (round to nearest even, no flush to zero,
    /// no default NaN), the NaN lanes overwritten as the function answers them (the instruction keeps a NaN's top payload bits;
    /// the definition answers the sign with `0x7e00`).
    #[inline(always)]
    #[must_use]
    pub fn f16_bits(self, low: F32x4, high: F32x4) -> [u16; 8] {
        let halves: uint16x8_t;
        // SAFETY: `FCVTN` and `FCVTN2` (written out: the half-precision vector types are not stable in Rust): base Advanced SIMD
        // and floating point, proven by `self`; they read two vector registers and write one and touch no memory. `FCVTN2`
        // writes the upper half of the register `FCVTN` wrote and keeps its lower half, inside the one template; `high` is
        // read after the output's first write, so the output is `out` (never sharing an input's register), not `lateout`. An inexact or
        // overflowing conversion sets cumulative bits of `FPSR`, so the flags are not declared preserved.
        unsafe {
            std::arch::asm!(
                "fcvtn {halves:v}.4h, {low:v}.4s",
                "fcvtn2 {halves:v}.8h, {high:v}.4s",
                low = in(vreg) low.0,
                high = in(vreg) high.0,
                halves = out(vreg) halves,
                options(pure, nomem, nostack),
            );
        }
        let mut out = [0_u16; 8];
        // SAFETY: Advanced SIMD (`self`); `vst1q_u16` writes exactly the 16 bytes of `out`.
        unsafe { vst1q_u16(out.as_mut_ptr(), halves) };
        // the NaN lanes (unordered with themselves), overwritten with the definition's quiet half
        // SAFETY: Advanced SIMD (`self`); a lane operation on registers, no memory.
        let low_equal = unsafe { vceqq_f32(low.0, low.0) };
        // SAFETY: Advanced SIMD (`self`); a lane operation on registers, no memory.
        let high_equal = unsafe { vceqq_f32(high.0, high.0) };
        // SAFETY: Advanced SIMD (`self`); a lane operation on registers, no memory.
        let low_nan = unsafe { vmvnq_u32(low_equal) };
        // SAFETY: Advanced SIMD (`self`); a lane operation on registers, no memory.
        let high_nan = unsafe { vmvnq_u32(high_equal) };
        // SAFETY: Advanced SIMD (`self`); a lane operation on registers, no memory.
        let either = unsafe { vorrq_u32(low_nan, high_nan) };
        // SAFETY: Advanced SIMD (`self`); a lane operation on registers, no memory.
        let unordered = unsafe { vmaxvq_u32(either) };
        if unordered != 0 {
            let (mut first, mut second) = ([0.0_f32; 4], [0.0_f32; 4]);
            low.store(&mut first);
            high.store(&mut second);
            for (half, source) in out.iter_mut().zip(first.into_iter().chain(second)) {
                if source.is_nan() {
                    *half = ((source.to_bits() >> 16) & 0x8000) as u16 | 0x7e00;
                }
            }
        }
        out
    }
}

impl Neon {
    /// **Sixteen offset-binary bytes as signed codes**: `byte ^ 0x80` each (`EOR` with `0x80` in every lane), a resident `Q8`
    /// block's stored code `c + 128` back to `c`. Pure bit operation: any input's bytes come out as the scalar XOR's.
    #[inline(always)]
    #[must_use]
    pub fn flip_high_bits16(self, source: &[u8; 16]) -> [i8; 16] {
        use std::arch::aarch64::{vdupq_n_u8, veorq_u8, vld1q_u8, vreinterpretq_s8_u8, vst1q_s8};
        // SAFETY: Advanced SIMD (`self`); the load reads exactly the 16 bytes of `source`.
        let bytes = unsafe { vld1q_u8(source.as_ptr()) };
        // SAFETY: Advanced SIMD (`self`); a register broadcast.
        let high_bits = unsafe { vdupq_n_u8(0x80) };
        // SAFETY: Advanced SIMD (`self`); a register operation.
        let flipped = unsafe { veorq_u8(bytes, high_bits) };
        // SAFETY: as above, a reinterpretation of the register's bits.
        let flipped = unsafe { vreinterpretq_s8_u8(flipped) };
        let mut out = [0_i8; 16];
        // SAFETY: Advanced SIMD (`self`); the store writes exactly the 16 bytes of `out`.
        unsafe { vst1q_s8(out.as_mut_ptr(), flipped) };
        out
    }

    /// **Two 16-byte runs interleaved by eight-byte words**: `([a[0..8], b[0..8]], [a[8..16], b[8..16]])`, the `ZIP1` and
    /// `ZIP2` instructions over 64-bit lanes. Pure data movement: any input's bytes come out unchanged.
    #[inline(always)]
    #[must_use]
    pub fn zip_words8(self, a: &[i8; 16], b: &[i8; 16]) -> ([i8; 16], [i8; 16]) {
        use std::arch::aarch64::{
            vld1q_s8, vreinterpretq_s8_u64, vreinterpretq_u64_s8, vst1q_s8, vzip1q_u64, vzip2q_u64,
        };
        // SAFETY: Advanced SIMD (`self`); each load reads exactly the 16 bytes of its array.
        let a = unsafe { vld1q_s8(a.as_ptr()) };
        // SAFETY: as above.
        let b = unsafe { vld1q_s8(b.as_ptr()) };
        // SAFETY: Advanced SIMD (`self`); a reinterpretation of the register's bits.
        let a = unsafe { vreinterpretq_u64_s8(a) };
        // SAFETY: as above.
        let b = unsafe { vreinterpretq_u64_s8(b) };
        let (mut low, mut high) = ([0_i8; 16], [0_i8; 16]);
        // SAFETY: Advanced SIMD (`self`); lane permutations and reinterpretations of registers.
        let first = unsafe { vzip1q_u64(a, b) };
        // SAFETY: as above.
        let second = unsafe { vzip2q_u64(a, b) };
        // SAFETY: as above.
        let first = unsafe { vreinterpretq_s8_u64(first) };
        // SAFETY: as above.
        let second = unsafe { vreinterpretq_s8_u64(second) };
        // SAFETY: Advanced SIMD (`self`); the store writes exactly the 16 bytes of `low`.
        unsafe { vst1q_s8(low.as_mut_ptr(), first) };
        // SAFETY: as above, `high`.
        unsafe { vst1q_s8(high.as_mut_ptr(), second) };
        (low, high)
    }
}

impl F32x4 {
    /// All four lanes into an array.
    #[inline(always)]
    pub fn store(self, destination: &mut [f32; 4]) {
        // SAFETY: Advanced SIMD (this value); writes exactly the 16 bytes of `destination`.
        unsafe { vst1q_f32(destination.as_mut_ptr(), self.0) }
    }

    /// The lanes as an array.
    #[inline(always)]
    #[must_use]
    pub fn to_array(self) -> [f32; 4] {
        let mut out = [0.0; 4];
        self.store(&mut out);
        out
    }
}

impl std::ops::Add for F32x4 {
    type Output = F32x4;

    /// Lane-wise `self + rhs`, one rounding.
    #[inline(always)]
    fn add(self, rhs: F32x4) -> F32x4 {
        // SAFETY: Advanced SIMD, proven by this value's existence.
        F32x4(unsafe { vaddq_f32(self.0, rhs.0) })
    }
}

impl std::ops::Sub for F32x4 {
    type Output = F32x4;

    /// Lane-wise `self - rhs`, one rounding.
    #[inline(always)]
    fn sub(self, rhs: F32x4) -> F32x4 {
        // SAFETY: Advanced SIMD, proven by this value's existence.
        F32x4(unsafe { vsubq_f32(self.0, rhs.0) })
    }
}

impl std::ops::Mul for F32x4 {
    type Output = F32x4;

    /// Lane-wise `self × rhs`, one rounding (never fused).
    #[inline(always)]
    fn mul(self, rhs: F32x4) -> F32x4 {
        // SAFETY: Advanced SIMD, proven by this value's existence.
        F32x4(unsafe { vmulq_f32(self.0, rhs.0) })
    }
}

// ------------------------------------------------------------------------------------------------
// The graph kernels' lane operations (TF-P02-082): little-endian byte loads and stores, windows,
// the x86-shaped `max`, comparisons, selects and the even lanes, so a kernel body written once over
// the lane type runs on NEON with the same bits as on AVX2.
// ------------------------------------------------------------------------------------------------

use std::arch::aarch64::{
    uint32x4_t, vandq_u32, vbslq_f32, vceqq_f32, vcgtq_f32, vcleq_f32, vld1q_u8, vmvnq_u32,
    vorrq_u32, vreinterpretq_f32_u8, vreinterpretq_u8_f32, vst1q_u8, vuzp1q_f32,
};

/// A lane mask of four 32-bit all-ones or all-zeros lanes.
///
/// Code outside the crate cannot make one from a register:
///
/// ```compile_fail,E0423
/// # use std::arch::aarch64::*;
/// let forged = tenta_cpu_simd::neon::Mask4(unsafe { vdupq_n_u32(0) });
/// ```
#[derive(Clone, Copy, Debug)]
pub struct Mask4(pub(crate) uint32x4_t);

impl Neon {
    /// Four little-endian `f32` values from 16 bytes.
    #[inline(always)]
    #[must_use]
    pub fn f32x4_load_le_bytes(self, source: &[u8; 16]) -> F32x4 {
        // SAFETY: Advanced SIMD (`self`); reads exactly the 16 bytes of `source`; every bit
        // pattern is an `f32`, and aarch64 Linux and macOS are little-endian.
        let raw = unsafe { vld1q_u8(source.as_ptr()) };
        // SAFETY: Advanced SIMD (`self`); a bit cast.
        F32x4(unsafe { vreinterpretq_f32_u8(raw) })
    }

    /// Four lanes of a row of little-endian `f32` values: lane `k` is element `start + k` where
    /// the row has it, `fill` elsewhere. An edge is assembled in a stack array.
    #[inline(always)]
    #[must_use]
    pub fn f32x4_load_le_window(self, row: &[u8], start: isize, fill: f32) -> F32x4 {
        if let Ok(from) = usize::try_from(start)
            && let Some(chunk) = row.get(from * 4..).and_then(<[u8]>::first_chunk::<16>)
        {
            return self.f32x4_load_le_bytes(chunk);
        }
        let mut lanes = [fill; 4];
        for (k, lane) in lanes.iter_mut().enumerate() {
            let Some(element) = start.checked_add(k as isize) else {
                continue;
            };
            if let Ok(element) = usize::try_from(element)
                && let Some(bytes) = row.get(element * 4..).and_then(<[u8]>::first_chunk::<4>)
            {
                *lane = f32::from_le_bytes(*bytes);
            }
        }
        self.f32x4_load(&lanes)
    }
}

impl F32x4 {
    /// `self * rhs[LANE]`: every lane multiplied by one lane of `rhs` (`FMUL` by element), one rounding, never fused with a
    /// following add.
    #[inline(always)]
    #[must_use]
    pub fn mul_lane<const LANE: i32>(self, rhs: F32x4) -> F32x4 {
        // SAFETY: Advanced SIMD, proven by this value's existence; `LANE` is checked at compile time to be 0 to 3.
        F32x4(unsafe { std::arch::aarch64::vmulq_laneq_f32::<LANE>(self.0, rhs.0) })
    }

    /// The four lanes as 16 little-endian bytes.
    #[inline(always)]
    pub fn store_le_bytes(self, destination: &mut [u8; 16]) {
        // SAFETY: Advanced SIMD (this value); writes exactly the 16 bytes of `destination`.
        let raw = unsafe { vreinterpretq_u8_f32(self.0) };
        // SAFETY: as above.
        unsafe { vst1q_u8(destination.as_mut_ptr(), raw) }
    }

    /// `self` where `self > rhs`, else `rhs`: x86 `MAXPS(self, rhs)` (`rhs` for a NaN and for equal
    /// values, so `±0.0` and NaN follow the same rule as on AVX2).
    #[inline(always)]
    #[must_use]
    pub fn max(self, rhs: F32x4) -> F32x4 {
        // SAFETY: Advanced SIMD, proven by this value's existence.
        let greater = unsafe { vcgtq_f32(self.0, rhs.0) };
        // SAFETY: as above.
        F32x4(unsafe { vbslq_f32(greater, self.0, rhs.0) })
    }

    /// Lanes where `!(self <= rhs)`: `self > rhs`, or either operand is NaN.
    #[inline(always)]
    #[must_use]
    pub fn gt_or_unordered(self, rhs: F32x4) -> Mask4 {
        // SAFETY: Advanced SIMD, proven by this value's existence.
        let le = unsafe { vcleq_f32(self.0, rhs.0) };
        // SAFETY: as above.
        Mask4(unsafe { vmvnq_u32(le) })
    }

    /// Lanes where either operand is NaN.
    #[inline(always)]
    #[must_use]
    pub fn unordered(self, rhs: F32x4) -> Mask4 {
        // SAFETY: Advanced SIMD, proven by this value's existence. A lane compares equal to
        // itself unless it is NaN.
        let a = unsafe { vceqq_f32(self.0, self.0) };
        // SAFETY: as above.
        let b = unsafe { vceqq_f32(rhs.0, rhs.0) };
        // SAFETY: as above.
        let both = unsafe { vandq_u32(a, b) };
        // SAFETY: as above.
        Mask4(unsafe { vmvnq_u32(both) })
    }

    /// The even lanes of the eight values `self ++ high`: `[s0, s2, h0, h2]`.
    #[inline(always)]
    #[must_use]
    pub fn even_lanes(self, high: F32x4) -> F32x4 {
        // SAFETY: Advanced SIMD, proven by this value's existence.
        F32x4(unsafe { vuzp1q_f32(self.0, high.0) })
    }
}

impl Mask4 {
    /// Lanes set in either mask.
    #[inline(always)]
    #[must_use]
    pub fn or(self, rhs: Mask4) -> Mask4 {
        // SAFETY: Advanced SIMD, proven by this value's existence.
        Mask4(unsafe { vorrq_u32(self.0, rhs.0) })
    }

    /// `if_true` where the mask is set, else `if_false`, bit for bit.
    #[inline(always)]
    #[must_use]
    pub fn select(self, if_true: F32x4, if_false: F32x4) -> F32x4 {
        // SAFETY: Advanced SIMD, proven by this value's existence.
        F32x4(unsafe { vbslq_f32(self.0, if_true.0, if_false.0) })
    }
}

// ------------------------------------------------------------------------------------------------
// Byte lanes for integer dot products (quantised weights against quantised activations)
// ------------------------------------------------------------------------------------------------

use std::arch::aarch64::{
    int8x16_t, int32x4_t, vaddq_s32, vaddvq_s32, vdupq_n_s32, vget_low_s8, vld1q_s8, vmull_high_s8,
    vmull_s8, vmulq_s32, vpadalq_s16,
};

use crate::isa::NeonDot;

/// Sixteen signed bytes in one NEON register.
///
/// ```compile_fail,E0423
/// # use std::arch::aarch64::*;
/// let forged = tenta_cpu_simd::neon::I8x16(unsafe { vdupq_n_s8(0) });
/// ```
#[derive(Clone, Copy, Debug)]
pub struct I8x16(pub(crate) int8x16_t);

/// Four `i32` lanes in one NEON register.
///
/// ```compile_fail,E0423
/// # use std::arch::aarch64::*;
/// let forged = tenta_cpu_simd::neon::I32x4(unsafe { vdupq_n_s32(0) });
/// ```
#[derive(Clone, Copy, Debug)]
pub struct I32x4(pub(crate) int32x4_t);

/// What a token must offer for the integer dot kernels: the lane loads and the byte multiply-accumulate, whether by `SDOT` ([`NeonDot`]) or by widening multiplies
/// and pairwise adds ([`Neon`]). Both give the same `i32` lanes, because integer sums do not depend on their grouping and a byte product fits sixteen bits.
pub trait ByteDot: Copy {
    /// Sixteen signed bytes from an array: the length is the type.
    fn i8x16_load(self, source: &[i8; 16]) -> I8x16;

    /// Every lane set to `value`.
    fn i32x4_splat(self, value: i32) -> I32x4;

    /// Lane `i` of the result is `acc[i] + a[4i]·b[4i] + a[4i+1]·b[4i+1] + a[4i+2]·b[4i+2] + a[4i+3]·b[4i+3]` (wrapping `i32`).
    fn dot_acc(self, acc: I32x4, a: I8x16, b: I8x16) -> I32x4;
}

impl ByteDot for Neon {
    #[inline(always)]
    fn i8x16_load(self, source: &[i8; 16]) -> I8x16 {
        // SAFETY: Advanced SIMD (`self`); the load reads exactly the 16 bytes of `source`.
        I8x16(unsafe { vld1q_s8(source.as_ptr()) })
    }

    #[inline(always)]
    fn i32x4_splat(self, value: i32) -> I32x4 {
        // SAFETY: Advanced SIMD (`self`).
        I32x4(unsafe { vdupq_n_s32(value) })
    }

    #[inline(always)]
    fn dot_acc(self, acc: I32x4, a: I8x16, b: I8x16) -> I32x4 {
        // SAFETY: Advanced SIMD (`self`): the low half.
        let a_low = unsafe { vget_low_s8(a.0) };
        // SAFETY: as above.
        let b_low = unsafe { vget_low_s8(b.0) };
        // SAFETY: Advanced SIMD (`self`): the widening byte multiply of the low halves (`SMULL`).
        let low = unsafe { vmull_s8(a_low, b_low) };
        // SAFETY: as above.
        let high = unsafe { vmull_high_s8(a.0, b.0) };
        // SAFETY: Advanced SIMD (`self`): the pairwise add of sixteen-bit lanes into the thirty-two-bit accumulator (`SADALP`).
        let acc = unsafe { vpadalq_s16(acc.0, low) };
        // SAFETY: as above.
        I32x4(unsafe { vpadalq_s16(acc, high) })
    }
}

impl ByteDot for NeonDot {
    #[inline(always)]
    fn i8x16_load(self, source: &[i8; 16]) -> I8x16 {
        self.neon().i8x16_load(source)
    }

    #[inline(always)]
    fn i32x4_splat(self, value: i32) -> I32x4 {
        self.neon().i32x4_splat(value)
    }

    #[inline(always)]
    fn dot_acc(self, acc: I32x4, a: I8x16, b: I8x16) -> I32x4 {
        let mut out = acc.0;
        // SAFETY: `SDOT` (written out because the `vdotq_s32` intrinsic was not inlined into the kernel and became a call per instruction): Advanced SIMD and
        // the byte dot product, proven by `self`; it reads and writes only its three vector registers, touches no memory and no flags.
        unsafe {
            std::arch::asm!(
                ".arch_extension dotprod",
                "sdot {acc:v}.4s, {a:v}.16b, {b:v}.16b",
                acc = inout(vreg) out,
                a = in(vreg) a.0,
                b = in(vreg) b.0,
                options(pure, nomem, nostack, preserves_flags),
            );
        }
        I32x4(out)
    }
}

impl std::ops::Add for I32x4 {
    type Output = I32x4;

    /// Lane-wise `self + rhs` (wrapping).
    #[inline(always)]
    fn add(self, rhs: I32x4) -> I32x4 {
        // SAFETY: Advanced SIMD, proven by this value's existence.
        I32x4(unsafe { vaddq_s32(self.0, rhs.0) })
    }
}

impl std::ops::Sub for I32x4 {
    type Output = I32x4;

    /// Lane-wise `self - rhs` (wrapping).
    #[inline(always)]
    fn sub(self, rhs: I32x4) -> I32x4 {
        // SAFETY: Advanced SIMD, proven by this value's existence.
        I32x4(unsafe { vsubq_s32(self.0, rhs.0) })
    }
}

impl I32x4 {
    /// Lane-wise low 32 bits of `self × rhs` (wrapping).
    #[inline(always)]
    #[must_use]
    pub fn mul_lo(self, rhs: I32x4) -> I32x4 {
        // SAFETY: Advanced SIMD, proven by this value's existence.
        I32x4(unsafe { vmulq_s32(self.0, rhs.0) })
    }

    /// The sum of the four lanes (wrapping): a plain integer addition in any order.
    #[inline(always)]
    #[must_use]
    pub fn horizontal_sum(self) -> i32 {
        // SAFETY: Advanced SIMD, proven by this value's existence.
        unsafe { vaddvq_s32(self.0) }
    }
}

// ------------------------------------------------------------------------------------------------
// Integer matrix multiply (SMMLA) and the lane operations the pair kernels finish with
// ------------------------------------------------------------------------------------------------

use std::arch::aarch64::{vcvtq_f32_s32, vld1q_s32, vshlq_n_s32, vst1q_s32, vsubq_s32};

use crate::isa::NeonMm;

impl ByteDot for NeonMm {
    #[inline(always)]
    fn i8x16_load(self, source: &[i8; 16]) -> I8x16 {
        self.dot().neon().i8x16_load(source)
    }

    #[inline(always)]
    fn i32x4_splat(self, value: i32) -> I32x4 {
        self.dot().neon().i32x4_splat(value)
    }

    #[inline(always)]
    fn dot_acc(self, acc: I32x4, a: I8x16, b: I8x16) -> I32x4 {
        self.dot().dot_acc(acc, a, b)
    }
}

impl NeonDot {
    /// `acc[i]` plus the dot of the four bytes `i` of `a` with the four bytes `LANE` of `b` (`SDOT` by element): `a` carries four outputs' four bytes, `b` four groups of four activation bytes, and the group
    /// `LANE` is applied to all four outputs at once. Integer sums, so the grouping of the products does not matter.
    #[inline(always)]
    #[must_use]
    pub fn dot_lane<const LANE: i32>(self, acc: I32x4, a: I8x16, b: I8x16) -> I32x4 {
        let mut out = acc.0;
        // SAFETY: `SDOT` by element (written out like `dot_acc`): Advanced SIMD and the byte dot product, proven by `self`; it reads and writes only its three vector registers, touches no memory and no flags.
        unsafe {
            std::arch::asm!(
                ".arch_extension dotprod",
                "sdot {acc:v}.4s, {a:v}.16b, {b:v}.4b[{lane}]",
                acc = inout(vreg) out,
                a = in(vreg) a.0,
                b = in(vreg) b.0,
                lane = const LANE,
                options(pure, nomem, nostack, preserves_flags),
            );
        }
        I32x4(out)
    }

    /// Four `i32` lanes from an array.
    #[inline(always)]
    #[must_use]
    pub fn i32x4_load(self, source: &[i32; 4]) -> I32x4 {
        // SAFETY: Advanced SIMD (`self`); reads exactly the 16 bytes of `source`.
        I32x4(unsafe { vld1q_s32(source.as_ptr()) })
    }

    /// Four `f32` lanes from an array.
    #[inline(always)]
    #[must_use]
    pub fn f32x4_load(self, source: &[f32; 4]) -> F32x4 {
        self.neon().f32x4_load(source)
    }

    /// Every lane set to `value`.
    #[inline(always)]
    #[must_use]
    pub fn f32x4_splat(self, value: f32) -> F32x4 {
        self.neon().f32x4_splat(value)
    }
}

impl NeonMm {
    /// **A 2 × 2 tile of byte dot products**: `a` holds two rows of eight signed bytes (bytes 0..8 and 8..16) and `b` two more; lane `2i + j` of the result is
    /// `acc[2i + j]` plus the dot of row `i` of `a` with row `j` of `b`, in `i32` (`SMMLA`). Integer sums, so the grouping of the products does not matter.
    #[inline(always)]
    #[must_use]
    pub fn mmla(self, acc: I32x4, a: I8x16, b: I8x16) -> I32x4 {
        let mut out = acc.0;
        // SAFETY: `SMMLA` (`vmmlaq_s32` is not stable in Rust, so the one instruction is written out): Advanced SIMD and the signed integer matrix multiply,
        // proven by `self`; it reads and writes only its three vector registers (the accumulator in and out), touches no memory and no flags.
        unsafe {
            std::arch::asm!(
                ".arch_extension i8mm",
                "smmla {acc:v}.4s, {a:v}.16b, {b:v}.16b",
                acc = inout(vreg) out,
                a = in(vreg) a.0,
                b = in(vreg) b.0,
                options(pure, nomem, nostack, preserves_flags),
            );
        }
        I32x4(out)
    }

    /// Four `i32` lanes from an array.
    #[inline(always)]
    #[must_use]
    pub fn i32x4_load(self, source: &[i32; 4]) -> I32x4 {
        // SAFETY: Advanced SIMD (`self`); reads exactly the 16 bytes of `source`.
        I32x4(unsafe { vld1q_s32(source.as_ptr()) })
    }

    /// Four `f32` lanes from an array.
    #[inline(always)]
    #[must_use]
    pub fn f32x4_load(self, source: &[f32; 4]) -> F32x4 {
        self.dot().neon().f32x4_load(source)
    }
}

impl I32x4 {
    /// Each lane shifted left by `N` bits (wrapping), `N` in `0..32`.
    #[inline(always)]
    #[must_use]
    pub fn shift_left<const N: i32>(self) -> I32x4 {
        // SAFETY: Advanced SIMD, proven by this value's existence (`SHL`, an immediate shift).
        I32x4(unsafe { vshlq_n_s32::<N>(self.0) })
    }

    /// Each lane as an `f32`, rounded to nearest even exactly as `as f32` does.
    #[inline(always)]
    #[must_use]
    pub fn to_f32(self) -> F32x4 {
        // SAFETY: Advanced SIMD, proven by this value's existence (`SCVTF`, the current rounding mode, which is nearest even).
        F32x4(unsafe { vcvtq_f32_s32(self.0) })
    }

    /// All four lanes into an array.
    #[inline(always)]
    pub fn store(self, destination: &mut [i32; 4]) {
        // SAFETY: Advanced SIMD (this value); writes exactly the 16 bytes of `destination`.
        unsafe { vst1q_s32(destination.as_mut_ptr(), self.0) }
    }
}

// ------------------------------------------------------------------------------------------------
// The fused multiply-add of the encoder's f32 kernels
// ------------------------------------------------------------------------------------------------

use std::arch::aarch64::vfmaq_f32;

impl Neon {
    /// `a × b + acc` in every lane with one rounding (`FMLA`): the bits of `f32::mul_add`.
    #[inline(always)]
    #[must_use]
    pub fn f32x4_fused_mul_add(self, a: F32x4, b: F32x4, acc: F32x4) -> F32x4 {
        // SAFETY: Advanced SIMD, proven by `self`; the fused multiply-add is part of it on aarch64.
        F32x4(unsafe { vfmaq_f32(acc.0, a.0, b.0) })
    }
}

// ------------------------------------------------------------------------------------------------
// Unsigned byte lanes: loads, masks, shifts and the widening to `i32` lanes, so a kernel unpacks
// packed codes in registers with the scalar definition's integer values
// ------------------------------------------------------------------------------------------------

use std::arch::aarch64::{
    uint8x16_t, vandq_u8, vdupq_n_s8, vdupq_n_u8, vget_high_s8, vget_high_s16, vget_low_s16,
    vmovl_s8, vmovl_s16, vorrq_u8, vreinterpretq_s8_u8, vshlq_n_u8, vshlq_u8, vshrq_n_u8, vsubq_s8,
};

/// Sixteen unsigned bytes in one NEON register.
///
/// ```compile_fail,E0423
/// # use std::arch::aarch64::*;
/// let forged = tenta_cpu_simd::neon::U8x16(unsafe { vdupq_n_u8(0) });
/// ```
#[derive(Clone, Copy, Debug)]
pub struct U8x16(pub(crate) uint8x16_t);

impl Neon {
    /// Sixteen bytes from an array: the length is the type.
    #[inline(always)]
    #[must_use]
    pub fn u8x16_load(self, source: &[u8; 16]) -> U8x16 {
        // SAFETY: Advanced SIMD (`self`); the load reads exactly the 16 bytes of `source`.
        U8x16(unsafe { vld1q_u8(source.as_ptr()) })
    }

    /// Every lane set to `value`.
    #[inline(always)]
    #[must_use]
    pub fn u8x16_splat(self, value: u8) -> U8x16 {
        // SAFETY: Advanced SIMD (`self`).
        U8x16(unsafe { vdupq_n_u8(value) })
    }

    /// Every lane set to `value`.
    #[inline(always)]
    #[must_use]
    pub fn i8x16_splat(self, value: i8) -> I8x16 {
        // SAFETY: Advanced SIMD (`self`).
        I8x16(unsafe { vdupq_n_s8(value) })
    }
}

impl U8x16 {
    /// Lane-wise `self & rhs`.
    #[inline(always)]
    #[must_use]
    pub fn and(self, rhs: U8x16) -> U8x16 {
        // SAFETY: Advanced SIMD, proven by this value's existence.
        U8x16(unsafe { vandq_u8(self.0, rhs.0) })
    }

    /// Lane-wise `self | rhs`.
    #[inline(always)]
    #[must_use]
    pub fn or(self, rhs: U8x16) -> U8x16 {
        // SAFETY: Advanced SIMD, proven by this value's existence.
        U8x16(unsafe { vorrq_u8(self.0, rhs.0) })
    }

    /// Each lane `>> N` (logical), `N` in `1..=8`: `u8 >> N`, zero at eight.
    #[inline(always)]
    #[must_use]
    pub fn shift_right<const N: i32>(self) -> U8x16 {
        // SAFETY: Advanced SIMD, proven by this value's existence (`USHR`, an immediate the intrinsic holds to 1..=8).
        U8x16(unsafe { vshrq_n_u8::<N>(self.0) })
    }

    /// Each lane `<< N` (the bits past eight dropped), `N` in `0..=7`: `u8 << N`, wrapping.
    #[inline(always)]
    #[must_use]
    pub fn shift_left<const N: i32>(self) -> U8x16 {
        // SAFETY: Advanced SIMD, proven by this value's existence (`SHL`, an immediate the intrinsic holds to 0..=7).
        U8x16(unsafe { vshlq_n_u8::<N>(self.0) })
    }

    /// Each lane `>> bits` (logical) for a shift known only at run time: `u8 >> bits` for `bits` in `0..8`, zero for
    /// eight or more (a shift of a `u8` by eight or more has no scalar value; every bit has left the lane).
    #[inline(always)]
    #[must_use]
    pub fn shift_right_by(self, bits: u32) -> U8x16 {
        // `USHL` by a negative count shifts right; a count of -8 or less clears the lane
        let count = -(bits.min(8) as i8);
        // SAFETY: Advanced SIMD, proven by this value's existence.
        let counts = unsafe { vdupq_n_s8(count) };
        // SAFETY: Advanced SIMD, proven by this value's existence.
        U8x16(unsafe { vshlq_u8(self.0, counts) })
    }

    /// The same sixteen bytes read as signed (`u8 as i8`, a bit cast).
    #[inline(always)]
    #[must_use]
    pub fn as_i8(self) -> I8x16 {
        // SAFETY: Advanced SIMD, proven by this value's existence; a bit cast.
        I8x16(unsafe { vreinterpretq_s8_u8(self.0) })
    }

    /// All sixteen lanes into an array.
    #[inline(always)]
    pub fn store(self, destination: &mut [u8; 16]) {
        // SAFETY: Advanced SIMD (this value); writes exactly the 16 bytes of `destination`.
        unsafe { vst1q_u8(destination.as_mut_ptr(), self.0) }
    }
}

impl I8x16 {
    /// Lane-wise `self.wrapping_sub(rhs)`.
    #[inline(always)]
    #[must_use]
    pub fn wrapping_sub(self, rhs: I8x16) -> I8x16 {
        // SAFETY: Advanced SIMD, proven by this value's existence.
        I8x16(unsafe { vsubq_s8(self.0, rhs.0) })
    }

    /// The sixteen lanes sign-extended to `i32`, four a register in lane order: element `4q + k` of the bytes is lane `k`
    /// of register `q` (`i32::from(byte)`, exact).
    #[inline(always)]
    #[must_use]
    pub fn widen_to_i32(self) -> [I32x4; 4] {
        // SAFETY: Advanced SIMD, proven by this value's existence; lanes 0..8, a split.
        let bytes_low = unsafe { vget_low_s8(self.0) };
        // SAFETY: Advanced SIMD, proven by this value's existence; lanes 8..16, a split.
        let bytes_high = unsafe { vget_high_s8(self.0) };
        // SAFETY: Advanced SIMD, proven by this value's existence; a sign extension of eight lanes.
        let low = unsafe { vmovl_s8(bytes_low) };
        // SAFETY: Advanced SIMD, proven by this value's existence; a sign extension of eight lanes.
        let high = unsafe { vmovl_s8(bytes_high) };
        // SAFETY: Advanced SIMD, proven by this value's existence; four lanes, a split.
        let part0 = unsafe { vget_low_s16(low) };
        // SAFETY: Advanced SIMD, proven by this value's existence; four lanes, a split.
        let part1 = unsafe { vget_high_s16(low) };
        // SAFETY: Advanced SIMD, proven by this value's existence; four lanes, a split.
        let part2 = unsafe { vget_low_s16(high) };
        // SAFETY: Advanced SIMD, proven by this value's existence; four lanes, a split.
        let part3 = unsafe { vget_high_s16(high) };
        // SAFETY: Advanced SIMD, proven by this value's existence; a sign extension of four lanes.
        let word0 = unsafe { vmovl_s16(part0) };
        // SAFETY: Advanced SIMD, proven by this value's existence; a sign extension of four lanes.
        let word1 = unsafe { vmovl_s16(part1) };
        // SAFETY: Advanced SIMD, proven by this value's existence; a sign extension of four lanes.
        let word2 = unsafe { vmovl_s16(part2) };
        // SAFETY: Advanced SIMD, proven by this value's existence; a sign extension of four lanes.
        let word3 = unsafe { vmovl_s16(part3) };
        [I32x4(word0), I32x4(word1), I32x4(word2), I32x4(word3)]
    }
}

#[cfg(test)]
mod byte_lane_tests {
    use super::*;

    fn token() -> Neon {
        crate::Isa::detect()
            .neon()
            .expect("every aarch64 CPU executes Advanced SIMD")
    }

    /// Every one of the 65,536 halves converts to the `f32` of its value: normals, subnormals, both zeros and infinities exactly, a NaN quiet with its payload.
    #[test]
    fn every_half_converts_to_its_exact_f32() {
        let t = token();
        let exact = |bits: u16| -> u32 {
            let sign = u32::from(bits & 0x8000) << 16;
            let exponent = i32::from((bits >> 10) & 0x1f);
            let mantissa = u32::from(bits & 0x03ff);
            match exponent {
                0x1f if mantissa != 0 => sign | 0x7fc0_0000 | (mantissa << 13),
                0x1f => sign | 0x7f80_0000,
                0 => sign | (mantissa as f32 * 2.0_f32.powi(-24)).to_bits(),
                _ => sign | (((exponent + 112) as u32) << 23) | (mantissa << 13),
            }
        };
        for first in (0..=u16::MAX).step_by(8) {
            let source: [u16; 8] = std::array::from_fn(|l| first + l as u16);
            let (low, high) = t.f32x8_from_f16(&source);
            let (mut lanes, mut upper) = ([0.0_f32; 4], [0.0_f32; 4]);
            low.store(&mut lanes);
            high.store(&mut upper);
            for (bits, lane) in source.iter().zip(lanes.into_iter().chain(upper)) {
                assert_eq!(lane.to_bits(), exact(*bits), "half {bits:#06x}");
            }
        }
    }

    /// Sixteen bytes a case: every byte value in every lane over sixteen rotations.
    fn cases() -> impl Iterator<Item = [u8; 16]> {
        (0..256_usize).map(|first| std::array::from_fn(|lane| ((first + 17 * lane) % 256) as u8))
    }

    fn bytes(value: U8x16) -> [u8; 16] {
        let mut out = [0; 16];
        value.store(&mut out);
        out
    }

    fn ints(value: [I32x4; 4]) -> [i32; 16] {
        let mut out = [0; 16];
        for (q, register) in value.iter().enumerate() {
            let mut four = [0; 4];
            register.store(&mut four);
            out[4 * q..4 * q + 4].copy_from_slice(&four);
        }
        out
    }

    /// **The loads, splats, masks and ors answer the scalar bytes**, every byte value in every lane.
    #[test]
    fn the_byte_loads_masks_and_ors_answer_the_scalar_bytes() {
        let t = token();
        for a in cases() {
            assert_eq!(bytes(t.u8x16_load(&a)), a);
            for mask in [0x00_u8, 0x03, 0x0f, 0x30, 0xf0, 0xff] {
                let m = t.u8x16_splat(mask);
                assert_eq!(bytes(t.u8x16_load(&a).and(m)), a.map(|b| b & mask));
                assert_eq!(bytes(t.u8x16_load(&a).or(m)), a.map(|b| b | mask));
            }
        }
    }

    /// **The shifts answer the scalar `u8` shifts**, the immediate ones at every count the scalar has and the run-time one
    /// from zero to eight (zero past seven).
    #[test]
    fn the_byte_shifts_answer_the_scalar_shifts() {
        let t = token();
        for a in cases() {
            let v = t.u8x16_load(&a);
            assert_eq!(bytes(v.shift_right::<1>()), a.map(|b| b >> 1));
            assert_eq!(bytes(v.shift_right::<2>()), a.map(|b| b >> 2));
            assert_eq!(bytes(v.shift_right::<4>()), a.map(|b| b >> 4));
            assert_eq!(bytes(v.shift_right::<7>()), a.map(|b| b >> 7));
            assert_eq!(bytes(v.shift_right::<8>()), [0; 16]);
            assert_eq!(bytes(v.shift_left::<0>()), a);
            assert_eq!(bytes(v.shift_left::<1>()), a.map(|b| b << 1));
            assert_eq!(bytes(v.shift_left::<4>()), a.map(|b| b << 4));
            assert_eq!(bytes(v.shift_left::<7>()), a.map(|b| b << 7));
            for bits in 0..8 {
                assert_eq!(
                    bytes(v.shift_right_by(bits)),
                    a.map(|b| b >> bits),
                    "{bits}"
                );
            }
            for bits in [8, 9, 255, u32::MAX] {
                assert_eq!(bytes(v.shift_right_by(bits)), [0; 16], "{bits}");
            }
        }
    }

    /// **The signed view, its wrapping subtraction and the widening answer `as i8`, `wrapping_sub` and `i32::from`**, every
    /// byte value against every subtrahend, in lane order.
    #[test]
    fn the_signed_bytes_subtract_and_widen_as_the_scalar() {
        let t = token();
        for a in cases() {
            let signed = t.u8x16_load(&a).as_i8();
            assert_eq!(ints(signed.widen_to_i32()), a.map(|b| i32::from(b as i8)));
            for rhs in i8::MIN..=i8::MAX {
                let difference = signed.wrapping_sub(t.i8x16_splat(rhs));
                assert_eq!(
                    ints(difference.widen_to_i32()),
                    a.map(|b| i32::from((b as i8).wrapping_sub(rhs))),
                    "{rhs}"
                );
            }
        }
    }
}
