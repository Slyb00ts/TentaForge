// =============================================================================
// File: neon_w4a8.rs
// Description: Safe aarch64 lanes for the W4A8 int8 expert product (TF-P02-138, ADR-0050 amendment of 2026-11-12): 16-byte code loads, the nibble split, the 16-entry signed byte table (TBL), the widening of sixteen or four E8M0 bytes, integer comparisons and bit casts, and the float operations of the definition's SiLU. Compiled on aarch64 only.
// Example: let (low, high) = t.u8x16_load(chunk).nibbles(); let w = low.lookup16(table); let acc = t.dot_lane::<0>(acc, w, act);
// =============================================================================

//! **What this is.** The NEON counterpart of [`crate::x86_w4a8`]: the lane operations the
//! `tenta-w4a8` NEON kernel needs beyond [`crate::neon`]. The byte dot product itself is
//! [`NeonDot::dot_lane`] (`SDOT` by element), already there. Every operation is a single integer
//! or IEEE binary32 instruction; with the default FPCR (round to nearest even, no flush to zero)
//! the float ones are the definition's correctly rounded operations. Like [`crate::neon`] this
//! module is cross-checked with `cargo check --target aarch64-unknown-linux-gnu` here and runs on
//! the aarch64 machines.
#![cfg(target_arch = "aarch64")]

use std::arch::aarch64::{
    uint8x16_t, uint16x4_t, vandq_u8, vceqq_s32, vcgeq_f32, vcltq_f32, vcvtq_s32_f32, vdivq_f32,
    vdupq_n_u8, vget_high_u8, vget_high_u16, vget_low_u8, vget_low_u16, vld1_u8, vld1q_u8,
    vmovl_u8, vmovl_u16, vqtbl1q_s8, vreinterpretq_f32_s32, vreinterpretq_s8_u8,
    vreinterpretq_s32_f32, vreinterpretq_s32_u32, vrndmq_f32, vshrq_n_u8,
};

use crate::isa::NeonDot;
use crate::neon::{F32x4, I8x16, I32x4, Mask4};

/// Sixteen unsigned bytes in one NEON register (the code bytes of a W4A8 tile).
///
/// Code outside the crate cannot make one from a register (only a token's methods can):
///
/// ```compile_fail,E0423
/// # use std::arch::aarch64::*;
/// let forged = tenta_cpu_simd::neon_w4a8::U8x16(unsafe { vdupq_n_u8(0) });
/// ```
#[derive(Clone, Copy, Debug)]
pub struct U8x16(uint8x16_t);

impl NeonDot {
    /// Sixteen bytes from an array: the length is the type.
    #[inline(always)]
    #[must_use]
    pub fn u8x16_load(self, source: &[u8; 16]) -> U8x16 {
        // SAFETY: Advanced SIMD (`self`); the load reads exactly the 16 bytes of `source`.
        U8x16(unsafe { vld1q_u8(source.as_ptr()) })
    }

    /// Sixteen signed bytes from an array (a lookup table, or sixteen activation codes).
    #[inline(always)]
    #[must_use]
    pub fn i8x16_load_bytes(self, source: &[i8; 16]) -> I8x16 {
        // SAFETY: Advanced SIMD (`self`); the load reads exactly the 16 bytes of `source`.
        I8x16(unsafe { std::arch::aarch64::vld1q_s8(source.as_ptr()) })
    }

    /// **Sixteen bytes, each zero-extended to a 32-bit lane**, in four registers: register `k`
    /// holds bytes `4k .. 4k + 4`.
    #[inline(always)]
    #[must_use]
    pub fn i32x4_widen_u8(self, source: &[u8; 16]) -> [I32x4; 4] {
        // SAFETY: Advanced SIMD (`self`); the load reads exactly the 16 bytes of `source`.
        let bytes = unsafe { vld1q_u8(source.as_ptr()) };
        // SAFETY: Advanced SIMD (`self`): the low eight bytes.
        let low8 = unsafe { vget_low_u8(bytes) };
        // SAFETY: as above, the high eight bytes.
        let high8 = unsafe { vget_high_u8(bytes) };
        // SAFETY: Advanced SIMD (`self`): eight bytes widened to 16 bits.
        let low = unsafe { vmovl_u8(low8) };
        // SAFETY: as above.
        let high = unsafe { vmovl_u8(high8) };
        let widen = |half: uint16x4_t| {
            // SAFETY: Advanced SIMD (`self`): four 16-bit values widened to 32 bits.
            let wide = unsafe { vmovl_u16(half) };
            // SAFETY: as above, a bit cast (every value is below 256).
            I32x4(unsafe { vreinterpretq_s32_u32(wide) })
        };
        // SAFETY: Advanced SIMD (`self`): the halves of the 16-bit vectors.
        let (l0, l1) = (unsafe { vget_low_u16(low) }, unsafe { vget_high_u16(low) });
        // SAFETY: as above.
        let (h0, h1) = (unsafe { vget_low_u16(high) }, unsafe {
            vget_high_u16(high)
        });
        let (a, b, c, d) = (widen(l0), widen(l1), widen(h0), widen(h1));
        [a, b, c, d]
    }

    /// **Four bytes, each zero-extended to a 32-bit lane**: lane `i` is `source[i]` (the E8M0
    /// bytes of a quarter of a W4A8 tile).
    #[inline(always)]
    #[must_use]
    pub fn i32x4_widen_u8x4(self, source: &[u8; 4]) -> I32x4 {
        let [b0, b1, b2, b3] = *source;
        let eight = [b0, b1, b2, b3, 0, 0, 0, 0];
        // SAFETY: Advanced SIMD (`self`); the load reads exactly the 8 bytes of `eight`.
        let bytes = unsafe { vld1_u8(eight.as_ptr()) };
        // SAFETY: Advanced SIMD (`self`): eight bytes widened to 16 bits.
        let halves = unsafe { vmovl_u8(bytes) };
        // SAFETY: Advanced SIMD (`self`): the low four 16-bit values (the four bytes).
        let low = unsafe { vget_low_u16(halves) };
        // SAFETY: Advanced SIMD (`self`): four 16-bit values widened to 32 bits.
        let wide = unsafe { vmovl_u16(low) };
        // SAFETY: as above, a bit cast (every value is below 256).
        I32x4(unsafe { vreinterpretq_s32_u32(wide) })
    }
}

impl U8x16 {
    /// **The two nibbles of every byte**, each as a byte in `0..16`: `(byte & 15, byte >> 4)`.
    #[inline(always)]
    #[must_use]
    pub fn nibbles(self) -> (U8x16, U8x16) {
        // SAFETY: Advanced SIMD, proven by this value's existence.
        let mask = unsafe { vdupq_n_u8(0x0f) };
        // SAFETY: as above.
        let low = unsafe { vandq_u8(self.0, mask) };
        // SAFETY: as above: a byte-wise logical shift, so no neighbouring bits come in.
        let high = unsafe { vshrq_n_u8::<4>(self.0) };
        (U8x16(low), U8x16(high))
    }

    /// **Each byte replaced by the signed table entry it indexes** (`TBL`): indices in `0..16`.
    #[inline(always)]
    #[must_use]
    pub fn lookup16(self, table: I8x16) -> I8x16 {
        // SAFETY: Advanced SIMD, proven by this value's existence; an index past 15 would give zero.
        I8x16(unsafe { vqtbl1q_s8(table.0, self.0) })
    }

    /// The same bytes as signed bytes (a reinterpretation; no instruction).
    #[inline(always)]
    #[must_use]
    pub fn as_i8(self) -> I8x16 {
        // SAFETY: Advanced SIMD, proven by this value's existence (a bit cast).
        I8x16(unsafe { vreinterpretq_s8_u8(self.0) })
    }
}

impl I32x4 {
    /// The lanes' bits read as `f32` (a cast; no instruction).
    #[inline(always)]
    #[must_use]
    pub fn as_f32_bits(self) -> F32x4 {
        // SAFETY: Advanced SIMD, proven by this value's existence (a bit cast).
        F32x4(unsafe { vreinterpretq_f32_s32(self.0) })
    }

    /// Lanes where `self == rhs`.
    #[inline(always)]
    #[must_use]
    pub fn eq_mask(self, rhs: I32x4) -> Mask4 {
        // SAFETY: Advanced SIMD, proven by this value's existence.
        Mask4(unsafe { vceqq_s32(self.0, rhs.0) })
    }
}

impl F32x4 {
    /// Lane-wise `floor` (`FRINTM`): exact.
    #[inline(always)]
    #[must_use]
    pub fn floor(self) -> F32x4 {
        // SAFETY: Advanced SIMD, proven by this value's existence.
        F32x4(unsafe { vrndmq_f32(self.0) })
    }

    /// Lanes where `self >= rhs` (false where either is NaN).
    #[inline(always)]
    #[must_use]
    pub fn ge_mask(self, rhs: F32x4) -> Mask4 {
        // SAFETY: Advanced SIMD, proven by this value's existence.
        Mask4(unsafe { vcgeq_f32(self.0, rhs.0) })
    }

    /// Lanes where `self < rhs` (false where either is NaN).
    #[inline(always)]
    #[must_use]
    pub fn lt_mask(self, rhs: F32x4) -> Mask4 {
        // SAFETY: Advanced SIMD, proven by this value's existence.
        Mask4(unsafe { vcltq_f32(self.0, rhs.0) })
    }

    /// Each lane truncated toward zero to `i32` (`FCVTZS`): exact for an integral lane inside
    /// `i32`; a lane outside it saturates and NaN gives zero.
    #[inline(always)]
    #[must_use]
    pub fn to_i32_truncated(self) -> I32x4 {
        // SAFETY: Advanced SIMD, proven by this value's existence.
        I32x4(unsafe { vcvtq_s32_f32(self.0) })
    }

    /// The lanes' bits read as `i32` (a cast; no instruction).
    #[inline(always)]
    #[must_use]
    pub fn to_bits(self) -> I32x4 {
        // SAFETY: Advanced SIMD, proven by this value's existence (a bit cast).
        I32x4(unsafe { vreinterpretq_s32_f32(self.0) })
    }
}

/// Lane-wise `self / rhs`, the correctly rounded IEEE division (`FDIV`).
impl std::ops::Div for F32x4 {
    type Output = F32x4;

    #[inline(always)]
    fn div(self, rhs: F32x4) -> F32x4 {
        // SAFETY: Advanced SIMD, proven by this value's existence.
        F32x4(unsafe { vdivq_f32(self.0, rhs.0) })
    }
}
