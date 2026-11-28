// =============================================================================
// File: neon_pixel.rs
// Description: Safe aarch64 pixel-kernel lanes for NEON bodies (the image decoder and the resize's horizontal pass): widening byte and 16-bit loads, wrapping 32- and 16-bit lanes, an 8 × 8 transpose of 32-bit lanes, saturating narrowing to bytes and byte interleaving, each the operation of `x86_pixel` on the same operands.
// Example: let rows = I32x8::transpose8(rows); let bytes = I32x8::narrow_u8_saturating(a, b);
// =============================================================================

//! **Why a separate module.** The image decoder's kernels (inverse DCT, upsampling, colour) and the
//! resize's horizontal pass need lane operations [`crate::neon`]'s arithmetic lane
//! types do not have: widening loads from bytes and 16-bit values, a register transpose, packing
//! with saturation and byte interleaving. They mirror [`crate::x86_pixel`] lane for lane, so a
//! kernel's NEON body is its AVX2 body over these types. The proof rule is the one of
//! [`crate::neon`]: a value of a lane type exists only after a token proved its instructions, so
//! every method below may execute them, and every load and store takes an array whose type is its
//! length.
//!
//! **Integer only, the x86 answers.** Nothing here rounds: every operation is exact, wraps (32- and
//! 16-bit `add`, `sub`, low product) or saturates where its name says so, and each answers what its
//! `x86_pixel` namesake answers on the same lanes: `narrow_u8_saturating` clamps to `0..=255` as
//! `PACKSSDW` then `PACKUSWB` do (`SQXTUN` then `UQXTN`), a 16-bit narrowing clamps a signed lane as
//! `PACKUSWB` does (`SQXTUN`), and a shift by a count at or past the lane's width gives what the x86
//! shift by register gives (zero, or the sign for an arithmetic shift). The tests below hold each to
//! its scalar definition.
#![cfg(target_arch = "aarch64")]

use std::arch::aarch64::{
    int16x8_t, int32x4_t, uint8x16x2_t, uint8x16x3_t, vaddq_s16, vaddq_s32, vandq_s32, vcombine_u8,
    vcombine_u16, vdupq_n_s16, vdupq_n_s32, vget_low_s16, vget_low_u8, vget_low_u16, vld1_u8,
    vld1q_s16, vld1q_s32, vld1q_u8, vmovl_high_s16, vmovl_high_u8, vmovl_high_u16, vmovl_s16,
    vmovl_u8, vmovl_u16, vmulq_s16, vmulq_s32, vorrq_s32, vqmovn_u16, vqmovun_s16, vqmovun_s32,
    vreinterpretq_s16_u16, vreinterpretq_s32_s64, vreinterpretq_s32_u32, vreinterpretq_s64_s32,
    vreinterpretq_u16_s16, vshlq_s16, vshlq_s32, vshlq_u16, vst1q_s16, vst1q_s32, vst1q_u8,
    vst2q_u8, vst3q_u8, vsubq_s16, vsubq_s32, vtrn1q_s32, vtrn1q_s64, vtrn2q_s32, vtrn2q_s64,
};

use crate::isa::Neon;

/// Eight 32-bit lanes in two NEON registers (lanes 0–3, then 4–7): the decoder's block rows.
///
/// Code outside the crate cannot make one from registers (only a token's methods can):
///
/// ```compile_fail,E0423
/// # use std::arch::aarch64::*;
/// let v = unsafe { vdupq_n_s32(0) };
/// let forged = tenta_cpu_simd::neon_pixel::I32x8(v, v);
/// ```
#[derive(Clone, Copy, Debug)]
pub struct I32x8(pub(crate) int32x4_t, pub(crate) int32x4_t);

/// Sixteen 16-bit lanes in two NEON registers (lanes 0–7, then 8–15), wrapping: the filters' and
/// the blends' samples.
#[derive(Clone, Copy, Debug)]
pub struct I16x16(pub(crate) int16x8_t, pub(crate) int16x8_t);

impl Neon {
    /// Every lane set to `value`.
    #[inline(always)]
    #[must_use]
    pub fn i32x8_splat(self, value: i32) -> I32x8 {
        // SAFETY: Advanced SIMD, which `self` proves.
        let v = unsafe { vdupq_n_s32(value) };
        I32x8(v, v)
    }

    /// Eight lanes from an array.
    #[inline(always)]
    #[must_use]
    pub fn i32x8_load(self, source: &[i32; 8]) -> I32x8 {
        let (low, high) = source.split_at(4);
        // SAFETY: Advanced SIMD (`self`); reads exactly the four elements of `low` and needs only
        // element alignment, which the slice has.
        let low = unsafe { vld1q_s32(low.as_ptr()) };
        // SAFETY: as above, the four elements of `high`.
        let high = unsafe { vld1q_s32(high.as_ptr()) };
        I32x8(low, high)
    }

    /// Eight bytes widened (zero-extended) to 32-bit lanes.
    #[inline(always)]
    #[must_use]
    pub fn i32x8_widen_u8(self, source: &[u8; 8]) -> I32x8 {
        // SAFETY: Advanced SIMD (`self`); reads exactly the 8 bytes of `source`.
        let bytes = unsafe { vld1_u8(source.as_ptr()) };
        // SAFETY: Advanced SIMD (`self`); a zero extension of eight lanes.
        let words = unsafe { vmovl_u8(bytes) };
        // SAFETY: Advanced SIMD (`self`); four lanes, a split.
        let low_words = unsafe { vget_low_u16(words) };
        // SAFETY: Advanced SIMD (`self`); a zero extension of four lanes.
        let low = unsafe { vmovl_u16(low_words) };
        // SAFETY: Advanced SIMD (`self`); a zero extension of the high four lanes.
        let high = unsafe { vmovl_high_u16(words) };
        // SAFETY: Advanced SIMD (`self`); a reinterpretation, no instruction.
        let low = unsafe { vreinterpretq_s32_u32(low) };
        // SAFETY: as above.
        let high = unsafe { vreinterpretq_s32_u32(high) };
        I32x8(low, high)
    }

    /// Eight signed 16-bit values widened (sign-extended) to 32-bit lanes.
    #[inline(always)]
    #[must_use]
    pub fn i32x8_widen_i16(self, source: &[i16; 8]) -> I32x8 {
        // SAFETY: Advanced SIMD (`self`); reads exactly the 16 bytes of `source` and needs only
        // element alignment, which `&[i16; 8]` has.
        let words = unsafe { vld1q_s16(source.as_ptr()) };
        // SAFETY: Advanced SIMD (`self`); four lanes, a split.
        let low_words = unsafe { vget_low_s16(words) };
        // SAFETY: Advanced SIMD (`self`); a sign extension of four lanes.
        let low = unsafe { vmovl_s16(low_words) };
        // SAFETY: Advanced SIMD (`self`); a sign extension of the high four lanes.
        let high = unsafe { vmovl_high_s16(words) };
        I32x8(low, high)
    }

    /// Sixteen bytes widened (zero-extended) to 16-bit lanes.
    #[inline(always)]
    #[must_use]
    pub fn i16x16_widen_u8(self, source: &[u8; 16]) -> I16x16 {
        // SAFETY: Advanced SIMD (`self`); reads exactly the 16 bytes of `source`.
        let bytes = unsafe { vld1q_u8(source.as_ptr()) };
        // SAFETY: Advanced SIMD (`self`); eight lanes, a split.
        let low_bytes = unsafe { vget_low_u8(bytes) };
        // SAFETY: Advanced SIMD (`self`); a zero extension of eight lanes.
        let low = unsafe { vmovl_u8(low_bytes) };
        // SAFETY: Advanced SIMD (`self`); a zero extension of the high eight lanes.
        let high = unsafe { vmovl_high_u8(bytes) };
        // SAFETY: Advanced SIMD (`self`); a reinterpretation, no instruction.
        let low = unsafe { vreinterpretq_s16_u16(low) };
        // SAFETY: as above.
        let high = unsafe { vreinterpretq_s16_u16(high) };
        I16x16(low, high)
    }

    /// Sixteen 16-bit lanes from an array.
    #[inline(always)]
    #[must_use]
    pub fn i16x16_load(self, source: &[i16; 16]) -> I16x16 {
        let (low, high) = source.split_at(8);
        // SAFETY: Advanced SIMD (`self`); reads exactly the eight elements of `low` and needs only
        // element alignment, which the slice has.
        let low = unsafe { vld1q_s16(low.as_ptr()) };
        // SAFETY: as above, the eight elements of `high`.
        let high = unsafe { vld1q_s16(high.as_ptr()) };
        I16x16(low, high)
    }

    /// Every lane set to `value`.
    #[inline(always)]
    #[must_use]
    pub fn i16x16_splat(self, value: i16) -> I16x16 {
        // SAFETY: Advanced SIMD, which `self` proves.
        let v = unsafe { vdupq_n_s16(value) };
        I16x16(v, v)
    }

    /// The bytes `a0 b0 c0 a1 b1 c1 …` of three sixteen-byte planes: sixteen packed pixels.
    #[inline(always)]
    #[must_use]
    pub fn interleave3_u8(self, a: &[u8; 16], b: &[u8; 16], c: &[u8; 16]) -> [u8; 48] {
        // SAFETY: Advanced SIMD (`self`); reads exactly the 16 bytes of `a`.
        let a = unsafe { vld1q_u8(a.as_ptr()) };
        // SAFETY: as above, `b`.
        let b = unsafe { vld1q_u8(b.as_ptr()) };
        // SAFETY: as above, `c`.
        let c = unsafe { vld1q_u8(c.as_ptr()) };
        let mut out = [0_u8; 48];
        // SAFETY: Advanced SIMD (`self`); writes exactly the 48 bytes of `out`.
        unsafe { vst3q_u8(out.as_mut_ptr(), uint8x16x3_t(a, b, c)) };
        out
    }
}

/// The two 64-bit halves' pairing of two 32-bit registers: (`x`'s low half then `y`'s, `x`'s high
/// half then `y`'s).
#[inline(always)]
fn pair_halves(x: int32x4_t, y: int32x4_t) -> (int32x4_t, int32x4_t) {
    // SAFETY: Advanced SIMD, proven by the lane values the caller holds; a reinterpretation.
    let x = unsafe { vreinterpretq_s64_s32(x) };
    // SAFETY: as above.
    let y = unsafe { vreinterpretq_s64_s32(y) };
    // SAFETY: Advanced SIMD (as above); a register permutation.
    let low = unsafe { vtrn1q_s64(x, y) };
    // SAFETY: Advanced SIMD (as above); a register permutation.
    let high = unsafe { vtrn2q_s64(x, y) };
    // SAFETY: Advanced SIMD (as above); a reinterpretation.
    let low = unsafe { vreinterpretq_s32_s64(low) };
    // SAFETY: as above.
    let high = unsafe { vreinterpretq_s32_s64(high) };
    (low, high)
}

/// The 4 × 4 transpose of four 32-bit registers: lane `c` of output `r` is lane `r` of input `c`.
#[inline(always)]
fn transpose4(a: int32x4_t, b: int32x4_t, c: int32x4_t, d: int32x4_t) -> [int32x4_t; 4] {
    // `a0 b0 a2 b2`, `a1 b1 a3 b3`, `c0 d0 c2 d2`, `c1 d1 c3 d3`.
    // SAFETY: Advanced SIMD, proven by the lane values the caller holds; a register permutation.
    let t0 = unsafe { vtrn1q_s32(a, b) };
    // SAFETY: as above.
    let t1 = unsafe { vtrn2q_s32(a, b) };
    // SAFETY: as above.
    let t2 = unsafe { vtrn1q_s32(c, d) };
    // SAFETY: as above.
    let t3 = unsafe { vtrn2q_s32(c, d) };
    let (r0, r2) = pair_halves(t0, t2);
    let (r1, r3) = pair_halves(t1, t3);
    [r0, r1, r2, r3]
}

impl I32x8 {
    /// Lane-wise wrapping product, the low 32 bits (`VPMULLD`'s answer).
    #[inline(always)]
    #[must_use]
    pub fn mul_lo(self, rhs: I32x8) -> I32x8 {
        // SAFETY: Advanced SIMD (this value).
        let low = unsafe { vmulq_s32(self.0, rhs.0) };
        // SAFETY: Advanced SIMD (this value).
        let high = unsafe { vmulq_s32(self.1, rhs.1) };
        I32x8(low, high)
    }

    /// Both registers shifted by `count` lanes-wise (`SSHL`: left where positive, arithmetically
    /// right where negative).
    #[inline(always)]
    fn shift_by(self, count: i32) -> I32x8 {
        // SAFETY: Advanced SIMD (this value).
        let by = unsafe { vdupq_n_s32(count) };
        // SAFETY: Advanced SIMD (this value).
        let low = unsafe { vshlq_s32(self.0, by) };
        // SAFETY: Advanced SIMD (this value).
        let high = unsafe { vshlq_s32(self.1, by) };
        I32x8(low, high)
    }

    /// Lane-wise arithmetic right shift by `bits` (a count of 32 or more fills with the sign, as
    /// `VPSRAD` by register does).
    #[inline(always)]
    #[must_use]
    pub fn shift_right_arith(self, bits: u32) -> I32x8 {
        // A count held to 31 fills with the sign; `bits.min(31)` always fits.
        self.shift_by(-(bits.min(31) as i32))
    }

    /// Lane-wise left shift by `bits` (a count of 32 or more gives zero, as `VPSLLD` by register
    /// does).
    #[inline(always)]
    #[must_use]
    pub fn shift_left(self, bits: u32) -> I32x8 {
        // `SSHL` by a count of 32 gives zero; the count is held to 32 so it fits its byte.
        self.shift_by(bits.min(32) as i32)
    }

    /// The transpose of the 8 × 8 matrix whose rows are `rows`: lane `c` of output `r` is lane `r`
    /// of input `c`.
    #[inline(always)]
    #[must_use]
    pub fn transpose8(rows: [I32x8; 8]) -> [I32x8; 8] {
        let [r0, r1, r2, r3, r4, r5, r6, r7] = rows;
        // The four 4 × 4 blocks: rows 0–3 and 4–7, lanes 0–3 and 4–7.
        let [a0, a1, a2, a3] = transpose4(r0.0, r1.0, r2.0, r3.0);
        let [b0, b1, b2, b3] = transpose4(r0.1, r1.1, r2.1, r3.1);
        let [c0, c1, c2, c3] = transpose4(r4.0, r5.0, r6.0, r7.0);
        let [d0, d1, d2, d3] = transpose4(r4.1, r5.1, r6.1, r7.1);
        [
            I32x8(a0, c0),
            I32x8(a1, c1),
            I32x8(a2, c2),
            I32x8(a3, c3),
            I32x8(b0, d0),
            I32x8(b1, d1),
            I32x8(b2, d2),
            I32x8(b3, d3),
        ]
    }

    /// The eight lanes clamped to `0..=255`, as bytes.
    #[inline(always)]
    fn clamp_u8(self) -> std::arch::aarch64::uint8x8_t {
        // `SQXTUN` clamps each signed lane to `0..=65535`.
        // SAFETY: Advanced SIMD (this value).
        let low = unsafe { vqmovun_s32(self.0) };
        // SAFETY: Advanced SIMD (this value).
        let high = unsafe { vqmovun_s32(self.1) };
        // SAFETY: Advanced SIMD (this value); a register join.
        let words = unsafe { vcombine_u16(low, high) };
        // `UQXTN` then clamps to `0..=255`.
        // SAFETY: Advanced SIMD (this value).
        unsafe { vqmovn_u16(words) }
    }

    /// The sixteen lanes of `lo` then `hi`, each clamped to `0..=255`, as bytes.
    #[inline(always)]
    #[must_use]
    pub fn narrow_u8_saturating(lo: I32x8, hi: I32x8) -> [u8; 16] {
        // SAFETY: Advanced SIMD (`lo`); a register join.
        let bytes = unsafe { vcombine_u8(lo.clamp_u8(), hi.clamp_u8()) };
        let mut out = [0_u8; 16];
        // SAFETY: Advanced SIMD (`lo`); writes exactly the 16 bytes of `out`.
        unsafe { vst1q_u8(out.as_mut_ptr(), bytes) };
        out
    }

    /// One bit per lane, lane 0 in bit 0: set where the lane is not zero.
    #[inline(always)]
    #[must_use]
    pub fn nonzero_lanes(self) -> u8 {
        self.to_array()
            .iter()
            .enumerate()
            .fold(0_u8, |bits, (lane, value)| {
                bits | (u8::from(*value != 0) << lane)
            })
    }

    /// The eight lanes.
    #[inline(always)]
    #[must_use]
    pub fn to_array(self) -> [i32; 8] {
        let mut out = [0_i32; 8];
        let (low, high) = out.split_at_mut(4);
        // SAFETY: Advanced SIMD (this value); writes exactly the four elements of `low`.
        unsafe { vst1q_s32(low.as_mut_ptr(), self.0) };
        // SAFETY: as above, `high`.
        unsafe { vst1q_s32(high.as_mut_ptr(), self.1) };
        out
    }
}

impl std::ops::Add for I32x8 {
    type Output = I32x8;

    /// Lane-wise wrapping add.
    #[inline(always)]
    fn add(self, rhs: I32x8) -> I32x8 {
        // SAFETY: Advanced SIMD (this value).
        let low = unsafe { vaddq_s32(self.0, rhs.0) };
        // SAFETY: Advanced SIMD (this value).
        let high = unsafe { vaddq_s32(self.1, rhs.1) };
        I32x8(low, high)
    }
}

impl std::ops::Sub for I32x8 {
    type Output = I32x8;

    /// Lane-wise wrapping subtract.
    #[inline(always)]
    fn sub(self, rhs: I32x8) -> I32x8 {
        // SAFETY: Advanced SIMD (this value).
        let low = unsafe { vsubq_s32(self.0, rhs.0) };
        // SAFETY: Advanced SIMD (this value).
        let high = unsafe { vsubq_s32(self.1, rhs.1) };
        I32x8(low, high)
    }
}

impl std::ops::BitAnd for I32x8 {
    type Output = I32x8;

    #[inline(always)]
    fn bitand(self, rhs: I32x8) -> I32x8 {
        // SAFETY: Advanced SIMD (this value).
        let low = unsafe { vandq_s32(self.0, rhs.0) };
        // SAFETY: Advanced SIMD (this value).
        let high = unsafe { vandq_s32(self.1, rhs.1) };
        I32x8(low, high)
    }
}

impl std::ops::BitOr for I32x8 {
    type Output = I32x8;

    #[inline(always)]
    fn bitor(self, rhs: I32x8) -> I32x8 {
        // SAFETY: Advanced SIMD (this value).
        let low = unsafe { vorrq_s32(self.0, rhs.0) };
        // SAFETY: Advanced SIMD (this value).
        let high = unsafe { vorrq_s32(self.1, rhs.1) };
        I32x8(low, high)
    }
}

impl I16x16 {
    /// Lane-wise wrapping product, the low 16 bits (`VPMULLW`'s answer).
    #[inline(always)]
    #[must_use]
    pub fn mul_lo(self, rhs: I16x16) -> I16x16 {
        // SAFETY: Advanced SIMD (this value).
        let low = unsafe { vmulq_s16(self.0, rhs.0) };
        // SAFETY: Advanced SIMD (this value).
        let high = unsafe { vmulq_s16(self.1, rhs.1) };
        I16x16(low, high)
    }

    /// Lane-wise logical right shift by `bits` (a count of 16 or more gives zero, as `VPSRLW` by
    /// register does).
    #[inline(always)]
    #[must_use]
    pub fn shift_right_logical(self, bits: u32) -> I16x16 {
        // `USHL` by a negative count shifts right logically; a count held to 16 gives zero and
        // always fits.
        // SAFETY: Advanced SIMD (this value).
        let by = unsafe { vdupq_n_s16(-(bits.min(16) as i16)) };
        // SAFETY: Advanced SIMD (this value); a reinterpretation.
        let low = unsafe { vreinterpretq_u16_s16(self.0) };
        // SAFETY: as above.
        let high = unsafe { vreinterpretq_u16_s16(self.1) };
        // SAFETY: Advanced SIMD (this value).
        let low = unsafe { vshlq_u16(low, by) };
        // SAFETY: Advanced SIMD (this value).
        let high = unsafe { vshlq_u16(high, by) };
        // SAFETY: Advanced SIMD (this value); a reinterpretation.
        let low = unsafe { vreinterpretq_s16_u16(low) };
        // SAFETY: as above.
        let high = unsafe { vreinterpretq_s16_u16(high) };
        I16x16(low, high)
    }

    /// Lane-wise left shift by `bits` (a count of 16 or more gives zero, as `VPSLLW` by register
    /// does).
    #[inline(always)]
    #[must_use]
    pub fn shift_left(self, bits: u32) -> I16x16 {
        // A count held to 16 gives zero and always fits.
        // SAFETY: Advanced SIMD (this value).
        let by = unsafe { vdupq_n_s16(bits.min(16) as i16) };
        // SAFETY: Advanced SIMD (this value).
        let low = unsafe { vshlq_s16(self.0, by) };
        // SAFETY: Advanced SIMD (this value).
        let high = unsafe { vshlq_s16(self.1, by) };
        I16x16(low, high)
    }

    /// The sixteen lanes, each read as signed and clamped to `0..=255` (`PACKUSWB`'s rule, `SQXTUN`).
    #[inline(always)]
    fn clamp_u8(self) -> std::arch::aarch64::uint8x16_t {
        // SAFETY: Advanced SIMD (this value).
        let low = unsafe { vqmovun_s16(self.0) };
        // SAFETY: Advanced SIMD (this value).
        let high = unsafe { vqmovun_s16(self.1) };
        // SAFETY: Advanced SIMD (this value); a register join.
        unsafe { vcombine_u8(low, high) }
    }

    /// The sixteen lanes, each read as signed and clamped to `0..=255` (`PACKUSWB`'s rule), as
    /// bytes.
    #[inline(always)]
    #[must_use]
    pub fn narrow_u8_saturating(self) -> [u8; 16] {
        let mut out = [0_u8; 16];
        // SAFETY: Advanced SIMD (this value); writes exactly the 16 bytes of `out`.
        unsafe { vst1q_u8(out.as_mut_ptr(), self.clamp_u8()) };
        out
    }

    /// `even` and `odd` narrowed as [`Self::narrow_u8_saturating`] and interleaved: byte `2 j` is
    /// lane `j` of `even`, byte `2 j + 1` lane `j` of `odd`.
    #[inline(always)]
    #[must_use]
    pub fn interleave_narrow_u8_saturating(even: I16x16, odd: I16x16) -> [u8; 32] {
        let pairs = uint8x16x2_t(even.clamp_u8(), odd.clamp_u8());
        let mut out = [0_u8; 32];
        // SAFETY: Advanced SIMD (`even`); writes exactly the 32 bytes of `out`.
        unsafe { vst2q_u8(out.as_mut_ptr(), pairs) };
        out
    }

    /// The sixteen lanes.
    #[inline(always)]
    #[must_use]
    pub fn to_array(self) -> [i16; 16] {
        let mut out = [0_i16; 16];
        let (low, high) = out.split_at_mut(8);
        // SAFETY: Advanced SIMD (this value); writes exactly the eight elements of `low`.
        unsafe { vst1q_s16(low.as_mut_ptr(), self.0) };
        // SAFETY: as above, `high`.
        unsafe { vst1q_s16(high.as_mut_ptr(), self.1) };
        out
    }
}

impl std::ops::Add for I16x16 {
    type Output = I16x16;

    /// Lane-wise wrapping add.
    #[inline(always)]
    fn add(self, rhs: I16x16) -> I16x16 {
        // SAFETY: Advanced SIMD (this value).
        let low = unsafe { vaddq_s16(self.0, rhs.0) };
        // SAFETY: Advanced SIMD (this value).
        let high = unsafe { vaddq_s16(self.1, rhs.1) };
        I16x16(low, high)
    }
}

impl std::ops::Sub for I16x16 {
    type Output = I16x16;

    /// Lane-wise wrapping subtract.
    #[inline(always)]
    fn sub(self, rhs: I16x16) -> I16x16 {
        // SAFETY: Advanced SIMD (this value).
        let low = unsafe { vsubq_s16(self.0, rhs.0) };
        // SAFETY: Advanced SIMD (this value).
        let high = unsafe { vsubq_s16(self.1, rhs.1) };
        I16x16(low, high)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Isa;

    /// A xorshift stream for the comparisons with the scalar definitions.
    fn stream(seed: u64) -> impl FnMut() -> u64 {
        let mut state = seed;
        move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        }
    }

    /// Wide and extreme 32-bit values: the limits, the clamp's edges and random words.
    fn extreme(r: u64) -> i32 {
        match r % 7 {
            0 => i32::MIN,
            1 => i32::MAX,
            2 => -1,
            3 => 256,
            4 => (r >> 8) as i32 % 300,
            5 => 255,
            _ => (r >> 16) as i32,
        }
    }

    fn neon() -> Option<Neon> {
        Isa::detect().neon()
    }

    /// **Each 32-bit lane operation answers its scalar definition**: wrapping add, subtract and low
    /// product, and, or, the shifts at every count `0..=40` (past the width: zero, or the sign), the
    /// widening loads, the clamp to bytes and the nonzero mask, on random and extreme lanes.
    ///
    /// **Mutation.** The arithmetic shift's count left positive (a left shift), or a plain
    /// truncating narrow (`XTN`) for `SQXTUN` (a negative lane would keep its low bits): fails.
    #[test]
    fn the_32_bit_lanes_answer_their_scalar_definitions() {
        let Some(t) = neon() else { return };
        let mut next = stream(0x9E37_79B9_7F4A_7C15);
        for _ in 0..2_000 {
            let a: [i32; 8] = std::array::from_fn(|_| extreme(next()));
            let b: [i32; 8] = std::array::from_fn(|_| extreme(next()));
            let (va, vb) = (t.i32x8_load(&a), t.i32x8_load(&b));
            let lanes =
                |f: fn(i32, i32) -> i32| -> [i32; 8] { std::array::from_fn(|i| f(a[i], b[i])) };
            assert_eq!((va + vb).to_array(), lanes(i32::wrapping_add));
            assert_eq!((va - vb).to_array(), lanes(i32::wrapping_sub));
            assert_eq!(va.mul_lo(vb).to_array(), lanes(i32::wrapping_mul));
            assert_eq!((va & vb).to_array(), lanes(|x, y| x & y));
            assert_eq!((va | vb).to_array(), lanes(|x, y| x | y));
            for bits in 0..=40_u32 {
                let right: [i32; 8] = std::array::from_fn(|i| a[i] >> bits.min(31));
                let left: [i32; 8] = std::array::from_fn(|i| {
                    if bits >= 32 {
                        0
                    } else {
                        a[i].wrapping_shl(bits)
                    }
                });
                assert_eq!(va.shift_right_arith(bits).to_array(), right, "sra {bits}");
                assert_eq!(va.shift_left(bits).to_array(), left, "sll {bits}");
            }
            let clamped: [u8; 16] = std::array::from_fn(|i| {
                let v = if i < 8 { a[i] } else { b[i - 8] };
                v.clamp(0, 255) as u8
            });
            assert_eq!(I32x8::narrow_u8_saturating(va, vb), clamped);
            let mask = a
                .iter()
                .enumerate()
                .fold(0_u8, |m, (i, v)| m | (u8::from(*v != 0) << i));
            assert_eq!(va.nonzero_lanes(), mask);
            let bytes: [u8; 8] = std::array::from_fn(|i| a[i] as u8);
            assert_eq!(t.i32x8_widen_u8(&bytes).to_array(), bytes.map(i32::from));
            let words: [i16; 8] = std::array::from_fn(|i| a[i] as i16);
            assert_eq!(t.i32x8_widen_i16(&words).to_array(), words.map(i32::from));
            assert_eq!(t.i32x8_splat(a[0]).to_array(), [a[0]; 8]);
        }
    }

    /// **The transpose is the matrix's**: lane `c` of output `r` is lane `r` of input `c`.
    ///
    /// **Mutation.** The two 64-bit halves of a 4 × 4 block swapped (`vtrn2q_s64` for `vtrn1q_s64`):
    /// fails.
    #[test]
    fn the_transpose_is_the_matrixs() {
        let Some(t) = neon() else { return };
        let rows: [I32x8; 8] = std::array::from_fn(|r| {
            let row: [i32; 8] = std::array::from_fn(|c| (10 * r + c) as i32);
            t.i32x8_load(&row)
        });
        let out = I32x8::transpose8(rows).map(I32x8::to_array);
        for (r, row) in out.iter().enumerate() {
            for (c, value) in row.iter().enumerate() {
                assert_eq!(*value, (10 * c + r) as i32, "row {r} lane {c}");
            }
        }
    }

    /// **Each 16-bit lane operation answers its scalar definition**: wrapping add, subtract and low
    /// product, the shifts at every count `0..=20`, the widening load, the signed clamp to bytes and
    /// the interleaved narrowing.
    ///
    /// **Mutation.** `UQXTN` for `SQXTUN` in the narrowing (a lane of 32,768 or more would become 255
    /// where `PACKUSWB` answers 0): fails.
    #[test]
    fn the_16_bit_lanes_answer_their_scalar_definitions() {
        let Some(t) = neon() else { return };
        let mut next = stream(0x1234_5678_9ABC_DEF1);
        for _ in 0..2_000 {
            let a: [i16; 16] = std::array::from_fn(|_| extreme(next()) as i16);
            let b: [i16; 16] = std::array::from_fn(|_| extreme(next()) as i16);
            let (va, vb) = (t.i16x16_load(&a), t.i16x16_load(&b));
            let lanes =
                |f: fn(i16, i16) -> i16| -> [i16; 16] { std::array::from_fn(|i| f(a[i], b[i])) };
            assert_eq!((va + vb).to_array(), lanes(i16::wrapping_add));
            assert_eq!((va - vb).to_array(), lanes(i16::wrapping_sub));
            assert_eq!(va.mul_lo(vb).to_array(), lanes(i16::wrapping_mul));
            for bits in 0..=20_u32 {
                let right: [i16; 16] = std::array::from_fn(|i| {
                    if bits >= 16 {
                        0
                    } else {
                        ((a[i] as u16) >> bits) as i16
                    }
                });
                let left: [i16; 16] = std::array::from_fn(|i| {
                    if bits >= 16 {
                        0
                    } else {
                        a[i].wrapping_shl(bits)
                    }
                });
                assert_eq!(va.shift_right_logical(bits).to_array(), right, "srl {bits}");
                assert_eq!(va.shift_left(bits).to_array(), left, "sll {bits}");
            }
            let clamp = |v: i16| v.clamp(0, 255) as u8;
            assert_eq!(va.narrow_u8_saturating(), a.map(clamp));
            let pairs: [u8; 32] = std::array::from_fn(|i| {
                if i % 2 == 0 {
                    clamp(a[i / 2])
                } else {
                    clamp(b[i / 2])
                }
            });
            assert_eq!(I16x16::interleave_narrow_u8_saturating(va, vb), pairs);
            let bytes: [u8; 16] = std::array::from_fn(|i| a[i] as u8);
            assert_eq!(t.i16x16_widen_u8(&bytes).to_array(), bytes.map(i16::from));
            assert_eq!(t.i16x16_splat(a[0]).to_array(), [a[0]; 16]);
        }
    }

    /// **The interleave is the byte permutation**: byte `3 j + c` of the packed pixels is byte `j`
    /// of plane `c`.
    ///
    /// **Mutation.** Two planes swapped: fails.
    #[test]
    fn the_byte_interleave_is_the_permutation() {
        let Some(t) = neon() else { return };
        let planes: [[u8; 16]; 3] =
            std::array::from_fn(|c| std::array::from_fn(|j| (3 * j + c) as u8));
        let packed: [u8; 48] = std::array::from_fn(|i| i as u8);
        assert_eq!(t.interleave3_u8(&planes[0], &planes[1], &planes[2]), packed);
    }

    /// **The aarch64 pin**: fixed lanes through the decoder's chain (a widened load, a product, a
    /// rounding add, an arithmetic shift, the clamp to bytes, the interleave) answer bytes written
    /// out here, not recomputed: a change to any helper's answer on this architecture shows as a
    /// changed literal, whatever the scalar definitions say.
    #[test]
    fn the_aarch64_pin() {
        let Some(t) = neon() else { return };
        let words: [i16; 8] = [-32768, -1, 0, 1, 127, 255, 4096, 32767];
        let lanes = t.i32x8_widen_i16(&words).mul_lo(t.i32x8_splat(2217));
        let rounded = (lanes + t.i32x8_splat(1 << 9)).shift_right_arith(10);
        assert_eq!(
            rounded.to_array(),
            [-70944, -2, 0, 2, 275, 552, 8868, 70942]
        );
        let bytes = I32x8::narrow_u8_saturating(rounded, t.i32x8_splat(300) - rounded);
        assert_eq!(
            bytes,
            [
                0, 0, 0, 2, 255, 255, 255, 255, 255, 255, 255, 255, 25, 0, 0, 0
            ]
        );
        let near = t.i16x16_widen_u8(&bytes);
        let filtered = (near.shift_left(1) + near + t.i16x16_splat(2)).shift_right_logical(2);
        assert_eq!(
            filtered.narrow_u8_saturating(),
            [
                0, 0, 0, 2, 191, 191, 191, 191, 191, 191, 191, 191, 19, 0, 0, 0
            ]
        );
        let packed = t.interleave3_u8(&bytes, &filtered.narrow_u8_saturating(), &[7; 16]);
        assert_eq!(packed[9..18], [2, 2, 7, 255, 191, 7, 255, 191, 7]);
    }
}
