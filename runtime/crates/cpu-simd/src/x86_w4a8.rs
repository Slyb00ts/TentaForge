// =============================================================================
// File: x86_w4a8.rs
// Description: Safe x86_64 lanes for the W4A8 int8 expert product (TF-P02-138, ADR-0050 amendment of 2026-11-12): 64-byte code loads, the nibble split, the 16-entry byte table, the unsigned-by-signed four- and sixteen-byte dot products (VPDPBUSD, VPMADDUBSW + VPADDW + VPMADDWD), the integer-to-float and bit casts, and the float operations of the definition's SiLU (division, floor, ordered comparisons, truncating conversion).
// Example: let (low, high) = t.u8x64_load(chunk).nibbles(); let w = low.lookup16(table); let acc = vnni.dot_accumulate(acc, w, word);
// =============================================================================

//! **Why a separate module.** `tenta-w4a8` computes one product whose bits are fixed by a
//! written definition on every device. Its CPU kernels need lane operations the graph kernels'
//! lanes ([`crate::x86`]) do not have: a 64-byte code load, the split of a code byte into its two
//! nibbles, a byte table lookup (`VPSHUFB`), the four-byte dot products on 512-bit registers, and
//! the operations of the definition's SiLU. They are kept here so this module's review covers one
//! consumer, as [`crate::x86_pixel`] covers the JPEG decoder. The proof rule is [`crate::x86`]'s: a
//! lane value exists only after a token proved its instructions, so every method may execute
//! them, and every load takes an array whose type is its length.
//!
//! **Exactness.** The integer operations are exact for the operands the product feeds them (the
//! bounds are stated on each method; the caller keeps to them). The float operations are single
//! IEEE binary32 operations rounded to nearest even under the default MXCSR (no flush to zero, no
//! denormals-are-zero), which is what the definition requires.
#![cfg(target_arch = "x86_64")]

use std::arch::x86_64::{
    __m512i, _CMP_EQ_OQ, _CMP_GE_OQ, _CMP_LT_OQ, _MM_FROUND_NO_EXC, _MM_FROUND_TO_NEG_INF,
    _mm_loadu_si128, _mm256_and_si256, _mm256_broadcastsi128_si256, _mm256_castps_si256,
    _mm256_castsi256_ps, _mm256_cmp_ps, _mm256_cmpeq_epi32, _mm256_cvttps_epi32, _mm256_div_ps,
    _mm256_round_ps, _mm256_set1_epi8, _mm256_shuffle_epi8, _mm256_srli_epi16, _mm512_add_epi16,
    _mm512_and_si512, _mm512_broadcast_i32x4, _mm512_castps_si512, _mm512_castsi512_ps,
    _mm512_cmp_ps_mask, _mm512_cmpeq_epi32_mask, _mm512_cvtepi32_ps, _mm512_cvttps_epi32,
    _mm512_div_ps, _mm512_dpbusd_epi32, _mm512_loadu_epi8, _mm512_madd_epi16, _mm512_maddubs_epi16,
    _mm512_roundscale_ps, _mm512_set1_epi8, _mm512_set1_epi16, _mm512_shuffle_epi8,
    _mm512_srli_epi16,
};

use crate::isa::{Avx2, Avx512, Avx512Vnni};
use crate::x86::{F32x8, F32x16, I8x32, I32x8, I32x16, Mask8, Mask16, U8x32};

// ------------------------------------------------------------------------------------------------
// AVX-512: 64 bytes
// ------------------------------------------------------------------------------------------------

/// Sixty-four unsigned bytes in one AVX-512 register (the code bytes of a W4A8 tile, or byte
/// values decoded from them).
///
/// Code outside the crate cannot make one from a register (only a token's methods can):
///
/// ```compile_fail,E0423
/// # use std::arch::x86_64::*;
/// let forged = tenta_cpu_simd::x86_w4a8::U8x64(unsafe { _mm512_setzero_si512() });
/// ```
#[derive(Clone, Copy, Debug)]
pub struct U8x64(__m512i);

impl Avx512 {
    /// Sixty-four bytes from an array: the length is the type.
    #[inline(always)]
    #[must_use]
    pub fn u8x64_load(self, source: &[u8; 64]) -> U8x64 {
        // SAFETY: AVX-512BW (`self`); the unaligned load reads exactly the 64 bytes of `source`.
        U8x64(unsafe { _mm512_loadu_epi8(source.as_ptr().cast::<i8>()) })
    }

    /// **Four signed bytes repeated in each of the sixteen 32-bit lanes** (`VPBROADCASTD` from
    /// memory, which a dot product folds into its `{1to16}` operand): the activation codes of one
    /// four-byte group, against sixteen rows' four weights.
    #[inline(always)]
    #[must_use]
    pub fn i32x16_broadcast4(self, source: &[i8; 4]) -> I32x16 {
        // SAFETY: the read is exactly the 4 bytes of `source`, unaligned.
        let word = unsafe { std::ptr::read_unaligned(source.as_ptr().cast::<i32>()) };
        // SAFETY: AVX-512F (`self`): the 32-bit broadcast.
        I32x16(unsafe { std::arch::x86_64::_mm512_set1_epi32(word) })
    }

    /// **A 16-entry byte table repeated in each of the four 128-bit lanes**, the operand
    /// [`U8x64::lookup16`] reads (`VBROADCASTI32X4`).
    #[inline(always)]
    #[must_use]
    pub fn u8x64_table16(self, table: &[u8; 16]) -> U8x64 {
        // SAFETY: SSE2 (baseline); the unaligned load reads exactly the 16 bytes of `table`.
        let row = unsafe { _mm_loadu_si128(table.as_ptr().cast()) };
        // SAFETY: AVX-512F (`self`).
        U8x64(unsafe { _mm512_broadcast_i32x4(row) })
    }

    /// **Sixteen sums of four unsigned-by-signed byte products** (`VPMADDUBSW` then `VPMADDWD`
    /// against ones): lane `i` is `u[4i]·s[4i] + … + u[4i+3]·s[4i+3]`, `s` the bytes of `words`
    /// (lane `i`'s four bytes, little-endian). The pair sums are 16-bit and **saturate** past
    /// ±32,767, so the caller bounds the operands: with `u ≤ 24` and `|s| ≤ 128` a pair is at most
    /// `2 · 24 · 128 = 6,144`, and the result is the exact integer.
    #[inline(always)]
    #[must_use]
    pub fn dot4_u8_i8(self, u: U8x64, words: I32x16) -> I32x16 {
        // SAFETY: AVX-512BW (`self`): the unsigned-by-signed byte pair products.
        let pairs = unsafe { _mm512_maddubs_epi16(u.0, words.0) };
        // SAFETY: AVX-512BW (`self`).
        let ones = unsafe { _mm512_set1_epi16(1) };
        // SAFETY: AVX-512BW (`self`): the pairwise widening add of 16-bit lanes.
        I32x16(unsafe { _mm512_madd_epi16(pairs, ones) })
    }
}

impl Avx512 {
    /// **Sixteen sums of sixteen unsigned-by-signed byte products**, four [`Self::dot4_u8_i8`]s
    /// added with one widening: lane `i` is `Σ_c Σ_k u[c][4i+k]·s[c][4i+k]`, `s[c]` the bytes of
    /// `words[c]` (`VPMADDUBSW` for each `c`, the four 16-bit results added by `VPADDW`, then one
    /// `VPMADDWD` against ones). Every 16-bit value is a sum of at most eight byte products, so the
    /// caller bounds the operands: with `u ≤ 24` and `|s| ≤ 128` a pair is at most `6,144` and a
    /// 16-bit sum at most `4 · 6,144 = 24,576`, inside ±32,767, and the result is the exact integer.
    #[inline(always)]
    #[must_use]
    pub fn dot16_u8_i8(self, u: [U8x64; 4], words: [I32x16; 4]) -> I32x16 {
        let [u0, u1, u2, u3] = u;
        let [s0, s1, s2, s3] = words;
        // SAFETY: AVX-512BW (`self`): the unsigned-by-signed byte pair products.
        let p0 = unsafe { _mm512_maddubs_epi16(u0.0, s0.0) };
        // SAFETY: as above.
        let p1 = unsafe { _mm512_maddubs_epi16(u1.0, s1.0) };
        // SAFETY: as above.
        let p2 = unsafe { _mm512_maddubs_epi16(u2.0, s2.0) };
        // SAFETY: as above.
        let p3 = unsafe { _mm512_maddubs_epi16(u3.0, s3.0) };
        // SAFETY: AVX-512BW (`self`): 16-bit additions, none of which leaves the range (above).
        let low = unsafe { _mm512_add_epi16(p0, p1) };
        // SAFETY: as above.
        let high = unsafe { _mm512_add_epi16(p2, p3) };
        // SAFETY: as above.
        let sum = unsafe { _mm512_add_epi16(low, high) };
        // SAFETY: AVX-512BW (`self`).
        let ones = unsafe { _mm512_set1_epi16(1) };
        // SAFETY: AVX-512BW (`self`): the pairwise widening add of 16-bit lanes.
        I32x16(unsafe { _mm512_madd_epi16(sum, ones) })
    }
}

impl Avx512Vnni {
    /// **`acc` plus sixteen sums of four unsigned-by-signed byte products** (`VPDPBUSD`): lane `i`
    /// is `acc[i] + u[4i]·s[4i] + … + u[4i+3]·s[4i+3]` in `i32` (wrapping, like the instruction),
    /// `s` the bytes of `words`. Every byte product widens straight to 32 bits, so nothing
    /// saturates; the sum is exact for any order of accumulation while it stays in `i32`.
    #[inline(always)]
    #[must_use]
    pub fn dot_accumulate(self, acc: I32x16, u: U8x64, words: I32x16) -> I32x16 {
        // SAFETY: AVX512_VNNI with AVX-512F, which this token proves.
        I32x16(unsafe { _mm512_dpbusd_epi32(acc.0, u.0, words.0) })
    }
}

impl U8x64 {
    /// **The two nibbles of every byte**, each as a byte in `0..16`: `(byte & 15, byte >> 4)`
    /// (`VPANDD`; `VPSRLW` by four then `VPANDD`, the mask clearing the bits the 16-bit shift
    /// brings in from the neighbouring byte).
    #[inline(always)]
    #[must_use]
    pub fn nibbles(self) -> (U8x64, U8x64) {
        // SAFETY: AVX-512BW, proven by this value's existence.
        let mask = unsafe { _mm512_set1_epi8(0x0f) };
        // SAFETY: AVX-512F, proven by this value's existence.
        let low = unsafe { _mm512_and_si512(self.0, mask) };
        // SAFETY: AVX-512BW, proven by this value's existence: each 16-bit lane shifted right by 4.
        let shifted = unsafe { _mm512_srli_epi16::<4>(self.0) };
        // SAFETY: AVX-512F, proven by this value's existence.
        let high = unsafe { _mm512_and_si512(shifted, mask) };
        (U8x64(low), U8x64(high))
    }

    /// **Each byte replaced by the table entry it indexes** (`VPSHUFB`): `self` holds indices in
    /// `0..16` (an index with its top bit set would give zero), `table` a 16-entry table repeated in
    /// every 128-bit lane ([`Avx512::u8x64_table16`]).
    #[inline(always)]
    #[must_use]
    pub fn lookup16(self, table: U8x64) -> U8x64 {
        // SAFETY: AVX-512BW, proven by this value's existence.
        U8x64(unsafe { _mm512_shuffle_epi8(table.0, self.0) })
    }
}

impl I32x16 {
    /// Each lane converted to `f32`, rounded to nearest even (`VCVTDQ2PS` under the default
    /// MXCSR): exact for every lane below `2^24` in magnitude.
    #[inline(always)]
    #[must_use]
    pub fn to_f32(self) -> F32x16 {
        // SAFETY: AVX-512F, proven by this value's existence.
        F32x16(unsafe { _mm512_cvtepi32_ps(self.0) })
    }

    /// The lanes' bits read as `f32` (a cast; no instruction).
    #[inline(always)]
    #[must_use]
    pub fn as_f32_bits(self) -> F32x16 {
        // SAFETY: AVX-512F, proven by this value's existence (a bit cast).
        F32x16(unsafe { _mm512_castsi512_ps(self.0) })
    }

    /// Lanes where `self == rhs`.
    #[inline(always)]
    #[must_use]
    pub fn eq_mask(self, rhs: I32x16) -> Mask16 {
        // SAFETY: AVX-512F, proven by this value's existence.
        Mask16(unsafe { _mm512_cmpeq_epi32_mask(self.0, rhs.0) })
    }
}

impl F32x16 {
    /// Lane-wise `floor` (`VRNDSCALEPS` toward negative infinity, no precision exception): exact.
    #[inline(always)]
    #[must_use]
    pub fn floor(self) -> F32x16 {
        // SAFETY: AVX-512F, proven by this value's existence.
        F32x16(unsafe {
            _mm512_roundscale_ps::<{ _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC }>(self.0)
        })
    }

    /// Lanes where `self >= rhs` (ordered: false where either is NaN, `_CMP_GE_OQ`).
    #[inline(always)]
    #[must_use]
    pub fn ge_mask(self, rhs: F32x16) -> Mask16 {
        // SAFETY: AVX-512F, proven by this value's existence.
        Mask16(unsafe { _mm512_cmp_ps_mask::<_CMP_GE_OQ>(self.0, rhs.0) })
    }

    /// Lanes where `self < rhs` (ordered: false where either is NaN, `_CMP_LT_OQ`).
    #[inline(always)]
    #[must_use]
    pub fn lt_mask(self, rhs: F32x16) -> Mask16 {
        // SAFETY: AVX-512F, proven by this value's existence.
        Mask16(unsafe { _mm512_cmp_ps_mask::<_CMP_LT_OQ>(self.0, rhs.0) })
    }

    /// Lanes where `self == rhs` (ordered, `_CMP_EQ_OQ`).
    #[inline(always)]
    #[must_use]
    pub fn eq_mask(self, rhs: F32x16) -> Mask16 {
        // SAFETY: AVX-512F, proven by this value's existence.
        Mask16(unsafe { _mm512_cmp_ps_mask::<_CMP_EQ_OQ>(self.0, rhs.0) })
    }

    /// Each lane truncated toward zero to `i32` (`VCVTTPS2DQ`): exact for an integral lane inside
    /// `i32`; a lane outside it (or NaN) gives `i32::MIN`, the instruction's indefinite value.
    #[inline(always)]
    #[must_use]
    pub fn to_i32_truncated(self) -> I32x16 {
        // SAFETY: AVX-512F, proven by this value's existence.
        I32x16(unsafe { _mm512_cvttps_epi32(self.0) })
    }

    /// The lanes' bits read as `i32` (a cast; no instruction).
    #[inline(always)]
    #[must_use]
    pub fn to_bits(self) -> I32x16 {
        // SAFETY: AVX-512F, proven by this value's existence (a bit cast).
        I32x16(unsafe { _mm512_castps_si512(self.0) })
    }
}

// ------------------------------------------------------------------------------------------------
// AVX2: 32 bytes
// ------------------------------------------------------------------------------------------------

impl Avx2 {
    /// **A 16-entry byte table repeated in both 128-bit lanes**, the operand
    /// [`U8x32::lookup16`] reads (`VBROADCASTI128`).
    #[inline(always)]
    #[must_use]
    pub fn u8x32_table16(self, table: &[u8; 16]) -> U8x32 {
        // SAFETY: SSE2 (baseline); the unaligned load reads exactly the 16 bytes of `table`.
        let row = unsafe { _mm_loadu_si128(table.as_ptr().cast()) };
        // SAFETY: AVX2 (`self`).
        U8x32(unsafe { _mm256_broadcastsi128_si256(row) })
    }
}

impl U8x32 {
    /// **The two nibbles of every byte**, each as a byte in `0..16`: `(byte & 15, byte >> 4)`.
    #[inline(always)]
    #[must_use]
    pub fn nibbles(self) -> (U8x32, U8x32) {
        // SAFETY: AVX2, proven by this value's existence.
        let mask = unsafe { _mm256_set1_epi8(0x0f) };
        // SAFETY: AVX2, proven by this value's existence.
        let low = unsafe { _mm256_and_si256(self.0, mask) };
        // SAFETY: AVX2, proven by this value's existence: each 16-bit lane shifted right by 4.
        let shifted = unsafe { _mm256_srli_epi16::<4>(self.0) };
        // SAFETY: AVX2, proven by this value's existence.
        let high = unsafe { _mm256_and_si256(shifted, mask) };
        (U8x32(low), U8x32(high))
    }

    /// **Each byte replaced by the table entry it indexes** (`VPSHUFB`): indices in `0..16`, the
    /// table repeated in both 128-bit lanes ([`Avx2::u8x32_table16`]).
    #[inline(always)]
    #[must_use]
    pub fn lookup16(self, table: U8x32) -> U8x32 {
        // SAFETY: AVX2, proven by this value's existence.
        U8x32(unsafe { _mm256_shuffle_epi8(table.0, self.0) })
    }

    /// The same bytes as signed bytes (a reinterpretation; no instruction).
    #[inline(always)]
    #[must_use]
    pub fn as_i8(self) -> I8x32 {
        I8x32(self.0)
    }
}

impl I32x8 {
    /// The lanes' bits read as `f32` (a cast; no instruction).
    #[inline(always)]
    #[must_use]
    pub fn as_f32_bits(self) -> F32x8 {
        // SAFETY: AVX, implied by this value's existence (a bit cast).
        F32x8(unsafe { _mm256_castsi256_ps(self.0) })
    }

    /// Lanes where `self == rhs`.
    #[inline(always)]
    #[must_use]
    pub fn eq_mask(self, rhs: I32x8) -> Mask8 {
        // SAFETY: AVX2, proven by this value's existence.
        let equal = unsafe { _mm256_cmpeq_epi32(self.0, rhs.0) };
        // SAFETY: AVX (a bit cast): every bit of a selected lane is set, which `Mask8::select` reads.
        Mask8(unsafe { _mm256_castsi256_ps(equal) })
    }
}

impl F32x8 {
    /// Lane-wise `floor` (`VROUNDPS` toward negative infinity, no precision exception): exact.
    #[inline(always)]
    #[must_use]
    pub fn floor(self) -> F32x8 {
        // SAFETY: AVX, proven by this value's existence.
        F32x8(unsafe { _mm256_round_ps::<{ _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC }>(self.0) })
    }

    /// Lanes where `self >= rhs` (ordered, `_CMP_GE_OQ`).
    #[inline(always)]
    #[must_use]
    pub fn ge_mask(self, rhs: F32x8) -> Mask8 {
        // SAFETY: AVX, proven by this value's existence.
        Mask8(unsafe { _mm256_cmp_ps::<_CMP_GE_OQ>(self.0, rhs.0) })
    }

    /// Lanes where `self < rhs` (ordered, `_CMP_LT_OQ`).
    #[inline(always)]
    #[must_use]
    pub fn lt_mask(self, rhs: F32x8) -> Mask8 {
        // SAFETY: AVX, proven by this value's existence.
        Mask8(unsafe { _mm256_cmp_ps::<_CMP_LT_OQ>(self.0, rhs.0) })
    }

    /// Each lane truncated toward zero to `i32` (`VCVTTPS2DQ`): exact for an integral lane inside
    /// `i32`; a lane outside it (or NaN) gives `i32::MIN`.
    #[inline(always)]
    #[must_use]
    pub fn to_i32_truncated(self) -> I32x8 {
        // SAFETY: AVX, proven by this value's existence.
        I32x8(unsafe { _mm256_cvttps_epi32(self.0) })
    }

    /// The lanes' bits read as `i32` (a cast; no instruction).
    #[inline(always)]
    #[must_use]
    pub fn to_bits(self) -> I32x8 {
        // SAFETY: AVX, proven by this value's existence (a bit cast).
        I32x8(unsafe { _mm256_castps_si256(self.0) })
    }
}

/// Lane-wise `self / rhs`, the correctly rounded IEEE division (`VDIVPS`).
impl std::ops::Div for F32x16 {
    type Output = F32x16;

    #[inline(always)]
    fn div(self, rhs: F32x16) -> F32x16 {
        // SAFETY: AVX-512F, proven by this value's existence.
        F32x16(unsafe { _mm512_div_ps(self.0, rhs.0) })
    }
}

/// Lane-wise `self / rhs`, the correctly rounded IEEE division (`VDIVPS`).
impl std::ops::Div for F32x8 {
    type Output = F32x8;

    #[inline(always)]
    fn div(self, rhs: F32x8) -> F32x8 {
        // SAFETY: AVX, proven by this value's existence.
        F32x8(unsafe { _mm256_div_ps(self.0, rhs.0) })
    }
}

#[cfg(test)]
mod tests {
    use crate::Isa;

    fn bytes(seed: u64) -> [u8; 64] {
        let mut state = seed;
        std::array::from_fn(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 56) as u8
        })
    }

    const TABLE: [u8; 16] = [12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0];

    #[test]
    fn avx512_nibbles_lookup_and_dots_match_their_scalar_definitions() {
        let Some(t) = Isa::detect().avx512() else {
            return;
        };
        for seed in 0..64 {
            let raw = bytes(seed);
            let acts = bytes(seed + 1000);
            let (low, high) = t.u8x64_load(&raw).nibbles();
            let table = t.u8x64_table16(&TABLE);
            let wl = low.lookup16(table);
            let wh = high.lookup16(table);
            let words: [i32; 16] = std::array::from_fn(|i| {
                i32::from_le_bytes([
                    acts[4 * i],
                    acts[4 * i + 1],
                    acts[4 * i + 2],
                    acts[4 * i + 3],
                ])
            });
            let w = t.i32x16_load(&words);
            let dl = t.dot4_u8_i8(wl, w).to_array();
            let dh = t.dot4_u8_i8(wh, w).to_array();
            for i in 0..16 {
                let mut el = 0_i32;
                let mut eh = 0_i32;
                for k in 0..4 {
                    let s = i32::from(acts[4 * i + k] as i8);
                    el += i32::from(TABLE[usize::from(raw[4 * i + k] & 15)]) * s;
                    eh += i32::from(TABLE[usize::from(raw[4 * i + k] >> 4)]) * s;
                }
                assert_eq!(dl[i], el);
                assert_eq!(dh[i], eh);
            }
            let words4: [_; 4] = std::array::from_fn(|c| {
                t.i32x16_load(&std::array::from_fn(|i| words[(i + 5 * c) % 16]))
            });
            let sixteen = t.dot16_u8_i8([wl, wh, wh, wl], words4).to_array();
            for i in 0..16 {
                let mut want = 0_i32;
                for (c, u) in [&raw, &raw, &raw, &raw].into_iter().enumerate() {
                    let word = words[(i + 5 * c) % 16].to_le_bytes();
                    for k in 0..4 {
                        let code = if c == 1 || c == 2 {
                            u[4 * i + k] >> 4
                        } else {
                            u[4 * i + k] & 15
                        };
                        want += i32::from(TABLE[usize::from(code)]) * i32::from(word[k] as i8);
                    }
                }
                assert_eq!(sixteen[i], want);
            }
            if let Some(v) = Isa::detect().avx512_vnni() {
                let acc = t.i32x16_splat(7);
                let got = v.dot_accumulate(acc, wl, w).to_array();
                for i in 0..16 {
                    assert_eq!(got[i], dl[i] + 7);
                }
            }
        }
    }

    #[test]
    fn avx512_sixteen_byte_dot_is_exact_at_its_bounds() {
        let Some(t) = Isa::detect().avx512() else {
            return;
        };
        let table = t.u8x64_table16(&TABLE);
        // Code 7 is the weight +12, so `w + 12 = 24`; code 15 is -12, so `w + 12 = 0`.
        let most = t.u8x64_load(&[0x77; 64]).nibbles().0.lookup16(table);
        for byte in [-128_i8, -127, 127] {
            let word = i32::from_le_bytes([byte as u8; 4]);
            let words = [t.i32x16_splat(word); 4];
            let got = t.dot16_u8_i8([most; 4], words).to_array();
            assert_eq!(got, [16 * 24 * i32::from(byte); 16]);
        }
    }

    #[test]
    fn avx512_float_operations_are_the_ieee_ones() {
        let Some(t) = Isa::detect().avx512() else {
            return;
        };
        let values: [f32; 16] = [
            -32.5,
            -32.0,
            -0.0,
            0.0,
            0.75,
            127.99,
            128.0,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            1.0e-40,
            -1.0e-40,
            3.0,
            -3.25,
            1.0e30,
            5.5,
        ];
        let x = t.f32x16_load(&values);
        let floor = x.floor().to_array();
        let quotient = (x / t.f32x16_splat(3.0)).to_array();
        let ge = x.ge_mask(t.f32x16_splat(128.0)).bits();
        let lt = x.lt_mask(t.f32x16_splat(-32.0)).bits();
        for (i, v) in values.iter().enumerate() {
            assert_eq!(floor[i].to_bits(), v.floor().to_bits(), "floor {v}");
            assert_eq!(quotient[i].to_bits(), (v / 3.0).to_bits(), "div {v}");
            assert_eq!(ge >> i & 1 == 1, *v >= 128.0);
            assert_eq!(lt >> i & 1 == 1, *v < -32.0);
        }
        let ints = t.f32x16_load(&[3.0; 16]).to_i32_truncated().to_array();
        assert_eq!(ints, [3; 16]);
        let bits = t.i32x16_splat(0x3f80_0000).as_f32_bits().to_array();
        assert_eq!(bits, [1.0; 16]);
        assert_eq!(t.i32x16_splat(5).to_f32().to_array(), [5.0; 16]);
    }

    #[test]
    fn avx2_nibbles_and_lookup_match_their_scalar_definitions() {
        let Some(t) = Isa::detect().avx2() else {
            return;
        };
        for seed in 0..32 {
            let raw = bytes(seed);
            let half: [u8; 32] = std::array::from_fn(|i| raw[i]);
            let (low, high) = t.u8x32_load(&half).nibbles();
            let table = t.u8x32_table16(&TABLE);
            let mut wl = [0_u8; 32];
            let mut wh = [0_u8; 32];
            let one = t.i8x32_broadcast4(&[1, 0, 0, 0]);
            let dl = t.dot_u8_i8(low.lookup16(table), one).to_array();
            let dh = t.dot_u8_i8(high.lookup16(table), one).to_array();
            for i in 0..32 {
                wl[i] = TABLE[usize::from(half[i] & 15)];
                wh[i] = TABLE[usize::from(half[i] >> 4)];
            }
            for i in 0..8 {
                assert_eq!(dl[i], i32::from(wl[4 * i]));
                assert_eq!(dh[i], i32::from(wh[4 * i]));
            }
        }
        let x = t.f32x8_load(&[-32.5, 0.5, 127.5, 128.0, f32::NAN, -1.0e-40, 7.0, -7.5]);
        let floor = x.floor().to_array();
        for (got, want) in floor.iter().zip([-33.0_f32, 0.0, 127.0, 128.0]) {
            assert_eq!(got.to_bits(), want.to_bits());
        }
        assert_eq!(x.ge_mask(t.f32x8_splat(128.0)).bits(), 0b0000_1000);
        assert_eq!(x.lt_mask(t.f32x8_splat(-32.0)).bits(), 0b0000_0001);
        assert_eq!(t.i32x8_splat(3).eq_mask(t.i32x8_splat(3)).bits(), 0xff);
    }
}
