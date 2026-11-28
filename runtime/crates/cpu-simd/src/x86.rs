// =============================================================================
// File: x86.rs
// Description: Safe x86_64 lane types for AVX2 and AVX-512 bodies: bounds-checked loads and stores from arrays and slices, masked tails, the arithmetic bit-exact kernels need (no fused multiply-add in their operators), and the fused multiply-add a tolerance kernel (`FusedKernel`) may call by name.
// Example: let x = t.f32x16_load(chunk); let y = acc + x * w; y.store(out);
// =============================================================================

//! **Why a value of these types is proof.** Every lane type has a private field and is created only
//! by a token's method ([`Avx2`], [`Avx512`]), and a token exists only after detection. So each
//! method below may execute its instruction: the `unsafe` in it is the call into a
//! `#[target_feature]` intrinsic (or a pointer-taking load or store) whose precondition the value's
//! existence already proves, plus, for loads and stores, a length the argument's type or a check
//! just above proves.
//!
//! **Semantics worth knowing.** `max`/`min` are the x86 `MAXPS`/`MINPS`/`PMAXSD` rules: for floats,
//! when either operand is NaN, or both are zeros of either sign, the result is the **second**
//! operand (`rhs`). Integer `mul_lo` keeps the low 32 bits. `shift_right_arith`/`shift_left` take a count; a count
//! of 32 or more gives all sign bits (arithmetic right) or zero (left), as the instructions do.
//!
//! **Masks and the stride-2 read** (CG1). [`Mask16`]/[`Mask8`] come only from a comparison
//! (`gt_or_unordered`, `unordered`) and select between two lane values bit for bit; `even_lanes`
//! reads every second value of two consecutive vectors (a stride-2 convolution or pooling row).
//!
//! **Not here yet.** 16-bit lanes, other permutes and conversions: the JPEG decoder (slice B) adds
//! what it needs, each with its own reviewed `SAFETY` comment.
#![cfg(target_arch = "x86_64")]

use std::arch::x86_64::{
    __m128i, __m256, __m256i, __m512, __m512i, __mmask16, _CMP_NLE_UQ, _CMP_UNORD_Q,
    _MM_FROUND_NO_EXC, _MM_FROUND_TO_NEAREST_INT, _mm_cvtsi32_si128, _mm_loadu_si128,
    _mm_storeu_si128, _mm256_abs_epi8, _mm256_add_epi32, _mm256_add_ps, _mm256_blendv_ps,
    _mm256_castpd_ps, _mm256_castps_pd, _mm256_cmp_ps, _mm256_cvtph_ps, _mm256_cvtps_ph,
    _mm256_dpbusd_epi32, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_loadu_si256, _mm256_madd_epi16,
    _mm256_maddubs_epi16, _mm256_max_epi32, _mm256_max_ps, _mm256_min_epi32, _mm256_min_ps,
    _mm256_movemask_ps, _mm256_mul_ps, _mm256_mullo_epi32, _mm256_or_ps, _mm256_permute2x128_si256,
    _mm256_permute4x64_pd, _mm256_set1_epi16, _mm256_set1_epi32, _mm256_set1_ps,
    _mm256_setzero_si256, _mm256_shuffle_ps, _mm256_sign_epi8, _mm256_sll_epi32, _mm256_sra_epi32,
    _mm256_storeu_ps, _mm256_storeu_si256, _mm256_sub_epi32, _mm256_sub_ps, _mm256_unpackhi_epi32,
    _mm256_unpackhi_epi64, _mm256_unpacklo_epi32, _mm256_unpacklo_epi64, _mm512_add_epi32,
    _mm512_add_ps, _mm512_cmp_ps_mask, _mm512_cvtph_ps, _mm512_cvtps_ph, _mm512_fmadd_ps,
    _mm512_loadu_epi32, _mm512_loadu_ps, _mm512_mask_blend_ps, _mm512_mask_loadu_ps,
    _mm512_mask_storeu_epi32, _mm512_mask_storeu_ps, _mm512_maskz_loadu_epi32,
    _mm512_maskz_loadu_ps, _mm512_max_epi32, _mm512_max_ps, _mm512_min_epi32, _mm512_min_ps,
    _mm512_mul_ps, _mm512_mullo_epi32, _mm512_permutex2var_ps, _mm512_set1_epi32, _mm512_set1_ps,
    _mm512_setr_epi32, _mm512_sll_epi32, _mm512_sra_epi32, _mm512_storeu_epi32, _mm512_storeu_ps,
    _mm512_sub_epi32, _mm512_sub_ps,
};

use crate::isa::{Avx2, Avx2F16c, Avx2Fma, Avx512};

/// A slice was shorter than the vector a load or a store needs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaneShortfall {
    /// Elements the operation needs.
    pub needed: usize,
    /// Elements the slice has.
    pub available: usize,
}

/// The shift count register the `sra`/`sll` instructions read: the low 64 bits. Counts of 32 or
/// more saturate in the instruction, so clamping to 32 keeps the meaning and fits an `i32`.
#[inline(always)]
fn shift_count(bits: u32) -> __m128i {
    let count = i32::try_from(bits.min(32)).unwrap_or(32);
    // SAFETY: `_mm_cvtsi32_si128` is SSE2, part of the x86_64 baseline every x86_64 CPU executes.
    unsafe { _mm_cvtsi32_si128(count) }
}

/// The AVX-512 mask selecting the first `len.min(16)` lanes.
#[inline(always)]
fn mask16(len: usize) -> __mmask16 {
    if len >= 16 {
        u16::MAX
    } else {
        // `len < 16`, so the shift is in range and the result fits.
        u16::try_from((1_u32 << len) - 1).unwrap_or(u16::MAX)
    }
}

/// The lanes `first..last` of a `lanes`-wide window at element `start` that fall inside a row of
/// `elements` elements: lane `k` is element `start + k`. Empty (`first ≥ last`) when none does.
#[inline(always)]
fn window_lanes(elements: usize, start: isize, lanes: usize) -> (usize, usize) {
    let first = usize::try_from(start.saturating_neg()).map_or(0, |f| f.min(lanes));
    let last = match usize::try_from(start) {
        Ok(start) => elements.saturating_sub(start).min(lanes),
        Err(_) => elements.saturating_add(start.unsigned_abs()).min(lanes),
    };
    (first, last)
}

// ------------------------------------------------------------------------------------------------
// AVX-512: 16 × f32 and 16 × i32
// ------------------------------------------------------------------------------------------------

/// Sixteen `f32` lanes in one AVX-512 register.
///
/// Code outside the crate cannot make one from a register (only a token's methods can):
///
/// ```compile_fail,E0423
/// # use std::arch::x86_64::*;
/// let forged = tenta_cpu_simd::x86::F32x16(unsafe { _mm512_setzero_ps() });
/// ```
#[derive(Clone, Copy, Debug)]
pub struct F32x16(pub(crate) __m512);

/// Sixteen `i32` lanes in one AVX-512 register.
///
/// Code outside the crate cannot make one from a register (only a token's methods can):
///
/// ```compile_fail,E0423
/// # use std::arch::x86_64::*;
/// let forged = tenta_cpu_simd::x86::I32x16(unsafe { _mm512_setzero_si512() });
/// ```
#[derive(Clone, Copy, Debug)]
pub struct I32x16(pub(crate) __m512i);

impl Avx512 {
    /// Every lane set to `value`.
    #[inline(always)]
    #[must_use]
    pub fn f32x16_splat(self, value: f32) -> F32x16 {
        // SAFETY: AVX-512F, which `self` proves.
        F32x16(unsafe { _mm512_set1_ps(value) })
    }

    /// Sixteen lanes from an array: the length is the type.
    #[inline(always)]
    #[must_use]
    pub fn f32x16_load(self, source: &[f32; 16]) -> F32x16 {
        // SAFETY: AVX-512F (`self`); the unaligned load reads exactly the 64 bytes of `source`.
        F32x16(unsafe { _mm512_loadu_ps(source.as_ptr()) })
    }

    /// The first sixteen elements of `source`, or a shortfall when it has fewer.
    #[inline(always)]
    pub fn f32x16_load_slice(self, source: &[f32]) -> Result<F32x16, LaneShortfall> {
        match source.first_chunk::<16>() {
            Some(chunk) => Ok(self.f32x16_load(chunk)),
            None => Err(LaneShortfall {
                needed: 16,
                available: source.len(),
            }),
        }
    }

    /// The first `source.len().min(16)` elements of `source`, zeros in the remaining lanes: the
    /// tail of a row.
    #[inline(always)]
    #[must_use]
    pub fn f32x16_load_partial(self, source: &[f32]) -> F32x16 {
        if source.is_empty() {
            return self.f32x16_splat(0.0);
        }
        let mask = mask16(source.len());
        // SAFETY: AVX-512F (`self`). `source` is not empty, so its pointer is a live element. The
        // masked load reads only the lanes `mask` selects, the first `min(len, 16)` elements, all
        // in bounds; AVX-512 suppresses faults on masked-off elements (Intel SDM and AMD APM,
        // EVEX memory fault suppression), unlike AVX `vmaskmov`.
        F32x16(unsafe { _mm512_maskz_loadu_ps(mask, source.as_ptr()) })
    }

    /// **Sixteen IEEE half-precision values as `f32`**, exactly (`vcvtph2ps`, AVX-512F): every
    /// finite, infinite and subnormal half converts to the one `f32` of the same value; a NaN
    /// keeps its sign and payload and is made quiet (a signalling NaN gains the quiet bit).
    #[inline(always)]
    #[must_use]
    pub fn f32x16_from_f16(self, source: &[u16; 16]) -> F32x16 {
        // SAFETY: AVX-512F (`self`, which implies AVX); the unaligned load reads exactly the 32
        // bytes of `source`.
        let halves = unsafe { _mm256_loadu_si256(source.as_ptr().cast::<__m256i>()) };
        // SAFETY: AVX-512F, which `self` proves.
        F32x16(unsafe { _mm512_cvtph_ps(halves) })
    }

    /// **Sixteen `f32` values as IEEE half-precision bit patterns**, round to nearest even (`vcvtps2ph`, AVX-512F): the same half as the scalar `tenta_quant::f32_to_fp16` for every input, a NaN
    /// included: the instruction keeps a NaN's payload, the scalar definition answers the sign with `0x7e00`, so a lane that is a NaN is overwritten with that.
    #[inline(always)]
    #[must_use]
    pub fn f16_bits(self, value: F32x16) -> [u16; 16] {
        const ROUNDING: i32 = _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC;
        // SAFETY: AVX-512F, which `self` proves: the conversion with an explicit rounding mode.
        let halves = unsafe { _mm512_cvtps_ph::<ROUNDING>(value.0) };
        let mut out = [0_u16; 16];
        // SAFETY: AVX (implied by AVX-512F); the unaligned store writes exactly the 32 bytes of `out`.
        unsafe { _mm256_storeu_si256(out.as_mut_ptr().cast::<__m256i>(), halves) };
        // SAFETY: AVX-512F, which `self` proves: the lanes that are NaN (unordered with themselves).
        let nan = unsafe { _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(value.0, value.0) };
        if nan != 0 {
            let lanes = value.to_array();
            for (lane, (half, source)) in out.iter_mut().zip(lanes).enumerate() {
                if nan >> lane & 1 == 1 {
                    *half = ((source.to_bits() >> 16) & 0x8000) as u16 | 0x7e00;
                }
            }
        }
        out
    }

    /// Sixteen little-endian `f32` values from 64 bytes (x86 memory is little-endian).
    #[inline(always)]
    #[must_use]
    pub fn f32x16_load_le_bytes(self, source: &[u8; 64]) -> F32x16 {
        // SAFETY: AVX-512F (`self`); the unaligned load reads exactly the 64 bytes of `source`,
        // and every bit pattern is a valid `f32`.
        F32x16(unsafe { _mm512_loadu_ps(source.as_ptr().cast::<f32>()) })
    }

    /// Sixteen lanes of a row of little-endian `f32` values (`row.len() / 4` whole elements):
    /// lane `k` is element `start + k` when the row has it, and `fill` where it does not (before
    /// the row's start, past its end) — a padded row's edge in one masked load.
    #[inline(always)]
    #[must_use]
    pub fn f32x16_load_le_window(self, row: &[u8], start: isize, fill: f32) -> F32x16 {
        let (first, last) = window_lanes(row.len() / 4, start, 16);
        if first >= last {
            return self.f32x16_splat(fill);
        }
        if first == 0
            && last == 16
            && let Some(chunk) = row
                .get(start.unsigned_abs() * 4..)
                .and_then(<[u8]>::first_chunk::<64>)
        {
            return self.f32x16_load_le_bytes(chunk);
        }
        let mask = mask16(last) & !mask16(first);
        // `first < last ≤ 16` and `start + first ≥ 0`, so `start` is above `-16` and `start · 4`
        // does not overflow; the pointer is only formed here, with `wrapping_offset`.
        let base = row.as_ptr().wrapping_offset(start * 4).cast::<f32>();
        let fill = self.f32x16_splat(fill);
        // SAFETY: AVX-512F (`self`). The mask selects lanes `first..last`, which are elements
        // `start + first ..= start + last − 1` of `row`, all in bounds (`window_lanes`); only they
        // are read. Masked-off lanes are not accessed and their faults are suppressed (EVEX memory
        // fault suppression), so the lanes before the row's start or past its end touch nothing.
        F32x16(unsafe { _mm512_mask_loadu_ps(fill.0, mask, base) })
    }

    /// Every lane set to `value`.
    #[inline(always)]
    #[must_use]
    pub fn i32x16_splat(self, value: i32) -> I32x16 {
        // SAFETY: AVX-512F, which `self` proves.
        I32x16(unsafe { _mm512_set1_epi32(value) })
    }

    /// Sixteen lanes from an array.
    #[inline(always)]
    #[must_use]
    pub fn i32x16_load(self, source: &[i32; 16]) -> I32x16 {
        // SAFETY: AVX-512F (`self`); the unaligned load reads exactly the 64 bytes of `source`.
        I32x16(unsafe { _mm512_loadu_epi32(source.as_ptr()) })
    }

    /// The first sixteen elements of `source`, or a shortfall.
    #[inline(always)]
    pub fn i32x16_load_slice(self, source: &[i32]) -> Result<I32x16, LaneShortfall> {
        match source.first_chunk::<16>() {
            Some(chunk) => Ok(self.i32x16_load(chunk)),
            None => Err(LaneShortfall {
                needed: 16,
                available: source.len(),
            }),
        }
    }

    /// The first `source.len().min(16)` elements, zeros elsewhere.
    #[inline(always)]
    #[must_use]
    pub fn i32x16_load_partial(self, source: &[i32]) -> I32x16 {
        if source.is_empty() {
            return self.i32x16_splat(0);
        }
        let mask = mask16(source.len());
        // SAFETY: AVX-512F (`self`); `source` is not empty; only the first `min(len, 16)` in-bounds
        // elements are read, and AVX-512 suppresses faults on masked-off elements.
        I32x16(unsafe { _mm512_maskz_loadu_epi32(mask, source.as_ptr()) })
    }
}

impl F32x16 {
    /// Lane-wise `MAXPS`: `rhs` when either is NaN or both are zero.
    #[inline(always)]
    #[must_use]
    pub fn max(self, rhs: F32x16) -> F32x16 {
        // SAFETY: AVX-512F, proven by this value's existence.
        F32x16(unsafe { _mm512_max_ps(self.0, rhs.0) })
    }

    /// Lane-wise `MINPS`: `rhs` when either is NaN or both are zero.
    #[inline(always)]
    #[must_use]
    pub fn min(self, rhs: F32x16) -> F32x16 {
        // SAFETY: AVX-512F, proven by this value's existence.
        F32x16(unsafe { _mm512_min_ps(self.0, rhs.0) })
    }

    /// All sixteen lanes into an array.
    #[inline(always)]
    pub fn store(self, destination: &mut [f32; 16]) {
        // SAFETY: AVX-512F (this value); the unaligned store writes exactly the 64 bytes of
        // `destination`, which is borrowed mutably.
        unsafe { _mm512_storeu_ps(destination.as_mut_ptr(), self.0) }
    }

    /// All sixteen lanes into the first sixteen elements of `destination`, or a shortfall (and no
    /// write) when it has fewer.
    #[inline(always)]
    pub fn store_slice(self, destination: &mut [f32]) -> Result<(), LaneShortfall> {
        let available = destination.len();
        match destination.first_chunk_mut::<16>() {
            Some(chunk) => {
                self.store(chunk);
                Ok(())
            }
            None => Err(LaneShortfall {
                needed: 16,
                available,
            }),
        }
    }

    /// The first `destination.len().min(16)` lanes into `destination`; returns how many.
    #[inline(always)]
    pub fn store_partial(self, destination: &mut [f32]) -> usize {
        let written = destination.len().min(16);
        if written == 0 {
            return 0;
        }
        let mask = mask16(written);
        // SAFETY: AVX-512F (this value); `destination` is not empty; the masked store writes only
        // the first `written` elements, all in bounds, and AVX-512 suppresses faults on
        // masked-off elements.
        unsafe { _mm512_mask_storeu_ps(destination.as_mut_ptr(), mask, self.0) }
        written
    }

    /// All sixteen lanes as little-endian bytes.
    #[inline(always)]
    pub fn store_le_bytes(self, destination: &mut [u8; 64]) {
        // SAFETY: AVX-512F (this value); the unaligned store writes exactly the 64 bytes of
        // `destination`.
        unsafe { _mm512_storeu_ps(destination.as_mut_ptr().cast::<f32>(), self.0) }
    }

    /// The lanes as an array.
    #[inline(always)]
    #[must_use]
    pub fn to_array(self) -> [f32; 16] {
        let mut out = [0.0; 16];
        self.store(&mut out);
        out
    }
}

/// A lane mask over an [`F32x16`]: one bit per lane, from a comparison.
///
/// Created only by a comparison of two [`F32x16`] values, and used only with [`F32x16`] values, so
/// its methods may execute AVX-512 instructions. Code outside the crate cannot make one:
///
/// ```compile_fail,E0423
/// let forged = tenta_cpu_simd::x86::Mask16(0xffff);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mask16(pub(crate) __mmask16);

impl F32x16 {
    /// Lanes where `!(self <= rhs)`: `self > rhs`, or either operand is NaN (`_CMP_NLE_UQ`).
    /// `x.gt_or_unordered(zero)` is the Relu condition "x > 0 or NaN".
    #[inline(always)]
    #[must_use]
    pub fn gt_or_unordered(self, rhs: F32x16) -> Mask16 {
        // SAFETY: AVX-512F, proven by this value's existence.
        Mask16(unsafe { _mm512_cmp_ps_mask::<_CMP_NLE_UQ>(self.0, rhs.0) })
    }

    /// Lanes where either operand is NaN (`_CMP_UNORD_Q`); `x.unordered(x)` is "x is NaN".
    #[inline(always)]
    #[must_use]
    pub fn unordered(self, rhs: F32x16) -> Mask16 {
        // SAFETY: AVX-512F, proven by this value's existence.
        Mask16(unsafe { _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(self.0, rhs.0) })
    }

    /// The even lanes of the 32 values `self ++ high`: `[self[0], self[2], …, self[14], high[0],
    /// high[2], …, high[14]]` — a stride-2 read of 32 consecutive values (`VPERMT2PS`).
    #[inline(always)]
    #[must_use]
    pub fn even_lanes(self, high: F32x16) -> F32x16 {
        // SAFETY: AVX-512F, proven by this value's existence.
        let index =
            unsafe { _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30) };
        // SAFETY: AVX-512F, proven by this value's existence. Every index is below 32, so each lane
        // selects one of the 32 source lanes.
        F32x16(unsafe { _mm512_permutex2var_ps(self.0, index, high.0) })
    }
}

impl Mask16 {
    /// Lanes set in either mask.
    #[inline(always)]
    #[must_use]
    pub const fn or(self, rhs: Mask16) -> Mask16 {
        Mask16(self.0 | rhs.0)
    }

    /// The mask's bits, lane 0 in bit 0 (diagnostics and tests).
    #[inline(always)]
    #[must_use]
    pub const fn bits(self) -> u16 {
        self.0
    }

    /// Per lane, `if_true` where the mask is set, else `if_false`; bit patterns pass through
    /// unchanged (NaN payloads included).
    #[inline(always)]
    #[must_use]
    pub fn select(self, if_true: F32x16, if_false: F32x16) -> F32x16 {
        // SAFETY: AVX-512F, proven by the existence of `if_true` and `if_false`.
        F32x16(unsafe { _mm512_mask_blend_ps(self.0, if_false.0, if_true.0) })
    }
}

impl I32x16 {
    /// Lane-wise low 32 bits of `self × rhs` (wrapping).
    #[inline(always)]
    #[must_use]
    pub fn mul_lo(self, rhs: I32x16) -> I32x16 {
        // SAFETY: AVX-512F, proven by this value's existence.
        I32x16(unsafe { _mm512_mullo_epi32(self.0, rhs.0) })
    }

    /// Lane-wise arithmetic right shift by `bits` (32 or more: all sign bits).
    #[inline(always)]
    #[must_use]
    pub fn shift_right_arith(self, bits: u32) -> I32x16 {
        let count = shift_count(bits);
        // SAFETY: AVX-512F, proven by this value's existence.
        I32x16(unsafe { _mm512_sra_epi32(self.0, count) })
    }

    /// Lane-wise left shift by `bits` (32 or more: zero).
    #[inline(always)]
    #[must_use]
    pub fn shift_left(self, bits: u32) -> I32x16 {
        let count = shift_count(bits);
        // SAFETY: AVX-512F, proven by this value's existence.
        I32x16(unsafe { _mm512_sll_epi32(self.0, count) })
    }

    /// Lane-wise signed maximum.
    #[inline(always)]
    #[must_use]
    pub fn max(self, rhs: I32x16) -> I32x16 {
        // SAFETY: AVX-512F, proven by this value's existence.
        I32x16(unsafe { _mm512_max_epi32(self.0, rhs.0) })
    }

    /// Lane-wise signed minimum.
    #[inline(always)]
    #[must_use]
    pub fn min(self, rhs: I32x16) -> I32x16 {
        // SAFETY: AVX-512F, proven by this value's existence.
        I32x16(unsafe { _mm512_min_epi32(self.0, rhs.0) })
    }

    /// All sixteen lanes into an array.
    #[inline(always)]
    pub fn store(self, destination: &mut [i32; 16]) {
        // SAFETY: AVX-512F (this value); writes exactly the 64 bytes of `destination`.
        unsafe { _mm512_storeu_epi32(destination.as_mut_ptr(), self.0) }
    }

    /// All sixteen lanes into the first sixteen elements of `destination`, or a shortfall.
    #[inline(always)]
    pub fn store_slice(self, destination: &mut [i32]) -> Result<(), LaneShortfall> {
        let available = destination.len();
        match destination.first_chunk_mut::<16>() {
            Some(chunk) => {
                self.store(chunk);
                Ok(())
            }
            None => Err(LaneShortfall {
                needed: 16,
                available,
            }),
        }
    }

    /// The first `destination.len().min(16)` lanes; returns how many.
    #[inline(always)]
    pub fn store_partial(self, destination: &mut [i32]) -> usize {
        let written = destination.len().min(16);
        if written == 0 {
            return 0;
        }
        let mask = mask16(written);
        // SAFETY: AVX-512F (this value); `destination` is not empty; writes only the first
        // `written` in-bounds elements, and AVX-512 suppresses faults on masked-off elements.
        unsafe { _mm512_mask_storeu_epi32(destination.as_mut_ptr(), mask, self.0) }
        written
    }

    /// The lanes as an array.
    #[inline(always)]
    #[must_use]
    pub fn to_array(self) -> [i32; 16] {
        let mut out = [0; 16];
        self.store(&mut out);
        out
    }
}

impl Avx2 {
    /// **The 8 x 8 transpose of 32-bit words, straight from and to bytes**: eight rows of 32 bytes (eight words each) in, `out[c]` holds word `c` of every row, row 0 first (`out[c]` word `r`
    /// is `rows[r]` word `c`). Pure data movement (unpack, unpack, lane permute): every bit is where the scalar loop puts it.
    #[inline(always)]
    pub fn transpose_8x8_words(self, rows: [&[i8; 32]; 8], out: &mut [[i8; 32]; 8]) {
        let load = |row: &[i8; 32]| -> __m256i {
            // SAFETY: AVX (implied by AVX2, which `self` proves); the unaligned load reads exactly the 32 bytes of `row`.
            unsafe { _mm256_loadu_si256(row.as_ptr().cast::<__m256i>()) }
        };
        let [r0, r1, r2, r3, r4, r5, r6, r7] = rows.map(load);
        // SAFETY: AVX2, which `self` proves; a register-only shuffle.
        let lo32 = |a: __m256i, b: __m256i| unsafe { _mm256_unpacklo_epi32(a, b) };
        // SAFETY: AVX2, which `self` proves; a register-only shuffle.
        let hi32 = |a: __m256i, b: __m256i| unsafe { _mm256_unpackhi_epi32(a, b) };
        // SAFETY: AVX2, which `self` proves; a register-only shuffle.
        let lo64 = |a: __m256i, b: __m256i| unsafe { _mm256_unpacklo_epi64(a, b) };
        // SAFETY: AVX2, which `self` proves; a register-only shuffle.
        let hi64 = |a: __m256i, b: __m256i| unsafe { _mm256_unpackhi_epi64(a, b) };
        // SAFETY: AVX2, which `self` proves; a register-only shuffle.
        let low_halves =
            |a: __m256i, b: __m256i| unsafe { _mm256_permute2x128_si256::<0x20>(a, b) };
        // SAFETY: AVX2, which `self` proves; a register-only shuffle.
        let high_halves =
            |a: __m256i, b: __m256i| unsafe { _mm256_permute2x128_si256::<0x31>(a, b) };
        let (t0, t1) = (lo32(r0, r1), hi32(r0, r1));
        let (t2, t3) = (lo32(r2, r3), hi32(r2, r3));
        let (t4, t5) = (lo32(r4, r5), hi32(r4, r5));
        let (t6, t7) = (lo32(r6, r7), hi32(r6, r7));
        let (u0, u1) = (lo64(t0, t2), hi64(t0, t2));
        let (u2, u3) = (lo64(t1, t3), hi64(t1, t3));
        let (u4, u5) = (lo64(t4, t6), hi64(t4, t6));
        let (u6, u7) = (lo64(t5, t7), hi64(t5, t7));
        let columns = [
            low_halves(u0, u4),
            low_halves(u1, u5),
            low_halves(u2, u6),
            low_halves(u3, u7),
            high_halves(u0, u4),
            high_halves(u1, u5),
            high_halves(u2, u6),
            high_halves(u3, u7),
        ];
        for (row, column) in out.iter_mut().zip(columns) {
            // SAFETY: AVX (implied by AVX2, which `self` proves); the unaligned store writes exactly the 32 bytes of one output row.
            unsafe { _mm256_storeu_si256(row.as_mut_ptr().cast::<__m256i>(), column) };
        }
    }
}

impl Avx2F16c {
    /// **Eight IEEE halves as `f32`, exactly**: the `VCVTPH2PS` instruction. Every half converts to the `f32` of the same value (subnormals included); a NaN comes out quiet.
    #[inline(always)]
    #[must_use]
    pub fn f32x8_from_f16(self, source: &[u16; 8]) -> F32x8 {
        // SAFETY: SSE2; the unaligned load reads exactly the 16 bytes of `source`.
        let halves = unsafe { _mm_loadu_si128(source.as_ptr().cast::<__m128i>()) };
        // SAFETY: AVX and F16C, which `self` proves.
        F32x8(unsafe { _mm256_cvtph_ps(halves) })
    }

    /// **Eight `f32` as IEEE halves, round to nearest even**, bit for bit `tenta_quant::f32_to_fp16`: the `VCVTPS2PH` instruction with an explicit rounding mode, the NaN lanes
    /// overwritten as the function answers them (the instruction keeps a NaN's payload; the definition answers the sign with `0x7e00`).
    #[inline(always)]
    #[must_use]
    pub fn f16_bits(self, value: F32x8) -> [u16; 8] {
        // F16C's immediate is the rounding mode alone (bits 0-2): no exception-suppress bit, unlike AVX-512's.
        const ROUNDING: i32 = _MM_FROUND_TO_NEAREST_INT;
        // SAFETY: AVX and F16C, which `self` proves: the conversion with an explicit rounding mode.
        let halves = unsafe { _mm256_cvtps_ph::<ROUNDING>(value.0) };
        let mut out = [0_u16; 8];
        // SAFETY: SSE2; the unaligned store writes exactly the 16 bytes of `out`.
        unsafe { _mm_storeu_si128(out.as_mut_ptr().cast::<__m128i>(), halves) };
        // SAFETY: AVX, which `self` proves: the lanes that are NaN (unordered with themselves), one bit a lane.
        let unordered = unsafe { _mm256_cmp_ps::<_CMP_UNORD_Q>(value.0, value.0) };
        // SAFETY: AVX, which `self` proves: one sign bit a lane into an integer.
        let nan = unsafe { _mm256_movemask_ps(unordered) };
        if nan != 0 {
            for (lane, (half, source)) in out.iter_mut().zip(value.to_array()).enumerate() {
                if nan >> lane & 1 == 1 {
                    *half = ((source.to_bits() >> 16) & 0x8000) as u16 | 0x7e00;
                }
            }
        }
        out
    }
}

// ------------------------------------------------------------------------------------------------
// AVX2: 8 × f32 and 8 × i32
// ------------------------------------------------------------------------------------------------

/// Eight `f32` lanes in one AVX register.
///
/// Code outside the crate cannot make one from a register (only a token's methods can):
///
/// ```compile_fail,E0423
/// # use std::arch::x86_64::*;
/// let forged = tenta_cpu_simd::x86::F32x8(unsafe { _mm256_setzero_ps() });
/// ```
#[derive(Clone, Copy, Debug)]
pub struct F32x8(pub(crate) __m256);

/// Eight `i32` lanes in one AVX register.
///
/// Code outside the crate cannot make one from a register (only a token's methods can):
///
/// ```compile_fail,E0423
/// # use std::arch::x86_64::*;
/// let forged = tenta_cpu_simd::x86::I32x8(unsafe { _mm256_setzero_si256() });
/// ```
#[derive(Clone, Copy, Debug)]
pub struct I32x8(pub(crate) __m256i);

impl Avx2 {
    /// Every lane set to `value`.
    #[inline(always)]
    #[must_use]
    pub fn f32x8_splat(self, value: f32) -> F32x8 {
        // SAFETY: AVX, implied by AVX2, which `self` proves.
        F32x8(unsafe { _mm256_set1_ps(value) })
    }

    /// Eight lanes from an array.
    #[inline(always)]
    #[must_use]
    pub fn f32x8_load(self, source: &[f32; 8]) -> F32x8 {
        // SAFETY: AVX (`self`); the unaligned load reads exactly the 32 bytes of `source`.
        F32x8(unsafe { _mm256_loadu_ps(source.as_ptr()) })
    }

    /// The first eight elements of `source`, or a shortfall.
    #[inline(always)]
    pub fn f32x8_load_slice(self, source: &[f32]) -> Result<F32x8, LaneShortfall> {
        match source.first_chunk::<8>() {
            Some(chunk) => Ok(self.f32x8_load(chunk)),
            None => Err(LaneShortfall {
                needed: 8,
                available: source.len(),
            }),
        }
    }

    /// The first `source.len().min(8)` elements, zeros elsewhere.
    ///
    /// No `vmaskmovps`: AMD's manual allows a masked-off element to fault, so a short tail is
    /// assembled in a stack array and loaded whole; eight or more elements are a plain load.
    #[inline(always)]
    #[must_use]
    pub fn f32x8_load_partial(self, source: &[f32]) -> F32x8 {
        if let Some(chunk) = source.first_chunk::<8>() {
            return self.f32x8_load(chunk);
        }
        let mut lanes = [0.0_f32; 8];
        if let Some(head) = lanes.get_mut(..source.len()) {
            head.copy_from_slice(source);
        }
        self.f32x8_load(&lanes)
    }

    /// Eight little-endian `f32` values from 32 bytes.
    #[inline(always)]
    #[must_use]
    pub fn f32x8_load_le_bytes(self, source: &[u8; 32]) -> F32x8 {
        // SAFETY: AVX (`self`); reads exactly the 32 bytes of `source`; every bit pattern is an
        // `f32`.
        F32x8(unsafe { _mm256_loadu_ps(source.as_ptr().cast::<f32>()) })
    }

    /// Eight lanes of a row of little-endian `f32` values, as [`Avx512::f32x16_load_le_window`]:
    /// lane `k` is element `start + k` where the row has it, `fill` elsewhere. An edge is assembled
    /// in a stack array (no `vmaskmovps`, see [`Avx2::f32x8_load_partial`]).
    #[inline(always)]
    #[must_use]
    pub fn f32x8_load_le_window(self, row: &[u8], start: isize, fill: f32) -> F32x8 {
        let (first, last) = window_lanes(row.len() / 4, start, 8);
        if first == 0
            && last == 8
            && let Some(chunk) = row
                .get(start.unsigned_abs() * 4..)
                .and_then(<[u8]>::first_chunk::<32>)
        {
            return self.f32x8_load_le_bytes(chunk);
        }
        let mut lanes = [fill; 8];
        if first < last {
            // Element `start + first` is the first in the row (`window_lanes`), so the offset is
            // not negative.
            let offset = (start + first as isize).unsigned_abs() * 4;
            let source = row.get(offset..offset + (last - first) * 4).unwrap_or(&[]);
            for (lane, bytes) in lanes.iter_mut().skip(first).zip(source.as_chunks::<4>().0) {
                *lane = f32::from_le_bytes(*bytes);
            }
        }
        self.f32x8_load(&lanes)
    }

    /// Every lane set to `value`.
    #[inline(always)]
    #[must_use]
    pub fn i32x8_splat(self, value: i32) -> I32x8 {
        // SAFETY: AVX, implied by AVX2 (`self`).
        I32x8(unsafe { _mm256_set1_epi32(value) })
    }

    /// Eight lanes from an array.
    #[inline(always)]
    #[must_use]
    pub fn i32x8_load(self, source: &[i32; 8]) -> I32x8 {
        // SAFETY: AVX (`self`); reads exactly the 32 bytes of `source` (unaligned load).
        I32x8(unsafe { _mm256_loadu_si256(source.as_ptr().cast::<__m256i>()) })
    }

    /// The first eight elements of `source`, or a shortfall.
    #[inline(always)]
    pub fn i32x8_load_slice(self, source: &[i32]) -> Result<I32x8, LaneShortfall> {
        match source.first_chunk::<8>() {
            Some(chunk) => Ok(self.i32x8_load(chunk)),
            None => Err(LaneShortfall {
                needed: 8,
                available: source.len(),
            }),
        }
    }

    /// The first `source.len().min(8)` elements, zeros elsewhere (a short tail through a stack
    /// array, as [`Avx2::f32x8_load_partial`]).
    #[inline(always)]
    #[must_use]
    pub fn i32x8_load_partial(self, source: &[i32]) -> I32x8 {
        if let Some(chunk) = source.first_chunk::<8>() {
            return self.i32x8_load(chunk);
        }
        let mut lanes = [0_i32; 8];
        if let Some(head) = lanes.get_mut(..source.len()) {
            head.copy_from_slice(source);
        }
        self.i32x8_load(&lanes)
    }
}

impl F32x8 {
    /// Lane-wise `MAXPS`: `rhs` when either is NaN or both are zero.
    #[inline(always)]
    #[must_use]
    pub fn max(self, rhs: F32x8) -> F32x8 {
        // SAFETY: AVX, proven by this value's existence.
        F32x8(unsafe { _mm256_max_ps(self.0, rhs.0) })
    }

    /// Lane-wise `MINPS`: `rhs` when either is NaN or both are zero.
    #[inline(always)]
    #[must_use]
    pub fn min(self, rhs: F32x8) -> F32x8 {
        // SAFETY: AVX, proven by this value's existence.
        F32x8(unsafe { _mm256_min_ps(self.0, rhs.0) })
    }

    /// All eight lanes into an array.
    #[inline(always)]
    pub fn store(self, destination: &mut [f32; 8]) {
        // SAFETY: AVX (this value); writes exactly the 32 bytes of `destination`.
        unsafe { _mm256_storeu_ps(destination.as_mut_ptr(), self.0) }
    }

    /// All eight lanes into the first eight elements of `destination`, or a shortfall.
    #[inline(always)]
    pub fn store_slice(self, destination: &mut [f32]) -> Result<(), LaneShortfall> {
        let available = destination.len();
        match destination.first_chunk_mut::<8>() {
            Some(chunk) => {
                self.store(chunk);
                Ok(())
            }
            None => Err(LaneShortfall {
                needed: 8,
                available,
            }),
        }
    }

    /// The first `destination.len().min(8)` lanes; returns how many. No `vmaskmovps` (see
    /// [`Avx2::f32x8_load_partial`]): eight or more is a plain store, a short tail is copied from
    /// the lanes' array.
    #[inline(always)]
    pub fn store_partial(self, destination: &mut [f32]) -> usize {
        if let Some(chunk) = destination.first_chunk_mut::<8>() {
            self.store(chunk);
            return 8;
        }
        let written = destination.len();
        if let Some(head) = self.to_array().get(..written) {
            destination.copy_from_slice(head);
        }
        written
    }

    /// All eight lanes as little-endian bytes.
    #[inline(always)]
    pub fn store_le_bytes(self, destination: &mut [u8; 32]) {
        // SAFETY: AVX (this value); writes exactly the 32 bytes of `destination`.
        unsafe { _mm256_storeu_ps(destination.as_mut_ptr().cast::<f32>(), self.0) }
    }

    /// The lanes as an array.
    #[inline(always)]
    #[must_use]
    pub fn to_array(self) -> [f32; 8] {
        let mut out = [0.0; 8];
        self.store(&mut out);
        out
    }
}

/// A lane mask over an [`F32x8`]: all ones or all zeros per lane, from a comparison.
///
/// Created only by a comparison of two [`F32x8`] values. Code outside the crate cannot make one:
///
/// ```compile_fail,E0423
/// # use std::arch::x86_64::*;
/// let forged = tenta_cpu_simd::x86::Mask8(unsafe { _mm256_setzero_ps() });
/// ```
#[derive(Clone, Copy, Debug)]
pub struct Mask8(pub(crate) __m256);

impl F32x8 {
    /// Lanes where `!(self <= rhs)`: `self > rhs`, or either operand is NaN (`_CMP_NLE_UQ`).
    #[inline(always)]
    #[must_use]
    pub fn gt_or_unordered(self, rhs: F32x8) -> Mask8 {
        // SAFETY: AVX, proven by this value's existence.
        Mask8(unsafe { _mm256_cmp_ps::<_CMP_NLE_UQ>(self.0, rhs.0) })
    }

    /// Lanes where either operand is NaN (`_CMP_UNORD_Q`).
    #[inline(always)]
    #[must_use]
    pub fn unordered(self, rhs: F32x8) -> Mask8 {
        // SAFETY: AVX, proven by this value's existence.
        Mask8(unsafe { _mm256_cmp_ps::<_CMP_UNORD_Q>(self.0, rhs.0) })
    }

    /// The even lanes of the 16 values `self ++ high`: `[self[0], self[2], self[4], self[6],
    /// high[0], high[2], high[4], high[6]]` (`VSHUFPS`, then `VPERMPD` to restore the order).
    #[inline(always)]
    #[must_use]
    pub fn even_lanes(self, high: F32x8) -> F32x8 {
        // SAFETY: AVX, proven by this value's existence. Per 128-bit half: `[s0, s2, h0, h2]`.
        let shuffled = unsafe { _mm256_shuffle_ps::<0b10_00_10_00>(self.0, high.0) };
        // SAFETY: AVX (a bit cast; no instruction).
        let pairs = unsafe { _mm256_castps_pd(shuffled) };
        // SAFETY: AVX2, proven by this value's existence. The 64-bit pairs `[s0 s2, h0 h2, s4 s6,
        // h4 h6]` are put in the order 0, 2, 1, 3.
        let ordered = unsafe { _mm256_permute4x64_pd::<0b11_01_10_00>(pairs) };
        // SAFETY: AVX (a bit cast; no instruction).
        F32x8(unsafe { _mm256_castpd_ps(ordered) })
    }
}

impl Mask8 {
    /// Lanes set in either mask.
    #[inline(always)]
    #[must_use]
    pub fn or(self, rhs: Mask8) -> Mask8 {
        // SAFETY: AVX, proven by this mask's existence (made from `F32x8` values).
        Mask8(unsafe { _mm256_or_ps(self.0, rhs.0) })
    }

    /// The mask's bits, lane 0 in bit 0 (diagnostics and tests).
    #[inline(always)]
    #[must_use]
    pub fn bits(self) -> u8 {
        // SAFETY: AVX, proven by this mask's existence.
        let bits = unsafe { _mm256_movemask_ps(self.0) };
        u8::try_from(bits & 0xff).unwrap_or(u8::MAX)
    }

    /// Per lane, `if_true` where the mask is set, else `if_false`; bit patterns pass through.
    #[inline(always)]
    #[must_use]
    pub fn select(self, if_true: F32x8, if_false: F32x8) -> F32x8 {
        // SAFETY: AVX, proven by this mask's existence. A comparison sets every bit of a selected
        // lane, so the sign bit `VBLENDVPS` reads is the mask.
        F32x8(unsafe { _mm256_blendv_ps(if_false.0, if_true.0, self.0) })
    }
}

impl I32x8 {
    /// Lane-wise low 32 bits of `self × rhs`.
    #[inline(always)]
    #[must_use]
    pub fn mul_lo(self, rhs: I32x8) -> I32x8 {
        // SAFETY: AVX2, proven by this value's existence.
        I32x8(unsafe { _mm256_mullo_epi32(self.0, rhs.0) })
    }

    /// Lane-wise arithmetic right shift by `bits` (32 or more: all sign bits).
    #[inline(always)]
    #[must_use]
    pub fn shift_right_arith(self, bits: u32) -> I32x8 {
        let count = shift_count(bits);
        // SAFETY: AVX2, proven by this value's existence.
        I32x8(unsafe { _mm256_sra_epi32(self.0, count) })
    }

    /// Lane-wise left shift by `bits` (32 or more: zero).
    #[inline(always)]
    #[must_use]
    pub fn shift_left(self, bits: u32) -> I32x8 {
        let count = shift_count(bits);
        // SAFETY: AVX2, proven by this value's existence.
        I32x8(unsafe { _mm256_sll_epi32(self.0, count) })
    }

    /// Lane-wise signed maximum.
    #[inline(always)]
    #[must_use]
    pub fn max(self, rhs: I32x8) -> I32x8 {
        // SAFETY: AVX2, proven by this value's existence.
        I32x8(unsafe { _mm256_max_epi32(self.0, rhs.0) })
    }

    /// Lane-wise signed minimum.
    #[inline(always)]
    #[must_use]
    pub fn min(self, rhs: I32x8) -> I32x8 {
        // SAFETY: AVX2, proven by this value's existence.
        I32x8(unsafe { _mm256_min_epi32(self.0, rhs.0) })
    }

    /// All eight lanes into an array.
    #[inline(always)]
    pub fn store(self, destination: &mut [i32; 8]) {
        // SAFETY: AVX (this value); writes exactly the 32 bytes of `destination` (unaligned).
        unsafe { _mm256_storeu_si256(destination.as_mut_ptr().cast::<__m256i>(), self.0) }
    }

    /// All eight lanes into the first eight elements of `destination`, or a shortfall.
    #[inline(always)]
    pub fn store_slice(self, destination: &mut [i32]) -> Result<(), LaneShortfall> {
        let available = destination.len();
        match destination.first_chunk_mut::<8>() {
            Some(chunk) => {
                self.store(chunk);
                Ok(())
            }
            None => Err(LaneShortfall {
                needed: 8,
                available,
            }),
        }
    }

    /// The first `destination.len().min(8)` lanes; returns how many (a short tail through the
    /// lanes' array, as [`F32x8::store_partial`]).
    #[inline(always)]
    pub fn store_partial(self, destination: &mut [i32]) -> usize {
        if let Some(chunk) = destination.first_chunk_mut::<8>() {
            self.store(chunk);
            return 8;
        }
        let written = destination.len();
        if let Some(head) = self.to_array().get(..written) {
            destination.copy_from_slice(head);
        }
        written
    }

    /// The lanes as an array.
    #[inline(always)]
    #[must_use]
    pub fn to_array(self) -> [i32; 8] {
        let mut out = [0; 8];
        self.store(&mut out);
        out
    }
}

// ------------------------------------------------------------------------------------------------
// The fused multiply-add, by name only: for `FusedKernel` bodies, never an operator
// ------------------------------------------------------------------------------------------------

impl F32x16 {
    /// Lane-wise `self × factor + addend` with **one** rounding (`VFMADD231PS zmm`). Its answer
    /// differs from `self * factor + addend` (two roundings), so only a kernel whose contract is a
    /// tolerance calls it ([`crate::FusedKernel`]); the operators never fuse.
    #[inline(always)]
    #[must_use]
    pub fn fused_mul_add(self, factor: F32x16, addend: F32x16) -> F32x16 {
        // SAFETY: AVX-512F, proven by this value's existence; the fused multiply-add of `zmm`
        // registers is an AVX-512F instruction.
        F32x16(unsafe { _mm512_fmadd_ps(self.0, factor.0, addend.0) })
    }
}

impl Avx2Fma {
    /// Lane-wise `a × b + c` with **one** rounding (`VFMADD231PS ymm`, FMA3, which `self` proves),
    /// for [`crate::FusedKernel`] bodies only, as [`F32x16::fused_mul_add`].
    #[inline(always)]
    #[must_use]
    pub fn f32x8_fused_mul_add(self, a: F32x8, b: F32x8, c: F32x8) -> F32x8 {
        // SAFETY: FMA3, which `self` proves (the AVX the operands need is implied by their
        // existence).
        F32x8(unsafe { _mm256_fmadd_ps(a.0, b.0, c.0) })
    }
}

// ------------------------------------------------------------------------------------------------
// Arithmetic operators (each one instruction, one rounding; no operator fuses)
// ------------------------------------------------------------------------------------------------

impl std::ops::Add for F32x16 {
    type Output = F32x16;

    /// Lane-wise `self + rhs`, one rounding.
    #[inline(always)]
    fn add(self, rhs: F32x16) -> F32x16 {
        // SAFETY: AVX-512F, proven by this value's existence.
        F32x16(unsafe { _mm512_add_ps(self.0, rhs.0) })
    }
}

impl std::ops::Sub for F32x16 {
    type Output = F32x16;

    /// Lane-wise `self - rhs`, one rounding.
    #[inline(always)]
    fn sub(self, rhs: F32x16) -> F32x16 {
        // SAFETY: AVX-512F, proven by this value's existence.
        F32x16(unsafe { _mm512_sub_ps(self.0, rhs.0) })
    }
}

impl std::ops::Mul for F32x16 {
    type Output = F32x16;

    /// Lane-wise `self × rhs`, one rounding (never fused with a following add).
    #[inline(always)]
    fn mul(self, rhs: F32x16) -> F32x16 {
        // SAFETY: AVX-512F, proven by this value's existence.
        F32x16(unsafe { _mm512_mul_ps(self.0, rhs.0) })
    }
}

impl std::ops::Add for I32x16 {
    type Output = I32x16;

    /// Lane-wise wrapping `self + rhs`.
    #[inline(always)]
    fn add(self, rhs: I32x16) -> I32x16 {
        // SAFETY: AVX-512F, proven by this value's existence.
        I32x16(unsafe { _mm512_add_epi32(self.0, rhs.0) })
    }
}

impl std::ops::Sub for I32x16 {
    type Output = I32x16;

    /// Lane-wise wrapping `self - rhs`.
    #[inline(always)]
    fn sub(self, rhs: I32x16) -> I32x16 {
        // SAFETY: AVX-512F, proven by this value's existence.
        I32x16(unsafe { _mm512_sub_epi32(self.0, rhs.0) })
    }
}

impl std::ops::Add for F32x8 {
    type Output = F32x8;

    /// Lane-wise `self + rhs`, one rounding.
    #[inline(always)]
    fn add(self, rhs: F32x8) -> F32x8 {
        // SAFETY: AVX, proven by this value's existence (created from an AVX2 token).
        F32x8(unsafe { _mm256_add_ps(self.0, rhs.0) })
    }
}

impl std::ops::Sub for F32x8 {
    type Output = F32x8;

    /// Lane-wise `self - rhs`, one rounding.
    #[inline(always)]
    fn sub(self, rhs: F32x8) -> F32x8 {
        // SAFETY: AVX, proven by this value's existence.
        F32x8(unsafe { _mm256_sub_ps(self.0, rhs.0) })
    }
}

impl std::ops::Mul for F32x8 {
    type Output = F32x8;

    /// Lane-wise `self × rhs`, one rounding (never fused).
    #[inline(always)]
    fn mul(self, rhs: F32x8) -> F32x8 {
        // SAFETY: AVX, proven by this value's existence.
        F32x8(unsafe { _mm256_mul_ps(self.0, rhs.0) })
    }
}

/// Sixteen 16-bit integer lanes (the pair sums of the byte products).
#[derive(Clone, Copy, Debug)]
#[allow(non_camel_case_types)]
pub struct I16x16(pub(crate) __m256i);

impl std::ops::Add for I16x16 {
    type Output = I16x16;

    /// Lane-wise wrapping `self + rhs` (`VPADDW`).
    #[inline(always)]
    fn add(self, rhs: I16x16) -> I16x16 {
        // SAFETY: AVX2, proven by this value's existence.
        I16x16(unsafe { std::arch::x86_64::_mm256_add_epi16(self.0, rhs.0) })
    }
}

impl I32x8 {
    /// The lanes as `f32`, each rounded to nearest even (`VCVTDQ2PS`): `lane as f32` per lane.
    #[inline(always)]
    #[must_use]
    pub fn to_f32(self) -> F32x8 {
        // SAFETY: AVX, proven by this value's existence: the conversion of eight 32-bit integers to single precision.
        F32x8(unsafe { std::arch::x86_64::_mm256_cvtepi32_ps(self.0) })
    }
}

impl std::ops::Add for I32x8 {
    type Output = I32x8;

    /// Lane-wise wrapping `self + rhs`.
    #[inline(always)]
    fn add(self, rhs: I32x8) -> I32x8 {
        // SAFETY: AVX2, proven by this value's existence.
        I32x8(unsafe { _mm256_add_epi32(self.0, rhs.0) })
    }
}

impl std::ops::Sub for I32x8 {
    type Output = I32x8;

    /// Lane-wise wrapping `self - rhs`.
    #[inline(always)]
    fn sub(self, rhs: I32x8) -> I32x8 {
        // SAFETY: AVX2, proven by this value's existence.
        I32x8(unsafe { _mm256_sub_epi32(self.0, rhs.0) })
    }
}

// ------------------------------------------------------------------------------------------------
// Byte lanes for integer dot products (quantised weights against quantised activations)
// ------------------------------------------------------------------------------------------------

/// Thirty-two signed bytes in one AVX2 register. Code outside the crate cannot make one from a register (only a token's method can).
#[derive(Clone, Copy, Debug)]
pub struct I8x32(pub(crate) __m256i);

/// Thirty-two unsigned bytes in one AVX2 register (the weight codes of a dot product).
#[derive(Clone, Copy, Debug)]
pub struct U8x32(pub(crate) __m256i);

impl Avx2 {
    /// **Four signed bytes repeated eight times** (`VPBROADCASTD`): the activation bytes of one four-byte group, for the products against eight outputs' groups.
    #[inline(always)]
    #[must_use]
    pub fn i8x32_broadcast4(self, source: &[i8; 4]) -> I8x32 {
        // SAFETY: AVX2 (`self`); the read is exactly the 4 bytes of `source`, unaligned.
        let word = unsafe { std::ptr::read_unaligned(source.as_ptr().cast::<i32>()) };
        // SAFETY: AVX2 (`self`): the 32-bit broadcast.
        I8x32(unsafe { _mm256_set1_epi32(word) })
    }

    /// Sixteen 16-bit values from an array.
    #[inline(always)]
    #[must_use]
    pub fn i16x16_load(self, source: &[i16; 16]) -> I16x16 {
        // SAFETY: AVX2 (`self`); the unaligned load reads exactly the 32 bytes of `source`.
        I16x16(unsafe { _mm256_loadu_si256(source.as_ptr().cast::<__m256i>()) })
    }

    /// **The byte-pair products as sixteen 16-bit sums** (`VPMADDUBSW`): lane `i` is `u[2i]*s[2i] + u[2i+1]*s[2i+1]`, **saturating** past the 16-bit range; the caller bounds the operands as
    /// [`Self::dot_u8_i8`] documents.
    #[inline(always)]
    #[must_use]
    pub fn maddubs_i16(self, u: U8x32, s: I8x32) -> I16x16 {
        // SAFETY: AVX2, proven by `self`.
        I16x16(unsafe { _mm256_maddubs_epi16(u.0, s.0) })
    }

    /// **Eight 32-bit sums of 16-bit pair products** (`VPMADDWD`): lane `i` is `a[2i]*b[2i] + a[2i+1]*b[2i+1]` in `i32`.
    #[inline(always)]
    #[must_use]
    pub fn madd_i16(self, a: I16x16, b: I16x16) -> I32x8 {
        // SAFETY: AVX2, proven by `self`.
        I32x8(unsafe { _mm256_madd_epi16(a.0, b.0) })
    }

    /// Thirty-two signed bytes from an array: the length is the type.
    #[inline(always)]
    #[must_use]
    pub fn i8x32_load(self, source: &[i8; 32]) -> I8x32 {
        // SAFETY: AVX2 (`self`); the unaligned load reads exactly the 32 bytes of `source`.
        I8x32(unsafe { _mm256_loadu_si256(source.as_ptr().cast::<__m256i>()) })
    }

    /// The same 32 bytes of an `i8` array as unsigned bytes (a code stored in a signed byte, read as its bit pattern).
    #[inline(always)]
    #[must_use]
    pub fn u8x32_load_bits(self, source: &[i8; 32]) -> U8x32 {
        // SAFETY: AVX2 (`self`); the unaligned load reads exactly the 32 bytes of `source`.
        U8x32(unsafe { _mm256_loadu_si256(source.as_ptr().cast::<__m256i>()) })
    }

    /// Thirty-two unsigned bytes from an array: the length is the type.
    #[inline(always)]
    #[must_use]
    pub fn u8x32_load(self, source: &[u8; 32]) -> U8x32 {
        // SAFETY: AVX2 (`self`); the unaligned load reads exactly the 32 bytes of `source`.
        U8x32(unsafe { _mm256_loadu_si256(source.as_ptr().cast::<__m256i>()) })
    }

    /// **Eight sums of four byte products**: lane `i` of the result is `u[4i]·s[4i] + u[4i+1]·s[4i+1] + u[4i+2]·s[4i+2] + u[4i+3]·s[4i+3]` in `i32`
    /// (`VPMADDUBSW` then `VPMADDWD`). The intermediate pair sums are `i16` and **saturate** past ±32,767, so the caller bounds `u` and `s`: with `|s| ≤ 127`
    /// a pair is at most `255 · 127 · 2`, which is why a code `u ≤ 128` (the most a `Q8_0` weight magnitude is) cannot saturate and a code `u ≤ 63` or `u ≤ 31`
    /// (the K-quant codes) cannot either.
    #[inline(always)]
    #[must_use]
    pub fn dot_u8_i8(self, u: U8x32, s: I8x32) -> I32x8 {
        // SAFETY: AVX2, proven by `self`: the multiply-add of unsigned by signed bytes is an AVX2 instruction.
        let pairs = unsafe { _mm256_maddubs_epi16(u.0, s.0) };
        // SAFETY: AVX2, proven by `self`.
        let ones = unsafe { _mm256_set1_epi16(1) };
        // SAFETY: AVX2, proven by `self`: the pairwise widening add of sixteen-bit lanes.
        I32x8(unsafe { _mm256_madd_epi16(pairs, ones) })
    }

    /// **[`Self::dot_u8_i8`] with each 32-bit lane multiplied by a small scale**: lanes 0..4 (the low 128 bits) by `low`, lanes 4..8 by `high`, as one `VPMADDUBSW`
    /// and one `VPMADDWD` against the scales (`VPMADDWD` multiplies each 16-bit pair sum by the scale and adds the two), in place of the `VPMADDWD` against ones and a
    /// `VPMULLD`. The integers are those of the unscaled dot times the scale: with `|scale| ≤ 127` and the pair sums inside the bounds [`Self::dot_u8_i8`] documents, no
    /// product and no sum leaves `i32`.
    #[inline(always)]
    #[must_use]
    pub fn dot_u8_i8_scaled(self, u: U8x32, s: I8x32, low: i16, high: i16) -> I32x8 {
        // SAFETY: AVX2, proven by `self`.
        let pairs = unsafe { _mm256_maddubs_epi16(u.0, s.0) };
        // SAFETY: AVX2 (which includes SSE2), proven by `self`: eight sixteen-bit lanes of `high`.
        let high_half = unsafe { std::arch::x86_64::_mm_set1_epi16(high) };
        // SAFETY: AVX2 (which includes SSE2), proven by `self`: eight sixteen-bit lanes of `low`.
        let low_half = unsafe { std::arch::x86_64::_mm_set1_epi16(low) };
        // SAFETY: AVX2, proven by `self`: the two halves joined, `low` in the low half and `high` in the high half.
        let scales = unsafe { std::arch::x86_64::_mm256_set_m128i(high_half, low_half) };
        // SAFETY: AVX2, proven by `self`.
        I32x8(unsafe { _mm256_madd_epi16(pairs, scales) })
    }
}

impl crate::Avx512Vnni {
    /// **The same eight sums of four byte products as [`Avx2::dot_u8_i8`]**, by one `VPDPBUSD` (EVEX, 256-bit): the byte products widen straight to 32 bits, so the
    /// intermediate 16-bit saturation of the `AVX2` pair does not exist; for operands inside the bounds that one documents, the two answer the same integers.
    #[inline(always)]
    #[must_use]
    pub fn dot_u8_i8(self, u: U8x32, s: I8x32) -> I32x8 {
        // SAFETY: AVX2 (implied by this token) for the zero vector.
        let zero = unsafe { _mm256_setzero_si256() };
        // SAFETY: `AVX512_VNNI` with `AVX512VL`, which this token proves: the 256-bit unsigned-by-signed byte dot product accumulating into 32-bit lanes.
        I32x8(unsafe { _mm256_dpbusd_epi32(zero, u.0, s.0) })
    }
}

impl crate::Avx512Vnni {
    /// **[`Self::dot_u8_i8`] added to `acc`** by one `VPDPBUSD` (EVEX, 256-bit): lane `i` of the result is `acc[i]` plus the four byte products `u[4i..4i+4] · s[4i..4i+4]`
    /// in `i32`, wrapping like the instruction. The products are exact integers, so for any order of accumulation the sum is the same integer (barring wrap, which the caller's
    /// operand bounds exclude).
    #[inline(always)]
    #[must_use]
    pub fn dot_accumulate_u8_i8(self, acc: I32x8, u: U8x32, s: I8x32) -> I32x8 {
        // SAFETY: `AVX512_VNNI` with `AVX512VL`, which this token proves: the 256-bit unsigned-by-signed byte dot product accumulating into 32-bit lanes.
        I32x8(unsafe { _mm256_dpbusd_epi32(acc.0, u.0, s.0) })
    }
}

impl I8x32 {
    /// Each byte plus 128 as an unsigned byte (`VPXOR` with 0x80: `v + 128` for every `v` in -128..=127, the same bits as the offset-binary code). With it as the unsigned operand,
    /// `dot(biased(w), x) = dot(w, x) + 128 * sum(x)` over the four-byte groups, exactly, so the signed product is the dot minus 128 times the sum of the signed operand.
    #[inline(always)]
    #[must_use]
    pub fn biased(self) -> U8x32 {
        // SAFETY: AVX2, proven by this value's existence: the byte broadcast of the sign bit.
        let sign = unsafe { std::arch::x86_64::_mm256_set1_epi8(i8::MIN) };
        // SAFETY: AVX2, proven by this value's existence: the byte-wise xor with the sign bit.
        U8x32(unsafe { std::arch::x86_64::_mm256_xor_si256(self.0, sign) })
    }

    /// The magnitudes of the bytes as unsigned (`VPABSB`; −128 gives 128).
    #[inline(always)]
    #[must_use]
    pub fn magnitude(self) -> U8x32 {
        // SAFETY: AVX2, proven by this value's existence.
        U8x32(unsafe { _mm256_abs_epi8(self.0) })
    }

    /// Each byte of `self` negated where the byte of `by` is negative, zeroed where it is zero (`VPSIGNB`): with `by.magnitude()` as the unsigned operand,
    /// the byte products of `self` and `by` are those of `by.magnitude()` and `self.sign_by(by)`.
    #[inline(always)]
    #[must_use]
    pub fn sign_by(self, by: I8x32) -> I8x32 {
        // SAFETY: AVX2, proven by this value's existence.
        I8x32(unsafe { _mm256_sign_epi8(self.0, by.0) })
    }
}

impl I32x8 {
    /// The sum of the eight lanes (wrapping), a plain integer addition in any order.
    #[inline(always)]
    #[must_use]
    pub fn horizontal_sum(self) -> i32 {
        let mut lanes = [0_i32; 8];
        self.store(&mut lanes);
        lanes.iter().fold(0_i32, |a, b| a.wrapping_add(*b))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Isa;

    fn floats(n: usize) -> Vec<f32> {
        (0..n).map(|i| i as f32 * 1.5 - 7.25).collect()
    }

    /// **The 8 x 8 word transpose is the scalar transpose**, for patterns that tell every word's origin apart.
    #[test]
    fn avx2_transpose_8x8_is_the_scalar_transpose() {
        let Some(t) = Isa::detect().avx2() else {
            return;
        };
        let mut seed = 0x9e37_79b9_u32;
        for _ in 0..64 {
            let rows: [[i8; 32]; 8] = std::array::from_fn(|_| {
                std::array::from_fn(|_| {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (seed >> 13) as i8
                })
            });
            let mut got = [[0_i8; 32]; 8];
            t.transpose_8x8_words(rows.each_ref().map(|r| r), &mut got);
            for c in 0..8 {
                for r in 0..8 {
                    assert_eq!(
                        got[c][r * 4..r * 4 + 4],
                        rows[r][c * 4..c * 4 + 4],
                        "word ({r}, {c})"
                    );
                }
            }
        }
    }

    /// **The hardware half conversion is the exact one** for all 65,536 halves: the value of a
    /// non-NaN half written out by its fields, and a NaN with its sign and payload, quiet.
    #[test]
    fn avx512_half_conversion_is_exact() {
        let Some(t) = Isa::detect().avx512() else {
            return;
        };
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
        for first in (0..=u16::MAX).step_by(16) {
            let source: [u16; 16] = std::array::from_fn(|l| first + l as u16);
            let lanes = t.f32x16_from_f16(&source).to_array();
            for (bits, lane) in source.iter().zip(lanes) {
                assert_eq!(lane.to_bits(), exact(*bits), "half {bits:#06x}");
            }
        }
    }

    #[test]
    fn avx512_round_trips_and_checks_bounds() {
        let Some(t) = Isa::detect().avx512() else {
            return;
        };
        let data = floats(20);
        let v = t.f32x16_load_slice(&data).unwrap();
        assert_eq!(v.to_array().as_slice(), &data[..16]);
        assert_eq!(
            t.f32x16_load_slice(&data[..15]).unwrap_err(),
            LaneShortfall {
                needed: 16,
                available: 15
            }
        );
        for len in 0..=17 {
            let source = floats(len);
            let partial = t.f32x16_load_partial(&source).to_array();
            for (lane, value) in partial.iter().enumerate() {
                let expected = source.get(lane).copied().unwrap_or(0.0);
                assert_eq!(value.to_bits(), expected.to_bits(), "len {len} lane {lane}");
            }
            let mut out = vec![-1.0_f32; len];
            assert_eq!(v.store_partial(&mut out), len.min(16));
            assert_eq!(&out[..len.min(16)], &data[..len.min(16)]);
            assert!(out[len.min(16)..].iter().all(|x| *x == -1.0));
            let mut short = vec![0.0_f32; len];
            let stored = v.store_slice(&mut short);
            assert_eq!(stored.is_ok(), len >= 16);
            if len < 16 {
                assert!(
                    short.iter().all(|x| *x == 0.0),
                    "no partial write on shortfall"
                );
            }
        }
        let mut bytes = [0_u8; 64];
        v.store_le_bytes(&mut bytes);
        assert_eq!(t.f32x16_load_le_bytes(&bytes).to_array(), v.to_array());
        for (chunk, value) in bytes.as_chunks::<4>().0.iter().zip(v.to_array()) {
            assert_eq!(f32::from_le_bytes(*chunk).to_bits(), value.to_bits());
        }
    }

    #[test]
    fn avx512_integer_lanes_match_scalar() {
        let Some(t) = Isa::detect().avx512() else {
            return;
        };
        let a: [i32; 16] = std::array::from_fn(|i| (i as i32 - 8) * 0x0123_4567);
        let b: [i32; 16] = std::array::from_fn(|i| (i as i32 * 37) ^ 0x55);
        let (va, vb) = (t.i32x16_load(&a), t.i32x16_load(&b));
        for i in 0..16 {
            assert_eq!((va + vb).to_array()[i], a[i].wrapping_add(b[i]));
            assert_eq!((va - vb).to_array()[i], a[i].wrapping_sub(b[i]));
            assert_eq!(va.mul_lo(vb).to_array()[i], a[i].wrapping_mul(b[i]));
            assert_eq!(va.max(vb).to_array()[i], a[i].max(b[i]));
            assert_eq!(va.min(vb).to_array()[i], a[i].min(b[i]));
            assert_eq!(va.shift_right_arith(3).to_array()[i], a[i] >> 3);
            assert_eq!(va.shift_left(5).to_array()[i], a[i] << 5);
            assert_eq!(va.shift_right_arith(40).to_array()[i], a[i] >> 31);
            assert_eq!(va.shift_left(40).to_array()[i], 0);
        }
        let mut out = [0_i32; 3];
        assert_eq!(va.store_partial(&mut out), 3);
        assert_eq!(out, [a[0], a[1], a[2]]);
        assert_eq!(t.i32x16_load_partial(&a[..2]).to_array()[2], 0);
    }

    #[test]
    fn avx2_round_trips_and_checks_bounds() {
        let Some(t) = Isa::detect().avx2() else {
            return;
        };
        let data = floats(10);
        let v = t.f32x8_load_slice(&data).unwrap();
        assert_eq!(v.to_array().as_slice(), &data[..8]);
        assert!(t.f32x8_load_slice(&data[..7]).is_err());
        for len in 0..=9 {
            let source = floats(len);
            let partial = t.f32x8_load_partial(&source).to_array();
            for (lane, value) in partial.iter().enumerate() {
                let expected = source.get(lane).copied().unwrap_or(0.0);
                assert_eq!(value.to_bits(), expected.to_bits(), "len {len} lane {lane}");
            }
            let mut out = vec![-1.0_f32; len];
            assert_eq!(v.store_partial(&mut out), len.min(8));
            assert_eq!(&out[..len.min(8)], &data[..len.min(8)]);
            let ints: Vec<i32> = (0..len as i32).collect();
            let vi = t.i32x8_load_partial(&ints).to_array();
            for (lane, value) in vi.iter().enumerate() {
                assert_eq!(*value, ints.get(lane).copied().unwrap_or(0));
            }
        }
        let a: [i32; 8] = std::array::from_fn(|i| i as i32 * -77_777);
        let b: [i32; 8] = std::array::from_fn(|i| 3 - i as i32);
        let (va, vb) = (t.i32x8_load(&a), t.i32x8_load(&b));
        for i in 0..8 {
            assert_eq!(va.mul_lo(vb).to_array()[i], a[i].wrapping_mul(b[i]));
            assert_eq!(va.shift_right_arith(4).to_array()[i], a[i] >> 4);
            assert_eq!(va.shift_left(2).to_array()[i], a[i] << 2);
        }
        let mut bytes = [0_u8; 32];
        v.store_le_bytes(&mut bytes);
        assert_eq!(t.f32x8_load_le_bytes(&bytes).to_array(), v.to_array());
    }

    #[test]
    fn max_and_min_follow_the_x86_rule() {
        let nan = f32::NAN;
        let lhs = [nan, 1.0, 0.0, -0.0, 2.0, -3.0, 5.0, nan];
        let rhs = [1.0, nan, -0.0, 0.0, 3.0, -4.0, 5.0, nan];
        let expect_max: Vec<u32> = lhs
            .iter()
            .zip(rhs)
            .map(|(a, b)| if *a > b { a.to_bits() } else { b.to_bits() })
            .collect();
        let expect_min: Vec<u32> = lhs
            .iter()
            .zip(rhs)
            .map(|(a, b)| if *a < b { a.to_bits() } else { b.to_bits() })
            .collect();
        if let Some(t) = Isa::detect().avx2() {
            let (a, b) = (t.f32x8_load(&lhs), t.f32x8_load(&rhs));
            let got: Vec<u32> = a.max(b).to_array().iter().map(|x| x.to_bits()).collect();
            assert_eq!(got, expect_max);
            let got: Vec<u32> = a.min(b).to_array().iter().map(|x| x.to_bits()).collect();
            assert_eq!(got, expect_min);
        }
        if let Some(t) = Isa::detect().avx512() {
            let mut l16 = [0.0_f32; 16];
            let mut r16 = [0.0_f32; 16];
            l16[..8].copy_from_slice(&lhs);
            r16[..8].copy_from_slice(&rhs);
            let got = t.f32x16_load(&l16).max(t.f32x16_load(&r16)).to_array();
            let got: Vec<u32> = got[..8].iter().map(|x| x.to_bits()).collect();
            assert_eq!(got, expect_max);
        }
    }

    /// The comparison masks, `select` and `even_lanes` against their scalar definitions on NaN,
    /// signed zeros, infinities and subnormals, at both levels.
    #[test]
    fn masks_select_and_even_lanes_match_their_scalar_definitions() {
        let specials = [
            f32::NAN,
            -f32::NAN,
            f32::from_bits(0x7f80_0001), // signalling NaN
            0.0,
            -0.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(1),
            -f32::from_bits(1),
            1.5,
            -2.25,
            f32::MAX,
            f32::MIN,
            3.0,
            -0.5,
            7.0,
        ];
        let rotated: [f32; 16] = std::array::from_fn(|i| specials[(i + 5) % 16]);
        let gt: Vec<bool> = specials
            .iter()
            .zip(rotated)
            .map(|(a, b)| *a > b || a.is_nan() || b.is_nan())
            .collect();
        let unord: Vec<bool> = specials
            .iter()
            .zip(rotated)
            .map(|(a, b)| a.is_nan() || b.is_nan())
            .collect();
        let pick = |mask: &[bool]| -> Vec<u32> {
            mask.iter()
                .enumerate()
                .map(|(i, m)| {
                    if *m {
                        specials[i].to_bits()
                    } else {
                        rotated[i].to_bits()
                    }
                })
                .collect()
        };
        let both: Vec<bool> = gt.iter().zip(&unord).map(|(a, b)| *a || *b).collect();
        let concat: Vec<f32> = specials.iter().chain(&rotated).copied().collect();
        if let Some(t) = Isa::detect().avx512() {
            let (a, b) = (t.f32x16_load(&specials), t.f32x16_load(&rotated));
            let bits =
                |m: Mask16| -> Vec<bool> { (0..16).map(|i| m.bits() >> i & 1 == 1).collect() };
            assert_eq!(bits(a.gt_or_unordered(b)), gt);
            assert_eq!(bits(a.unordered(b)), unord);
            let m = a.gt_or_unordered(b).or(a.unordered(b));
            assert_eq!(bits(m), both);
            let got: Vec<u32> = m
                .select(a, b)
                .to_array()
                .iter()
                .map(|x| x.to_bits())
                .collect();
            assert_eq!(got, pick(&both));
            let even: Vec<u32> = a
                .even_lanes(b)
                .to_array()
                .iter()
                .map(|x| x.to_bits())
                .collect();
            let want: Vec<u32> = concat.iter().step_by(2).map(|x| x.to_bits()).collect();
            assert_eq!(even, want);
        }
        if let Some(t) = Isa::detect().avx2() {
            for half in 0..2 {
                let lo: &[f32; 8] = specials[half * 8..].first_chunk().unwrap();
                let hi: &[f32; 8] = rotated[half * 8..].first_chunk().unwrap();
                let (a, b) = (t.f32x8_load(lo), t.f32x8_load(hi));
                let bits =
                    |m: Mask8| -> Vec<bool> { (0..8).map(|i| m.bits() >> i & 1 == 1).collect() };
                assert_eq!(bits(a.gt_or_unordered(b)), gt[half * 8..half * 8 + 8]);
                assert_eq!(bits(a.unordered(b)), unord[half * 8..half * 8 + 8]);
                let m = a.gt_or_unordered(b).or(a.unordered(b));
                let got: Vec<u32> = m
                    .select(a, b)
                    .to_array()
                    .iter()
                    .map(|x| x.to_bits())
                    .collect();
                assert_eq!(got, pick(&both)[half * 8..half * 8 + 8]);
                let even: Vec<u32> = a
                    .even_lanes(b)
                    .to_array()
                    .iter()
                    .map(|x| x.to_bits())
                    .collect();
                let want: Vec<u32> = lo
                    .iter()
                    .chain(hi)
                    .step_by(2)
                    .map(|x| x.to_bits())
                    .collect();
                assert_eq!(even, want);
            }
        }
    }

    /// The window loads against their definition at every start around both edges of rows of
    /// every length 0–40, including rows whose byte length is not a multiple of four.
    #[test]
    fn window_loads_read_exactly_the_row_and_fill_the_rest() {
        let values: Vec<f32> = (0..40).map(|i| i as f32 + 0.5).collect();
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        for elements in 0..=40_usize {
            for extra in [0_usize, 3] {
                let row = &bytes[..(elements * 4 + extra).min(bytes.len())];
                let elements = row.len() / 4;
                for start in -20_isize..=44 {
                    let want = |k: usize| -> u32 {
                        let index = start + k as isize;
                        if index >= 0 && (index as usize) < elements {
                            values[index as usize].to_bits()
                        } else {
                            (-7.25_f32).to_bits()
                        }
                    };
                    if let Some(t) = Isa::detect().avx512() {
                        let got = t.f32x16_load_le_window(row, start, -7.25).to_array();
                        for (k, v) in got.iter().enumerate() {
                            assert_eq!(v.to_bits(), want(k), "{elements} {start} lane {k}");
                        }
                    }
                    if let Some(t) = Isa::detect().avx2() {
                        let got = t.f32x8_load_le_window(row, start, -7.25).to_array();
                        for (k, v) in got.iter().enumerate() {
                            assert_eq!(v.to_bits(), want(k), "{elements} {start} lane {k}");
                        }
                    }
                }
            }
        }
        let (first, last) = window_lanes(10, isize::MIN, 16);
        assert!(first >= last, "nothing of the row is in the window");
        assert_eq!(window_lanes(usize::MAX, isize::MAX, 16), (0, 16));
    }
}
