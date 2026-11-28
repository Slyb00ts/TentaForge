// =============================================================================
// File: x86_pixel.rs
// Description: Safe x86_64 pixel-kernel lanes for AVX2 and AVX-512 bodies (TF-P02-080 slice B2, the JPEG decoder): widening byte and 16-bit loads, signed 16-bit lanes, 8 × 8 transposes of 32-bit lanes, saturating narrowing to bytes, and byte interleaving.
// Example: let rows = I32x8::transpose8(rows); let bytes = I32x8::narrow_u8_saturating(a, b);
// =============================================================================

//! **Why a separate module.** The JPEG decoder's kernels (inverse DCT, upsampling, colour) need
//! lane operations the arithmetic lane types of [`crate::x86`] do not have: widening loads from
//! bytes and 16-bit values, a register transpose, packing with saturation and byte shuffles. They
//! are kept here, apart from the graph kernels' additions to [`crate::x86`], so that each module's
//! review covers one consumer's needs. The proof rule is the one of [`crate::x86`]: a value of a
//! lane type exists only after a token proved its instructions, so every method below may execute
//! them, and every load and store takes an array whose type is its length.
//!
//! **Integer only.** Nothing here rounds: every operation is exact or wraps (16-bit `add`/`sub`),
//! or saturates where its name says so. The results are the same bits on every CPU that runs
//! them, which the decoder's bit-exact contract (`image-decode` v1) relies on.
#![cfg(target_arch = "x86_64")]

use std::arch::x86_64::{
    __m128i, __m256i, __m512i, _mm_cmpgt_epi32, _mm_cvtsi32_si128, _mm_loadl_epi64,
    _mm_loadu_si128, _mm_movemask_epi8, _mm_or_si128, _mm_set1_epi32, _mm_setzero_si128,
    _mm_shuffle_epi8, _mm_storeu_si128, _mm256_add_epi16, _mm256_and_si256,
    _mm256_broadcastsi128_si256, _mm256_castsi256_ps, _mm256_castsi256_si128, _mm256_cmpeq_epi32,
    _mm256_cmpgt_epi32, _mm256_cvtepi16_epi32, _mm256_cvtepu8_epi16, _mm256_cvtepu8_epi32,
    _mm256_i32gather_epi32, _mm256_i32gather_epi64, _mm256_i32gather_ps, _mm256_loadu_si256,
    _mm256_movemask_epi8, _mm256_movemask_ps, _mm256_mullo_epi16, _mm256_or_si256,
    _mm256_packs_epi32, _mm256_packus_epi16, _mm256_permute2x128_si256, _mm256_permute4x64_epi64,
    _mm256_permutevar8x32_epi32, _mm256_set1_epi16, _mm256_set1_epi32, _mm256_setr_epi32,
    _mm256_setzero_si256, _mm256_shuffle_epi8, _mm256_sll_epi16, _mm256_srl_epi16,
    _mm256_storeu_si256, _mm256_sub_epi16, _mm256_unpackhi_epi8, _mm256_unpackhi_epi16,
    _mm256_unpackhi_epi32, _mm256_unpackhi_epi64, _mm256_unpacklo_epi8, _mm256_unpacklo_epi16,
    _mm256_unpacklo_epi32, _mm256_unpacklo_epi64, _mm512_add_epi16, _mm512_and_si512,
    _mm512_castsi256_si512, _mm512_castsi512_si256, _mm512_cvtepi16_epi32, _mm512_cvtepu8_epi16,
    _mm512_cvtepu8_epi32, _mm512_cvtusepi16_epi8, _mm512_cvtusepi32_epi8,
    _mm512_extracti64x4_epi64, _mm512_i32gather_ps, _mm512_inserti64x4, _mm512_max_epi16,
    _mm512_max_epi32, _mm512_mullo_epi16, _mm512_or_si512, _mm512_packus_epi16,
    _mm512_permutex2var_epi64, _mm512_set1_epi16, _mm512_set1_epi32, _mm512_setr_epi64,
    _mm512_setzero_si512, _mm512_sll_epi16, _mm512_srl_epi16, _mm512_storeu_epi8, _mm512_sub_epi16,
    _mm512_test_epi32_mask, _mm512_unpackhi_epi16, _mm512_unpackhi_epi32, _mm512_unpackhi_epi64,
    _mm512_unpacklo_epi16, _mm512_unpacklo_epi32, _mm512_unpacklo_epi64,
};

use crate::isa::{Avx2, Avx512};
use crate::x86::{F32x8, F32x16, I32x8, I32x16};

/// The shift count register the 16-bit `srl`/`sll` instructions read; counts of 16 or more give
/// zero in the instruction, so clamping to 16 keeps the meaning.
#[inline(always)]
fn shift_count16(bits: u32) -> __m128i {
    let count = i32::try_from(bits.min(16)).unwrap_or(16);
    // SAFETY: `_mm_cvtsi32_si128` is SSE2, part of the x86_64 baseline.
    unsafe { _mm_cvtsi32_si128(count) }
}

/// The `PSHUFB` selectors that interleave three 16-byte vectors `a`, `b`, `c` into
/// `a0 b0 c0 a1 b1 c1 …`: for output vector `k` (bytes `16k .. 16k + 16`) and source `s`, the source
/// byte each output byte takes, or `0x80` (zero) where another source supplies it.
const INTERLEAVE3: [[[u8; 16]; 3]; 3] = interleave3_selectors();

// Evaluated at compile time: an index out of range would fail the build, not a run.
#[allow(clippy::indexing_slicing)]
const fn interleave3_selectors() -> [[[u8; 16]; 3]; 3] {
    let mut out = [[[0x80_u8; 16]; 3]; 3];
    let mut k = 0;
    while k < 3 {
        let mut j = 0;
        while j < 16 {
            let at = 16 * k + j;
            // `at < 48`, so the pixel is below 16 and fits a byte.
            out[k][at % 3][j] = (at / 3) as u8;
            j += 1;
        }
        k += 1;
    }
    out
}

// ------------------------------------------------------------------------------------------------
// AVX2
// ------------------------------------------------------------------------------------------------

/// Sixteen signed 16-bit lanes in one AVX register.
///
/// Code outside the crate cannot make one from a register (only a token's methods can):
///
/// ```compile_fail,E0423
/// # use std::arch::x86_64::*;
/// let forged = tenta_cpu_simd::x86_pixel::I16x16(unsafe { _mm256_setzero_si256() });
/// ```
#[derive(Clone, Copy, Debug)]
pub struct I16x16(__m256i);

impl Avx2 {
    /// Eight bytes, each zero-extended to a 32-bit lane.
    #[inline(always)]
    #[must_use]
    pub fn i32x8_widen_u8(self, source: &[u8; 8]) -> I32x8 {
        // SAFETY: SSE2 (baseline); `_mm_loadl_epi64` reads exactly the 8 bytes of `source`
        // (unaligned).
        let bytes = unsafe { _mm_loadl_epi64(source.as_ptr().cast::<__m128i>()) };
        // SAFETY: AVX2 (`self`).
        I32x8(unsafe { _mm256_cvtepu8_epi32(bytes) })
    }

    /// Eight signed 16-bit values, each sign-extended to a 32-bit lane.
    #[inline(always)]
    #[must_use]
    pub fn i32x8_widen_i16(self, source: &[i16; 8]) -> I32x8 {
        // SAFETY: SSE2 (baseline); reads exactly the 16 bytes of `source` (unaligned).
        let words = unsafe { _mm_loadu_si128(source.as_ptr().cast::<__m128i>()) };
        // SAFETY: AVX2 (`self`).
        I32x8(unsafe { _mm256_cvtepi16_epi32(words) })
    }

    /// Sixteen bytes, each zero-extended to a 16-bit lane.
    #[inline(always)]
    #[must_use]
    pub fn i16x16_widen_u8(self, source: &[u8; 16]) -> I16x16 {
        // SAFETY: SSE2 (baseline); reads exactly the 16 bytes of `source` (unaligned).
        let bytes = unsafe { _mm_loadu_si128(source.as_ptr().cast::<__m128i>()) };
        // SAFETY: AVX2 (`self`).
        I16x16(unsafe { _mm256_cvtepu8_epi16(bytes) })
    }

    /// Every 16-bit lane set to `value`.
    #[inline(always)]
    #[must_use]
    pub fn i16x16_splat(self, value: i16) -> I16x16 {
        // SAFETY: AVX, implied by AVX2 (`self`).
        I16x16(unsafe { _mm256_set1_epi16(value) })
    }

    /// The bytes of `a`, `b` and `c` interleaved: `a[0], b[0], c[0], a[1], b[1], c[1], …` (three
    /// planes into packed triples, e.g. R, G, B).
    #[inline(always)]
    #[must_use]
    pub fn interleave3_u8(self, a: &[u8; 16], b: &[u8; 16], c: &[u8; 16]) -> [u8; 48] {
        let _ = self;
        let load = |bytes: &[u8; 16]| {
            // SAFETY: SSE2 (baseline); reads exactly the 16 bytes of `bytes` (unaligned).
            unsafe { _mm_loadu_si128(bytes.as_ptr().cast::<__m128i>()) }
        };
        let sources = [load(a), load(b), load(c)];
        let mut out = [0_u8; 48];
        for (chunk, selectors) in out.as_chunks_mut::<16>().0.iter_mut().zip(&INTERLEAVE3) {
            let mut acc = None;
            for (source, selector) in sources.iter().zip(selectors) {
                let selector = load(selector);
                // SAFETY: SSSE3 `PSHUFB`, implied by AVX2 (`self`). A selector byte with its top
                // bit set writes zero; the others index the source's 16 bytes.
                let picked = unsafe { _mm_shuffle_epi8(*source, selector) };
                acc = Some(match acc {
                    // SAFETY: SSE2 (baseline).
                    Some(prior) => unsafe { _mm_or_si128(prior, picked) },
                    None => picked,
                });
            }
            if let Some(value) = acc {
                // SAFETY: SSE2 (baseline); writes exactly the 16 bytes of `chunk` (unaligned).
                unsafe { _mm_storeu_si128(chunk.as_mut_ptr().cast::<__m128i>(), value) }
            }
        }
        out
    }
}

/// The `PSHUFB` selectors that split 48 packed bytes `a0 b0 c0 a1 b1 c1 …` into three 16-byte
/// planes: for output plane `s` and source vector `k` (bytes `16k .. 16k + 16`), the source byte each
/// output byte takes, or `0x80` (zero) where another source vector supplies it.
const DEINTERLEAVE3: [[[u8; 16]; 3]; 3] = deinterleave3_selectors();

// Evaluated at compile time: an index out of range would fail the build, not a run.
#[allow(clippy::indexing_slicing)]
const fn deinterleave3_selectors() -> [[[u8; 16]; 3]; 3] {
    let mut out = [[[0x80_u8; 16]; 3]; 3];
    let mut s = 0;
    while s < 3 {
        let mut j = 0;
        while j < 16 {
            let at = 3 * j + s;
            // `at < 48`, so the byte index is below 16.
            out[s][at / 16][j] = (at % 16) as u8;
            j += 1;
        }
        s += 1;
    }
    out
}

/// Selects bytes 0–2, 4–6, 8–10 and 12–14 of each 128-bit half (the low three bytes of each
/// 32-bit lane) into its low twelve bytes; the high four bytes are zero.
const LOW_THREE_OF_FOUR: [u8; 16] = [
    0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 0x80, 0x80, 0x80, 0x80,
];

impl Avx2 {
    /// **Eight four-byte groups of `source`**: lane `i` is the little-endian `u32` of
    /// `source[offsets[i] .. offsets[i] + 4]` (a gather). `None` when an offset is negative or a
    /// group would end past `source`; nothing is read then.
    #[inline(always)]
    #[must_use]
    pub fn i32x8_gather_u8x4(self, source: &[u8], offsets: &[i32; 8]) -> Option<I32x8> {
        let _ = self;
        // The last offset a four-byte group may start at, as a signed 32-bit lane value.
        let last = i32::try_from(source.len().checked_sub(4)?).unwrap_or(i32::MAX);
        // SAFETY: AVX (`self`); reads exactly the 32 bytes of `offsets` (unaligned).
        let lanes = unsafe { _mm256_loadu_si256(offsets.as_ptr().cast::<__m256i>()) };
        // SAFETY: AVX (`self`).
        let limit = unsafe { _mm256_set1_epi32(last) };
        // SAFETY: AVX (`self`).
        let zero = unsafe { _mm256_setzero_si256() };
        // SAFETY: AVX2 (`self`).
        let past = unsafe { _mm256_cmpgt_epi32(lanes, limit) };
        // SAFETY: AVX2 (`self`).
        let negative = unsafe { _mm256_cmpgt_epi32(zero, lanes) };
        // SAFETY: AVX2 (`self`).
        let outside = unsafe { _mm256_or_si256(past, negative) };
        // SAFETY: AVX2 (`self`).
        if unsafe { _mm256_movemask_epi8(outside) } != 0 {
            return None;
        }
        // SAFETY: AVX2 (`self`). Every lane's offset is in `0 ..= source.len() - 4` (checked just
        // above), so each lane reads four bytes inside `source` (scale 1: the offsets are byte
        // offsets; a gather has no alignment requirement).
        Some(I32x8(unsafe {
            _mm256_i32gather_epi32::<1>(source.as_ptr().cast::<i32>(), lanes)
        }))
    }

    /// **Four eight-byte groups of `source`**: 64-bit lane `i` (32-bit lanes `2i`, `2i + 1`) is
    /// `source[offsets[i] .. offsets[i] + 8]`, little-endian (a gather). `None` when an offset is
    /// negative or a group would end past `source`; nothing is read then.
    #[inline(always)]
    #[must_use]
    pub fn i64x4_gather_u8x8(self, source: &[u8], offsets: &[i32; 4]) -> Option<I32x8> {
        let _ = self;
        let last = i32::try_from(source.len().checked_sub(8)?).unwrap_or(i32::MAX);
        // SAFETY: SSE2 (baseline); reads exactly the 16 bytes of `offsets` (unaligned).
        let lanes = unsafe { _mm_loadu_si128(offsets.as_ptr().cast::<__m128i>()) };
        // SAFETY: SSE2 (baseline).
        let limit = unsafe { _mm_set1_epi32(last) };
        // SAFETY: SSE2 (baseline).
        let zero = unsafe { _mm_setzero_si128() };
        // SAFETY: SSE2 (baseline).
        let past = unsafe { _mm_cmpgt_epi32(lanes, limit) };
        // SAFETY: SSE2 (baseline).
        let negative = unsafe { _mm_cmpgt_epi32(zero, lanes) };
        // SAFETY: SSE2 (baseline).
        let outside = unsafe { _mm_or_si128(past, negative) };
        // SAFETY: SSE2 (baseline).
        if unsafe { _mm_movemask_epi8(outside) } != 0 {
            return None;
        }
        // SAFETY: AVX2 (`self`). Every lane's offset is in `0 ..= source.len() - 8` (checked just
        // above), so each 64-bit lane reads eight bytes inside `source` (scale 1: byte offsets;
        // a gather has no alignment requirement).
        Some(I32x8(unsafe {
            _mm256_i32gather_epi64::<1>(source.as_ptr().cast::<i64>(), lanes)
        }))
    }

    /// **`table` at each lane of `indices`**, each index taken modulo 256 (its low eight bits), so
    /// every read is inside the table.
    #[inline(always)]
    #[must_use]
    pub fn f32x8_lookup256(self, table: &[f32; 256], indices: I32x8) -> F32x8 {
        // SAFETY: AVX (`self`).
        let mask = unsafe { _mm256_set1_epi32(0xFF) };
        // SAFETY: AVX2 (`self`).
        let indices = unsafe { _mm256_and_si256(indices.0, mask) };
        // SAFETY: AVX2 (`self`). Every index is in `0..256` (masked just above), so each lane reads
        // one `f32` inside `table` (scale 4: the indices count `f32` elements).
        F32x8(unsafe { _mm256_i32gather_ps::<4>(table.as_ptr(), indices) })
    }

    /// The three planes of sixteen packed triples `a0 b0 c0 a1 b1 c1 …`: `[a, b, c]`, the inverse
    /// of [`Avx2::interleave3_u8`].
    #[inline(always)]
    #[must_use]
    pub fn deinterleave3_u8(self, packed: &[u8; 48]) -> [[u8; 16]; 3] {
        let _ = self;
        let load = |bytes: &[u8; 16]| {
            // SAFETY: SSE2 (baseline); reads exactly the 16 bytes of `bytes` (unaligned).
            unsafe { _mm_loadu_si128(bytes.as_ptr().cast::<__m128i>()) }
        };
        let (chunks, _) = packed.as_chunks::<16>();
        let sources = [
            chunks.first().map_or([0; 16], |c| *c),
            chunks.get(1).map_or([0; 16], |c| *c),
            chunks.get(2).map_or([0; 16], |c| *c),
        ]
        .map(|c| load(&c));
        let mut out = [[0_u8; 16]; 3];
        for (plane, selectors) in out.iter_mut().zip(&DEINTERLEAVE3) {
            let mut acc = None;
            for (source, selector) in sources.iter().zip(selectors) {
                let selector = load(selector);
                // SAFETY: SSSE3 `PSHUFB`, implied by AVX2 (`self`). A selector byte with its top
                // bit set writes zero; the others index the source's 16 bytes.
                let picked = unsafe { _mm_shuffle_epi8(*source, selector) };
                acc = Some(match acc {
                    // SAFETY: SSE2 (baseline).
                    Some(prior) => unsafe { _mm_or_si128(prior, picked) },
                    None => picked,
                });
            }
            if let Some(value) = acc {
                // SAFETY: SSE2 (baseline); writes exactly the 16 bytes of `plane` (unaligned).
                unsafe { _mm_storeu_si128(plane.as_mut_ptr().cast::<__m128i>(), value) }
            }
        }
        out
    }
}

impl I32x8 {
    /// **The 32 bytes zero-extended to 16-bit lanes**, as two halves in the order of the in-lane
    /// unpack: `[0]` holds the four bytes of lanes 0, 1, 4 and 5, `[1]` those of lanes 2, 3, 6 and
    /// 7, each lane's bytes in order. [`I16x16::pack_u8_saturating`] is its inverse;
    /// [`I32x8::repeat_halves`] lays out per-lane values the same way.
    #[inline(always)]
    #[must_use]
    pub fn widen_bytes(self) -> [I16x16; 2] {
        // SAFETY: AVX, proven by this value's existence.
        let zero = unsafe { _mm256_setzero_si256() };
        // SAFETY: AVX2, proven by this value's existence.
        let low = unsafe { _mm256_unpacklo_epi8(self.0, zero) };
        // SAFETY: AVX2.
        let high = unsafe { _mm256_unpackhi_epi8(self.0, zero) };
        [I16x16(low), I16x16(high)]
    }

    /// **Each 32-bit lane twice, as 16-bit lanes**, in [`I32x8::widen_bytes`]'s order: `[0]`
    /// holds lanes 0, 0, 1, 1, 4, 4, 5, 5 and `[1]` lanes 2, 2, 3, 3, 6, 6, 7, 7. A lane holding
    /// `v · 0x0001_0001` so gives `v` in each of the four 16-bit lanes its pixel's bytes occupy.
    #[inline(always)]
    #[must_use]
    pub fn repeat_halves(self) -> [I16x16; 2] {
        // SAFETY: AVX2, proven by this value's existence.
        let low = unsafe { _mm256_unpacklo_epi32(self.0, self.0) };
        // SAFETY: AVX2.
        let high = unsafe { _mm256_unpackhi_epi32(self.0, self.0) };
        [I16x16(low), I16x16(high)]
    }

    /// **Bytes picked within each 128-bit half** by `selector` (`PSHUFB`, the same selector in
    /// both halves: a selector byte with its top bit set gives zero, the others index the half's
    /// sixteen bytes), as sixteen 16-bit lanes.
    #[inline(always)]
    #[must_use]
    pub fn select_bytes(self, selector: &[u8; 16]) -> I16x16 {
        // SAFETY: SSE2 (baseline); reads exactly the 16 bytes of `selector` (unaligned).
        let half = unsafe { _mm_loadu_si128(selector.as_ptr().cast::<__m128i>()) };
        // SAFETY: AVX2, proven by this value's existence.
        let both = unsafe { _mm256_broadcastsi128_si256(half) };
        // SAFETY: AVX2.
        I16x16(unsafe { _mm256_shuffle_epi8(self.0, both) })
    }

    /// **The lanes reordered**: lane `i` of the result is lane `order[i] mod 8` of `self`.
    #[inline(always)]
    #[must_use]
    pub fn permute(self, order: &[i32; 8]) -> I32x8 {
        // SAFETY: AVX (this value); reads exactly the 32 bytes of `order` (unaligned).
        let order = unsafe { _mm256_loadu_si256(order.as_ptr().cast::<__m256i>()) };
        // SAFETY: AVX2, proven by this value's existence.
        I32x8(unsafe { _mm256_permutevar8x32_epi32(self.0, order) })
    }

    /// The 32 bytes as sixteen 16-bit lanes (a reinterpretation, no instruction).
    #[inline(always)]
    #[must_use]
    pub const fn as_i16(self) -> I16x16 {
        I16x16(self.0)
    }

    /// **The low three bytes of each lane**, lanes in order (24 bytes): eight four-byte pixel
    /// groups as packed triples.
    #[inline(always)]
    #[must_use]
    pub fn low_three_bytes(self) -> [u8; 24] {
        // SAFETY: SSE2 (baseline); reads exactly the 16 bytes of the selector (unaligned).
        let half = unsafe { _mm_loadu_si128(LOW_THREE_OF_FOUR.as_ptr().cast::<__m128i>()) };
        // SAFETY: AVX2, proven by this value's existence.
        let selector = unsafe { _mm256_broadcastsi128_si256(half) };
        // Per 128-bit half: its four lanes' low three bytes in its low twelve bytes.
        // SAFETY: AVX2.
        let packed = unsafe { _mm256_shuffle_epi8(self.0, selector) };
        // 32-bit words 0, 1, 2 (the low half's twelve bytes), then 4, 5, 6 (the high half's).
        // SAFETY: AVX (`self`).
        let order = unsafe { _mm256_setr_epi32(0, 1, 2, 4, 5, 6, 3, 7) };
        // SAFETY: AVX2.
        let joined = unsafe { _mm256_permutevar8x32_epi32(packed, order) };
        let mut all = [0_u8; 32];
        // SAFETY: AVX; writes exactly the 32 bytes of `all` (unaligned).
        unsafe { _mm256_storeu_si256(all.as_mut_ptr().cast::<__m256i>(), joined) };
        let mut out = [0_u8; 24];
        if let Some(first) = all.first_chunk::<24>() {
            out = *first;
        }
        out
    }
}

impl I32x8 {
    /// The transpose of the 8 × 8 matrix whose rows are `rows`: lane `c` of output `r` is lane `r`
    /// of input `c`.
    #[inline(always)]
    #[must_use]
    pub fn transpose8(rows: [I32x8; 8]) -> [I32x8; 8] {
        let [r0, r1, r2, r3, r4, r5, r6, r7] = rows.map(|r| r.0);
        // Every intrinsic below is AVX2, proven by the existence of `rows` (lane values).
        // SAFETY: AVX2 (see above).
        let t0 = unsafe { _mm256_unpacklo_epi32(r0, r1) };
        // SAFETY: AVX2.
        let t1 = unsafe { _mm256_unpackhi_epi32(r0, r1) };
        // SAFETY: AVX2.
        let t2 = unsafe { _mm256_unpacklo_epi32(r2, r3) };
        // SAFETY: AVX2.
        let t3 = unsafe { _mm256_unpackhi_epi32(r2, r3) };
        // SAFETY: AVX2.
        let t4 = unsafe { _mm256_unpacklo_epi32(r4, r5) };
        // SAFETY: AVX2.
        let t5 = unsafe { _mm256_unpackhi_epi32(r4, r5) };
        // SAFETY: AVX2.
        let t6 = unsafe { _mm256_unpacklo_epi32(r6, r7) };
        // SAFETY: AVX2.
        let t7 = unsafe { _mm256_unpackhi_epi32(r6, r7) };
        // SAFETY: AVX2.
        let u0 = unsafe { _mm256_unpacklo_epi64(t0, t2) };
        // SAFETY: AVX2.
        let u1 = unsafe { _mm256_unpackhi_epi64(t0, t2) };
        // SAFETY: AVX2.
        let u2 = unsafe { _mm256_unpacklo_epi64(t1, t3) };
        // SAFETY: AVX2.
        let u3 = unsafe { _mm256_unpackhi_epi64(t1, t3) };
        // SAFETY: AVX2.
        let u4 = unsafe { _mm256_unpacklo_epi64(t4, t6) };
        // SAFETY: AVX2.
        let u5 = unsafe { _mm256_unpackhi_epi64(t4, t6) };
        // SAFETY: AVX2.
        let u6 = unsafe { _mm256_unpacklo_epi64(t5, t7) };
        // SAFETY: AVX2.
        let u7 = unsafe { _mm256_unpackhi_epi64(t5, t7) };
        // Lanes 0–3 of each output from the low 128 bits (`0x20`), lanes 4–7 from the high (`0x31`).
        // SAFETY: AVX2.
        let o0 = unsafe { _mm256_permute2x128_si256::<0x20>(u0, u4) };
        // SAFETY: AVX2.
        let o1 = unsafe { _mm256_permute2x128_si256::<0x20>(u1, u5) };
        // SAFETY: AVX2.
        let o2 = unsafe { _mm256_permute2x128_si256::<0x20>(u2, u6) };
        // SAFETY: AVX2.
        let o3 = unsafe { _mm256_permute2x128_si256::<0x20>(u3, u7) };
        // SAFETY: AVX2.
        let o4 = unsafe { _mm256_permute2x128_si256::<0x31>(u0, u4) };
        // SAFETY: AVX2.
        let o5 = unsafe { _mm256_permute2x128_si256::<0x31>(u1, u5) };
        // SAFETY: AVX2.
        let o6 = unsafe { _mm256_permute2x128_si256::<0x31>(u2, u6) };
        // SAFETY: AVX2.
        let o7 = unsafe { _mm256_permute2x128_si256::<0x31>(u3, u7) };
        [o0, o1, o2, o3, o4, o5, o6, o7].map(I32x8)
    }

    /// The sixteen lanes of `lo` then `hi`, each clamped to `0..=255`, as bytes.
    #[inline(always)]
    #[must_use]
    pub fn narrow_u8_saturating(lo: I32x8, hi: I32x8) -> [u8; 16] {
        // Signed saturation to 16 bits, per 128-bit half: `lo0..3, hi0..3 | lo4..7, hi4..7`.
        // SAFETY: AVX2, proven by the existence of `lo`.
        let words = unsafe { _mm256_packs_epi32(lo.0, hi.0) };
        // Quadwords 0, 2, 1, 3: `lo0..7 | hi0..7`.
        // SAFETY: AVX2.
        let words = unsafe { _mm256_permute4x64_epi64::<0b11_01_10_00>(words) };
        // Unsigned saturation of the signed words to bytes, per half: `lo0..7, lo0..7 | hi0..7, …`.
        // SAFETY: AVX2.
        let bytes = unsafe { _mm256_packus_epi16(words, words) };
        // Quadwords 0 and 2 to the low 128 bits.
        // SAFETY: AVX2.
        let bytes = unsafe { _mm256_permute4x64_epi64::<0b11_01_10_00>(bytes) };
        // SAFETY: AVX (`lo`); a cast, no instruction.
        let low = unsafe { _mm256_castsi256_si128(bytes) };
        let mut out = [0_u8; 16];
        // SAFETY: SSE2 (baseline); writes exactly the 16 bytes of `out` (unaligned).
        unsafe { _mm_storeu_si128(out.as_mut_ptr().cast::<__m128i>(), low) };
        out
    }

    /// One bit per lane, lane 0 in bit 0: set where the lane is not zero.
    #[inline(always)]
    #[must_use]
    pub fn nonzero_lanes(self) -> u8 {
        // SAFETY: AVX (this value).
        let zero = unsafe { _mm256_setzero_si256() };
        // SAFETY: AVX2 (this value).
        let equal = unsafe { _mm256_cmpeq_epi32(self.0, zero) };
        // SAFETY: AVX (this value); a cast, no instruction.
        let as_float = unsafe { _mm256_castsi256_ps(equal) };
        // SAFETY: AVX (this value).
        let bits = unsafe { _mm256_movemask_ps(as_float) };
        // `movemask` sets only bits 0–7.
        !(bits.to_le_bytes()[0])
    }
}

impl std::ops::BitAnd for I32x8 {
    type Output = I32x8;

    /// Lane-wise bitwise and.
    #[inline(always)]
    fn bitand(self, rhs: I32x8) -> I32x8 {
        // SAFETY: AVX2, proven by this value's existence.
        I32x8(unsafe { _mm256_and_si256(self.0, rhs.0) })
    }
}

impl std::ops::BitOr for I32x8 {
    type Output = I32x8;

    /// Lane-wise bitwise or.
    #[inline(always)]
    fn bitor(self, rhs: I32x8) -> I32x8 {
        // SAFETY: AVX2, proven by this value's existence.
        I32x8(unsafe { _mm256_or_si256(self.0, rhs.0) })
    }
}

impl I16x16 {
    /// Lane-wise logical right shift by `bits` (16 or more: zero).
    #[inline(always)]
    #[must_use]
    pub fn shift_right_logical(self, bits: u32) -> I16x16 {
        let count = shift_count16(bits);
        // SAFETY: AVX2, proven by this value's existence.
        I16x16(unsafe { _mm256_srl_epi16(self.0, count) })
    }

    /// Lane-wise left shift by `bits` (16 or more: zero).
    #[inline(always)]
    #[must_use]
    pub fn shift_left(self, bits: u32) -> I16x16 {
        let count = shift_count16(bits);
        // SAFETY: AVX2, proven by this value's existence.
        I16x16(unsafe { _mm256_sll_epi16(self.0, count) })
    }

    /// The sixteen lanes, each clamped to `0..=255` (read as signed), as bytes.
    #[inline(always)]
    #[must_use]
    pub fn narrow_u8_saturating(self) -> [u8; 16] {
        // Per 128-bit half: `v0..7, v0..7 | v8..15, v8..15`.
        // SAFETY: AVX2, proven by this value's existence.
        let bytes = unsafe { _mm256_packus_epi16(self.0, self.0) };
        // Quadwords 0 and 2 to the low 128 bits.
        // SAFETY: AVX2.
        let bytes = unsafe { _mm256_permute4x64_epi64::<0b11_01_10_00>(bytes) };
        // SAFETY: AVX; a cast, no instruction.
        let low = unsafe { _mm256_castsi256_si128(bytes) };
        let mut out = [0_u8; 16];
        // SAFETY: SSE2 (baseline); writes exactly the 16 bytes of `out` (unaligned).
        unsafe { _mm_storeu_si128(out.as_mut_ptr().cast::<__m128i>(), low) };
        out
    }

    /// `even[0], odd[0], even[1], odd[1], …`, each lane clamped to `0..=255` (read as signed), as
    /// 32 bytes: a row's even and odd output samples merged.
    #[inline(always)]
    #[must_use]
    pub fn interleave_narrow_u8_saturating(even: I16x16, odd: I16x16) -> [u8; 32] {
        // Per 128-bit half `h`: `e[8h..8h+4]` and `o[8h..8h+4]` interleaved, then `[8h+4..8h+8]`.
        // SAFETY: AVX2, proven by the existence of `even`.
        let low = unsafe { _mm256_unpacklo_epi16(even.0, odd.0) };
        // SAFETY: AVX2.
        let high = unsafe { _mm256_unpackhi_epi16(even.0, odd.0) };
        // Per half: `low`'s eight words then `high`'s, which is the interleaved order.
        // SAFETY: AVX2.
        let bytes = unsafe { _mm256_packus_epi16(low, high) };
        let mut out = [0_u8; 32];
        // SAFETY: AVX; writes exactly the 32 bytes of `out` (unaligned).
        unsafe { _mm256_storeu_si256(out.as_mut_ptr().cast::<__m256i>(), bytes) };
        out
    }

    /// The lanes as an array (tests and diagnostics).
    #[inline(always)]
    #[must_use]
    pub fn to_array(self) -> [i16; 16] {
        let mut out = [0_i16; 16];
        // SAFETY: AVX (this value); writes exactly the 32 bytes of `out` (unaligned).
        unsafe { _mm256_storeu_si256(out.as_mut_ptr().cast::<__m256i>(), self.0) };
        out
    }
}

impl std::ops::Add for I16x16 {
    type Output = I16x16;

    /// Lane-wise wrapping `self + rhs`.
    #[inline(always)]
    fn add(self, rhs: I16x16) -> I16x16 {
        // SAFETY: AVX2, proven by this value's existence.
        I16x16(unsafe { _mm256_add_epi16(self.0, rhs.0) })
    }
}

impl std::ops::Sub for I16x16 {
    type Output = I16x16;

    /// Lane-wise wrapping `self - rhs`.
    #[inline(always)]
    fn sub(self, rhs: I16x16) -> I16x16 {
        // SAFETY: AVX2, proven by this value's existence.
        I16x16(unsafe { _mm256_sub_epi16(self.0, rhs.0) })
    }
}

impl I16x16 {
    /// Lane-wise wrapping product, the low 16 bits of `self · rhs`.
    #[inline(always)]
    #[must_use]
    pub fn mul_lo(self, rhs: I16x16) -> I16x16 {
        // SAFETY: AVX2, proven by this value's existence.
        I16x16(unsafe { _mm256_mullo_epi16(self.0, rhs.0) })
    }

    /// **The inverse of [`I32x8::widen_bytes`]**: each lane of `low` and `high` clamped to
    /// `0..=255` (read as signed) and put back in the byte it came from.
    #[inline(always)]
    #[must_use]
    pub fn pack_u8_saturating(low: I16x16, high: I16x16) -> I32x8 {
        // Per 128-bit half: `low`'s eight words then `high`'s, the order `widen_bytes` split.
        // SAFETY: AVX2, proven by the existence of `low`.
        I32x8(unsafe { _mm256_packus_epi16(low.0, high.0) })
    }
}

// ------------------------------------------------------------------------------------------------
// AVX-512
// ------------------------------------------------------------------------------------------------

/// Thirty-two signed 16-bit lanes in one AVX-512 register.
///
/// Code outside the crate cannot make one from a register (only a token's methods can):
///
/// ```compile_fail,E0423
/// # use std::arch::x86_64::*;
/// let forged = tenta_cpu_simd::x86_pixel::I16x32(unsafe { _mm512_setzero_si512() });
/// ```
#[derive(Clone, Copy, Debug)]
pub struct I16x32(__m512i);

impl Avx512 {
    /// Sixteen bytes, each zero-extended to a 32-bit lane.
    #[inline(always)]
    #[must_use]
    pub fn i32x16_widen_u8(self, source: &[u8; 16]) -> I32x16 {
        // SAFETY: SSE2 (baseline); reads exactly the 16 bytes of `source` (unaligned).
        let bytes = unsafe { _mm_loadu_si128(source.as_ptr().cast::<__m128i>()) };
        // SAFETY: AVX-512F (`self`).
        I32x16(unsafe { _mm512_cvtepu8_epi32(bytes) })
    }

    /// Sixteen signed 16-bit values, each sign-extended to a 32-bit lane.
    #[inline(always)]
    #[must_use]
    pub fn i32x16_widen_i16(self, source: &[i16; 16]) -> I32x16 {
        // SAFETY: AVX (implied by `self`); reads exactly the 32 bytes of `source` (unaligned).
        let words = unsafe { _mm256_loadu_si256(source.as_ptr().cast::<__m256i>()) };
        // SAFETY: AVX-512F (`self`).
        I32x16(unsafe { _mm512_cvtepi16_epi32(words) })
    }

    /// Lanes 0–7 from `low` and 8–15 from `high`.
    #[inline(always)]
    #[must_use]
    pub fn i32x16_join(self, low: I32x8, high: I32x8) -> I32x16 {
        // SAFETY: AVX-512F (`self`); a cast, no instruction (the upper half is then replaced).
        let wide = unsafe { _mm512_castsi256_si512(low.0) };
        // SAFETY: AVX-512F (`self`).
        I32x16(unsafe { _mm512_inserti64x4::<1>(wide, high.0) })
    }

    /// Thirty-two bytes, each zero-extended to a 16-bit lane.
    #[inline(always)]
    #[must_use]
    pub fn i16x32_widen_u8(self, source: &[u8; 32]) -> I16x32 {
        // SAFETY: AVX (implied by `self`); reads exactly the 32 bytes of `source` (unaligned).
        let bytes = unsafe { _mm256_loadu_si256(source.as_ptr().cast::<__m256i>()) };
        // SAFETY: AVX-512BW (`self`).
        I16x32(unsafe { _mm512_cvtepu8_epi16(bytes) })
    }

    /// Every 16-bit lane set to `value`.
    #[inline(always)]
    #[must_use]
    pub fn i16x32_splat(self, value: i16) -> I16x32 {
        // SAFETY: AVX-512F (`self`).
        I16x32(unsafe { _mm512_set1_epi16(value) })
    }

    /// [`Avx2::interleave3_u8`], available at this level too.
    #[inline(always)]
    #[must_use]
    pub fn interleave3_u8(self, a: &[u8; 16], b: &[u8; 16], c: &[u8; 16]) -> [u8; 48] {
        self.avx2().interleave3_u8(a, b, c)
    }
}

impl I32x16 {
    /// Two 8 × 8 transposes at once: lanes 0–7 of the eight inputs are one matrix's rows and lanes
    /// 8–15 another's; each half of the outputs is its matrix transposed.
    #[inline(always)]
    #[must_use]
    pub fn transpose8_halves(rows: [I32x16; 8]) -> [I32x16; 8] {
        let [r0, r1, r2, r3, r4, r5, r6, r7] = rows.map(|r| r.0);
        // Every intrinsic below is AVX-512F, proven by the existence of `rows`. The 32- and 64-bit
        // unpacks work within each 128-bit lane, as their AVX2 forms do.
        // SAFETY: AVX-512F (see above).
        let t0 = unsafe { _mm512_unpacklo_epi32(r0, r1) };
        // SAFETY: AVX-512F.
        let t1 = unsafe { _mm512_unpackhi_epi32(r0, r1) };
        // SAFETY: AVX-512F.
        let t2 = unsafe { _mm512_unpacklo_epi32(r2, r3) };
        // SAFETY: AVX-512F.
        let t3 = unsafe { _mm512_unpackhi_epi32(r2, r3) };
        // SAFETY: AVX-512F.
        let t4 = unsafe { _mm512_unpacklo_epi32(r4, r5) };
        // SAFETY: AVX-512F.
        let t5 = unsafe { _mm512_unpackhi_epi32(r4, r5) };
        // SAFETY: AVX-512F.
        let t6 = unsafe { _mm512_unpacklo_epi32(r6, r7) };
        // SAFETY: AVX-512F.
        let t7 = unsafe { _mm512_unpackhi_epi32(r6, r7) };
        // SAFETY: AVX-512F.
        let u0 = unsafe { _mm512_unpacklo_epi64(t0, t2) };
        // SAFETY: AVX-512F.
        let u1 = unsafe { _mm512_unpackhi_epi64(t0, t2) };
        // SAFETY: AVX-512F.
        let u2 = unsafe { _mm512_unpacklo_epi64(t1, t3) };
        // SAFETY: AVX-512F.
        let u3 = unsafe { _mm512_unpackhi_epi64(t1, t3) };
        // SAFETY: AVX-512F.
        let u4 = unsafe { _mm512_unpacklo_epi64(t4, t6) };
        // SAFETY: AVX-512F.
        let u5 = unsafe { _mm512_unpackhi_epi64(t4, t6) };
        // SAFETY: AVX-512F.
        let u6 = unsafe { _mm512_unpacklo_epi64(t5, t7) };
        // SAFETY: AVX-512F.
        let u7 = unsafe { _mm512_unpackhi_epi64(t5, t7) };
        // Per 256-bit half, the low 128 bits of `a` and `b` (quadword indices 0–7 select `a`, 8–15
        // `b`), and the high 128 bits.
        // SAFETY: AVX-512F.
        let low = unsafe { _mm512_setr_epi64(0, 1, 8, 9, 4, 5, 12, 13) };
        // SAFETY: AVX-512F.
        let high = unsafe { _mm512_setr_epi64(2, 3, 10, 11, 6, 7, 14, 15) };
        let pick = |a: __m512i, index: __m512i, b: __m512i| {
            // SAFETY: AVX-512F; every index is below 16, so each quadword selects one of `a`'s or
            // `b`'s.
            unsafe { _mm512_permutex2var_epi64(a, index, b) }
        };
        [
            pick(u0, low, u4),
            pick(u1, low, u5),
            pick(u2, low, u6),
            pick(u3, low, u7),
            pick(u0, high, u4),
            pick(u1, high, u5),
            pick(u2, high, u6),
            pick(u3, high, u7),
        ]
        .map(I32x16)
    }

    /// The sixteen lanes, each clamped to `0..=255`, as bytes.
    #[inline(always)]
    #[must_use]
    pub fn narrow_u8_saturating(self) -> [u8; 16] {
        // SAFETY: AVX-512F, proven by this value's existence.
        let zero = unsafe { _mm512_setzero_si512() };
        // SAFETY: AVX-512F.
        let non_negative = unsafe { _mm512_max_epi32(self.0, zero) };
        // Unsigned saturation of the (now non-negative) lanes to bytes.
        // SAFETY: AVX-512F.
        let bytes = unsafe { _mm512_cvtusepi32_epi8(non_negative) };
        let mut out = [0_u8; 16];
        // SAFETY: SSE2 (baseline); writes exactly the 16 bytes of `out` (unaligned).
        unsafe { _mm_storeu_si128(out.as_mut_ptr().cast::<__m128i>(), bytes) };
        out
    }

    /// One bit per lane, lane 0 in bit 0: set where the lane is not zero.
    #[inline(always)]
    #[must_use]
    pub fn nonzero_lanes(self) -> u16 {
        // SAFETY: AVX-512F, proven by this value's existence.
        unsafe { _mm512_test_epi32_mask(self.0, self.0) }
    }

    /// Lanes 0–7 and lanes 8–15.
    #[inline(always)]
    #[must_use]
    pub fn halves(self) -> (I32x8, I32x8) {
        // SAFETY: AVX-512F, proven by this value's existence; a cast, no instruction.
        let low = unsafe { _mm512_castsi512_si256(self.0) };
        // SAFETY: AVX-512F.
        let high = unsafe { _mm512_extracti64x4_epi64::<1>(self.0) };
        // The AVX-512 level implies AVX2 (`Isa::detect`), so the halves are valid `I32x8` values.
        (I32x8(low), I32x8(high))
    }
}

impl std::ops::BitAnd for I32x16 {
    type Output = I32x16;

    /// Lane-wise bitwise and.
    #[inline(always)]
    fn bitand(self, rhs: I32x16) -> I32x16 {
        // SAFETY: AVX-512F, proven by this value's existence.
        I32x16(unsafe { _mm512_and_si512(self.0, rhs.0) })
    }
}

impl std::ops::BitOr for I32x16 {
    type Output = I32x16;

    /// Lane-wise bitwise or.
    #[inline(always)]
    fn bitor(self, rhs: I32x16) -> I32x16 {
        // SAFETY: AVX-512F, proven by this value's existence.
        I32x16(unsafe { _mm512_or_si512(self.0, rhs.0) })
    }
}

impl I16x32 {
    /// Lane-wise logical right shift by `bits` (16 or more: zero).
    #[inline(always)]
    #[must_use]
    pub fn shift_right_logical(self, bits: u32) -> I16x32 {
        let count = shift_count16(bits);
        // SAFETY: AVX-512BW, proven by this value's existence.
        I16x32(unsafe { _mm512_srl_epi16(self.0, count) })
    }

    /// Lane-wise left shift by `bits` (16 or more: zero).
    #[inline(always)]
    #[must_use]
    pub fn shift_left(self, bits: u32) -> I16x32 {
        let count = shift_count16(bits);
        // SAFETY: AVX-512BW, proven by this value's existence.
        I16x32(unsafe { _mm512_sll_epi16(self.0, count) })
    }

    /// The thirty-two lanes, each clamped to `0..=255` (read as signed), as bytes.
    #[inline(always)]
    #[must_use]
    pub fn narrow_u8_saturating(self) -> [u8; 32] {
        // SAFETY: AVX-512F, proven by this value's existence.
        let zero = unsafe { _mm512_setzero_si512() };
        // SAFETY: AVX-512BW.
        let non_negative = unsafe { _mm512_max_epi16(self.0, zero) };
        // SAFETY: AVX-512BW.
        let bytes = unsafe { _mm512_cvtusepi16_epi8(non_negative) };
        let mut out = [0_u8; 32];
        // SAFETY: AVX; writes exactly the 32 bytes of `out` (unaligned).
        unsafe { _mm256_storeu_si256(out.as_mut_ptr().cast::<__m256i>(), bytes) };
        out
    }

    /// `even[0], odd[0], even[1], odd[1], …`, each lane clamped to `0..=255` (read as signed), as
    /// 64 bytes.
    #[inline(always)]
    #[must_use]
    pub fn interleave_narrow_u8_saturating(even: I16x32, odd: I16x32) -> [u8; 64] {
        // Per 128-bit lane `k`: `e[8k..8k+4]`/`o[8k..8k+4]` interleaved, then `[8k+4..8k+8]`.
        // SAFETY: AVX-512BW, proven by the existence of `even`.
        let low = unsafe { _mm512_unpacklo_epi16(even.0, odd.0) };
        // SAFETY: AVX-512BW.
        let high = unsafe { _mm512_unpackhi_epi16(even.0, odd.0) };
        // SAFETY: AVX-512BW.
        let bytes = unsafe { _mm512_packus_epi16(low, high) };
        let mut out = [0_u8; 64];
        // SAFETY: AVX-512BW; writes exactly the 64 bytes of `out` (unaligned).
        unsafe { _mm512_storeu_epi8(out.as_mut_ptr().cast::<i8>(), bytes) };
        out
    }

    /// The lanes as an array (tests and diagnostics).
    #[inline(always)]
    #[must_use]
    pub fn to_array(self) -> [i16; 32] {
        let mut out = [0_i16; 32];
        // SAFETY: AVX-512BW, proven by this value's existence; writes exactly the 64 bytes of
        // `out` (unaligned).
        unsafe { _mm512_storeu_epi8(out.as_mut_ptr().cast::<i8>(), self.0) };
        out
    }
}

impl std::ops::Add for I16x32 {
    type Output = I16x32;

    /// Lane-wise wrapping `self + rhs`.
    #[inline(always)]
    fn add(self, rhs: I16x32) -> I16x32 {
        // SAFETY: AVX-512BW, proven by this value's existence.
        I16x32(unsafe { _mm512_add_epi16(self.0, rhs.0) })
    }
}

impl std::ops::Sub for I16x32 {
    type Output = I16x32;

    /// Lane-wise wrapping `self - rhs`.
    #[inline(always)]
    fn sub(self, rhs: I16x32) -> I16x32 {
        // SAFETY: AVX-512BW, proven by this value's existence.
        I16x32(unsafe { _mm512_sub_epi16(self.0, rhs.0) })
    }
}

impl Avx512 {
    /// [`Avx2::f32x8_lookup256`] on sixteen lanes: `table` at each lane of `indices`, each index
    /// taken modulo 256.
    #[inline(always)]
    #[must_use]
    pub fn f32x16_lookup256(self, table: &[f32; 256], indices: I32x16) -> F32x16 {
        // SAFETY: AVX-512F (`self`).
        let mask = unsafe { _mm512_set1_epi32(0xFF) };
        // SAFETY: AVX-512F (`self`).
        let indices = unsafe { _mm512_and_si512(indices.0, mask) };
        // SAFETY: AVX-512F (`self`). Every index is in `0..256` (masked just above), so each lane
        // reads one `f32` inside `table` (scale 4: the indices count `f32` elements).
        F32x16(unsafe { _mm512_i32gather_ps::<4>(indices, table.as_ptr()) })
    }

    /// [`Avx2::deinterleave3_u8`], available at this level too.
    #[inline(always)]
    #[must_use]
    pub fn deinterleave3_u8(self, packed: &[u8; 48]) -> [[u8; 16]; 3] {
        self.avx2().deinterleave3_u8(packed)
    }
}

impl I16x32 {
    /// Lane-wise wrapping product, the low 16 bits of `self · rhs`.
    #[inline(always)]
    #[must_use]
    pub fn mul_lo(self, rhs: I16x32) -> I16x32 {
        // SAFETY: AVX-512BW, proven by this value's existence.
        I16x32(unsafe { _mm512_mullo_epi16(self.0, rhs.0) })
    }
}

#[cfg(test)]
#[allow(clippy::needless_range_loop)]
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

    fn extreme(r: u64) -> i32 {
        match r % 6 {
            0 => i32::MIN,
            1 => i32::MAX,
            2 => -1,
            3 => 256,
            4 => (r >> 8) as i32 % 300,
            _ => (r >> 16) as i32,
        }
    }

    #[test]
    fn interleave3_selectors_take_every_byte_once() {
        let mut seen = [[false; 16]; 3];
        for (k, selectors) in INTERLEAVE3.iter().enumerate() {
            for j in 0..16 {
                let sources: Vec<usize> = (0..3).filter(|s| selectors[*s][j] != 0x80).collect();
                assert_eq!(sources.len(), 1, "output {k} byte {j}");
                let s = sources[0];
                assert_eq!(s, (16 * k + j) % 3);
                let pixel = usize::from(selectors[s][j]);
                assert!(!seen[s][pixel]);
                seen[s][pixel] = true;
            }
        }
        assert!(seen.iter().flatten().all(|b| *b));
    }

    /// The gather, the table lookup, the deinterleave, the byte widen/pack pair, the repeated
    /// halves and the 16-bit product against their definitions (the resize and normalise kernels'
    /// lanes, TF-P02-080 prepare).
    ///
    /// **Mutations.** Accept an offset of `len - 3` in the gather: the out-of-range group is not
    /// refused. Drop the lookup's mask: an index of 256 or more reads past the table (and the
    /// masked expectation fails).
    #[test]
    fn resample_lanes_match_their_scalar_definitions() {
        let Some(t) = Isa::detect().avx2() else {
            return;
        };
        let mut next = stream(0x0D1E_5A11_7E5A_3301);
        let table: [f32; 256] = std::array::from_fn(|i| (i as f32 - 100.5) / 3.0);
        for round in 0..2_000 {
            let len = 4 + (next() % 200) as usize;
            let source: Vec<u8> = (0..len).map(|_| next() as u8).collect();
            let offsets: [i32; 8] = std::array::from_fn(|_| (next() % (len as u64 - 3)) as i32);
            let gathered = t.i32x8_gather_u8x4(&source, &offsets).expect("in range");
            let expected = offsets.map(|o| {
                let o = o as usize;
                i32::from_le_bytes([source[o], source[o + 1], source[o + 2], source[o + 3]])
            });
            assert_eq!(gathered.to_array(), expected);
            let mut bad = offsets;
            bad[round % 8] = if round % 2 == 0 { len as i32 - 3 } else { -1 };
            assert!(
                t.i32x8_gather_u8x4(&source, &bad).is_none(),
                "{bad:?} {len}"
            );
            assert!(t.i32x8_gather_u8x4(&source[..3], &[0; 8]).is_none());
            // Widen and pack back.
            let [low, high] = gathered.widen_bytes();
            assert_eq!(I16x16::pack_u8_saturating(low, high).to_array(), expected);
            let bytes: Vec<u8> = expected.iter().flat_map(|v| v.to_le_bytes()).collect();
            let order = [0, 1, 4, 5, 2, 3, 6, 7];
            let halves = [low.to_array(), high.to_array()];
            for (k, lane) in order.iter().enumerate() {
                for b in 0..4 {
                    assert_eq!(
                        halves[k / 4][4 * (k % 4) + b],
                        i16::from(bytes[4 * lane + b])
                    );
                }
            }
            // The repeated halves line up with the widened bytes.
            let weights: [i32; 8] = std::array::from_fn(|_| (next() % 257) as i32 * 0x0001_0001);
            let [w0, w1] = t.i32x8_load(&weights).repeat_halves();
            let repeated = [w0.to_array(), w1.to_array()];
            for (k, lane) in order.iter().enumerate() {
                for b in 0..4 {
                    assert_eq!(
                        repeated[k / 4][4 * (k % 4) + b],
                        (weights[*lane] & 0xFFFF) as i16
                    );
                }
            }
            // The 16-bit product wraps.
            let a: [u8; 16] = std::array::from_fn(|_| next() as u8);
            let w: i16 = (next() % 257) as i16;
            let product = t.i16x16_widen_u8(&a).mul_lo(t.i16x16_splat(w));
            assert_eq!(product.to_array(), a.map(|v| i16::from(v).wrapping_mul(w)));
            // The low three bytes of each lane.
            let three = gathered.low_three_bytes();
            for (lane, value) in expected.iter().enumerate() {
                assert_eq!(three[3 * lane..3 * lane + 3], value.to_le_bytes()[..3]);
            }
            // Deinterleave is interleave's inverse.
            let packed: [u8; 48] = std::array::from_fn(|_| next() as u8);
            let [p0, p1, p2] = t.deinterleave3_u8(&packed);
            for i in 0..16 {
                assert_eq!([p0[i], p1[i], p2[i]], packed[3 * i..3 * i + 3]);
            }
            assert_eq!(t.interleave3_u8(&p0, &p1, &p2), packed);
            // The table lookup, indices taken modulo 256.
            let indices: [i32; 8] = std::array::from_fn(|_| next() as i32);
            let looked = t.f32x8_lookup256(&table, t.i32x8_load(&indices)).to_array();
            for (value, index) in looked.iter().zip(indices) {
                assert_eq!(value.to_bits(), table[(index & 0xFF) as usize].to_bits());
            }
        }
        let Some(t) = Isa::detect().avx512() else {
            return;
        };
        for _ in 0..2_000 {
            let indices: [i32; 16] = std::array::from_fn(|_| next() as i32);
            let looked = t
                .f32x16_lookup256(&table, t.i32x16_load(&indices))
                .to_array();
            for (value, index) in looked.iter().zip(indices) {
                assert_eq!(value.to_bits(), table[(index & 0xFF) as usize].to_bits());
            }
            let a: [u8; 32] = std::array::from_fn(|_| next() as u8);
            let w: i16 = (next() % 257) as i16;
            let product = t.i16x32_widen_u8(&a).mul_lo(t.i16x32_splat(w));
            assert_eq!(product.to_array(), a.map(|v| i16::from(v).wrapping_mul(w)));
            let packed: [u8; 48] = std::array::from_fn(|_| next() as u8);
            assert_eq!(
                t.deinterleave3_u8(&packed),
                t.avx2().deinterleave3_u8(&packed)
            );
        }
    }

    #[test]
    fn deinterleave3_selectors_take_every_byte_once() {
        let mut seen = [false; 48];
        for (s, planes) in DEINTERLEAVE3.iter().enumerate() {
            for j in 0..16 {
                let sources: Vec<usize> = (0..3).filter(|k| planes[*k][j] != 0x80).collect();
                assert_eq!(sources.len(), 1, "plane {s} byte {j}");
                let at = 16 * sources[0] + usize::from(planes[sources[0]][j]);
                assert_eq!(at, 3 * j + s);
                assert!(!seen[at]);
                seen[at] = true;
            }
        }
        assert!(seen.iter().all(|b| *b));
    }

    #[test]
    fn avx2_pixel_lanes_match_their_scalar_definitions() {
        let Some(t) = Isa::detect().avx2() else {
            return;
        };
        let mut next = stream(0x9E37_79B9_7F4A_7C15);
        for _ in 0..2_000 {
            let rows: [[i32; 8]; 8] =
                std::array::from_fn(|_| std::array::from_fn(|_| extreme(next())));
            let transposed = I32x8::transpose8(rows.map(|r| t.i32x8_load(&r)));
            for (r, lane) in transposed.iter().enumerate() {
                assert_eq!(lane.to_array(), std::array::from_fn(|c| rows[c][r]));
            }
            let narrow =
                I32x8::narrow_u8_saturating(t.i32x8_load(&rows[0]), t.i32x8_load(&rows[1]));
            let expected: Vec<u8> = rows[0]
                .iter()
                .chain(&rows[1])
                .map(|v| (*v).clamp(0, 255) as u8)
                .collect();
            assert_eq!(narrow.as_slice(), expected.as_slice());
            let nonzero = t.i32x8_load(&rows[2]).nonzero_lanes();
            for (lane, v) in rows[2].iter().enumerate() {
                assert_eq!(nonzero >> lane & 1 == 1, *v != 0);
            }
            let (a, b) = (t.i32x8_load(&rows[3]), t.i32x8_load(&rows[4]));
            for lane in 0..8 {
                assert_eq!((a & b).to_array()[lane], rows[3][lane] & rows[4][lane]);
                assert_eq!((a | b).to_array()[lane], rows[3][lane] | rows[4][lane]);
            }
            let bytes: [u8; 16] = std::array::from_fn(|_| next() as u8);
            let first: [u8; 8] = std::array::from_fn(|i| bytes[i]);
            assert_eq!(t.i32x8_widen_u8(&first).to_array(), first.map(i32::from));
            let words: [i16; 8] = std::array::from_fn(|_| next() as i16);
            assert_eq!(t.i32x8_widen_i16(&words).to_array(), words.map(i32::from));
            let wide = t.i16x16_widen_u8(&bytes);
            assert_eq!(wide.to_array(), bytes.map(i16::from));
            let three = t.i16x16_splat(3);
            let other: [u8; 16] = std::array::from_fn(|_| next() as u8);
            let tap = (wide.shift_left(1) + wide + t.i16x16_widen_u8(&other) + t.i16x16_splat(2))
                .shift_right_logical(2);
            let expected: [i16; 16] =
                std::array::from_fn(|i| (3 * i16::from(bytes[i]) + i16::from(other[i]) + 2) >> 2);
            assert_eq!(tap.to_array(), expected);
            assert_eq!(
                (tap - three).to_array(),
                expected.map(|v| v.wrapping_sub(3))
            );
            let signed: [i16; 16] = std::array::from_fn(|_| next() as i16 >> (next() % 12));
            let signed_lanes = t.i16x16_widen_u8(&[0; 16]) + {
                let lo: [u8; 16] = signed.map(|v| v as u8);
                let hi: [u8; 16] = signed.map(|v| (v >> 8) as u8);
                t.i16x16_widen_u8(&hi).shift_left(8) + t.i16x16_widen_u8(&lo)
            };
            assert_eq!(signed_lanes.to_array(), signed);
            assert_eq!(
                signed_lanes.narrow_u8_saturating(),
                signed.map(|v| v.clamp(0, 255) as u8)
            );
            let merged = I16x16::interleave_narrow_u8_saturating(signed_lanes, tap);
            for i in 0..16 {
                assert_eq!(merged[2 * i], signed[i].clamp(0, 255) as u8);
                assert_eq!(merged[2 * i + 1], expected[i].clamp(0, 255) as u8);
            }
            assert_eq!(signed_lanes.shift_right_logical(16).to_array(), [0; 16]);
            let c: [u8; 16] = std::array::from_fn(|_| next() as u8);
            let packed = t.interleave3_u8(&bytes, &other, &c);
            for i in 0..16 {
                assert_eq!(packed[3 * i..3 * i + 3], [bytes[i], other[i], c[i]]);
            }
        }
    }

    #[test]
    fn avx512_pixel_lanes_match_their_scalar_definitions() {
        let Some(t) = Isa::detect().avx512() else {
            return;
        };
        let mut next = stream(0x2545_F491_4F6C_DD1D);
        for _ in 0..2_000 {
            let rows: [[i32; 16]; 8] =
                std::array::from_fn(|_| std::array::from_fn(|_| extreme(next())));
            let transposed = I32x16::transpose8_halves(rows.map(|r| t.i32x16_load(&r)));
            for (r, lane) in transposed.iter().enumerate() {
                let expected: [i32; 16] = std::array::from_fn(|c| rows[c % 8][r + 8 * (c / 8)]);
                assert_eq!(lane.to_array(), expected);
            }
            let v = t.i32x16_load(&rows[0]);
            assert_eq!(
                v.narrow_u8_saturating(),
                rows[0].map(|x| x.clamp(0, 255) as u8)
            );
            let nonzero = v.nonzero_lanes();
            for (lane, x) in rows[0].iter().enumerate() {
                assert_eq!(nonzero >> lane & 1 == 1, *x != 0);
            }
            let (low, high) = v.halves();
            assert_eq!(low.to_array(), std::array::from_fn(|i| rows[0][i]));
            assert_eq!(high.to_array(), std::array::from_fn(|i| rows[0][8 + i]));
            assert_eq!(t.i32x16_join(low, high).to_array(), rows[0]);
            let w = t.i32x16_load(&rows[1]);
            for lane in 0..16 {
                assert_eq!((v & w).to_array()[lane], rows[0][lane] & rows[1][lane]);
                assert_eq!((v | w).to_array()[lane], rows[0][lane] | rows[1][lane]);
            }
            let bytes: [u8; 32] = std::array::from_fn(|_| next() as u8);
            let first: [u8; 16] = std::array::from_fn(|i| bytes[i]);
            assert_eq!(t.i32x16_widen_u8(&first).to_array(), first.map(i32::from));
            let words: [i16; 16] = std::array::from_fn(|_| next() as i16);
            assert_eq!(t.i32x16_widen_i16(&words).to_array(), words.map(i32::from));
            let wide = t.i16x32_widen_u8(&bytes);
            assert_eq!(wide.to_array(), bytes.map(i16::from));
            let other: [u8; 32] = std::array::from_fn(|_| next() as u8);
            let tap = (wide.shift_left(1) + wide + t.i16x32_widen_u8(&other) + t.i16x32_splat(2))
                .shift_right_logical(2);
            let expected: [i16; 32] =
                std::array::from_fn(|i| (3 * i16::from(bytes[i]) + i16::from(other[i]) + 2) >> 2);
            assert_eq!(tap.to_array(), expected);
            let negative = tap - t.i16x32_splat(200);
            let expected_negative = expected.map(|x| x - 200);
            assert_eq!(negative.to_array(), expected_negative);
            assert_eq!(
                negative.narrow_u8_saturating(),
                expected_negative.map(|x| x.clamp(0, 255) as u8)
            );
            let big = negative.shift_left(3);
            let merged = I16x32::interleave_narrow_u8_saturating(big, tap);
            for i in 0..32 {
                assert_eq!(
                    merged[2 * i],
                    (expected_negative[i] << 3).clamp(0, 255) as u8
                );
                assert_eq!(merged[2 * i + 1], expected[i].clamp(0, 255) as u8);
            }
            assert_eq!(wide.shift_right_logical(20).to_array(), [0; 32]);
        }
    }
}
