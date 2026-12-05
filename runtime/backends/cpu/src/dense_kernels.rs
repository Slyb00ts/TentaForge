// =============================================================================
// File: dense_kernels.rs
// Description: The CPU's fused K-quant matrix products and the small kernels of a dense decoder step (norm, rotary, fp16 cache rows, attention, gated SiLU), written for a fixed reduction order that does not depend on how many tokens a call carries.
// Example: product(isa, Quant::Q4K, &plane, rows, columns, &activations, tokens, &out);
// =============================================================================

//! **What this module is.** The arithmetic of a generative step on the CPU. A weight plane is the
//! file's own `Q4_K`, `Q5_K` or `Q6_K` blocks, or the resident `Q8_0` step (ADR-0016 code 6: eight
//! half-precision scales, then 256 codes biased by `0x80`), laid out row after row or interleaved in
//! groups of 32 rows ([`Layout`]); a row is dequantized to `f32` (the registry's values, bit for bit:
//! `the_dequantizers_are_the_registry_values` holds every one to it) and dotted with each token's
//! activation row. The layout only says where a row's blocks lie: the values and the reduction are
//! the same, so a row-major and an interleaved plane of the same blocks answer the same bits.
//!
//! **The reduction tree is part of the contract.** A (row, token) dot product accumulates the row's
//! elements into sixteen lanes — lane `l` sums the elements whose column is `l` modulo sixteen, in
//! ascending column order, as separate multiply and add — and the sixteen are then summed pairwise
//! (`l` with `l + 8`, then with `l + 4`, `l + 2`, `l + 1`). Nothing in it depends on how many tokens
//! the call carries, on how the rows are tiled or on how many threads share the product, so a token's
//! row of a single step, of a batched step and of a verify pass are the same bits (the property
//! speculation relies on, TF-P02-021).
//!
//! The kernels are written once and compiled at the level [`tenta_cpu_simd::Isa::dispatch`] picks:
//! the body is `#[inline(always)]` into the level's `#[target_feature]` entry. A product's sixteen
//! lanes are a [`Lane16`] value — one `zmm` (AVX-512), two `ymm` (AVX2) or a plain array — so the
//! accumulators stay in registers; the column loop is the outer one, with `R × T` (row, token)
//! accumulators live across it. A call of one or two tokens (a decode step of one or two seats) decodes each block
//! sixteen values at a time in registers ([`BlockDecoder`]) instead of writing a dequantized row
//! (TF-P02-104 speed work, `evidence/TF-P02-104/cpu-qwen35-speed-20261101.md`). No FMA is used (a
//! separate multiply and add), so every level and every tile shape rounds the same way.

use std::sync::atomic::{AtomicU32, Ordering};
#[cfg(target_arch = "aarch64")]
use tenta_cpu_simd::Neon;
#[cfg(target_arch = "aarch64")]
use tenta_cpu_simd::neon::F32x4;
#[cfg(target_arch = "x86_64")]
use tenta_cpu_simd::{Avx2, Avx512};
use tenta_cpu_simd::{Isa, SimdKernel, WorkerPool};

/// Elements of one K-quant block.
pub(crate) use tenta_quant::K_QUANT_ELEMENTS as BLOCK_ELEMENTS;
/// Rows of a plane dequantized together.
const ROW_TILE: usize = 4;
/// Lanes of the accumulator a dot product is reduced through.
pub(crate) const LANES: usize = 16;

/// The weight encodings a product reads: the K-quants of a GGUF file (`Q4_K` and `Q6_K` of a dense
/// Bielik file, `Q5_K` of the Qwen3.5 hybrids), the resident `Q8_0` step, and IEEE half precision (a
/// Whisper GGML file's matrices, TF-P02-118), converted to `f32` exactly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Quant {
    Q4K,
    /// `Q5_K`: the 176-byte block the producer copies whole (registry code 120, resident 121).
    Q5K,
    Q6K,
    /// **The resident `Q8_0` step** (ADR-0016 destination code 6): the eight 34-byte `Q8_0` blocks of
    /// 256 elements re-laid as their eight little-endian half-precision scales, then the 256 codes,
    /// each XOR `0x80` (`tenta_execution_artifact::write_resident_tensor`). 272 bytes.
    Q8,
    /// **`Q4_0` as a GGUF stores it** (Gemma 4's matrices, registry code `Q4_0_SOURCE`): a 256-column step is eight
    /// 18-byte blocks, each a half-precision `d` and sixteen bytes whose low nibbles are values 0..16 and high nibbles
    /// 16..32, each `(nibble − 8) · d`. 144 bytes.
    Q40,
    F16,
}

impl Quant {
    /// Bytes of one block (one element for `F16`).
    pub(crate) const fn block_bytes(self) -> usize {
        match self {
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
            Self::Q8 => 272,
            Self::Q40 => 144,
            Self::F16 => 2,
        }
    }

    /// Bytes of one row of `columns` elements.
    pub(crate) const fn row_bytes(self, columns: usize) -> usize {
        match self {
            Self::F16 => columns * 2,
            Self::Q4K | Self::Q5K | Self::Q6K | Self::Q8 | Self::Q40 => {
                columns / BLOCK_ELEMENTS * self.block_bytes()
            }
        }
    }
}

/// **Where a plane's row keeps its blocks.** Row-major is row after row (a GGUF tensor as stored, the
/// dense profile's planes); interleaved is ADR-0016's resident layout of the mixed profiles: groups
/// of [`INTERLEAVE_ROWS`] rows, each group holding block 0 of its 32 rows, then block 1, and so on, so
/// the block `step` of row `row` is at
/// `((row / 32) · steps · 32 + step · 32 + row mod 32) · block_bytes`. Only a block encoding is
/// interleaved; half precision is row-major only.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Layout {
    RowMajor,
    Interleaved,
}

/// Rows of one interleave group (ADR-0016's group shift of 5).
pub(crate) use tenta_execution_artifact::INTERLEAVE_ROWS;

/// The byte offset of block `step` of row `row` in a plane of `columns` columns.
#[inline(always)]
pub(crate) const fn block_offset(
    quant: Quant,
    layout: Layout,
    row: usize,
    step: usize,
    columns: usize,
) -> usize {
    let steps = columns / BLOCK_ELEMENTS;
    match layout {
        Layout::RowMajor => (row * steps + step) * quant.block_bytes(),
        Layout::Interleaved => {
            ((row / INTERLEAVE_ROWS) * steps * INTERLEAVE_ROWS
                + step * INTERLEAVE_ROWS
                + row % INTERLEAVE_ROWS)
                * quant.block_bytes()
        }
    }
}

/// The bytes a plane of `stored_rows` rows of `columns` columns occupies, in either layout (an
/// interleaved plane stores a whole number of groups).
pub(crate) const fn plane_bytes(quant: Quant, stored_rows: usize, columns: usize) -> usize {
    stored_rows * quant.row_bytes(columns)
}

/// The 6-bit scale and minimum of sub-block `index` of a `Q4_K` block's twelve packed bytes.
#[inline(always)]
fn scale_and_minimum(packed: &[u8; 12], index: usize) -> (f32, f32) {
    let (scale, minimum) = if index < 4 {
        (packed[index] & 63, packed[index + 4] & 63)
    } else {
        (
            (packed[index + 4] & 0x0f) | ((packed[index - 4] >> 6) << 4),
            (packed[index + 4] >> 4) | ((packed[index] >> 6) << 4),
        )
    };
    (f32::from(scale), f32::from(minimum))
}

/// One `Q4_K` block as `f32`: `(d · scale) · code − (dmin · minimum)`, sub-block by sub-block.
#[inline(always)]
pub(crate) fn dequantize_q4k(block: &[u8; 144], out: &mut [f32; BLOCK_ELEMENTS]) {
    let d = tenta_quant::fp16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let dmin = tenta_quant::fp16_to_f32(u16::from_le_bytes([block[2], block[3]]));
    let mut packed = [0_u8; 12];
    packed.copy_from_slice(&block[4..16]);
    let codes: &[u8; 128] = block[16..144].try_into().unwrap_or(&[0; 128]);
    for group in 0..4 {
        let (low_scale, low_minimum) = scale_and_minimum(&packed, 2 * group);
        let (high_scale, high_minimum) = scale_and_minimum(&packed, 2 * group + 1);
        let (low_d, low_min) = (d * low_scale, dmin * low_minimum);
        let (high_d, high_min) = (d * high_scale, dmin * high_minimum);
        let bytes = &codes[group * 32..group * 32 + 32];
        let (low, high) = out[group * 64..group * 64 + 64].split_at_mut(32);
        for lane in 0..32 {
            low[lane] = low_d * f32::from(bytes[lane] & 0x0f) - low_min;
            high[lane] = high_d * f32::from(bytes[lane] >> 4) - high_min;
        }
    }
}

/// One `Q6_K` block as `f32`: `(d · scale) · (code − 32)`, with the scale a signed byte.
#[inline(always)]
pub(crate) fn dequantize_q6k(block: &[u8; 210], out: &mut [f32; BLOCK_ELEMENTS]) {
    let d = tenta_quant::fp16_to_f32(u16::from_le_bytes([block[208], block[209]]));
    let low = &block[0..128];
    let high = &block[128..192];
    let scales = &block[192..208];
    for half in 0..2 {
        for lane in 0..32 {
            let ql = low[half * 64 + lane];
            let ql2 = low[half * 64 + lane + 32];
            let qh = high[half * 32 + lane];
            let sub = lane / 16;
            let q1 = i32::from((ql & 0x0f) | ((qh & 3) << 4)) - 32;
            let q2 = i32::from((ql2 & 0x0f) | (((qh >> 2) & 3) << 4)) - 32;
            let q3 = i32::from((ql >> 4) | (((qh >> 4) & 3) << 4)) - 32;
            let q4 = i32::from((ql2 >> 4) | (((qh >> 6) & 3) << 4)) - 32;
            let scale = |offset: usize| f32::from(scales[half * 8 + sub + offset] as i8);
            let base = half * 128;
            out[base + lane] = d * scale(0) * q1 as f32;
            out[base + lane + 32] = d * scale(2) * q2 as f32;
            out[base + lane + 64] = d * scale(4) * q3 as f32;
            out[base + lane + 96] = d * scale(6) * q4 as f32;
        }
    }
}

/// One `Q5_K` block as `f32`: `Q4_K`'s rule with a fifth bit a code, `(d · scale) · code − (dmin ·
/// minimum)`, the code's high bit read from the block's 32 high-bit bytes.
#[inline(always)]
pub(crate) fn dequantize_q5k(block: &[u8; 176], out: &mut [f32; BLOCK_ELEMENTS]) {
    let d = tenta_quant::fp16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let dmin = tenta_quant::fp16_to_f32(u16::from_le_bytes([block[2], block[3]]));
    let mut packed = [0_u8; 12];
    packed.copy_from_slice(&block[4..16]);
    let high: &[u8; 32] = block[16..48].try_into().unwrap_or(&[0; 32]);
    let codes: &[u8; 128] = block[48..176].try_into().unwrap_or(&[0; 128]);
    for group in 0..4 {
        let (low_scale, low_minimum) = scale_and_minimum(&packed, 2 * group);
        let (high_scale, high_minimum) = scale_and_minimum(&packed, 2 * group + 1);
        let (low_d, low_min) = (d * low_scale, dmin * low_minimum);
        let (high_d, high_min) = (d * high_scale, dmin * high_minimum);
        let bytes = &codes[group * 32..group * 32 + 32];
        let (low, upper) = out[group * 64..group * 64 + 64].split_at_mut(32);
        for lane in 0..32 {
            let low_code = (bytes[lane] & 0x0f) | (((high[lane] >> (2 * group)) & 1) << 4);
            let high_code = (bytes[lane] >> 4) | (((high[lane] >> (2 * group + 1)) & 1) << 4);
            low[lane] = low_d * f32::from(low_code) - low_min;
            upper[lane] = high_d * f32::from(high_code) - high_min;
        }
    }
}

/// One resident `Q8_0` step as `f32`: each of the eight 32-element blocks' codes (stored XOR
/// `0x80`) times its half-precision scale.
#[inline(always)]
pub(crate) fn dequantize_q8(block: &[u8; 272], out: &mut [f32; BLOCK_ELEMENTS]) {
    for quarter in 0..8 {
        let scale = tenta_quant::fp16_to_f32(u16::from_le_bytes([
            block[quarter * 2],
            block[quarter * 2 + 1],
        ]));
        let codes = &block[16 + quarter * 32..16 + quarter * 32 + 32];
        for (value, code) in out[quarter * 32..quarter * 32 + 32].iter_mut().zip(codes) {
            *value = f32::from((code ^ 0x80) as i8) * scale;
        }
    }
}

/// One `Q4_0` step (eight GGUF blocks of 32) as `f32`: each block's codes `(nibble − 8)` times its half-precision `d`,
/// the low nibbles first.
#[inline(always)]
pub(crate) fn dequantize_q40(block: &[u8; 144], out: &mut [f32; BLOCK_ELEMENTS]) {
    for sub in 0..8 {
        let at = sub * 18;
        let d = tenta_quant::fp16_to_f32(u16::from_le_bytes([block[at], block[at + 1]]));
        let codes = &block[at + 2..at + 18];
        let (low, high) = out[sub * 32..sub * 32 + 32].split_at_mut(16);
        for lane in 0..16 {
            low[lane] = f32::from((codes[lane] & 0x0f) as i8 - 8) * d;
            high[lane] = f32::from((codes[lane] >> 4) as i8 - 8) * d;
        }
    }
}

/// One block of a block encoding as `f32`; half precision is not a block encoding and leaves `out`
/// as it is.
#[inline(always)]
pub(crate) fn dequantize_block(quant: Quant, block: &[u8], out: &mut [f32; BLOCK_ELEMENTS]) {
    match quant {
        Quant::Q4K => {
            if let Ok(block) = block.try_into() {
                dequantize_q4k(block, out);
            }
        }
        Quant::Q5K => {
            if let Ok(block) = block.try_into() {
                dequantize_q5k(block, out);
            }
        }
        Quant::Q6K => {
            if let Ok(block) = block.try_into() {
                dequantize_q6k(block, out);
            }
        }
        Quant::Q8 => {
            if let Ok(block) = block.try_into() {
                dequantize_q8(block, out);
            }
        }
        Quant::Q40 => {
            if let Ok(block) = block.try_into() {
                dequantize_q40(block, out);
            }
        }
        Quant::F16 => {}
    }
}

/// One row of `quant` blocks, row after row as stored, as `f32`.
#[inline(always)]
pub(crate) fn dequantize_row(quant: Quant, row: &[u8], out: &mut [f32]) {
    match quant {
        Quant::F16 => {
            for (bits, value) in row.as_chunks::<2>().0.iter().zip(out.iter_mut()) {
                *value = tenta_quant::fp16_to_f32(u16::from_le_bytes(*bits));
            }
        }
        _ => {
            for (block, values) in row
                .chunks_exact(quant.block_bytes())
                .zip(out.as_chunks_mut::<BLOCK_ELEMENTS>().0.iter_mut())
            {
                dequantize_block(quant, block, values);
            }
        }
    }
}

/// Row `row` of a plane in `layout`, as `f32` (`out` is the row's `columns` values). A row whose
/// bytes lie outside `plane` leaves `out` as it is; the planes a product reads are checked whole
/// before it runs.
#[inline(always)]
pub(crate) fn dequantize_plane_row(
    quant: Quant,
    layout: Layout,
    plane: &[u8],
    row: usize,
    columns: usize,
    out: &mut [f32],
) {
    match layout {
        Layout::RowMajor => {
            let row_bytes = quant.row_bytes(columns);
            let start = row * row_bytes;
            if let Some(bytes) = plane.get(start..start + row_bytes) {
                dequantize_row(quant, bytes, out);
            }
        }
        Layout::Interleaved => {
            for (step, values) in out
                .as_chunks_mut::<BLOCK_ELEMENTS>()
                .0
                .iter_mut()
                .enumerate()
            {
                let at = block_offset(quant, layout, row, step, columns);
                if let Some(block) = plane.get(at..at + quant.block_bytes()) {
                    dequantize_block(quant, block, values);
                }
            }
        }
    }
}

/// The sixteen accumulator lanes of a dot product, summed in the fixed tree.
#[inline(always)]
pub(crate) fn reduce(acc: &[f32; LANES]) -> f32 {
    let mut eight = [0.0_f32; 8];
    for i in 0..8 {
        eight[i] = acc[i] + acc[i + 8];
    }
    let mut four = [0.0_f32; 4];
    for i in 0..4 {
        four[i] = eight[i] + eight[i + 4];
    }
    let two = [four[0] + four[2], four[1] + four[3]];
    two[0] + two[1]
}

/// **Sixteen `f32` lanes at a level**: a value the products accumulate a lane group in, loaded from
/// sixteen values and stored back, with the one operation a product needs — `acc + w · x`, a
/// separate multiply and add (each rounded once, never fused). A level's registers hold it as one
/// `zmm` (AVX-512), two `ymm` (AVX2) or an array the compiler keeps where it can (the portable
/// form). Every level computes the same lane-wise values, so a product's bits do not depend on it.
pub(crate) trait Lane16: Copy {
    type V: Copy;
    fn zero(self) -> Self::V;
    fn load(self, values: &[f32; LANES]) -> Self::V;
    fn mul_add(self, acc: Self::V, w: Self::V, x: Self::V) -> Self::V;
    fn store(self, value: Self::V) -> [f32; LANES];
    /// Every lane `value`.
    fn splat(self, value: f32) -> Self::V;
    /// `a + b`, `a − b` and `a · b` lane by lane, each rounded once.
    fn add(self, a: Self::V, b: Self::V) -> Self::V;
    fn sub(self, a: Self::V, b: Self::V) -> Self::V;
    fn mul(self, a: Self::V, b: Self::V) -> Self::V;
    /// Sixteen half-precision values as `f32`, exactly ([`crate::hybrid_step::half`]'s values
    /// for every half but a signalling NaN, which a level may answer quiet: the caches written by
    /// [`f16_bits`] hold none).
    #[inline(always)]
    fn load_half(self, bits: &[u16; LANES]) -> Self::V {
        self.load(&bits.map(crate::hybrid_step::half))
    }
    /// Values `16c .. 16c + 16` of a decoded block as lanes: [`BlockDecoder::chunk`] loaded, or a level's own
    /// decoding of the same values (the NEON level's, [`BlockDecoder::chunk_neon`]).
    #[inline(always)]
    fn decoded<D: BlockDecoder>(self, block: &D, c: usize) -> Self::V {
        self.load(&block.chunk(c))
    }
}

/// The portable form: a plain array.
#[derive(Clone, Copy)]
pub(crate) struct Portable;

impl Lane16 for Portable {
    type V = [f32; LANES];
    #[inline(always)]
    fn zero(self) -> Self::V {
        [0.0; LANES]
    }
    #[inline(always)]
    fn load(self, values: &[f32; LANES]) -> Self::V {
        *values
    }
    #[inline(always)]
    fn mul_add(self, mut acc: Self::V, w: Self::V, x: Self::V) -> Self::V {
        for l in 0..LANES {
            acc[l] += w[l] * x[l];
        }
        acc
    }
    #[inline(always)]
    fn store(self, value: Self::V) -> [f32; LANES] {
        value
    }
    #[inline(always)]
    fn splat(self, value: f32) -> Self::V {
        [value; LANES]
    }
    #[inline(always)]
    fn add(self, mut a: Self::V, b: Self::V) -> Self::V {
        for l in 0..LANES {
            a[l] += b[l];
        }
        a
    }
    #[inline(always)]
    fn sub(self, mut a: Self::V, b: Self::V) -> Self::V {
        for l in 0..LANES {
            a[l] -= b[l];
        }
        a
    }
    #[inline(always)]
    fn mul(self, mut a: Self::V, b: Self::V) -> Self::V {
        for l in 0..LANES {
            a[l] *= b[l];
        }
        a
    }
}

/// **The NEON form**: four `float32x4_t` registers, lane `4q + k` lane `k` of register `q`. Every operation is the
/// lane-wise one of [`Portable`]'s, each rounded once: `acc + w · x` is `FMUL` then `FADD` (the wrappers' `vmulq_f32`
/// and `vaddq_f32`), never the fused `FMLA`.
#[cfg(target_arch = "aarch64")]
impl Lane16 for Neon {
    type V = [F32x4; 4];
    #[inline(always)]
    fn zero(self) -> Self::V {
        [self.f32x4_splat(0.0); 4]
    }
    #[inline(always)]
    fn load(self, values: &[f32; LANES]) -> Self::V {
        let (quarters, _) = values.as_chunks::<4>();
        std::array::from_fn(|q| self.f32x4_load(&quarters[q]))
    }
    #[inline(always)]
    fn mul_add(self, acc: Self::V, w: Self::V, x: Self::V) -> Self::V {
        std::array::from_fn(|q| acc[q] + w[q] * x[q])
    }
    #[inline(always)]
    fn store(self, value: Self::V) -> [f32; LANES] {
        let mut out = [0.0; LANES];
        for (quarter, register) in out.as_chunks_mut::<4>().0.iter_mut().zip(value) {
            register.store(quarter);
        }
        out
    }
    #[inline(always)]
    fn splat(self, value: f32) -> Self::V {
        [self.f32x4_splat(value); 4]
    }
    #[inline(always)]
    fn add(self, a: Self::V, b: Self::V) -> Self::V {
        std::array::from_fn(|q| a[q] + b[q])
    }
    #[inline(always)]
    fn sub(self, a: Self::V, b: Self::V) -> Self::V {
        std::array::from_fn(|q| a[q] - b[q])
    }
    #[inline(always)]
    fn mul(self, a: Self::V, b: Self::V) -> Self::V {
        std::array::from_fn(|q| a[q] * b[q])
    }
    #[inline(always)]
    fn decoded<D: BlockDecoder>(self, block: &D, c: usize) -> Self::V {
        block.chunk_neon(self, c)
    }
    #[inline(always)]
    fn load_half(self, bits: &[u16; LANES]) -> Self::V {
        let (halves, _) = bits.as_chunks::<8>();
        let (a, b) = self.f32x8_from_f16(&halves[0]);
        let (c, d) = self.f32x8_from_f16(&halves[1]);
        [a, b, c, d]
    }
}

#[cfg(target_arch = "x86_64")]
impl Lane16 for Avx512 {
    type V = tenta_cpu_simd::x86::F32x16;
    #[inline(always)]
    fn zero(self) -> Self::V {
        self.f32x16_splat(0.0)
    }
    #[inline(always)]
    fn load(self, values: &[f32; LANES]) -> Self::V {
        self.f32x16_load(values)
    }
    #[inline(always)]
    fn mul_add(self, acc: Self::V, w: Self::V, x: Self::V) -> Self::V {
        acc + w * x
    }
    #[inline(always)]
    fn store(self, value: Self::V) -> [f32; LANES] {
        value.to_array()
    }
    #[inline(always)]
    fn splat(self, value: f32) -> Self::V {
        self.f32x16_splat(value)
    }
    #[inline(always)]
    fn load_half(self, bits: &[u16; LANES]) -> Self::V {
        self.f32x16_from_f16(bits)
    }
    #[inline(always)]
    fn add(self, a: Self::V, b: Self::V) -> Self::V {
        a + b
    }
    #[inline(always)]
    fn sub(self, a: Self::V, b: Self::V) -> Self::V {
        a - b
    }
    #[inline(always)]
    fn mul(self, a: Self::V, b: Self::V) -> Self::V {
        a * b
    }
}

#[cfg(target_arch = "x86_64")]
impl Lane16 for Avx2 {
    type V = (tenta_cpu_simd::x86::F32x8, tenta_cpu_simd::x86::F32x8);
    #[inline(always)]
    fn zero(self) -> Self::V {
        (self.f32x8_splat(0.0), self.f32x8_splat(0.0))
    }
    #[inline(always)]
    fn load(self, values: &[f32; LANES]) -> Self::V {
        let (low, high) = values.split_at(8);
        let low: &[f32; 8] = low.try_into().unwrap_or(&[0.0; 8]);
        let high: &[f32; 8] = high.try_into().unwrap_or(&[0.0; 8]);
        (self.f32x8_load(low), self.f32x8_load(high))
    }
    #[inline(always)]
    fn mul_add(self, acc: Self::V, w: Self::V, x: Self::V) -> Self::V {
        (acc.0 + w.0 * x.0, acc.1 + w.1 * x.1)
    }
    #[inline(always)]
    fn store(self, value: Self::V) -> [f32; LANES] {
        let mut out = [0.0; LANES];
        out[..8].copy_from_slice(&value.0.to_array());
        out[8..].copy_from_slice(&value.1.to_array());
        out
    }
    #[inline(always)]
    fn splat(self, value: f32) -> Self::V {
        (self.f32x8_splat(value), self.f32x8_splat(value))
    }
    #[inline(always)]
    fn add(self, a: Self::V, b: Self::V) -> Self::V {
        (a.0 + b.0, a.1 + b.1)
    }
    #[inline(always)]
    fn sub(self, a: Self::V, b: Self::V) -> Self::V {
        (a.0 - b.0, a.1 - b.1)
    }
    #[inline(always)]
    fn mul(self, a: Self::V, b: Self::V) -> Self::V {
        (a.0 * b.0, a.1 * b.1)
    }
}

/// **AVX2 with F16C**: the AVX2 lanes, the half-precision loads by the conversion instruction (a cache of halves is read at a quarter of the instructions the lane form of
/// [`crate::hybrid_step::half`] takes). Every other operation is [`Avx2`]'s, so the values are too.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
pub(crate) struct Avx2Half(pub(crate) tenta_cpu_simd::Avx2F16c);

#[cfg(target_arch = "x86_64")]
impl Lane16 for Avx2Half {
    type V = <Avx2 as Lane16>::V;
    #[inline(always)]
    fn zero(self) -> Self::V {
        self.0.avx2().zero()
    }
    #[inline(always)]
    fn load(self, values: &[f32; LANES]) -> Self::V {
        self.0.avx2().load(values)
    }
    #[inline(always)]
    fn mul_add(self, acc: Self::V, w: Self::V, x: Self::V) -> Self::V {
        self.0.avx2().mul_add(acc, w, x)
    }
    #[inline(always)]
    fn store(self, value: Self::V) -> [f32; LANES] {
        self.0.avx2().store(value)
    }
    #[inline(always)]
    fn splat(self, value: f32) -> Self::V {
        self.0.avx2().splat(value)
    }
    #[inline(always)]
    fn add(self, a: Self::V, b: Self::V) -> Self::V {
        self.0.avx2().add(a, b)
    }
    #[inline(always)]
    fn sub(self, a: Self::V, b: Self::V) -> Self::V {
        self.0.avx2().sub(a, b)
    }
    #[inline(always)]
    fn mul(self, a: Self::V, b: Self::V) -> Self::V {
        self.0.avx2().mul(a, b)
    }
    #[inline(always)]
    fn load_half(self, bits: &[u16; LANES]) -> Self::V {
        let (low, high) = bits.split_at(8);
        let low: &[u16; 8] = low.try_into().unwrap_or(&[0; 8]);
        let high: &[u16; 8] = high.try_into().unwrap_or(&[0; 8]);
        (self.0.f32x8_from_f16(low), self.0.f32x8_from_f16(high))
    }
}

/// **The dot products of `R` dequantized rows with `T` tokens' activations**, each (row, token)
/// pair through its own sixteen lanes and the fixed tree, written to
/// `out[token * stride + first_row + row]`.
///
/// The column loop is the outer one and every pair's accumulator lives across it in a register, so
/// the processor keeps `R × T` independent chains of adds in flight and loads each row chunk and
/// each token chunk once per `T` and `R` products; a pair's lane `l` still sums its columns
/// `≡ l mod 16` in ascending order with a separate multiply and add, which is the contract — the
/// tile shape and the level change no bit, only the speed. `rows` holds the `R` rows of `columns`
/// values.
// the column index reads the rows, the tokens and the decoded blocks alike
#[allow(clippy::needless_range_loop)]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn dots<L: Lane16, const R: usize, const T: usize>(
    lane: L,
    rows: &[f32],
    columns: usize,
    activations: &[f32],
    first_token: usize,
    out: &[AtomicU32],
    stride: usize,
    first_row: usize,
) {
    let chunks = columns / LANES;
    if rows.len() < R * columns || activations.len() < (first_token + T) * columns {
        return;
    }
    let w: [&[[f32; LANES]]; R] = std::array::from_fn(|i| {
        &rows[i * columns..(i + 1) * columns].as_chunks::<LANES>().0[..chunks]
    });
    let x: [&[[f32; LANES]]; T] = std::array::from_fn(|j| {
        let token = first_token + j;
        &activations[token * columns..(token + 1) * columns]
            .as_chunks::<LANES>()
            .0[..chunks]
    });
    let mut acc = [[lane.zero(); T]; R];
    for c in 0..chunks {
        let xv: [L::V; T] = std::array::from_fn(|j| lane.load(&x[j][c]));
        for i in 0..R {
            let wv = lane.load(&w[i][c]);
            for j in 0..T {
                acc[i][j] = lane.mul_add(acc[i][j], wv, xv[j]);
            }
        }
    }
    for (i, row_acc) in acc.iter().enumerate() {
        for (j, lanes) in row_acc.iter().enumerate() {
            if let Some(slot) = out.get((first_token + j) * stride + first_row + i) {
                slot.store(reduce(&lane.store(*lanes)).to_bits(), Ordering::Relaxed);
            }
        }
    }
}

/// The most tokens [`Band::run_blocks`] carries: a call of this many tokens or fewer of a block
/// encoding (a decode step of one or two seats) decodes block by block.
const BLOCK_TOKENS: usize = 2;

/// Whether a call of `tokens` tokens over a `quant` plane streams block by block: at most
/// [`BLOCK_TOKENS`] tokens of a block encoding, **except two tokens of a Q6_K plane**
/// (TF-P02-104, 2026-11-06): the streamed form's two-token width ran Q6_K at 14 GB/s (the 4B's
/// feed-forward down projection and head: 42 against 122 G multiply-adds/s at four tokens), so
/// two seats decoding together scaled 1.4x where four scale 3.2x. That call takes the
/// row-at-a-time form, which gives a row the same bits (the sixteen-lane tree is the same; the
/// permanent test `a_decode_row_is_the_same_bits_in_a_call_of_one_two_three_or_seven_tokens`
/// holds every encoding to it): 2 seats 19.5 tok/s against 13.7, one seat 9.9. The other
/// encodings stream two tokens at their memory rate and keep the form.
const fn streams(quant: Quant, tokens: usize) -> bool {
    tokens <= BLOCK_TOKENS
        && !matches!(quant, Quant::F16)
        && !(tokens == BLOCK_TOKENS && matches!(quant, Quant::Q6K))
}

/// One band of rows of `plane · activations`, written to `out[token * stride + row]`.
pub(crate) struct Band<'a> {
    pub quant: Quant,
    pub layout: Layout,
    /// The whole plane's bytes.
    pub plane: &'a [u8],
    pub columns: usize,
    pub first_row: usize,
    pub rows: usize,
    /// `tokens` activation rows of `columns` values.
    pub activations: &'a [f32],
    pub tokens: usize,
    pub out: &'a [AtomicU32],
    /// The plane's row count: the distance between two tokens' outputs.
    pub stride: usize,
    /// The participant's dequantized row tile ([`ROW_TILE`] rows of `columns`); empty for a call
    /// that streams block by block ([`streams`]), which needs none.
    pub scratch: &'a mut [f32],
}

impl Band<'_> {
    /// **The band at a level's tile shape**: `R` rows and `T` tokens a tile, or `S` rows a tile
    /// for a call that [`streams`], which runs its rows block by block ([`Self::run_blocks`]);
    /// every other call dequantizes `R` rows whole and runs the tokens over them
    /// ([`Self::run_rows`]).
    #[inline(always)]
    fn run<L: Lane16, const R: usize, const T: usize, const S: usize>(self, lane: L) {
        if streams(self.quant, self.tokens) {
            self.run_blocks::<L, S>(lane);
        } else if let Some(shape) = blocked_shape(
            self.tokens,
            block_steps(self.quant, self.columns),
            self.scratch.len(),
        ) {
            self.run_blocked::<L, R, T>(lane, shape);
        } else {
            self.run_rows::<L, R, T>(lane);
        }
    }

    /// **A prompt's tokens over the band, a block of columns at a time** (TF-P02-104 slice 5): a
    /// block of `shape.steps` 256-column steps of [`BLOCKED_ROWS`] rows is dequantized into the
    /// participant's scratch (at most 256 KiB, the second-level cache), and every `T`-token by
    /// `R`-row tile of a block of `shape.tokens` tokens runs over it; a pair's sixteen lanes are
    /// carried from one column block to the next in the scratch (`f32`, stored and loaded back
    /// exactly). A token tile's activations are then read from the outer cache once a row block,
    /// not once an `R`-row tile. A pair's lane `l` still adds its columns `≡ l mod 16` in ascending
    /// order, multiply then add, and is reduced by the fixed tree after the last column block:
    /// [`Self::run_rows`]' bits.
    #[inline(always)]
    fn run_blocked<L: Lane16, const R: usize, const T: usize>(self, lane: L, shape: BlockedShape) {
        let columns = self.columns;
        let steps = columns / BLOCK_ELEMENTS;
        let span = shape.steps * BLOCK_ELEMENTS;
        let (weights, partial) = self.scratch.split_at_mut(BLOCKED_ROWS * span);
        // a row of one column block carries no lanes
        let carried = if shape.steps >= steps {
            0
        } else {
            BLOCKED_ROWS * shape.tokens * LANES
        };
        let Some(partial) = partial.get_mut(..carried) else {
            return;
        };
        let partial: &mut [[f32; LANES]] = partial.as_chunks_mut::<LANES>().0;
        if self.activations.len() < self.tokens * columns {
            return;
        }
        let mut row_start = 0;
        while row_start < self.rows {
            let rows = BLOCKED_ROWS.min(self.rows - row_start);
            let mut token_start = 0;
            while token_start < self.tokens {
                let tokens = shape.tokens.min(self.tokens - token_start);
                let mut first_step = 0;
                while first_step < steps {
                    let count = shape.steps.min(steps - first_step);
                    for i in 0..rows {
                        let row = &mut weights[i * span..i * span + count * BLOCK_ELEMENTS];
                        if self.quant == Quant::F16 {
                            // half precision has no block: the column block is that many contiguous halves of the row, converted exactly
                            let start = ((self.first_row + row_start + i) * columns
                                + first_step * BLOCK_ELEMENTS)
                                * 2;
                            match self.plane.get(start..start + count * BLOCK_ELEMENTS * 2) {
                                Some(bytes) => dequantize_row(Quant::F16, bytes, row),
                                None => return,
                            }
                            continue;
                        }
                        for (s, values) in row
                            .as_chunks_mut::<BLOCK_ELEMENTS>()
                            .0
                            .iter_mut()
                            .enumerate()
                        {
                            let at = block_offset(
                                self.quant,
                                self.layout,
                                self.first_row + row_start + i,
                                first_step + s,
                                columns,
                            );
                            match self.plane.get(at..at + self.quant.block_bytes()) {
                                Some(block) => dequantize_block(self.quant, block, values),
                                None => return,
                            }
                        }
                    }
                    let tile = BlockedTile {
                        weights,
                        span,
                        activations: self.activations,
                        columns,
                        begin: first_step * BLOCK_ELEMENTS,
                        length: count * BLOCK_ELEMENTS,
                        first: first_step == 0,
                        last: first_step + count == steps,
                        token_block: shape.tokens,
                        out: self.out,
                        stride: self.stride,
                        first_row: self.first_row + row_start,
                    };
                    let mut t = 0;
                    while t < tokens {
                        let width = T.min(tokens - t);
                        let token = token_start + t;
                        let mut r = 0;
                        while r < rows {
                            if rows - r >= R {
                                tile.tokens::<L, R>(lane, partial, r, token, t, width);
                                r += R;
                            } else {
                                tile.tokens::<L, 1>(lane, partial, r, token, t, width);
                                r += 1;
                            }
                        }
                        t += width;
                    }
                    first_step += count;
                }
                token_start += tokens;
            }
            row_start += rows;
        }
    }

    /// Rows dequantized `R` at a time into the scratch, then `T` tokens a tile over them (the
    /// leftover tokens one at a time, the leftover rows one at a time).
    #[inline(always)]
    fn run_rows<L: Lane16, const R: usize, const T: usize>(self, lane: L) {
        let columns = self.columns;
        let Some(scratch) = self.scratch.get_mut(..R.min(ROW_TILE) * columns) else {
            return;
        };
        let mut done = 0;
        while done < self.rows {
            let tile = if self.rows - done >= R { R } else { 1 };
            for i in 0..tile {
                dequantize_plane_row(
                    self.quant,
                    self.layout,
                    self.plane,
                    self.first_row + done + i,
                    columns,
                    &mut scratch[i * columns..(i + 1) * columns],
                );
            }
            let first_row = self.first_row + done;
            let mut token = 0;
            if tile == R {
                while token + T <= self.tokens {
                    dots::<L, R, T>(
                        lane,
                        scratch,
                        columns,
                        self.activations,
                        token,
                        self.out,
                        self.stride,
                        first_row,
                    );
                    token += T;
                }
                while token < self.tokens {
                    dots::<L, R, 1>(
                        lane,
                        scratch,
                        columns,
                        self.activations,
                        token,
                        self.out,
                        self.stride,
                        first_row,
                    );
                    token += 1;
                }
            } else {
                while token + T <= self.tokens {
                    dots::<L, 1, T>(
                        lane,
                        scratch,
                        columns,
                        self.activations,
                        token,
                        self.out,
                        self.stride,
                        first_row,
                    );
                    token += T;
                }
                while token < self.tokens {
                    dots::<L, 1, 1>(
                        lane,
                        scratch,
                        columns,
                        self.activations,
                        token,
                        self.out,
                        self.stride,
                        first_row,
                    );
                    token += 1;
                }
            }
            done += tile;
        }
    }

    /// **A few tokens over a block encoding**: `R` rows at a time, each 256-column step's `R`
    /// blocks decoded sixteen values at a time in registers ([`BlockDecoder`]) and dotted with
    /// every token as they come, the `R × T` accumulators held across the steps. Nothing is written
    /// to memory but the results, so the plane streams through once at the rate the decoding keeps
    /// up with. Each value is the dequantizer's, bit for bit, and each pair's lanes take their
    /// columns in ascending order: the same sums as a dequantized row's.
    #[inline(always)]
    fn run_blocks<L: Lane16, const R: usize>(self, lane: L) {
        match (self.quant, self.tokens) {
            (Quant::Q4K, 1) => self.run_decoded::<L, Q4KBlock, R, 1>(lane),
            (Quant::Q4K, _) => self.run_decoded::<L, Q4KBlock, R, 2>(lane),
            (Quant::Q5K, 1) => self.run_decoded::<L, Q5KBlock, R, 1>(lane),
            (Quant::Q5K, _) => self.run_decoded::<L, Q5KBlock, R, 2>(lane),
            (Quant::Q6K, 1) => self.run_decoded::<L, Q6KBlock, R, 1>(lane),
            (Quant::Q6K, _) => self.run_decoded::<L, Q6KBlock, R, 2>(lane),
            (Quant::Q8, 1) => self.run_decoded::<L, Q8Block, R, 1>(lane),
            (Quant::Q8, _) => self.run_decoded::<L, Q8Block, R, 2>(lane),
            (Quant::Q40, 1) => self.run_decoded::<L, Q40Block, R, 1>(lane),
            (Quant::Q40, _) => self.run_decoded::<L, Q40Block, R, 2>(lane),
            (Quant::F16, _) => {}
        }
    }

    /// [`Self::run_blocks`] for one decoder and `T` tokens (one or two).
    #[inline(always)]
    fn run_decoded<L: Lane16, D: BlockDecoder, const R: usize, const T: usize>(self, lane: L) {
        let columns = self.columns;
        if self.tokens != T || self.activations.len() < T * columns {
            return;
        }
        let x: [&[[f32; LANES]]; T] = std::array::from_fn(|j| {
            self.activations[j * columns..(j + 1) * columns]
                .as_chunks::<LANES>()
                .0
        });
        let mut done = 0;
        while done < self.rows {
            let first_row = self.first_row + done;
            if self.rows - done >= R {
                self.decoded_tile::<L, D, R, T>(lane, first_row, &x);
                done += R;
            } else {
                self.decoded_tile::<L, D, 1, T>(lane, first_row, &x);
                done += 1;
            }
        }
    }

    /// [`Self::run_decoded`]'s `R` rows from `first_row`.
    // the column index reads the rows, the tokens and the decoded blocks alike
    #[allow(clippy::needless_range_loop)]
    #[inline(always)]
    fn decoded_tile<L: Lane16, D: BlockDecoder, const R: usize, const T: usize>(
        &self,
        lane: L,
        first_row: usize,
        x: &[&[[f32; LANES]]; T],
    ) {
        let steps = self.columns / BLOCK_ELEMENTS;
        let chunks = BLOCK_ELEMENTS / LANES;
        let mut acc = [[lane.zero(); R]; T];
        for step in 0..steps {
            let mut blocks: [&[u8]; R] = [&[]; R];
            for (i, block) in blocks.iter_mut().enumerate() {
                let at = block_offset(self.quant, self.layout, first_row + i, step, self.columns);
                match self.plane.get(at..at + D::BYTES) {
                    Some(bytes) => *block = bytes,
                    None => return,
                }
            }
            let blocks: [D; R] = std::array::from_fn(|i| D::prepare(blocks[i]));
            let xs: [&[[f32; LANES]]; T] =
                std::array::from_fn(|j| &x[j][step * chunks..(step + 1) * chunks]);
            for c in 0..chunks {
                let mut xv = [lane.zero(); T];
                for j in 0..T {
                    xv[j] = lane.load(&xs[j][c]);
                }
                for i in 0..R {
                    let w = lane.decoded(&blocks[i], c);
                    for j in 0..T {
                        acc[j][i] = lane.mul_add(acc[j][i], w, xv[j]);
                    }
                }
            }
        }
        for (j, token_acc) in acc.iter().enumerate() {
            for (i, lanes) in token_acc.iter().enumerate() {
                if let Some(slot) = self.out.get(j * self.stride + first_row + i) {
                    slot.store(reduce(&lane.store(*lanes)).to_bits(), Ordering::Relaxed);
                }
            }
        }
    }
}

/// **The 256-column steps a row is cut into for [`Band::run_blocked`]**: all of a block encoding's; a half-precision row only when its width is a whole number of steps (Whisper's
/// 384-wide tiny model is not, and keeps the row-at-a-time form). Zero steps is no blocked form.
const fn block_steps(quant: Quant, columns: usize) -> usize {
    if matches!(quant, Quant::F16) && !columns.is_multiple_of(BLOCK_ELEMENTS) {
        0
    } else {
        columns / BLOCK_ELEMENTS
    }
}

/// Rows of one row block of [`Band::run_blocked`].
const BLOCKED_ROWS: usize = 16;
/// The fewest tokens a call runs through [`Band::run_blocked`].
const BLOCKED_MIN_TOKENS: usize = 12;
/// The most 256-column steps of one column block of [`Band::run_blocked`]: a row block's
/// dequantized values are then at most 576 KiB of a Zen 4 core's 1 MiB second-level cache, a whole
/// row of the 4B's 9,216-column down projection (measured: 736 G multiply-adds a second with blocks
/// of 16 steps, 818 with one block of 36).
const BLOCKED_MAX_STEPS: usize = 36;
/// The most tokens of one token block of [`Band::run_blocked`] when a row has more than one column
/// block: the pairs' carried lanes are then `BLOCKED_ROWS × 48 × 64` bytes (48 KiB).
const BLOCKED_MAX_TOKENS: usize = 48;
/// **The scratch a participant needs for [`Band::run_blocked`]** at its widest: a column block of
/// [`BLOCKED_ROWS`] rows and the carried lanes of their pairs (624 KiB).
pub(crate) const BLOCKED_SCRATCH: usize =
    BLOCKED_ROWS * BLOCKED_MAX_STEPS * BLOCK_ELEMENTS + BLOCKED_ROWS * BLOCKED_MAX_TOKENS * LANES;

/// The column block (in 256-column steps) and the token block of [`Band::run_blocked`].
#[derive(Clone, Copy, Debug)]
struct BlockedShape {
    steps: usize,
    tokens: usize,
}

/// **The blocks a call of `tokens` tokens over rows of `steps` steps runs [`Band::run_blocked`]
/// with**, given a scratch of `scratch` values, or `None` for the row-at-a-time form: a block
/// encoding, enough tokens to reuse a block, and a scratch that holds a column block of at least
/// four steps (or the whole row) and the carried lanes of a token block. A row of one column block
/// carries no lanes, so its token block is every token. The blocks never change a bit.
const fn blocked_shape(tokens: usize, steps: usize, scratch: usize) -> Option<BlockedShape> {
    if tokens < BLOCKED_MIN_TOKENS || steps == 0 {
        return None;
    }
    let step_values = BLOCKED_ROWS * BLOCK_ELEMENTS;
    if steps <= BLOCKED_MAX_STEPS && scratch >= steps * step_values {
        return Some(BlockedShape { steps, tokens });
    }
    let carried = BLOCKED_ROWS
        * LANES
        * if tokens < BLOCKED_MAX_TOKENS {
            tokens
        } else {
            BLOCKED_MAX_TOKENS
        };
    let room = scratch.saturating_sub(carried) / step_values;
    let block = if room < BLOCKED_MAX_STEPS {
        room
    } else {
        BLOCKED_MAX_STEPS
    };
    let fewest = if steps < 4 { steps } else { 4 };
    if block < fewest {
        return None;
    }
    // the blocks of a row as even as the room allows (68 steps: two of 34, not 36 and 32)
    let blocks = steps.div_ceil(block);
    Some(BlockedShape {
        steps: steps.div_ceil(blocks),
        tokens: carried / (BLOCKED_ROWS * LANES),
    })
}

/// One column block of one row block of [`Band::run_blocked`]: the block's dequantized rows, and
/// where the tiles read their activations and write their sums.
struct BlockedTile<'a> {
    /// The row block's dequantized values, row `i` at `i · span`.
    weights: &'a [f32],
    span: usize,
    activations: &'a [f32],
    columns: usize,
    /// The block's first column and its columns.
    begin: usize,
    length: usize,
    /// The row's first column block: the lanes start at zero.
    first: bool,
    /// The row's last column block: the tile reduces its lanes and writes the rows.
    last: bool,
    token_block: usize,
    out: &'a [AtomicU32],
    stride: usize,
    first_row: usize,
}

impl BlockedTile<'_> {
    /// `R` rows from local row `r` by `width` (one to six) tokens from `token` (local `t`).
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn tokens<L: Lane16, const R: usize>(
        &self,
        lane: L,
        partial: &mut [[f32; LANES]],
        r: usize,
        token: usize,
        t: usize,
        width: usize,
    ) {
        match width {
            1 => self.pairs::<L, R, 1>(lane, partial, r, token, t),
            2 => self.pairs::<L, R, 2>(lane, partial, r, token, t),
            3 => self.pairs::<L, R, 3>(lane, partial, r, token, t),
            4 => self.pairs::<L, R, 4>(lane, partial, r, token, t),
            5 => self.pairs::<L, R, 5>(lane, partial, r, token, t),
            _ => self.pairs::<L, R, 6>(lane, partial, r, token, t),
        }
    }

    /// The `R × T` pairs over the column block: lanes loaded from the carried scratch (zero at the
    /// first block), the block's columns added in ascending order, then stored back or, at the last
    /// block, reduced by the fixed tree into the rows.
    // the chunk index reads the rows and the tokens alike
    #[allow(clippy::needless_range_loop)]
    #[inline(always)]
    fn pairs<L: Lane16, const R: usize, const T: usize>(
        &self,
        lane: L,
        partial: &mut [[f32; LANES]],
        r: usize,
        token: usize,
        t: usize,
    ) {
        let chunks = self.length / LANES;
        let Some(x) = self
            .activations
            .get(token * self.columns..(token + T) * self.columns)
        else {
            return;
        };
        let x: [&[[f32; LANES]]; T] = std::array::from_fn(|j| {
            let at = j * self.columns + self.begin;
            &x[at..at + self.length].as_chunks::<LANES>().0[..chunks]
        });
        let w: [&[[f32; LANES]]; R] = std::array::from_fn(|i| {
            let at = (r + i) * self.span;
            &self.weights[at..at + self.length].as_chunks::<LANES>().0[..chunks]
        });
        let slot = |i: usize, j: usize| (r + i) * self.token_block + t + j;
        let start: [[L::V; T]; R] = if self.first {
            [[lane.zero(); T]; R]
        } else {
            std::array::from_fn(|i| std::array::from_fn(|j| lane.load(&partial[slot(i, j)])))
        };
        let acc = accumulate::<L, R, T>(lane, start, &w, &x, chunks);
        for i in 0..R {
            for j in 0..T {
                if self.last {
                    if let Some(cell) = self
                        .out
                        .get((token + j) * self.stride + self.first_row + r + i)
                    {
                        cell.store(reduce(&lane.store(acc[i][j])).to_bits(), Ordering::Relaxed);
                    }
                } else {
                    partial[slot(i, j)] = lane.store(acc[i][j]);
                }
            }
        }
    }
}

/// `acc[i][j] += w[i][c] · x[j][c]` lane by lane for `c` in `0..chunks`, in order (multiply then
/// add): the accumulators passed and answered by value, so they stay in registers across the loop.
// the chunk index reads the rows and the tokens alike
#[allow(clippy::needless_range_loop)]
#[inline(always)]
fn accumulate<L: Lane16, const R: usize, const T: usize>(
    lane: L,
    mut acc: [[L::V; T]; R],
    w: &[&[[f32; LANES]]; R],
    x: &[&[[f32; LANES]]; T],
    chunks: usize,
) -> [[L::V; T]; R] {
    for c in 0..chunks {
        let xv: [L::V; T] = std::array::from_fn(|j| lane.load(&x[j][c]));
        for i in 0..R {
            let wv = lane.load(&w[i][c]);
            for j in 0..T {
                acc[i][j] = lane.mul_add(acc[i][j], wv, xv[j]);
            }
        }
    }
    acc
}

/// **One block of a block encoding, decoded sixteen values at a time**: what a block's scales give
/// is read once ([`Self::prepare`]), then [`Self::chunk`] answers values `16c .. 16c + 16` of the
/// block — each the value the block's dequantizer writes there, by the same operations
/// (`the_chunk_decoders_are_the_dequantizers` holds every chunk to it).
pub(crate) trait BlockDecoder: Sized {
    /// Bytes of one block.
    const BYTES: usize;
    /// The block's scales (a slice that is not one block reads as zeros; the planes a product
    /// reads are checked whole before it runs).
    fn prepare(block: &[u8]) -> Self;
    /// Values `16c .. 16c + 16`.
    fn chunk(&self, c: usize) -> [f32; LANES];
    /// [`Self::chunk`] as NEON lanes: its values loaded, or a decoder's own unpacking of the same values in registers.
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn chunk_neon(&self, lane: Neon, c: usize) -> [F32x4; 4] {
        lane.load(&self.chunk(c))
    }
}

/// A `Q4_K` block: `(d · scale) · code − (dmin · minimum)`, a sub-block of 32 per scale pair.
struct Q4KBlock {
    scales: [f32; 8],
    minimums: [f32; 8],
    codes: [u8; 128],
}

impl BlockDecoder for Q4KBlock {
    const BYTES: usize = 144;
    #[inline(always)]
    fn prepare(block: &[u8]) -> Self {
        let block: &[u8; 144] = block.try_into().unwrap_or(&[0; 144]);
        let d = tenta_quant::fp16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let dmin = tenta_quant::fp16_to_f32(u16::from_le_bytes([block[2], block[3]]));
        let mut packed = [0_u8; 12];
        packed.copy_from_slice(&block[4..16]);
        let mut scales = [0.0; 8];
        let mut minimums = [0.0; 8];
        for sub in 0..8 {
            let (scale, minimum) = scale_and_minimum(&packed, sub);
            scales[sub] = d * scale;
            minimums[sub] = dmin * minimum;
        }
        let mut codes = [0_u8; 128];
        codes.copy_from_slice(&block[16..144]);
        Self {
            scales,
            minimums,
            codes,
        }
    }
    #[inline(always)]
    fn chunk(&self, c: usize) -> [f32; LANES] {
        // a group of 64 values is 32 bytes: their low nibbles, then their high nibbles
        let (group, quarter) = (c / 4, c % 4);
        let sub = 2 * group + quarter / 2;
        let start = group * 32 + (quarter % 2) * 16;
        let bytes: &[u8; LANES] = self.codes[start..start + LANES]
            .try_into()
            .unwrap_or(&[0; LANES]);
        let (scale, minimum) = (self.scales[sub], self.minimums[sub]);
        let mut out = [0.0_f32; LANES];
        if quarter >= 2 {
            for l in 0..LANES {
                out[l] = scale * f32::from(bytes[l] >> 4) - minimum;
            }
        } else {
            for l in 0..LANES {
                out[l] = scale * f32::from(bytes[l] & 0x0f) - minimum;
            }
        }
        out
    }
    /// [`Self::chunk`]'s values unpacked in registers: the same nibble of each lane's byte (it lies in `0 ..= 15`, so the
    /// signed view is the code), widened exactly to `i32` and converted exactly, then `scale · code` and `− minimum`,
    /// two roundings as the scalar's: each lane its value bit for bit.
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn chunk_neon(&self, lane: Neon, c: usize) -> [F32x4; 4] {
        let (group, quarter) = (c / 4, c % 4);
        let sub = 2 * group + quarter / 2;
        let start = group * 32 + (quarter % 2) * 16;
        let bytes: &[u8; LANES] = self.codes[start..start + LANES]
            .try_into()
            .unwrap_or(&[0; LANES]);
        let scale = lane.f32x4_splat(self.scales[sub]);
        let minimum = lane.f32x4_splat(self.minimums[sub]);
        let bytes = lane.u8x16_load(bytes);
        let codes = if quarter >= 2 {
            bytes.shift_right::<4>()
        } else {
            bytes.and(lane.u8x16_splat(0x0f))
        };
        codes
            .as_i8()
            .widen_to_i32()
            .map(|code| scale * code.to_f32() - minimum)
    }
}

/// A `Q5_K` block: [`Q4KBlock`]'s rule with a fifth bit a code from the block's 32 high-bit bytes.
struct Q5KBlock {
    scales: [f32; 8],
    minimums: [f32; 8],
    high: [u8; 32],
    codes: [u8; 128],
}

impl BlockDecoder for Q5KBlock {
    const BYTES: usize = 176;
    #[inline(always)]
    fn prepare(block: &[u8]) -> Self {
        let block: &[u8; 176] = block.try_into().unwrap_or(&[0; 176]);
        let d = tenta_quant::fp16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let dmin = tenta_quant::fp16_to_f32(u16::from_le_bytes([block[2], block[3]]));
        let mut packed = [0_u8; 12];
        packed.copy_from_slice(&block[4..16]);
        let mut scales = [0.0; 8];
        let mut minimums = [0.0; 8];
        for sub in 0..8 {
            let (scale, minimum) = scale_and_minimum(&packed, sub);
            scales[sub] = d * scale;
            minimums[sub] = dmin * minimum;
        }
        let mut high = [0_u8; 32];
        high.copy_from_slice(&block[16..48]);
        let mut codes = [0_u8; 128];
        codes.copy_from_slice(&block[48..176]);
        Self {
            scales,
            minimums,
            high,
            codes,
        }
    }
    #[inline(always)]
    fn chunk(&self, c: usize) -> [f32; LANES] {
        let (group, quarter) = (c / 4, c % 4);
        let sub = 2 * group + quarter / 2;
        let lane0 = (quarter % 2) * 16;
        let start = group * 32 + lane0;
        let bytes: &[u8; LANES] = self.codes[start..start + LANES]
            .try_into()
            .unwrap_or(&[0; LANES]);
        let high_bits: &[u8; LANES] = self.high[lane0..lane0 + LANES]
            .try_into()
            .unwrap_or(&[0; LANES]);
        let (scale, minimum) = (self.scales[sub], self.minimums[sub]);
        let mut out = [0.0_f32; LANES];
        if quarter >= 2 {
            for l in 0..LANES {
                let code = (bytes[l] >> 4) | (((high_bits[l] >> sub) & 1) << 4);
                out[l] = scale * f32::from(code) - minimum;
            }
        } else {
            for l in 0..LANES {
                let code = (bytes[l] & 0x0f) | (((high_bits[l] >> sub) & 1) << 4);
                out[l] = scale * f32::from(code) - minimum;
            }
        }
        out
    }
    /// [`Self::chunk`]'s values unpacked in registers: the same nibble of each lane's byte and the same fifth bit of its
    /// high-bit byte (the code lies in `0 ..= 31`, so the signed view is the code), widened exactly to `i32` and
    /// converted exactly, then `scale · code` and `− minimum`, two roundings as the scalar's: each lane its value bit
    /// for bit.
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn chunk_neon(&self, lane: Neon, c: usize) -> [F32x4; 4] {
        let (group, quarter) = (c / 4, c % 4);
        let sub = 2 * group + quarter / 2;
        let lane0 = (quarter % 2) * 16;
        let start = group * 32 + lane0;
        let bytes: &[u8; LANES] = self.codes[start..start + LANES]
            .try_into()
            .unwrap_or(&[0; LANES]);
        let high_bits: &[u8; LANES] = self.high[lane0..lane0 + LANES]
            .try_into()
            .unwrap_or(&[0; LANES]);
        let scale = lane.f32x4_splat(self.scales[sub]);
        let minimum = lane.f32x4_splat(self.minimums[sub]);
        let bytes = lane.u8x16_load(bytes);
        let nibble = if quarter >= 2 {
            bytes.shift_right::<4>()
        } else {
            bytes.and(lane.u8x16_splat(0x0f))
        };
        let fifth = lane
            .u8x16_load(high_bits)
            .shift_right_by(sub as u32)
            .and(lane.u8x16_splat(1))
            .shift_left::<4>();
        nibble
            .or(fifth)
            .as_i8()
            .widen_to_i32()
            .map(|code| scale * code.to_f32() - minimum)
    }
}

/// A `Q6_K` block: `(d · scale) · (code − 32)`, a signed byte scale per 16 values.
struct Q6KBlock {
    scales: [f32; 16],
    low: [u8; 128],
    high: [u8; 64],
}

impl BlockDecoder for Q6KBlock {
    const BYTES: usize = 210;
    #[inline(always)]
    fn prepare(block: &[u8]) -> Self {
        let block: &[u8; 210] = block.try_into().unwrap_or(&[0; 210]);
        let d = tenta_quant::fp16_to_f32(u16::from_le_bytes([block[208], block[209]]));
        let scales = std::array::from_fn(|index| d * f32::from(block[192 + index] as i8));
        let mut low = [0_u8; 128];
        low.copy_from_slice(&block[0..128]);
        let mut high = [0_u8; 64];
        high.copy_from_slice(&block[128..192]);
        Self { scales, low, high }
    }
    #[inline(always)]
    fn chunk(&self, c: usize) -> [f32; LANES] {
        // value `half · 128 + k · 32 + lane`: the low nibble (k < 2) or the high nibble of byte
        // `half · 64 + lane + 32 (k mod 2)`, and bits `2k, 2k + 1` of byte `half · 32 + lane`
        let (half, k, lane0) = (c / 8, (c % 8) / 2, (c % 2) * 16);
        let start = half * 64 + lane0 + 32 * (k % 2);
        let low: &[u8; LANES] = self.low[start..start + LANES]
            .try_into()
            .unwrap_or(&[0; LANES]);
        let at = half * 32 + lane0;
        let high: &[u8; LANES] = self.high[at..at + LANES].try_into().unwrap_or(&[0; LANES]);
        let scale = self.scales[half * 8 + c % 2 + 2 * k];
        let shift = 2 * k;
        let mut out = [0.0_f32; LANES];
        if k >= 2 {
            for l in 0..LANES {
                let code = i32::from((low[l] >> 4) | (((high[l] >> shift) & 3) << 4)) - 32;
                out[l] = scale * code as f32;
            }
        } else {
            for l in 0..LANES {
                let code = i32::from((low[l] & 0x0f) | (((high[l] >> shift) & 3) << 4)) - 32;
                out[l] = scale * code as f32;
            }
        }
        out
    }
    /// [`Self::chunk`]'s values unpacked in registers: the same nibble and the same two high bits of each lane's
    /// bytes, the code less 32 in `i8` (it lies in `-32 ..= 31`), widened exactly to `i32` and converted exactly, then
    /// `scale · code`, one rounding: each lane the scalar's value bit for bit.
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn chunk_neon(&self, lane: Neon, c: usize) -> [F32x4; 4] {
        let (half, k, lane0) = (c / 8, (c % 8) / 2, (c % 2) * 16);
        let start = half * 64 + lane0 + 32 * (k % 2);
        let low: &[u8; LANES] = self.low[start..start + LANES]
            .try_into()
            .unwrap_or(&[0; LANES]);
        let at = half * 32 + lane0;
        let high: &[u8; LANES] = self.high[at..at + LANES].try_into().unwrap_or(&[0; LANES]);
        let scale = lane.f32x4_splat(self.scales[half * 8 + c % 2 + 2 * k]);
        let low = lane.u8x16_load(low);
        let nibble = if k >= 2 {
            low.shift_right::<4>()
        } else {
            low.and(lane.u8x16_splat(0x0f))
        };
        let top = lane
            .u8x16_load(high)
            .shift_right_by((2 * k) as u32)
            .and(lane.u8x16_splat(3))
            .shift_left::<4>();
        let codes = nibble.or(top).as_i8().wrapping_sub(lane.i8x16_splat(32));
        codes.widen_to_i32().map(|code| scale * code.to_f32())
    }
}

/// A GGUF `Q4_0` step: eight blocks of 32, each `(nibble − 8) · d`, the low nibbles first.
struct Q40Block {
    scales: [f32; 8],
    codes: [u8; 128],
}

impl BlockDecoder for Q40Block {
    const BYTES: usize = 144;
    #[inline(always)]
    fn prepare(block: &[u8]) -> Self {
        let block: &[u8; 144] = block.try_into().unwrap_or(&[0; 144]);
        let scales = std::array::from_fn(|sub| {
            tenta_quant::fp16_to_f32(u16::from_le_bytes([block[sub * 18], block[sub * 18 + 1]]))
        });
        let mut codes = [0_u8; 128];
        for sub in 0..8 {
            codes[sub * 16..sub * 16 + 16].copy_from_slice(&block[sub * 18 + 2..sub * 18 + 18]);
        }
        Self { scales, codes }
    }
    #[inline(always)]
    fn chunk(&self, c: usize) -> [f32; LANES] {
        // chunk `c` is block `c / 2`'s low nibbles (even) or high nibbles (odd)
        let sub = c / 2;
        let codes: &[u8; LANES] = self.codes[sub * 16..sub * 16 + LANES]
            .try_into()
            .unwrap_or(&[0; LANES]);
        let scale = self.scales[sub];
        let mut out = [0.0_f32; LANES];
        for l in 0..LANES {
            let nibble = if c.is_multiple_of(2) {
                codes[l] & 0x0f
            } else {
                codes[l] >> 4
            };
            out[l] = f32::from(nibble as i8 - 8) * scale;
        }
        out
    }
}

/// The resident `Q8_0` step: each 32 codes (stored XOR `0x80`) times its half-precision scale.
struct Q8Block {
    scales: [f32; 8],
    codes: [u8; 256],
}

impl BlockDecoder for Q8Block {
    const BYTES: usize = 272;
    #[inline(always)]
    fn prepare(block: &[u8]) -> Self {
        let block: &[u8; 272] = block.try_into().unwrap_or(&[0; 272]);
        let scales = std::array::from_fn(|quarter| {
            tenta_quant::fp16_to_f32(u16::from_le_bytes([
                block[quarter * 2],
                block[quarter * 2 + 1],
            ]))
        });
        let mut codes = [0_u8; 256];
        codes.copy_from_slice(&block[16..272]);
        Self { scales, codes }
    }
    #[inline(always)]
    fn chunk(&self, c: usize) -> [f32; LANES] {
        let codes: &[u8; LANES] = self.codes[c * 16..c * 16 + LANES]
            .try_into()
            .unwrap_or(&[0; LANES]);
        let scale = self.scales[c / 2];
        let mut out = [0.0_f32; LANES];
        for l in 0..LANES {
            out[l] = f32::from((codes[l] ^ 0x80) as i8) * scale;
        }
        out
    }
}

impl SimdKernel for Band<'_> {
    type Output = ();

    /// Baseline `x86-64` (SSE2): sixteen `xmm` registers, a lane group four of them: one row by four
    /// tokens, two rows streamed.
    fn scalar(self) {
        self.run::<Portable, 1, 4, 2>(Portable);
    }

    /// Sixteen `ymm` registers, a lane group two of them: two rows by two tokens, two rows streamed.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx2(self, token: Avx2) {
        self.run::<Avx2, 2, 2, 2>(token);
    }

    /// Thirty-two `zmm` registers, a lane group one of them: four rows by six tokens, four rows
    /// streamed.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx512(self, token: Avx512) {
        self.run::<Avx512, 4, 6, 4>(token);
    }

    /// Thirty-two `q` registers, a lane group four of them: two rows by two tokens, two rows streamed.
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn neon(self, token: Neon) {
        self.run::<Neon, 2, 2, 2>(token);
    }
}

/// The participants a product is spread over when the caller holds no lease.
const PARTICIPANTS: usize = tenta_cpu_simd::pool::MAX_PARTICIPANTS;
/// The rows of one band: a multiple of the row tile, small enough to balance the participants.
const BAND_ROWS: usize = 64;

/// **The rows of one band of a product of `rows` rows on `participants`**: [`BAND_ROWS`], or fewer
/// (down to eight, a multiple of the row tile) so that every participant has about four bands to
/// take — a plane of few rows (an output projection of 1,024 rows on sixteen participants) would
/// otherwise leave the last bands' wait to all. A row's value does not depend on its band.
fn band_rows(rows: usize, participants: usize) -> usize {
    (rows / (4 * participants.max(1)) / ROW_TILE * ROW_TILE).clamp(8, BAND_ROWS)
}

/// **The rows of one band of a decode-step product over interleaved planes**: one interleave group
/// of [`INTERLEAVE_ROWS`] rows, whose blocks lie together, so a participant streams one contiguous
/// range of the plane a band rather than every other part of each group's steps (measured on the
/// 0.8B's projections: 35-55 GB/s with bands of 16 rows, 42-59 GB/s with groups). A row's value does
/// not depend on its band.
const STREAMED_BAND_ROWS: usize = INTERLEAVE_ROWS;

/// `plane (rows × columns, quant blocks, row-major) · activations (tokens × columns)` into
/// `out[token * rows + row]`, over the pool.
#[allow(clippy::too_many_arguments)]
pub(crate) fn product(
    isa: Isa,
    quant: Quant,
    plane: &[u8],
    rows: usize,
    columns: usize,
    activations: &[f32],
    tokens: usize,
    out: &[AtomicU32],
) {
    product_laid(
        isa,
        quant,
        Layout::RowMajor,
        plane,
        rows,
        columns,
        activations,
        tokens,
        out,
    );
}

/// [`product`] over a plane in `layout`: the first `rows` rows of the plane (an interleaved plane
/// stores its rows padded to whole groups; the padding is never read).
#[allow(clippy::too_many_arguments)]
pub(crate) fn product_laid(
    isa: Isa,
    quant: Quant,
    layout: Layout,
    plane: &[u8],
    rows: usize,
    columns: usize,
    activations: &[f32],
    tokens: usize,
    out: &[AtomicU32],
) {
    let mut lease = WorkerPool::global().lease(PARTICIPANTS);
    product_leased(
        &mut lease,
        isa,
        quant,
        layout,
        plane,
        rows,
        columns,
        activations,
        tokens,
        out,
    );
}

/// [`product_laid`] on a lease the caller holds: a step that runs many products takes its lease
/// once, and its participant count is the caller's (the bands and their tree are the same at any
/// count, so a row's bits are too). Each participant dequantizes into its own tile of
/// [`ROW_TILE`] rows, allocated once a call (none for a call that streams block by block).
#[allow(clippy::too_many_arguments)]
pub(crate) fn product_leased(
    lease: &mut tenta_cpu_simd::pool::Lease<'_>,
    isa: Isa,
    quant: Quant,
    layout: Layout,
    plane: &[u8],
    rows: usize,
    columns: usize,
    activations: &[f32],
    tokens: usize,
    out: &[AtomicU32],
) {
    let band = band_rows(rows, lease.participants());
    let bands = rows.div_ceil(band);
    let participants = lease.participants().min(bands).max(1);
    // the scratch the product's form needs: none to stream; for half precision (whose prompt products run the blocked form) the blocked form's column block; otherwise a row tile
    // (a block encoding's callers that want the blocked form take `products_leased_in`'s kept tiles)
    let tile = if matches!(quant, Quant::F16) {
        band_scratch(quant, columns, tokens)
    } else if streams(quant, tokens) {
        0
    } else {
        ROW_TILE * columns
    };
    let mut tiles = vec![0.0_f32; participants * tile];
    let mut scratch: Vec<&mut [f32]> = if tile == 0 {
        (0..participants).map(|_| <&mut [f32]>::default()).collect()
    } else {
        tiles.chunks_mut(tile).collect()
    };
    let _ = lease.run_with_scratch(bands, &mut scratch, &|task_band, tile: &mut &mut [f32]| {
        let first_row = task_band * band;
        isa.dispatch(Band {
            quant,
            layout,
            plane,
            columns,
            first_row,
            rows: band.min(rows - first_row),
            activations,
            tokens,
            out,
            stride: rows,
            scratch: tile,
        });
    });
}

/// One product of [`products_leased`]: a plane in its layout, the activations it multiplies and
/// the cells its rows go to (`out[token * rows + row]`).
pub(crate) struct ProductCall<'a> {
    pub quant: Quant,
    pub layout: Layout,
    pub plane: &'a [u8],
    pub rows: usize,
    pub columns: usize,
    pub activations: &'a [f32],
    pub out: &'a [AtomicU32],
}

/// **Several products of `tokens` tokens in one parallel step**: the bands of every call are one
/// task list, so the participants wait for each other once rather than once a product, and the
/// last bands of one product overlap the first of the next. Each band is the band
/// [`product_leased`] runs, so every row is the same bits.
pub(crate) fn products_leased(
    lease: &mut tenta_cpu_simd::pool::Lease<'_>,
    isa: Isa,
    tokens: usize,
    calls: &[ProductCall<'_>],
) {
    products_leased_in(lease, isa, tokens, calls, &mut Vec::new());
}

/// [`products_leased`] with the participants' tiles in `tiles`, which a caller keeps across the
/// products of a step: grown (zeroed, fallibly) to what the call needs, never shrunk; a tile that
/// cannot be grown leaves the products to the row-at-a-time form's own tiles.
pub(crate) fn products_leased_in(
    lease: &mut tenta_cpu_simd::pool::Lease<'_>,
    isa: Isa,
    tokens: usize,
    calls: &[ProductCall<'_>],
    tiles: &mut Vec<f32>,
) {
    let mut firsts = [0_usize; 8];
    let mut total = 0;
    let all_rows: usize = calls.iter().map(|call| call.rows).sum();
    let grouped = calls
        .iter()
        .all(|call| streams(call.quant, tokens) && call.layout == Layout::Interleaved);
    let band = if grouped {
        STREAMED_BAND_ROWS
    } else {
        band_rows(all_rows, lease.participants())
    };
    for (first, call) in firsts.iter_mut().zip(calls) {
        *first = total;
        total += call.rows.div_ceil(band);
    }
    if calls.len() > firsts.len() || total == 0 {
        return;
    }
    let participants = lease.participants().min(total).max(1);
    let mut tile = calls
        .iter()
        .map(|call| band_scratch(call.quant, call.columns, tokens))
        .max()
        .unwrap_or(0);
    let needed = participants * tile;
    if tiles.len() < needed
        && (tiles.try_reserve_exact(needed - tiles.len()).is_err() || {
            tiles.resize(needed, 0.0);
            false
        })
    {
        // the row form's tiles, as small as the plain product's
        tile = calls
            .iter()
            .filter(|call| !streams(call.quant, tokens))
            .map(|call| ROW_TILE * call.columns)
            .max()
            .unwrap_or(0);
        tiles.clear();
        tiles.resize(participants * tile, 0.0);
    }
    let mut scratch: Vec<&mut [f32]> = if tile == 0 {
        (0..participants).map(|_| <&mut [f32]>::default()).collect()
    } else {
        tiles.chunks_mut(tile).take(participants).collect()
    };
    let _ = lease.run_with_scratch(total, &mut scratch, &|task, tile: &mut &mut [f32]| {
        let index = firsts[..calls.len()]
            .iter()
            .rposition(|first| *first <= task)
            .unwrap_or(0);
        let call = &calls[index];
        let first_row = (task - firsts[index]) * band;
        isa.dispatch(Band {
            quant: call.quant,
            layout: call.layout,
            plane: call.plane,
            columns: call.columns,
            first_row,
            rows: band.min(call.rows - first_row),
            activations: call.activations,
            tokens,
            out: call.out,
            stride: call.rows,
            scratch: tile,
        });
    });
}

/// **The scratch values one participant of a product holds** for a band of a `quant` plane of
/// `columns` columns over `tokens` tokens: none where the call streams block by block, the blocked
/// form's column block and carried lanes where it runs blocked, a tile of [`ROW_TILE`] rows
/// otherwise.
pub(crate) const fn band_scratch(quant: Quant, columns: usize, tokens: usize) -> usize {
    if streams(quant, tokens) {
        return 0;
    }
    let steps = block_steps(quant, columns);
    match blocked_shape(tokens, steps, BLOCKED_SCRATCH) {
        Some(shape) if shape.steps >= steps => BLOCKED_ROWS * shape.steps * BLOCK_ELEMENTS,
        Some(shape) => {
            BLOCKED_ROWS * shape.steps * BLOCK_ELEMENTS + BLOCKED_ROWS * shape.tokens * LANES
        }
        None => ROW_TILE * columns,
    }
}

/// **The most scratch values one participant of a product of at most `columns` columns holds**,
/// whatever the encoding and the tokens ([`band_scratch`]'s largest): what a caller reserves
/// beside its working buffers.
pub(crate) const fn products_scratch(columns: usize) -> usize {
    let rows = ROW_TILE * columns;
    if rows > BLOCKED_SCRATCH {
        rows
    } else {
        BLOCKED_SCRATCH
    }
}

/// A buffer the participants of a product write disjoint cells of.
pub(crate) fn shared(len: usize) -> Vec<AtomicU32> {
    (0..len).map(|_| AtomicU32::new(0)).collect()
}

/// A shared buffer read out as `f32`.
pub(crate) fn read_out(from: &[AtomicU32], into: &mut [f32]) {
    for (to, from) in into.iter_mut().zip(from) {
        *to = f32::from_bits(from.load(Ordering::Relaxed));
    }
}

/// `x · inverse_rms · weight`, with `inverse_rms = 1 / sqrt(mean(x²) + epsilon)`, the reference's
/// operations in the reference's order (a sequential sum of squares).
pub(crate) fn rms_norm(input: &[f32], weight: &[f32], epsilon: f32, out: &mut [f32]) {
    let squared = input.iter().fold(0.0_f32, |sum, value| sum + value * value);
    let inverse = (squared / input.len() as f32 + epsilon).sqrt().recip();
    for ((out, value), scale) in out.iter_mut().zip(input).zip(weight) {
        *out = value * inverse * scale;
    }
}

/// `gate / (1 + exp(-gate)) · up`.
pub(crate) fn gated_silu(gate: &[f32], up: &[f32], out: &mut [f32]) {
    for ((out, gate), up) in out.iter_mut().zip(gate).zip(up) {
        *out = (gate / (1.0 + (-gate).exp())) * up;
    }
}

/// The angles' frequencies of a head of `dimension` elements: `base^(-2i / dimension)`.
pub(crate) fn rotary_frequencies(dimension: usize, base: f32) -> Vec<f32> {
    (0..dimension / 2)
        .map(|pair| base.powf(-((2 * pair) as f32) / dimension as f32))
        .collect()
}

/// The cosine and sine of every pair at `position`.
pub(crate) fn rotary_angles(
    frequencies: &[f32],
    position: u32,
    cosines: &mut [f32],
    sines: &mut [f32],
) {
    for ((frequency, cosine), sine) in frequencies.iter().zip(cosines).zip(sines) {
        let (sin, cos) = (position as f32 * frequency).sin_cos();
        *cosine = cos;
        *sine = sin;
    }
}

/// Adjacent-pair rotary over every head of `row` (heads of `2 · cosines.len()` elements).
pub(crate) fn rotate(row: &mut [f32], cosines: &[f32], sines: &[f32]) {
    let head = cosines.len() * 2;
    for head_row in row.chunks_exact_mut(head) {
        for (pair, (cosine, sine)) in head_row
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .zip(cosines.iter().zip(sines))
        {
            let (a, b) = (pair[0], pair[1]);
            pair[0] = a * cosine - b * sine;
            pair[1] = a * sine + b * cosine;
        }
    }
}

/// An `f32` as IEEE half-precision bits, rounded to nearest even.
pub(crate) fn f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32;
    let mantissa = bits & 0x007f_ffff;
    if exponent == 0xff {
        return sign | 0x7c00 | if mantissa != 0 { 0x0200 } else { 0 };
    }
    let unbiased = exponent - 127;
    if unbiased > 15 {
        return sign | 0x7c00;
    }
    if unbiased >= -14 {
        let mut half = ((unbiased + 15) as u32) << 10 | (mantissa >> 13);
        let remainder = mantissa & 0x1fff;
        if remainder > 0x1000 || (remainder == 0x1000 && half & 1 == 1) {
            half += 1;
        }
        return sign | half as u16;
    }
    if unbiased < -25 {
        return sign;
    }
    // a subnormal half: the significand with its implicit bit, shifted into place
    let significand = mantissa | 0x0080_0000;
    let shift = (-unbiased - 14 + 13) as u32;
    let mut half = significand >> shift;
    let remainder = significand & ((1 << shift) - 1);
    let halfway = 1 << (shift - 1);
    if remainder > halfway || (remainder == halfway && half & 1 == 1) {
        half += 1;
    }
    sign | half as u16
}

/// Half-precision bits as `f32`, exactly.
#[inline(always)]
pub(crate) fn f16_value(bits: u16) -> f32 {
    tenta_quant::fp16_to_f32(bits)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encoder_weights::KQuant;

    fn bytes(seed: &mut u64, count: usize) -> Vec<u8> {
        (0..count)
            .map(|_| {
                *seed ^= *seed << 13;
                *seed ^= *seed >> 7;
                *seed ^= *seed << 17;
                (*seed >> 24) as u8
            })
            .collect()
    }

    /// **The dequantizers are the registry's values, bit for bit**, the same sweep the CPU
    /// encoder's decoders are held to.
    ///
    /// **Mutation caught:** a scale index, a code offset or a product order changed in either.
    #[test]
    fn the_dequantizers_are_the_registry_values() {
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let halves = [
            0x3c00_u16, 0x2e66, 0x3555, 0x4200, 0x1400, 0x5640, 0x0400, 0x3a00,
        ];
        for _ in 0..300 {
            let mut block = bytes(&mut seed, 144);
            block[0..2].copy_from_slice(&halves[(seed % 8) as usize].to_le_bytes());
            block[2..4].copy_from_slice(&halves[((seed >> 8) % 8) as usize].to_le_bytes());
            let mut ours = [0.0_f32; 256];
            dequantize_q4k(block.as_slice().try_into().unwrap(), &mut ours);
            let mut theirs = [0.0_f32; 256];
            KQuant::Q4.decode(&block, &mut theirs).unwrap();
            assert!(
                ours.iter()
                    .zip(&theirs)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
            let mut block = bytes(&mut seed, 210);
            block[208..210].copy_from_slice(&halves[(seed % 8) as usize].to_le_bytes());
            let mut ours = [0.0_f32; 256];
            dequantize_q6k(block.as_slice().try_into().unwrap(), &mut ours);
            KQuant::Q6.decode(&block, &mut theirs).unwrap();
            assert!(
                ours.iter()
                    .zip(&theirs)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
    }

    /// The registry's values of one block of a GGUF storage (`alias`), as `f32` bits.
    fn registry_values(alias: &str, block: &[u8], elements: usize) -> Vec<u32> {
        use tenta_quant::{
            BlockDecodeBudget, BlockDecodeLimits, BlockInput, NumericRegistry,
            RegisteredSemanticRef, ScalarByteOrder, decode_block, standard_alias,
        };
        let registry = NumericRegistry::with_standard_formats().expect("registry");
        let storage = RegisteredSemanticRef::of(
            registry
                .resolve(&standard_alias(&registry, alias).expect("alias"))
                .expect("storage"),
        )
        .expect("reference");
        let mut bits = vec![0_u32; elements];
        let mut budget = BlockDecodeBudget::new(BlockDecodeLimits {
            blocks: 1,
            input_bytes: block.len() as u64,
            output_elements: elements as u64,
        });
        decode_block(
            &registry,
            &storage,
            BlockInput {
                bytes: block,
                offset: 0,
                order: ScalarByteOrder::Little,
            },
            &mut bits,
            &mut budget,
        )
        .expect("registry decode")
        .bits()
        .to_vec()
    }

    const HALVES: [u16; 8] = [
        0x3c00, 0x2e66, 0x3555, 0x4200, 0x1400, 0x5640, 0x0400, 0x3a00,
    ];

    /// A random `Q5_K` block with finite half-precision scales.
    fn q5k_block(seed: &mut u64) -> Vec<u8> {
        let mut block = bytes(seed, 176);
        block[0..2].copy_from_slice(&HALVES[(*seed % 8) as usize].to_le_bytes());
        block[2..4].copy_from_slice(&HALVES[((*seed >> 8) % 8) as usize].to_le_bytes());
        block
    }

    /// A row of `steps × 8` random GGUF `Q8_0` blocks (34 bytes: a half-precision scale, 32 codes).
    fn q8_0_row(seed: &mut u64, steps: usize) -> Vec<u8> {
        let mut row = bytes(seed, steps * 8 * 34);
        for block in row.as_chunks_mut::<34>().0 {
            block[0..2].copy_from_slice(&HALVES[(*seed % 8) as usize].to_le_bytes());
            *seed = seed.rotate_left(7) ^ 0x51;
        }
        row
    }

    /// The resident record of a `rows × columns` matrix of GGUF `source` blocks laid out as the
    /// interleaved `destination` (ADR-0016's mixed recipe: rows padded to a whole number of groups).
    fn interleaved_source(
        source: u32,
        destination: u32,
        block_bytes: usize,
        rows: usize,
        columns: usize,
        source_row_bytes: usize,
    ) -> tenta_execution_artifact::ResidentMetadataSource {
        use tenta_core_types::{ContentHash, SchemaId};
        let hash = ContentHash::new(SchemaId::new("cpu-interleave", 1).expect("schema"), [0; 32]);
        let stored = rows.div_ceil(INTERLEAVE_ROWS) * INTERLEAVE_ROWS;
        tenta_execution_artifact::ResidentMetadataSource {
            name: "literal.weight".to_owned(),
            source_artifact_hash: hash.clone(),
            source_byte_offset: 0,
            source_byte_length: (rows * source_row_bytes) as u64,
            source_dimensions: vec![columns as u64, rows as u64],
            source_encoding: source,
            source_content_hash: hash,
            destination_span: 0,
            destination_offset: 0,
            destination_length: (stored * columns / BLOCK_ELEMENTS * block_bytes) as u64,
            destination_rows: stored as u32,
            destination_columns: columns as u32,
            destination_groups: rows.div_ceil(INTERLEAVE_ROWS) as u32,
            destination_encoding: destination,
            destination_group_shift: 5,
            destination_row_padding: (stored - rows) as u32,
            destination_block_bytes: block_bytes as u32,
            destination_alignment: 256,
        }
    }

    /// The producer's own transcoding of `bytes` (row-major source blocks) into `record`'s layout.
    fn resident(
        record: &tenta_execution_artifact::ResidentMetadataSource,
        bytes: &[u8],
    ) -> Vec<u8> {
        let mut plane = vec![0_u8; record.destination_length as usize];
        tenta_execution_artifact::write_resident_tensor(record, bytes, &mut plane)
            .expect("the producer's layout");
        plane
    }

    /// **The `Q5_K` and resident `Q8_0` dequantizers are the registry's values, bit for bit**: a
    /// `Q5_K` block against the registry's `gguf-q5-k`, and the producer's resident `Q8_0` steps
    /// (`write_resident_tensor` over random GGUF `Q8_0` rows, read back through the interleaved
    /// address) against the registry's `gguf-q8-0` of each source block.
    ///
    /// **Mutation caught:** a high-bit position, a scale index, the code bias or a product order
    /// changed in either; a step or row read from the wrong interleaved address.
    #[test]
    fn the_q5k_and_q8_dequantizers_are_the_registry_values() {
        let mut seed = 0x2545_f491_4f6c_dd1d_u64;
        for _ in 0..300 {
            let block = q5k_block(&mut seed);
            let mut ours = [0.0_f32; 256];
            dequantize_q5k(block.as_slice().try_into().unwrap(), &mut ours);
            let theirs = registry_values("gguf-q5-k", &block, 256);
            for (index, (mine, expected)) in ours.iter().zip(&theirs).enumerate() {
                assert_eq!(mine.to_bits(), *expected, "Q5_K element {index}");
            }
        }
        let (rows, columns) = (40_usize, 512_usize);
        let source_row = columns / 32 * 34;
        let gguf: Vec<u8> = (0..rows)
            .flat_map(|_| q8_0_row(&mut seed, columns / 256))
            .collect();
        let record = interleaved_source(9, 6, 272, rows, columns, source_row);
        let plane = resident(&record, &gguf);
        let mut ours = vec![0.0_f32; columns];
        for row in 0..rows {
            dequantize_plane_row(
                Quant::Q8,
                Layout::Interleaved,
                &plane,
                row,
                columns,
                &mut ours,
            );
            for (block, values) in gguf[row * source_row..(row + 1) * source_row]
                .as_chunks::<34>()
                .0
                .iter()
                .zip(ours.as_chunks::<32>().0)
            {
                let theirs = registry_values("gguf-q8-0", block, 32);
                for (mine, expected) in values.iter().zip(&theirs) {
                    assert_eq!(mine.to_bits(), *expected, "Q8_0 row {row}");
                }
            }
        }
    }

    /// The fixed reduction tree of the module's contract, written out independently: sixteen lanes
    /// by column modulo sixteen, ascending, multiply then add, then summed pairwise.
    fn tree_dot(weights: &[f32], activations: &[f32]) -> f32 {
        let mut lanes = [0.0_f32; LANES];
        for (column, (w, x)) in weights.iter().zip(activations).enumerate() {
            let product = w * x;
            lanes[column % LANES] += product;
        }
        let mut width = LANES / 2;
        while width > 0 {
            for lane in 0..width {
                lanes[lane] += lanes[lane + width];
            }
            width /= 2;
        }
        lanes[0]
    }

    /// **An interleaved plane answers the bits of the same blocks row-major**, for every block
    /// encoding the hybrid profile keeps (`Q4_K`, `Q5_K`, `Q6_K` from the producer's own transcoding,
    /// over a row count that is not a whole group), and **every row of every product is the fixed
    /// tree over the dequantized values**, whatever the tokens, the banding or the layout — the
    /// resident `Q8_0` step included, which has no row-major form.
    ///
    /// **Mutation caught:** an interleaved address off by a row, a step or a group; padding rows
    /// read as weights; a reduction order that depends on the layout or the token tile.
    #[test]
    fn interleaved_planes_answer_the_row_major_bits_and_the_fixed_tree() {
        let (rows, columns, tokens) = (37_usize, 512_usize, 7_usize);
        let mut seed = 0x0bad_5eed_1234_5678_u64;
        let activations: Vec<f32> = (0..tokens * columns)
            .map(|i| ((i * 2_654_435_761) % 1000) as f32 / 500.0 - 1.0)
            .collect();
        let isa = Isa::detect();
        for (quant, source, destination) in [
            (Quant::Q4K, 3_u32, 7_u32),
            (
                Quant::Q5K,
                tenta_core_types::encoding_code::Q5_K_SOURCE,
                tenta_core_types::encoding_code::Q5_K_RESIDENT,
            ),
            (Quant::Q6K, 4, 8),
            (Quant::Q8, 9, 6),
        ] {
            let (gguf, source_row) = if quant == Quant::Q8 {
                let row = columns / 32 * 34;
                let all: Vec<u8> = (0..rows)
                    .flat_map(|_| q8_0_row(&mut seed, columns / 256))
                    .collect();
                (all, row)
            } else {
                let block = quant.block_bytes();
                let mut all = bytes(&mut seed, rows * quant.row_bytes(columns));
                for chunk in all.chunks_exact_mut(block) {
                    let (first, second) = if quant == Quant::Q6K {
                        (208, 208)
                    } else {
                        (0, 2)
                    };
                    chunk[first..first + 2].copy_from_slice(&0x2c00_u16.to_le_bytes());
                    if second != first {
                        chunk[second..second + 2].copy_from_slice(&0x2800_u16.to_le_bytes());
                    }
                }
                (all, quant.row_bytes(columns))
            };
            let record = interleaved_source(
                source,
                destination,
                quant.block_bytes(),
                rows,
                columns,
                source_row,
            );
            let plane = resident(&record, &gguf);
            let interleaved = shared(tokens * rows);
            product_laid(
                isa,
                quant,
                Layout::Interleaved,
                &plane,
                rows,
                columns,
                &activations,
                tokens,
                &interleaved,
            );
            if quant != Quant::Q8 {
                let row_major = shared(tokens * rows);
                product(
                    isa,
                    quant,
                    &gguf,
                    rows,
                    columns,
                    &activations,
                    tokens,
                    &row_major,
                );
                for index in 0..tokens * rows {
                    assert_eq!(
                        interleaved[index].load(Ordering::Relaxed),
                        row_major[index].load(Ordering::Relaxed),
                        "{quant:?} cell {index}"
                    );
                }
            }
            let mut weights = vec![0.0_f32; columns];
            for row in 0..rows {
                dequantize_plane_row(
                    quant,
                    Layout::Interleaved,
                    &plane,
                    row,
                    columns,
                    &mut weights,
                );
                for token in 0..tokens {
                    let expected = tree_dot(
                        &weights,
                        &activations[token * columns..(token + 1) * columns],
                    );
                    assert_eq!(
                        interleaved[token * rows + row].load(Ordering::Relaxed),
                        expected.to_bits(),
                        "{quant:?} token {token} row {row}"
                    );
                }
            }
            // one token alone answers its row of the batch
            let alone = shared(rows);
            product_laid(
                isa,
                quant,
                Layout::Interleaved,
                &plane,
                rows,
                columns,
                &activations[3 * columns..4 * columns],
                1,
                &alone,
            );
            for row in 0..rows {
                assert_eq!(
                    alone[row].load(Ordering::Relaxed),
                    interleaved[3 * rows + row].load(Ordering::Relaxed)
                );
            }
        }
    }

    /// **A decode row has the same bits in a call of one, two, three or seven tokens, in every block encoding** (TF-P02-104, 2026-11-06): the one-token call streams the plane block by
    /// block, the others run the row-at-a-time form, and a call of two tokens used to stream too (a different, slower kernel on the Q6_K planes of a hybrid's down projection and head).
    /// The product's kernel is chosen by the call's token count only because every row is the same bits in each.
    ///
    /// **Mutation caught:** a streamed form whose lanes or tree differ from the row form's in one encoding (Q5_K, Q6_K or the resident Q8), or a two-token call that reads another
    /// token's activations.
    #[test]
    fn a_decode_row_is_the_same_bits_in_a_call_of_one_two_three_or_seven_tokens() {
        let (rows, columns, tokens) = (21_usize, 768_usize, 7_usize);
        let mut seed = 0x5eed_1234_9abc_def1_u64;
        for quant in [Quant::Q4K, Quant::Q5K, Quant::Q6K, Quant::Q8, Quant::Q40] {
            let mut plane = bytes(&mut seed, rows * quant.row_bytes(columns));
            for block in plane.chunks_exact_mut(quant.block_bytes()) {
                match quant {
                    Quant::Q40 => {
                        for sub in 0..8 {
                            block[sub * 18..sub * 18 + 2]
                                .copy_from_slice(&0x2c00_u16.to_le_bytes());
                        }
                    }
                    Quant::Q8 => {
                        for quarter in 0..8 {
                            block[quarter * 2..quarter * 2 + 2]
                                .copy_from_slice(&0x2c00_u16.to_le_bytes());
                        }
                    }
                    Quant::Q6K => block[208..210].copy_from_slice(&0x2c00_u16.to_le_bytes()),
                    _ => {
                        block[0..2].copy_from_slice(&0x2c00_u16.to_le_bytes());
                        block[2..4].copy_from_slice(&0x2800_u16.to_le_bytes());
                    }
                }
            }
            let activations: Vec<f32> = (0..tokens * columns)
                .map(|i| ((i * 2_654_435_761) % 1000) as f32 / 500.0 - 1.0)
                .collect();
            let call = |first: usize, count: usize| {
                let out = shared(count * rows);
                product(
                    Isa::detect(),
                    quant,
                    &plane,
                    rows,
                    columns,
                    &activations[first * columns..(first + count) * columns],
                    count,
                    &out,
                );
                out.iter()
                    .map(|cell| cell.load(Ordering::Relaxed))
                    .collect::<Vec<u32>>()
            };
            let whole = call(0, tokens);
            for token in 0..tokens {
                assert_eq!(
                    call(token, 1),
                    whole[token * rows..(token + 1) * rows],
                    "{quant:?} token {token} alone"
                );
            }
            for (first, count) in [(0_usize, 2_usize), (2, 2), (5, 2), (0, 3), (4, 3)] {
                assert_eq!(
                    call(first, count),
                    whole[first * rows..(first + count) * rows],
                    "{quant:?} {count} tokens from {first}"
                );
            }
        }
    }

    /// **A token's row is the same bits whatever else the call carries and however the rows are
    /// banded**: one token alone, the token among seven others, and the plane in odd bands.
    ///
    /// **Mutation caught:** an accumulation order that depends on the token tile or on the row tile,
    /// a band that skips or repeats a row.
    #[test]
    fn a_row_of_the_product_does_not_depend_on_what_else_is_in_the_call() {
        let (rows, columns, tokens) = (37_usize, 512_usize, 7_usize);
        let mut seed = 0x1234_5678_9abc_def1_u64;
        let mut plane = bytes(&mut seed, rows * Quant::Q4K.row_bytes(columns));
        for block in plane.as_chunks_mut::<144>().0 {
            block[0..2].copy_from_slice(&0x2c00_u16.to_le_bytes());
            block[2..4].copy_from_slice(&0x2800_u16.to_le_bytes());
        }
        let activations: Vec<f32> = (0..tokens * columns)
            .map(|i| ((i * 2_654_435_761) % 1000) as f32 / 500.0 - 1.0)
            .collect();
        let whole = shared(tokens * rows);
        product(
            Isa::detect(),
            Quant::Q4K,
            &plane,
            rows,
            columns,
            &activations,
            tokens,
            &whole,
        );
        for token in 0..tokens {
            let alone = shared(rows);
            product(
                Isa::detect(),
                Quant::Q4K,
                &plane,
                rows,
                columns,
                &activations[token * columns..(token + 1) * columns],
                1,
                &alone,
            );
            for row in 0..rows {
                assert_eq!(
                    alone[row].load(Ordering::Relaxed),
                    whole[token * rows + row].load(Ordering::Relaxed),
                    "token {token} row {row}"
                );
            }
        }
        // two tokens a call (the streamed form's other width, the row-at-a-time form's narrowest), each pair the whole call's rows
        for first in [0_usize, 3, 5] {
            let pair = shared(2 * rows);
            product(
                Isa::detect(),
                Quant::Q4K,
                &plane,
                rows,
                columns,
                &activations[first * columns..(first + 2) * columns],
                2,
                &pair,
            );
            for index in 0..2 * rows {
                assert_eq!(
                    pair[index].load(Ordering::Relaxed),
                    whole[first * rows + index].load(Ordering::Relaxed),
                    "pair from {first}, cell {index}"
                );
            }
        }
        // and the scalar level agrees with whatever level detection picked
        let scalar = shared(tokens * rows);
        let isa = Isa::detect();
        let lowest = isa
            .restricted_to(tenta_cpu_simd::SimdLevel::Scalar)
            .unwrap_or(isa);
        product(
            lowest,
            Quant::Q4K,
            &plane,
            rows,
            columns,
            &activations,
            tokens,
            &scalar,
        );
        for index in 0..tokens * rows {
            assert_eq!(
                scalar[index].load(Ordering::Relaxed),
                whole[index].load(Ordering::Relaxed)
            );
        }
    }

    /// **A prompt's blocked product is the fixed tree over the dequantized values**, row for row and
    /// token for token, at every ISA level the machine has: tokens that are not a whole token block
    /// or tile, rows that are not a whole row block, several steps, every block encoding, and the
    /// same tokens through the row-at-a-time form (a scratch too small for a block).
    ///
    /// **Mutation caught:** carried lanes not zeroed at the first step or not stored between steps,
    /// a step's columns out of order, a tile writing another pair's lanes, a tail token or row
    /// dropped.
    #[test]
    fn a_blocked_prompt_product_is_the_fixed_tree() {
        // three steps: one column block; eighteen: two blocks, the lanes carried between them
        for (columns, quants) in [
            (
                768_usize,
                &[Quant::Q4K, Quant::Q5K, Quant::Q6K, Quant::Q8, Quant::Q40][..],
            ),
            (
                18 * BLOCK_ELEMENTS,
                &[Quant::Q5K, Quant::Q8, Quant::Q40][..],
            ),
        ] {
            blocked_cases(columns, quants);
        }
    }

    fn blocked_cases(columns: usize, quants: &[Quant]) {
        let (rows, tokens) = (53_usize, 61_usize);
        let mut seed = 0x5eed_0bad_cafe_f00d_u64;
        let activations: Vec<f32> = (0..tokens * columns)
            .map(|i| ((i * 2_654_435_761) % 1000) as f32 / 500.0 - 1.0)
            .collect();
        let detected = Isa::detect();
        let levels = [
            tenta_cpu_simd::SimdLevel::Scalar,
            tenta_cpu_simd::SimdLevel::Avx2,
            tenta_cpu_simd::SimdLevel::Avx512,
            tenta_cpu_simd::SimdLevel::Neon,
        ];
        for &quant in quants {
            let mut plane = bytes(&mut seed, rows * quant.row_bytes(columns));
            for block in plane.chunks_exact_mut(quant.block_bytes()) {
                match quant {
                    Quant::Q6K => block[208..210].copy_from_slice(&0x2c00_u16.to_le_bytes()),
                    Quant::Q8 => {
                        for quarter in 0..8 {
                            block[quarter * 2..quarter * 2 + 2]
                                .copy_from_slice(&HALVES[quarter].to_le_bytes());
                        }
                    }
                    Quant::Q40 => {
                        for sub in 0..8 {
                            block[sub * 18..sub * 18 + 2]
                                .copy_from_slice(&HALVES[sub].to_le_bytes());
                        }
                    }
                    _ => {
                        block[0..2].copy_from_slice(&0x2c00_u16.to_le_bytes());
                        block[2..4].copy_from_slice(&0x2800_u16.to_le_bytes());
                    }
                }
            }
            let mut expected = vec![0_u32; tokens * rows];
            let mut weights = vec![0.0_f32; columns];
            for row in 0..rows {
                dequantize_plane_row(quant, Layout::RowMajor, &plane, row, columns, &mut weights);
                for token in 0..tokens {
                    expected[token * rows + row] = tree_dot(
                        &weights,
                        &activations[token * columns..(token + 1) * columns],
                    )
                    .to_bits();
                }
            }
            let call = |isa: Isa, count: usize, out: &[AtomicU32]| {
                let mut lease = WorkerPool::global().lease(4);
                products_leased(
                    &mut lease,
                    isa,
                    count,
                    &[ProductCall {
                        quant,
                        layout: Layout::RowMajor,
                        plane: &plane,
                        rows,
                        columns,
                        activations: &activations[..count * columns],
                        out,
                    }],
                );
            };
            for level in levels {
                let Some(isa) = detected.restricted_to(level) else {
                    continue;
                };
                for count in [tokens, 12, 47] {
                    let out = shared(count * rows);
                    call(isa, count, &out);
                    for (index, cell) in out.iter().enumerate() {
                        assert_eq!(
                            cell.load(Ordering::Relaxed),
                            expected[index],
                            "{quant:?} {level:?} {count} tokens, cell {index}"
                        );
                    }
                }
            }
            // the row-at-a-time form (the plain product's narrow scratch) agrees
            let narrow = shared(tokens * rows);
            product(
                detected,
                quant,
                &plane,
                rows,
                columns,
                &activations,
                tokens,
                &narrow,
            );
            for (index, cell) in narrow.iter().enumerate() {
                assert_eq!(
                    cell.load(Ordering::Relaxed),
                    expected[index],
                    "{quant:?} narrow"
                );
            }
        }
    }

    /// **A half-precision prompt product is the fixed tree over the converted values**, bit for bit, on the blocked form (widths of a whole number of 256-column steps: 512, 768 and 18 steps with the
    /// lanes carried between two column blocks) and on the row-at-a-time form (384, not a whole number of steps), for token counts on both sides of the blocked form's threshold and rows that are
    /// not a whole row block, at every level the machine has.
    ///
    /// **Mutation caught:** a column block read from the wrong half-precision offset, a tail of a width that is not a whole number of steps dropped, carried lanes not stored between column blocks.
    #[test]
    fn a_half_precision_prompt_product_is_the_fixed_tree() {
        let rows = 37_usize;
        let mut seed = 0x1357_9bdf_2468_ace0_u64;
        let detected = Isa::detect();
        for columns in [384_usize, 512, 768, 18 * BLOCK_ELEMENTS] {
            let halves: Vec<u16> = (0..rows * columns)
                .map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    f16_bits(((seed >> 40) as f32 / (1_u64 << 24) as f32) * 2.0 - 1.0)
                })
                .collect();
            let plane: Vec<u8> = halves.iter().flat_map(|h| h.to_le_bytes()).collect();
            let tokens = 53_usize;
            let activations: Vec<f32> = (0..tokens * columns)
                .map(|i| ((i * 2_654_435_761) % 1000) as f32 / 500.0 - 1.0)
                .collect();
            for count in [1_usize, 11, 12, 13, tokens] {
                let mut expected = vec![0_u32; count * rows];
                for row in 0..rows {
                    let weights: Vec<f32> = halves[row * columns..(row + 1) * columns]
                        .iter()
                        .map(|h| f16_value(*h))
                        .collect();
                    for token in 0..count {
                        expected[token * rows + row] = tree_dot(
                            &weights,
                            &activations[token * columns..(token + 1) * columns],
                        )
                        .to_bits();
                    }
                }
                for level in [
                    tenta_cpu_simd::SimdLevel::Scalar,
                    tenta_cpu_simd::SimdLevel::Avx2,
                    tenta_cpu_simd::SimdLevel::Avx512,
                    tenta_cpu_simd::SimdLevel::Neon,
                ] {
                    let Some(isa) = detected.restricted_to(level) else {
                        continue;
                    };
                    // the bits do not depend on the participants (the bands, not the lease, decide every row's order): 1 to 8 from one domain, more from every domain
                    for participants in [1_usize, 2, 3, 5, 8, 12, 16] {
                        let out = shared(count * rows);
                        let mut lease = if participants <= tenta_cpu_simd::pool::MAX_PARTICIPANTS {
                            WorkerPool::global().lease(participants)
                        } else {
                            WorkerPool::global().lease_spanning(participants)
                        };
                        product_leased(
                            &mut lease,
                            isa,
                            Quant::F16,
                            Layout::RowMajor,
                            &plane,
                            rows,
                            columns,
                            &activations[..count * columns],
                            count,
                            &out,
                        );
                        drop(lease);
                        for (index, cell) in out.iter().enumerate() {
                            assert_eq!(
                                cell.load(Ordering::Relaxed),
                                expected[index],
                                "{columns} columns, {count} tokens, {level:?}, {participants} participants, cell {index}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// Prices the product on a Bielik feed-forward plane (run by hand: `--release --ignored
    /// --nocapture`).
    #[test]
    #[ignore = "a timing, run by hand in release"]
    fn price_the_product() {
        let (rows, columns) = (11264_usize, 4096_usize);
        let mut seed = 0x1234_5678_9abc_def1_u64;
        let mut plane = bytes(&mut seed, rows * Quant::Q4K.row_bytes(columns));
        for block in plane.as_chunks_mut::<144>().0 {
            block[0..2].copy_from_slice(&0x2c00_u16.to_le_bytes());
            block[2..4].copy_from_slice(&0x2800_u16.to_le_bytes());
        }
        for tokens in [1_usize, 8, 64, 256] {
            let activations: Vec<f32> = (0..tokens * columns)
                .map(|i| ((i * 2_654_435_761) % 1000) as f32 / 500.0 - 1.0)
                .collect();
            let out = shared(tokens * rows);
            product(
                Isa::detect(),
                Quant::Q4K,
                &plane,
                rows,
                columns,
                &activations,
                tokens,
                &out,
            );
            let started = std::time::Instant::now();
            let repeats = if tokens >= 64 { 3 } else { 20 };
            for _ in 0..repeats {
                product(
                    Isa::detect(),
                    Quant::Q4K,
                    &plane,
                    rows,
                    columns,
                    &activations,
                    tokens,
                    &out,
                );
            }
            let seconds = started.elapsed().as_secs_f64() / f64::from(repeats);
            println!(
                "tokens {tokens}: {:.2} ms, {:.1} GB/s of weights, {:.1} GFLOP/s",
                seconds * 1e3,
                plane.len() as f64 / seconds / 1e9,
                2.0 * rows as f64 * columns as f64 * tokens as f64 / seconds / 1e9
            );
        }
    }

    /// **Prices each block encoding's product** on an interleaved plane far larger than the L3 (run by
    /// hand: `--release --ignored --nocapture`; `TENTA_PRICE_PARTICIPANTS` sets the lease, default
    /// 1 and every participant the pool grants): one token (decode, against the measured read
    /// bandwidth) and 256 tokens (prefill, multiply-adds a second).
    #[test]
    #[ignore = "a timing, run by hand in release"]
    fn price_the_block_products() {
        let columns: usize = std::env::var("TENTA_PRICE_COLUMNS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(4096);
        let isa = Isa::configured();
        let only = std::env::var("TENTA_PRICE_QUANTS").unwrap_or_default();
        let token_counts: Vec<usize> = std::env::var("TENTA_PRICE_TOKENS")
            .ok()
            .map(|v| v.split(',').filter_map(|t| t.parse().ok()).collect())
            .unwrap_or_else(|| vec![1, 256]);
        for quant in [Quant::Q4K, Quant::Q5K, Quant::Q6K, Quant::Q8] {
            if !only.is_empty() && !only.split(',').any(|name| name == format!("{quant:?}")) {
                continue;
            }
            // about 384 MB of weights, six times both L3 domains: a pass reads memory
            let rows = (384_000_000 / quant.row_bytes(columns)) / 32 * 32;
            let mut seed = 0x1234_5678_9abc_def1_u64;
            let mut plane = bytes(&mut seed, rows * quant.row_bytes(columns));
            let scale = match quant {
                Quant::Q6K => 208,
                Quant::Q8 => usize::MAX,
                _ => 0,
            };
            for block in plane.chunks_exact_mut(quant.block_bytes()) {
                if scale == usize::MAX {
                    for quarter in 0..8 {
                        block[quarter * 2..quarter * 2 + 2]
                            .copy_from_slice(&0x2c00_u16.to_le_bytes());
                    }
                } else {
                    block[scale..scale + 2].copy_from_slice(&0x2c00_u16.to_le_bytes());
                    if scale == 0 {
                        block[2..4].copy_from_slice(&0x2800_u16.to_le_bytes());
                    }
                }
            }
            let participants: Vec<usize> = std::env::var("TENTA_PRICE_PARTICIPANTS")
                .ok()
                .map(|v| v.split(',').filter_map(|p| p.parse().ok()).collect())
                .unwrap_or_else(|| vec![1, 64]);
            for wanted in participants {
                let mut lease = tenta_cpu_simd::pool::WorkerPool::global().lease_spanning(wanted);
                let granted = lease.participants();
                println!(
                    "PRICE pool {:?}",
                    tenta_cpu_simd::pool::WorkerPool::global().stats()
                );
                for &tokens in &token_counts {
                    let activations: Vec<f32> = (0..tokens * columns)
                        .map(|i| ((i * 2_654_435_761) % 1000) as f32 / 500.0 - 1.0)
                        .collect();
                    let out = shared(tokens * rows);
                    let mut tiles = Vec::new();
                    let mut run = |lease: &mut tenta_cpu_simd::pool::Lease<'_>| {
                        products_leased_in(
                            lease,
                            isa,
                            tokens,
                            &[ProductCall {
                                quant,
                                layout: Layout::Interleaved,
                                plane: &plane,
                                rows,
                                columns,
                                activations: &activations,
                                out: &out,
                            }],
                            &mut tiles,
                        );
                    };
                    run(&mut lease);
                    let repeats = if tokens > 1 { 1 } else { 10 };
                    let mut best = f64::MAX;
                    for _ in 0..3 {
                        let started = std::time::Instant::now();
                        for _ in 0..repeats {
                            run(&mut lease);
                        }
                        best = best.min(started.elapsed().as_secs_f64() / repeats as f64);
                    }
                    println!(
                        "PRICE {quant:?} {:?} participants {granted:2} tokens {tokens:3}: \
                         {:8.2} ms, {:6.1} GB/s of weights, {:7.1} G mul-adds/s",
                        isa.level(),
                        best * 1e3,
                        plane.len() as f64 / best / 1e9,
                        rows as f64 * columns as f64 * tokens as f64 / best / 1e9
                    );
                }
            }
        }
    }

    /// **The chunk decoders are the dequantizers**: every chunk of random blocks of each encoding
    /// is the sixteen values the block's dequantizer writes there, bit for bit (and so a streamed
    /// product is a dequantized one's).
    ///
    /// **Mutation caught:** a chunk read from the wrong nibble, sub-block, high bit or scale.
    #[test]
    fn the_chunk_decoders_are_the_dequantizers() {
        fn check<D: BlockDecoder>(quant: Quant, seed: &mut u64) {
            for _ in 0..64 {
                let mut block = bytes(seed, quant.block_bytes());
                // finite scales: a half-precision exponent below the top
                match quant {
                    Quant::Q4K | Quant::Q5K => {
                        block[1] &= 0x3b;
                        block[3] &= 0x3b;
                    }
                    Quant::Q6K => block[209] &= 0x3b,
                    Quant::Q8 => {
                        for quarter in 0..8 {
                            block[quarter * 2 + 1] &= 0x3b;
                        }
                    }
                    Quant::Q40 => {
                        for sub in 0..8 {
                            block[sub * 18 + 1] &= 0x3b;
                        }
                    }
                    Quant::F16 => {}
                }
                let mut whole = [0.0_f32; BLOCK_ELEMENTS];
                dequantize_block(quant, &block, &mut whole);
                let decoder = D::prepare(&block);
                for c in 0..BLOCK_ELEMENTS / LANES {
                    let chunk = decoder.chunk(c);
                    for l in 0..LANES {
                        assert_eq!(
                            chunk[l].to_bits(),
                            whole[c * LANES + l].to_bits(),
                            "{quant:?} chunk {c} lane {l}"
                        );
                    }
                }
            }
        }
        let mut seed = 0x5151_7272_9393_b4b4_u64;
        check::<Q4KBlock>(Quant::Q4K, &mut seed);
        check::<Q5KBlock>(Quant::Q5K, &mut seed);
        check::<Q6KBlock>(Quant::Q6K, &mut seed);
        check::<Q8Block>(Quant::Q8, &mut seed);
        check::<Q40Block>(Quant::Q40, &mut seed);
    }

    /// **A `Q4_0` step is eight GGUF blocks as llama.cpp reads them**: block `b`'s value `j` is `(q_j − 8) · d_b`, the
    /// low nibble of byte `j` for `j < 16`, the high nibble of byte `j − 16` above.
    ///
    /// **Mutation caught:** the nibbles' halves swapped, the bias of eight left out or a block read at another block's
    /// scale.
    #[test]
    fn a_q4_0_step_is_eight_gguf_blocks() {
        let mut step = [0_u8; 144];
        for sub in 0..8 {
            // d = 2^(sub - 3): 0x3000 is 0.125 in half precision, each exponent step one more
            step[sub * 18..sub * 18 + 2]
                .copy_from_slice(&(0x3000_u16 + 0x0400 * sub as u16).to_le_bytes());
            for byte in 0..16 {
                step[sub * 18 + 2 + byte] =
                    ((byte as u8 + sub as u8) & 0x0f) | (((15 - byte) as u8) << 4);
            }
        }
        let mut values = [0.0_f32; BLOCK_ELEMENTS];
        dequantize_q40(&step, &mut values);
        for sub in 0..8 {
            let d = 0.125_f32 * 2.0_f32.powi(sub as i32);
            for j in 0..32 {
                let q = if j < 16 {
                    (j + sub) & 0x0f
                } else {
                    15 - (j - 16)
                };
                assert_eq!(
                    values[sub * 32 + j],
                    (q as f32 - 8.0) * d,
                    "block {sub} value {j}"
                );
            }
        }
    }

    /// The bits of sixteen NEON lanes, in lane order.
    #[cfg(target_arch = "aarch64")]
    fn neon_bits(lane: Neon, value: [F32x4; 4]) -> [u32; LANES] {
        lane.store(value).map(f32::to_bits)
    }

    /// **The NEON Q6_K decoder answers the scalar decoder's bits for every code and scale**: a block whose element `e`
    /// holds code `(first + 37e + 5 ⌊e/32⌋) mod 64`, for every `first` (so every code in every position, and the two
    /// codes that share a byte differ: both nibbles, every pair of high bits), every one of the 256 scale bytes in every
    /// sub-block (both signs, zero and -128), and super-block scales of both signs, the smallest subnormal, one, the
    /// largest finite half, an infinity and a NaN; every chunk's sixteen lanes to the bit.
    ///
    /// **Mutations caught:** the high nibble taken for a low one, the wrong pair of high bits, the code less 31 or 33,
    /// the scale of a neighbouring sub-block, the lanes of a register out of order.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn the_neon_q6k_decoder_answers_the_scalar_bits_for_every_code_and_scale() {
        let Some(lane) = Isa::detect().neon() else {
            return;
        };
        let mut checked = 0_usize;
        for first in 0..64_usize {
            let mut block = [0_u8; 210];
            for e in 0..BLOCK_ELEMENTS {
                let code = ((first + 37 * e + 5 * (e / 32)) % 64) as u8;
                let (half, k, position) = (e / 128, (e % 128) / 32, e % 32);
                let low = half * 64 + position + 32 * (k % 2);
                block[low] |= if k >= 2 {
                    (code & 0x0f) << 4
                } else {
                    code & 0x0f
                };
                block[128 + half * 32 + position] |= (code >> 4) << (2 * k);
            }
            for d in [
                0x3c00_u16, 0xbc00, 0x0001, 0x8001, 0x7bff, 0xfbff, 0x2e66, 0x7c00, 0x7e00,
            ] {
                block[208..210].copy_from_slice(&d.to_le_bytes());
                for scale in 0..=255_u8 {
                    // the scale byte in every sub-block, a different one in each so a neighbour's is caught
                    for (index, byte) in block[192..208].iter_mut().enumerate() {
                        *byte = scale.wrapping_add((index as u8).wrapping_mul(29));
                    }
                    let decoder = Q6KBlock::prepare(&block);
                    for c in 0..BLOCK_ELEMENTS / LANES {
                        let scalar = decoder.chunk(c).map(f32::to_bits);
                        assert_eq!(
                            neon_bits(lane, decoder.chunk_neon(lane, c)),
                            scalar,
                            "first {first} d {d:#06x} scale {scale} chunk {c}"
                        );
                        checked += 1;
                    }
                }
            }
        }
        assert_eq!(checked, 64 * 9 * 256 * 16);
    }

    /// **The NEON Q4_K decoder answers the scalar decoder's bits for every code, scale and minimum**: a block whose
    /// element `e` holds code `(first + 7e + 3 ⌊e/32⌋) mod 16`, for every `first` (every code in every position, and
    /// the two codes that share a byte differ), every one of the 256 values of the twelve packed scale and minimum
    /// bytes (a different one in each), and `d` and `dmin` over both signs, the smallest subnormal, one, the largest
    /// finite half, an infinity and a NaN; every chunk's sixteen lanes to the bit.
    ///
    /// **Mutations caught:** the high nibble taken for a low one, the minimum added, a neighbouring sub-block's scale
    /// or minimum, the fused `scale · code − minimum`.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn the_neon_q4k_decoder_answers_the_scalar_bits_for_every_code_scale_and_minimum() {
        let Some(lane) = Isa::detect().neon() else {
            return;
        };
        let halves = [0x3c00_u16, 0xbc00, 0x0001, 0x7bff, 0x7c00, 0x7e00];
        let mut checked = 0_usize;
        for first in 0..16_usize {
            let mut block = [0_u8; 144];
            for e in 0..BLOCK_ELEMENTS {
                let code = ((first + 7 * e + 3 * (e / 32)) % 16) as u8;
                let (group, within) = (e / 64, e % 64);
                let at = 16 + group * 32 + within % 32;
                block[at] |= if within >= 32 { code << 4 } else { code };
            }
            for (d, dmin) in halves
                .iter()
                .flat_map(|&d| halves.iter().map(move |&m| (d, m)))
            {
                block[0..2].copy_from_slice(&d.to_le_bytes());
                block[2..4].copy_from_slice(&dmin.to_le_bytes());
                for packed in 0..=255_u8 {
                    for (index, byte) in block[4..16].iter_mut().enumerate() {
                        *byte = packed.wrapping_add((index as u8).wrapping_mul(53));
                    }
                    let decoder = Q4KBlock::prepare(&block);
                    for c in 0..BLOCK_ELEMENTS / LANES {
                        assert_eq!(
                            neon_bits(lane, decoder.chunk_neon(lane, c)),
                            decoder.chunk(c).map(f32::to_bits),
                            "first {first} d {d:#06x} dmin {dmin:#06x} packed {packed} chunk {c}"
                        );
                        checked += 1;
                    }
                }
            }
        }
        assert_eq!(checked, 16 * 36 * 256 * 16);
    }

    /// **The NEON Q5_K decoder answers the scalar decoder's bits for every code, scale and minimum**: a block whose
    /// element `e` holds code `(first + 7e + 3 ⌊e/32⌋) mod 32`, for every `first` (every code in every position; the two
    /// codes that share a byte differ, and so do the eight that share a high-bit byte), every one of the 256 values of
    /// the twelve packed scale and minimum bytes (a different one in each), and `d` and `dmin` over both signs, the
    /// smallest subnormal, one, the largest finite half, an infinity and a NaN; every chunk's sixteen lanes to the bit.
    ///
    /// **Mutations caught:** the high nibble taken for a low one, the fifth bit of a neighbouring sub-block, the fifth
    /// bit dropped, a neighbouring sub-block's scale or minimum, the fused `scale · code − minimum`.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn the_neon_q5k_decoder_answers_the_scalar_bits_for_every_code_scale_and_minimum() {
        let Some(lane) = Isa::detect().neon() else {
            return;
        };
        let halves = [0x3c00_u16, 0xbc00, 0x0001, 0x7bff, 0x7c00, 0x7e00];
        let mut checked = 0_usize;
        for first in 0..32_usize {
            let mut block = [0_u8; 176];
            for e in 0..BLOCK_ELEMENTS {
                let code = ((first + 7 * e + 3 * (e / 32)) % 32) as u8;
                let (group, within) = (e / 64, e % 64);
                let (sub, position) = (e / 32, within % 32);
                let at = 48 + group * 32 + position;
                block[at] |= if within >= 32 {
                    (code & 0x0f) << 4
                } else {
                    code & 0x0f
                };
                block[16 + position] |= (code >> 4) << sub;
            }
            for (d, dmin) in halves
                .iter()
                .flat_map(|&d| halves.iter().map(move |&m| (d, m)))
            {
                block[0..2].copy_from_slice(&d.to_le_bytes());
                block[2..4].copy_from_slice(&dmin.to_le_bytes());
                for packed in 0..=255_u8 {
                    for (index, byte) in block[4..16].iter_mut().enumerate() {
                        *byte = packed.wrapping_add((index as u8).wrapping_mul(53));
                    }
                    let decoder = Q5KBlock::prepare(&block);
                    for c in 0..BLOCK_ELEMENTS / LANES {
                        assert_eq!(
                            neon_bits(lane, decoder.chunk_neon(lane, c)),
                            decoder.chunk(c).map(f32::to_bits),
                            "first {first} d {d:#06x} dmin {dmin:#06x} packed {packed} chunk {c}"
                        );
                        checked += 1;
                    }
                }
            }
        }
        assert_eq!(checked, 32 * 36 * 256 * 16);
    }

    /// **The NEON lanes compute the portable lanes' bits**: load, store, splat, add, subtract, multiply and the separate
    /// multiply-add of [`Lane16`] over values of every class (signed zeros, subnormals, the largest finite values, the
    /// infinities, a NaN and ordinary values), lane for lane; and a multiply-add whose fused form rounds differently
    /// answers the unfused bits.
    ///
    /// **Mutation caught:** a fused multiply-add (`vfmaq_f32`) for `mul_add`; a register stored out of order.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn the_neon_lanes_compute_the_portable_lanes_bits() {
        let Some(lane) = Isa::detect().neon() else {
            return;
        };
        let classes = [
            0.0_f32,
            -0.0,
            f32::from_bits(1),
            -f32::from_bits(0x007f_ffff),
            f32::MAX,
            -f32::MAX,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            1.0,
            -1.5,
            3.402_823e30,
            1.0e-30,
            0.1,
            -7.25,
            1.0 + f32::EPSILON,
        ];
        let mut seed = 0x0bad_cafe_d00d_f00d_u64;
        let values = |seed: &mut u64| -> [f32; LANES] {
            std::array::from_fn(|l| {
                let raw = bytes(seed, 5);
                if raw[4] < 96 {
                    classes[(raw[0] as usize + l) % classes.len()]
                } else {
                    f32::from_bits(u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]))
                }
            })
        };
        let bits = |value: [f32; LANES]| value.map(f32::to_bits);
        for _ in 0..4096 {
            let (a, w, x) = (values(&mut seed), values(&mut seed), values(&mut seed));
            let (na, nw, nx) = (lane.load(&a), lane.load(&w), lane.load(&x));
            assert_eq!(bits(lane.store(na)), bits(a));
            assert_eq!(
                bits(lane.store(lane.mul_add(na, nw, nx))),
                bits(Portable.mul_add(a, w, x))
            );
            assert_eq!(bits(lane.store(lane.add(na, nw))), bits(Portable.add(a, w)));
            assert_eq!(bits(lane.store(lane.sub(na, nw))), bits(Portable.sub(a, w)));
            assert_eq!(bits(lane.store(lane.mul(na, nw))), bits(Portable.mul(a, w)));
            assert_eq!(bits(lane.store(lane.splat(a[3]))), [a[3].to_bits(); LANES]);
        }
        // 1 + ε times 1 − ε plus −1 is −ε² unfused only after rounding: the fused form keeps it, the separate one does not
        let (acc, w, x) = (
            [-1.0_f32; LANES],
            [1.0 + f32::EPSILON; LANES],
            [1.0 - f32::EPSILON; LANES],
        );
        let unfused = lane.store(lane.mul_add(lane.load(&acc), lane.load(&w), lane.load(&x)));
        assert_eq!(bits(unfused), bits(Portable.mul_add(acc, w, x)));
        assert_ne!(
            unfused[0].to_bits(),
            (1.0_f32 + f32::EPSILON)
                .mul_add(1.0 - f32::EPSILON, -1.0)
                .to_bits(),
            "the case tells a fused multiply-add from a separate one"
        );
        // every half loads as the portable lanes load it, but a signalling NaN, which the conversion answers quiet
        for first in (0..=u16::MAX).step_by(LANES) {
            let halves: [u16; LANES] = std::array::from_fn(|l| first + l as u16);
            let quiet = |bits: u32| {
                if bits & 0x7f80_0000 == 0x7f80_0000 && bits & 0x007f_ffff != 0 {
                    bits | 0x0040_0000
                } else {
                    bits
                }
            };
            assert_eq!(
                bits(lane.store(lane.load_half(&halves))),
                bits(Portable.load_half(&halves)).map(quiet),
                "halves from {first:#06x}"
            );
        }
    }

    #[test]
    fn half_precision_rounds_to_nearest_even_and_back() {
        for value in [
            0.0_f32,
            -0.0,
            1.0,
            -2.5,
            65504.0,
            6.1e-5,
            5.96e-8,
            3.25,
            1.0 / 3.0,
        ] {
            let bits = f16_bits(value);
            let back = f16_value(bits);
            let tolerance = value.abs().max(6.0e-8) * 1.0e-3;
            assert!(
                (back - value).abs() <= tolerance,
                "{value} -> {bits:#x} -> {back}"
            );
        }
        // a halfway case goes to the even neighbour: 1 + 2^-11 is halfway between 1 and 1 + 2^-10
        assert_eq!(f16_bits(1.0 + f32::powi(2.0, -11)), 0x3c00);
        assert_eq!(f16_bits(1.0 + 3.0 * f32::powi(2.0, -11)), 0x3c02);
        assert_eq!(f16_bits(1.0e-9), 0, "below the smallest subnormal half");
        assert_eq!(f16_bits(f32::INFINITY), 0x7c00);
        assert_eq!(f16_bits(1.0e9), 0x7c00);
    }
}
