// =============================================================================
// File: jpeg/kernels.rs
// Description: The decoder's dispatched kernels (TF-P02-080 slice B2): the inverse DCT of a row of blocks (sequential, and progressive with its dequantisation), the triangle upsampling filters and the colour conversions, each with its scalar definition and AVX2 and AVX-512 bodies built on `tenta-cpu-simd`, bit-identical at every level.
// Example: isa.dispatch(SequentialRow { blocks, counts, out, at, stride });
// =============================================================================

//! **One definition.** Every kernel's scalar body calls the scalar code of [`super::idct`] and
//! [`super::output`], which is the executable form of the arithmetic annex. The vector bodies
//! compute the same integer operations in the same order on lanes — wrapping 32-bit adds,
//! subtracts and products by the annex's constants, arithmetic shifts, a clamp at the end — so
//! their outputs are the same bits; the tests below run every level the CPU has against the
//! scalar body on random and extreme inputs, and the differential tests run whole files at every
//! level.
//!
//! **Where vector code would read another kernel's choice.** The kernel choice (annex §C.4) is
//! made per block exactly as the scalar code makes it; a vector body only changes how the chosen
//! kernel is computed. The 4 × 4 kernel's inputs outside the top-left 4 × 4 are masked to zero, as
//! the scalar 4 × 4 kernel leaves them out.
//!
//! **Slices C and D.** The kernels take one row of blocks or one row of samples and borrow their
//! output, so a band worker (C) or a fused resize sink (D) calls them on its own rows.

use tenta_cpu_simd::SimdKernel;
#[cfg(target_arch = "x86_64")]
use tenta_cpu_simd::{Avx2, Avx512};

#[cfg(target_arch = "aarch64")]
use tenta_cpu_simd::Neon;

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use super::idct::fill_block;
use super::idct::{IdctKernel, clear_block, idct_block};
use super::output::{copy3, grey, horizontal, vertical, ycbcr};

/// The inverse DCT of one row of a sequential band's blocks (dequantised coefficients, natural
/// order), each by the kernel its coefficient count selects, written at `at + 8 i` with rows
/// `stride` apart; every block is cleared after its transform as [`clear_block`] says.
pub(crate) struct SequentialRow<'a> {
    pub(crate) blocks: &'a mut [[i32; 64]],
    pub(crate) counts: &'a [u8],
    pub(crate) out: &'a mut [u8],
    pub(crate) at: usize,
    pub(crate) stride: usize,
}

impl SimdKernel for SequentialRow<'_> {
    type Output = ();

    #[inline(always)]
    fn scalar(self) {
        for (i, (x, n)) in self.blocks.iter_mut().zip(self.counts).enumerate() {
            let kernel = IdctKernel::for_sequential(*n);
            idct_block(x, kernel, self.out, self.at + 8 * i, self.stride);
            clear_block(x, kernel);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx2(self, t: Avx2) {
        let k = lanes::Constants::new(|v| t.i32x8_splat(v));
        for (i, (x, n)) in self.blocks.iter_mut().zip(self.counts).enumerate() {
            let kernel = IdctKernel::for_sequential(*n);
            let at = self.at + 8 * i;
            match lanes::plan_sequential(t, x, kernel) {
                lanes::Plan::Dc(v) => fill_block(v, self.out, at, self.stride),
                lanes::Plan::Transform { sparse } => {
                    let rows = lanes::rows_i32(t, x, sparse);
                    let samples = if sparse {
                        lanes::transform::<_, true>(rows, &k)
                    } else {
                        lanes::transform::<_, false>(rows, &k)
                    };
                    lanes::store::<Avx2>(samples, self.out, at, self.stride);
                }
            }
            clear_block(x, kernel);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx512(self, t: Avx512) {
        // The pairs buffer defers a block's write to the next block or to `finish`, so the result
        // equals the scalar order only when the blocks' output regions do not overlap: callers
        // pass `stride >= 8 * blocks.len()`.
        debug_assert!(self.stride >= 8 * self.blocks.len());
        let mut pairs = lanes::Pairs::new(t);
        let narrow = t.avx2();
        for (i, (x, n)) in self.blocks.iter().zip(self.counts).enumerate() {
            let at = self.at + 8 * i;
            match lanes::plan_sequential(narrow, x, IdctKernel::for_sequential(*n)) {
                lanes::Plan::Dc(v) => fill_block(v, self.out, at, self.stride),
                lanes::Plan::Transform { sparse } => {
                    let rows = lanes::rows_i32(narrow, x, sparse);
                    pairs.push(rows, sparse, at, self.out, self.stride);
                }
            }
        }
        pairs.finish(self.out, self.stride);
        for (x, n) in self.blocks.iter_mut().zip(self.counts) {
            clear_block(x, IdctKernel::for_sequential(*n));
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn neon(self, t: Neon) {
        // The AVX2 body over NEON's 8-lane rows (two registers a row).
        let k = lanes::Constants::new(|v| t.i32x8_splat(v));
        for (i, (x, n)) in self.blocks.iter_mut().zip(self.counts).enumerate() {
            let kernel = IdctKernel::for_sequential(*n);
            let at = self.at + 8 * i;
            match lanes::plan_sequential(t, x, kernel) {
                lanes::Plan::Dc(v) => fill_block(v, self.out, at, self.stride),
                lanes::Plan::Transform { sparse } => {
                    let rows = lanes::rows_i32(t, x, sparse);
                    let samples = if sparse {
                        lanes::transform::<_, true>(rows, &k)
                    } else {
                        lanes::transform::<_, false>(rows, &k)
                    };
                    lanes::store::<Neon>(samples, self.out, at, self.stride);
                }
            }
            clear_block(x, kernel);
        }
    }
}

/// The inverse DCT of one row of a progressive file's blocks: each coefficient dequantised as
/// `int32(c) × Q[n]` (annex §A.4), then the full-or-DC kernel, written at `at + 8 i`.
pub(crate) struct ProgressiveRow<'a> {
    pub(crate) blocks: &'a [[i16; 64]],
    pub(crate) quant: &'a [i32; 64],
    pub(crate) out: &'a mut [u8],
    pub(crate) at: usize,
    pub(crate) stride: usize,
}

impl SimdKernel for ProgressiveRow<'_> {
    type Output = ();

    #[inline(always)]
    fn scalar(self) {
        let mut block = [0_i32; 64];
        for (i, coefficients) in self.blocks.iter().enumerate() {
            for ((x, c), q) in block.iter_mut().zip(coefficients).zip(self.quant) {
                // Wrapping as the SIMD lanes do; |i16| × 65535 < 2^31, so it never wraps and the
                // bits equal the plain product.
                *x = i32::from(*c).wrapping_mul(*q);
            }
            idct_block(
                &block,
                IdctKernel::FullOrDc,
                self.out,
                self.at + 8 * i,
                self.stride,
            );
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx2(self, t: Avx2) {
        let k = lanes::Constants::new(|v| t.i32x8_splat(v));
        let quant = lanes::rows_quant(t, self.quant);
        for (i, coefficients) in self.blocks.iter().enumerate() {
            let at = self.at + 8 * i;
            let rows = lanes::rows_dequantised(t, coefficients, &quant);
            match lanes::plan_rows(t, &rows) {
                Some(v) => fill_block(v, self.out, at, self.stride),
                None => lanes::store::<Avx2>(
                    lanes::transform::<_, false>(rows, &k),
                    self.out,
                    at,
                    self.stride,
                ),
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx512(self, t: Avx512) {
        debug_assert!(self.stride >= 8 * self.blocks.len());
        let narrow = t.avx2();
        let quant = lanes::rows_quant(narrow, self.quant);
        let mut pairs = lanes::Pairs::new(t);
        for (i, coefficients) in self.blocks.iter().enumerate() {
            let at = self.at + 8 * i;
            let rows = lanes::rows_dequantised(narrow, coefficients, &quant);
            match lanes::plan_rows(narrow, &rows) {
                Some(v) => fill_block(v, self.out, at, self.stride),
                None => pairs.push(rows, false, at, self.out, self.stride),
            }
        }
        pairs.finish(self.out, self.stride);
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn neon(self, t: Neon) {
        let k = lanes::Constants::new(|v| t.i32x8_splat(v));
        let quant = lanes::rows_quant(t, self.quant);
        for (i, coefficients) in self.blocks.iter().enumerate() {
            let at = self.at + 8 * i;
            let rows = lanes::rows_dequantised(t, coefficients, &quant);
            match lanes::plan_rows(t, &rows) {
                Some(v) => fill_block(v, self.out, at, self.stride),
                None => lanes::store::<Neon>(
                    lanes::transform::<_, false>(rows, &k),
                    self.out,
                    at,
                    self.stride,
                ),
            }
        }
    }
}

/// The vertical triangle tap (annex §E.1) of two rows into `out`, over their common length.
pub(crate) struct Vertical<'a> {
    pub(crate) near: &'a [u8],
    pub(crate) far: &'a [u8],
    pub(crate) out: &'a mut [u8],
}

impl SimdKernel for Vertical<'_> {
    type Output = ();

    #[inline(always)]
    fn scalar(self) {
        vertical(self.near, self.far, self.out);
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx2(self, t: Avx2) {
        let n = self.out.len().min(self.near.len()).min(self.far.len());
        let bulk = n - n % 16;
        let two = t.i16x16_splat(2);
        let (out, out_tail) = self.out.split_at_mut(bulk.min(self.out.len()));
        for ((o, a), b) in out
            .as_chunks_mut::<16>()
            .0
            .iter_mut()
            .zip(self.near.as_chunks::<16>().0)
            .zip(self.far.as_chunks::<16>().0)
        {
            let a = t.i16x16_widen_u8(a);
            let b = t.i16x16_widen_u8(b);
            *o = (a.shift_left(1) + a + b + two)
                .shift_right_logical(2)
                .narrow_u8_saturating();
        }
        vertical(
            self.near.get(bulk..).unwrap_or_default(),
            self.far.get(bulk..).unwrap_or_default(),
            out_tail,
        );
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx512(self, t: Avx512) {
        let n = self.out.len().min(self.near.len()).min(self.far.len());
        let bulk = n - n % 32;
        let two = t.i16x32_splat(2);
        let (out, out_tail) = self.out.split_at_mut(bulk.min(self.out.len()));
        for ((o, a), b) in out
            .as_chunks_mut::<32>()
            .0
            .iter_mut()
            .zip(self.near.as_chunks::<32>().0)
            .zip(self.far.as_chunks::<32>().0)
        {
            let a = t.i16x32_widen_u8(a);
            let b = t.i16x32_widen_u8(b);
            *o = (a.shift_left(1) + a + b + two)
                .shift_right_logical(2)
                .narrow_u8_saturating();
        }
        Vertical {
            near: self.near.get(bulk..).unwrap_or_default(),
            far: self.far.get(bulk..).unwrap_or_default(),
            out: out_tail,
        }
        .avx2(t.avx2());
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn neon(self, t: Neon) {
        let n = self.out.len().min(self.near.len()).min(self.far.len());
        let bulk = n - n % 16;
        let two = t.i16x16_splat(2);
        let (out, out_tail) = self.out.split_at_mut(bulk.min(self.out.len()));
        for ((o, a), b) in out
            .as_chunks_mut::<16>()
            .0
            .iter_mut()
            .zip(self.near.as_chunks::<16>().0)
            .zip(self.far.as_chunks::<16>().0)
        {
            let a = t.i16x16_widen_u8(a);
            let b = t.i16x16_widen_u8(b);
            *o = (a.shift_left(1) + a + b + two)
                .shift_right_logical(2)
                .narrow_u8_saturating();
        }
        vertical(
            self.near.get(bulk..).unwrap_or_default(),
            self.far.get(bulk..).unwrap_or_default(),
            out_tail,
        );
    }
}

/// The horizontal triangle filter (annex §E.1) of a row into `out`, twice its width.
pub(crate) struct Horizontal<'a> {
    pub(crate) input: &'a [u8],
    pub(crate) out: &'a mut [u8],
}

impl SimdKernel for Horizontal<'_> {
    type Output = ();

    #[inline(always)]
    fn scalar(self) {
        horizontal(self.input, self.out);
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx2(self, t: Avx2) {
        let i = horizontal_avx2(t, self.input, self.out, 1);
        super::output::horizontal_finish(self.input, self.out, i);
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx512(self, t: Avx512) {
        // Interior samples 32 at a time: sample `i` needs `i - 1 ..= i + 32`.
        let (input, out) = (self.input, self.out);
        let two = t.i16x32_splat(2);
        let mut i = 1;
        while i + 33 <= input.len() {
            let window = (
                input.get(i - 1..).and_then(<[u8]>::first_chunk::<32>),
                input.get(i..).and_then(<[u8]>::first_chunk::<32>),
                input.get(i + 1..).and_then(<[u8]>::first_chunk::<32>),
                out.get_mut(2 * i..).and_then(<[u8]>::first_chunk_mut::<64>),
            );
            let (Some(left), Some(near), Some(right), Some(pairs)) = window else {
                break;
            };
            let near = t.i16x32_widen_u8(near);
            let base = near.shift_left(1) + near + two;
            let even = (base + t.i16x32_widen_u8(left)).shift_right_logical(2);
            let odd = (base + t.i16x32_widen_u8(right)).shift_right_logical(2);
            *pairs = tenta_cpu_simd::x86_pixel::I16x32::interleave_narrow_u8_saturating(even, odd);
            i += 32;
        }
        let i = horizontal_avx2(t.avx2(), input, out, i);
        super::output::horizontal_finish(input, out, i);
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn neon(self, t: Neon) {
        // The AVX2 body: interior samples sixteen at a time while sample `i + 16` exists.
        let (input, out) = (self.input, self.out);
        let two = t.i16x16_splat(2);
        let mut i = 1;
        while i + 17 <= input.len() {
            let window = (
                input.get(i - 1..).and_then(<[u8]>::first_chunk::<16>),
                input.get(i..).and_then(<[u8]>::first_chunk::<16>),
                input.get(i + 1..).and_then(<[u8]>::first_chunk::<16>),
                out.get_mut(2 * i..).and_then(<[u8]>::first_chunk_mut::<32>),
            );
            let (Some(left), Some(near), Some(right), Some(pairs)) = window else {
                break;
            };
            let near = t.i16x16_widen_u8(near);
            let base = near.shift_left(1) + near + two;
            let even = (base + t.i16x16_widen_u8(left)).shift_right_logical(2);
            let odd = (base + t.i16x16_widen_u8(right)).shift_right_logical(2);
            *pairs = tenta_cpu_simd::neon_pixel::I16x16::interleave_narrow_u8_saturating(even, odd);
            i += 16;
        }
        super::output::horizontal_finish(input, out, i);
    }
}

/// The horizontal filter's interior from sample `i`, sixteen samples at a time while sample
/// `i + 16` exists; returns the first sample not written.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn horizontal_avx2(t: Avx2, input: &[u8], out: &mut [u8], mut i: usize) -> usize {
    let two = t.i16x16_splat(2);
    while i + 17 <= input.len() {
        let window = (
            input.get(i - 1..).and_then(<[u8]>::first_chunk::<16>),
            input.get(i..).and_then(<[u8]>::first_chunk::<16>),
            input.get(i + 1..).and_then(<[u8]>::first_chunk::<16>),
            out.get_mut(2 * i..).and_then(<[u8]>::first_chunk_mut::<32>),
        );
        let (Some(left), Some(near), Some(right), Some(pairs)) = window else {
            break;
        };
        let near = t.i16x16_widen_u8(near);
        let base = near.shift_left(1) + near + two;
        let even = (base + t.i16x16_widen_u8(left)).shift_right_logical(2);
        let odd = (base + t.i16x16_widen_u8(right)).shift_right_logical(2);
        *pairs = tenta_cpu_simd::x86_pixel::I16x16::interleave_narrow_u8_saturating(even, odd);
        i += 16;
    }
    i
}

/// The colour conversion of one row's `n` pixels into packed `rgb8` (annex §F.1).
pub(crate) struct Colour<'a> {
    pub(crate) model: super::output::ColourModel,
    pub(crate) planes: [&'a [u8]; 3],
    pub(crate) n: usize,
    pub(crate) out: &'a mut [u8],
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
impl Colour<'_> {
    /// The scalar conversion from pixel `from` on (the vector bodies' tail).
    fn finish(self, from: usize) {
        let [c0, c1, c2] = self.planes.map(|p| p.get(from..).unwrap_or_default());
        let out = self.out.get_mut(3 * from..).unwrap_or_default();
        let n = self.n.saturating_sub(from);
        match self.model {
            super::output::ColourModel::Grey => grey(c0, n, out),
            super::output::ColourModel::Rgb => copy3(c0, c1, c2, n, out),
            super::output::ColourModel::YCbCr => ycbcr(c0, c1, c2, n, out),
        }
    }

    /// Pixels the vector bodies may convert sixteen at a time: within `n`, the output and every
    /// plane the model reads.
    fn bulk(&self) -> usize {
        let [c0, c1, c2] = self.planes;
        let mut n = self.n.min(self.out.len() / 3).min(c0.len());
        if self.model != super::output::ColourModel::Grey {
            n = n.min(c1.len()).min(c2.len());
        }
        n - n % 16
    }
}

impl SimdKernel for Colour<'_> {
    type Output = ();

    #[inline(always)]
    fn scalar(self) {
        let [c0, c1, c2] = self.planes;
        match self.model {
            super::output::ColourModel::Grey => grey(c0, self.n, self.out),
            super::output::ColourModel::Rgb => copy3(c0, c1, c2, self.n, self.out),
            super::output::ColourModel::YCbCr => ycbcr(c0, c1, c2, self.n, self.out),
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx2(self, t: Avx2) {
        let bulk = self.bulk();
        let model = self.model;
        let [c0, c1, c2] = self.planes;
        let k = ColourConstants::new(|v| t.i32x8_splat(v));
        let out = self.out.get_mut(..3 * bulk).unwrap_or_default();
        for (index, pixels) in out.as_chunks_mut::<48>().0.iter_mut().enumerate() {
            let at = 16 * index;
            let chunk = |plane: &[u8]| {
                plane
                    .get(at..)
                    .and_then(<[u8]>::first_chunk::<16>)
                    .copied()
                    .unwrap_or([0; 16])
            };
            *pixels = match model {
                super::output::ColourModel::Grey => {
                    let y = chunk(c0);
                    t.interleave3_u8(&y, &y, &y)
                }
                super::output::ColourModel::Rgb => {
                    t.interleave3_u8(&chunk(c0), &chunk(c1), &chunk(c2))
                }
                super::output::ColourModel::YCbCr => {
                    let (y, cb, cr) = (chunk(c0), chunk(c1), chunk(c2));
                    let halves = |bytes: &[u8; 16]| {
                        let (low, high) = bytes.split_at(8);
                        let widen = |half: &[u8]| {
                            half.first_chunk::<8>()
                                .map_or_else(|| t.i32x8_splat(0), |h| t.i32x8_widen_u8(h))
                        };
                        (widen(low), widen(high))
                    };
                    let (y0, y1) = halves(&y);
                    let (b0, b1) = halves(&cb);
                    let (r0, r1) = halves(&cr);
                    let [rl, gl, bl] = k.rgb(y0, b0, r0);
                    let [rh, gh, bh] = k.rgb(y1, b1, r1);
                    t.interleave3_u8(
                        &tenta_cpu_simd::x86::I32x8::narrow_u8_saturating(rl, rh),
                        &tenta_cpu_simd::x86::I32x8::narrow_u8_saturating(gl, gh),
                        &tenta_cpu_simd::x86::I32x8::narrow_u8_saturating(bl, bh),
                    )
                }
            };
        }
        self.finish(bulk);
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx512(self, t: Avx512) {
        if self.model != super::output::ColourModel::YCbCr {
            self.avx2(t.avx2());
            return;
        }
        let bulk = self.bulk();
        let [c0, c1, c2] = self.planes;
        let k = ColourConstants::new(|v| t.i32x16_splat(v));
        let out = self.out.get_mut(..3 * bulk).unwrap_or_default();
        for (((pixels, y), cb), cr) in out
            .as_chunks_mut::<48>()
            .0
            .iter_mut()
            .zip(c0.as_chunks::<16>().0)
            .zip(c1.as_chunks::<16>().0)
            .zip(c2.as_chunks::<16>().0)
        {
            let [r, g, b] = k.rgb(
                t.i32x16_widen_u8(y),
                t.i32x16_widen_u8(cb),
                t.i32x16_widen_u8(cr),
            );
            *pixels = t.interleave3_u8(
                &r.narrow_u8_saturating(),
                &g.narrow_u8_saturating(),
                &b.narrow_u8_saturating(),
            );
        }
        self.finish(bulk);
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn neon(self, t: Neon) {
        use tenta_cpu_simd::neon_pixel::I32x8;
        let bulk = self.bulk();
        let model = self.model;
        let [c0, c1, c2] = self.planes;
        let k = ColourConstants::new(|v| t.i32x8_splat(v));
        let out = self.out.get_mut(..3 * bulk).unwrap_or_default();
        for (index, pixels) in out.as_chunks_mut::<48>().0.iter_mut().enumerate() {
            let at = 16 * index;
            let chunk = |plane: &[u8]| {
                plane
                    .get(at..)
                    .and_then(<[u8]>::first_chunk::<16>)
                    .copied()
                    .unwrap_or([0; 16])
            };
            *pixels = match model {
                super::output::ColourModel::Grey => {
                    let y = chunk(c0);
                    t.interleave3_u8(&y, &y, &y)
                }
                super::output::ColourModel::Rgb => {
                    t.interleave3_u8(&chunk(c0), &chunk(c1), &chunk(c2))
                }
                super::output::ColourModel::YCbCr => {
                    let (y, cb, cr) = (chunk(c0), chunk(c1), chunk(c2));
                    let halves = |bytes: &[u8; 16]| {
                        let (low, high) = bytes.split_at(8);
                        let widen = |half: &[u8]| {
                            half.first_chunk::<8>()
                                .map_or_else(|| t.i32x8_splat(0), |h| t.i32x8_widen_u8(h))
                        };
                        (widen(low), widen(high))
                    };
                    let (y0, y1) = halves(&y);
                    let (b0, b1) = halves(&cb);
                    let (r0, r1) = halves(&cr);
                    let [rl, gl, bl] = k.rgb(y0, b0, r0);
                    let [rh, gh, bh] = k.rgb(y1, b1, r1);
                    t.interleave3_u8(
                        &I32x8::narrow_u8_saturating(rl, rh),
                        &I32x8::narrow_u8_saturating(gl, gh),
                        &I32x8::narrow_u8_saturating(bl, bh),
                    )
                }
            };
        }
        self.finish(bulk);
    }
}

/// The colour constants of annex §F.1 as lanes.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
struct ColourConstants<L> {
    round: L,
    centre: L,
    cr_r: L,
    cr_g: L,
    cb_g: L,
    cb_b: L,
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
impl<L: lanes::Lane> ColourConstants<L> {
    #[inline(always)]
    fn new(splat: impl Fn(i32) -> L) -> Self {
        use super::output::{CB_B, CB_G, CR_G, CR_R, ROUND};
        Self {
            round: splat(ROUND),
            centre: splat(128),
            cr_r: splat(CR_R),
            cr_g: splat(CR_G),
            cb_g: splat(CB_G),
            cb_b: splat(CB_B),
        }
    }

    /// R, G and B of samples `y`, `cb`, `cr` (each 0–255) before the clamp: the annex's
    /// `(y · 16384 + 8191 + …) >> 14`.
    #[inline(always)]
    fn rgb(&self, y: L, cb: L, cr: L) -> [L; 3] {
        // `Y_SCALE` is 2^14: the product is the shift.
        const _: () = assert!(super::output::Y_SCALE == 1 << 14);
        let y0 = y.sll(14) + self.round;
        let cb = cb - self.centre;
        let cr = cr - self.centre;
        [
            (y0 + cr.mul(self.cr_r)).sra(14),
            (y0 + cr.mul(self.cr_g) + cb.mul(self.cb_g)).sra(14),
            (y0 + cb.mul(self.cb_b)).sra(14),
        ]
    }
}

/// The lane form of the inverse DCT, generic over the 8-lane (one block) and 16-lane (two blocks)
/// registers, and over the token whose 8-lane rows a block is loaded into (AVX2's or NEON's).
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod lanes {
    use core::ops::{Add, BitAnd, BitOr, Sub};

    #[cfg(target_arch = "aarch64")]
    use tenta_cpu_simd::Neon;
    #[cfg(target_arch = "x86_64")]
    use tenta_cpu_simd::x86::{I32x8, I32x16};
    #[cfg(target_arch = "x86_64")]
    use tenta_cpu_simd::{Avx2, Avx512};

    use super::super::idct::{COLUMN_ROUND, ROW_ROUND, dc_sample};

    /// The lane operations the transform and the colour conversion use: wrapping add, subtract and
    /// low product, arithmetic right and left shifts, and an 8 × 8 transpose (per block).
    pub(super) trait Lane:
        Copy
        + Add<Output = Self>
        + Sub<Output = Self>
        + BitAnd<Output = Self>
        + BitOr<Output = Self>
    {
        fn mul(self, k: Self) -> Self;
        fn sra(self, n: u32) -> Self;
        fn sll(self, n: u32) -> Self;
        fn transpose(rows: [Self; 8]) -> [Self; 8];
    }

    /// The token whose 8-lane rows hold one block: the loads, the AC test and the clamp to bytes.
    pub(super) trait Rows: Copy {
        /// One row of a block.
        type Row: Lane;
        fn splat(self, value: i32) -> Self::Row;
        fn load(self, source: &[i32; 8]) -> Self::Row;
        fn widen_i16(self, source: &[i16; 8]) -> Self::Row;
        /// One bit per nonzero lane, lane 0 in bit 0.
        fn nonzero_lanes(row: Self::Row) -> u8;
        fn first_lane(row: Self::Row) -> i32;
        /// The lanes of `lo` then `hi`, each clamped to `0..=255`.
        fn narrow_u8_saturating(lo: Self::Row, hi: Self::Row) -> [u8; 16];
    }

    #[cfg(target_arch = "x86_64")]
    impl Lane for I32x8 {
        #[inline(always)]
        fn mul(self, k: Self) -> Self {
            self.mul_lo(k)
        }
        #[inline(always)]
        fn sra(self, n: u32) -> Self {
            self.shift_right_arith(n)
        }
        #[inline(always)]
        fn sll(self, n: u32) -> Self {
            self.shift_left(n)
        }
        #[inline(always)]
        fn transpose(rows: [Self; 8]) -> [Self; 8] {
            I32x8::transpose8(rows)
        }
    }

    #[cfg(target_arch = "x86_64")]
    impl Rows for Avx2 {
        type Row = I32x8;
        #[inline(always)]
        fn splat(self, value: i32) -> I32x8 {
            self.i32x8_splat(value)
        }
        #[inline(always)]
        fn load(self, source: &[i32; 8]) -> I32x8 {
            self.i32x8_load(source)
        }
        #[inline(always)]
        fn widen_i16(self, source: &[i16; 8]) -> I32x8 {
            self.i32x8_widen_i16(source)
        }
        #[inline(always)]
        fn nonzero_lanes(row: I32x8) -> u8 {
            row.nonzero_lanes()
        }
        #[inline(always)]
        fn first_lane(row: I32x8) -> i32 {
            row.to_array()[0]
        }
        #[inline(always)]
        fn narrow_u8_saturating(lo: I32x8, hi: I32x8) -> [u8; 16] {
            I32x8::narrow_u8_saturating(lo, hi)
        }
    }

    #[cfg(target_arch = "aarch64")]
    impl Lane for tenta_cpu_simd::neon_pixel::I32x8 {
        #[inline(always)]
        fn mul(self, k: Self) -> Self {
            self.mul_lo(k)
        }
        #[inline(always)]
        fn sra(self, n: u32) -> Self {
            self.shift_right_arith(n)
        }
        #[inline(always)]
        fn sll(self, n: u32) -> Self {
            self.shift_left(n)
        }
        #[inline(always)]
        fn transpose(rows: [Self; 8]) -> [Self; 8] {
            Self::transpose8(rows)
        }
    }

    #[cfg(target_arch = "aarch64")]
    impl Rows for Neon {
        type Row = tenta_cpu_simd::neon_pixel::I32x8;
        #[inline(always)]
        fn splat(self, value: i32) -> Self::Row {
            self.i32x8_splat(value)
        }
        #[inline(always)]
        fn load(self, source: &[i32; 8]) -> Self::Row {
            self.i32x8_load(source)
        }
        #[inline(always)]
        fn widen_i16(self, source: &[i16; 8]) -> Self::Row {
            self.i32x8_widen_i16(source)
        }
        #[inline(always)]
        fn nonzero_lanes(row: Self::Row) -> u8 {
            row.nonzero_lanes()
        }
        #[inline(always)]
        fn first_lane(row: Self::Row) -> i32 {
            row.to_array()[0]
        }
        #[inline(always)]
        fn narrow_u8_saturating(lo: Self::Row, hi: Self::Row) -> [u8; 16] {
            Self::Row::narrow_u8_saturating(lo, hi)
        }
    }

    #[cfg(target_arch = "x86_64")]
    impl Lane for I32x16 {
        #[inline(always)]
        fn mul(self, k: Self) -> Self {
            self.mul_lo(k)
        }
        #[inline(always)]
        fn sra(self, n: u32) -> Self {
            self.shift_right_arith(n)
        }
        #[inline(always)]
        fn sll(self, n: u32) -> Self {
            self.shift_left(n)
        }
        #[inline(always)]
        fn transpose(rows: [Self; 8]) -> [Self; 8] {
            I32x16::transpose8_halves(rows)
        }
    }

    /// The annex §C.1 constants and roundings as lanes.
    pub(super) struct Constants<L> {
        zero: L,
        c2217: L,
        m7567: L,
        c3135: L,
        c4816: L,
        m3685: L,
        m10497: L,
        m8034: L,
        m1597: L,
        c6149: L,
        c12586: L,
        c8410: L,
        c1223: L,
        column_round: L,
        row_round: L,
    }

    impl<L: Lane> Constants<L> {
        #[inline(always)]
        pub(super) fn new(splat: impl Fn(i32) -> L) -> Self {
            Self {
                zero: splat(0),
                c2217: splat(2217),
                m7567: splat(-7567),
                c3135: splat(3135),
                c4816: splat(4816),
                m3685: splat(-3685),
                m10497: splat(-10497),
                m8034: splat(-8034),
                m1597: splat(-1597),
                c6149: splat(6149),
                c12586: splat(12586),
                c8410: splat(8410),
                c1223: splat(1223),
                column_round: splat(COLUMN_ROUND),
                row_round: splat(ROW_ROUND),
            }
        }
    }

    /// Annex §C.1: one pass over eight registers, each lane its own column (or row).
    #[inline(always)]
    fn pass<L: Lane>(v: [L; 8], k: &Constants<L>, round: L, shift: u32) -> [L; 8] {
        let [x0, x1, x2, x3, x4, x5, x6, x7] = v;
        let p = (x2 + x6).mul(k.c2217);
        let t2 = p + x6.mul(k.m7567);
        let t3 = p + x2.mul(k.c3135);
        let t0 = (x0 + x4).sll(12);
        let t1 = (x0 - x4).sll(12);
        let e0 = t0 + t3 + round;
        let e3 = t0 - t3 + round;
        let e1 = t1 + t2 + round;
        let e2 = t1 - t2 + round;
        let s73 = x7 + x3;
        let s51 = x5 + x1;
        let z = (s73 + s51).mul(k.c4816);
        let q71 = z + (x7 + x1).mul(k.m3685);
        let q53 = z + (x5 + x3).mul(k.m10497);
        let q73 = s73.mul(k.m8034);
        let q51 = s51.mul(k.m1597);
        let o1 = x1.mul(k.c6149) + (q71 + q51);
        let o3 = x3.mul(k.c12586) + (q53 + q73);
        let o5 = x5.mul(k.c8410) + (q53 + q51);
        let o7 = x7.mul(k.c1223) + (q71 + q73);
        [
            (e0 + o1).sra(shift),
            (e1 + o3).sra(shift),
            (e2 + o5).sra(shift),
            (e3 + o7).sra(shift),
            (e3 - o7).sra(shift),
            (e2 - o5).sra(shift),
            (e1 - o3).sra(shift),
            (e0 - o1).sra(shift),
        ]
    }

    /// Annex §C.2: the column pass over the block's rows (each lane a column), the transpose, the
    /// row pass, the transpose back: output rows, not yet clamped. `SPARSE`: rows 4–7 are zero
    /// (the caller loads them so), hence so are columns 4–7 of the column pass's result, and the
    /// row pass is given those zeros as constants.
    #[inline(always)]
    pub(super) fn transform<L: Lane, const SPARSE: bool>(rows: [L; 8], k: &Constants<L>) -> [L; 8] {
        let rows = if SPARSE {
            let [r0, r1, r2, r3, ..] = rows;
            [r0, r1, r2, r3, k.zero, k.zero, k.zero, k.zero]
        } else {
            rows
        };
        let columns = L::transpose(pass(rows, k, k.column_round, 10));
        let columns = if SPARSE {
            let [c0, c1, c2, c3, ..] = columns;
            [c0, c1, c2, c3, k.zero, k.zero, k.zero, k.zero]
        } else {
            columns
        };
        L::transpose(pass(columns, k, k.row_round, 17))
    }

    /// How a block is computed once its kernel is chosen.
    pub(super) enum Plan {
        /// Every sample is this value.
        Dc(u8),
        /// The full transform; `sparse` for the 4 × 4 kernel.
        Transform { sparse: bool },
    }

    /// The `[-1, -1, -1, -1, 0, 0, 0, 0]` mask of a row's first four lanes, and the mask of every
    /// lane but the first.
    const FIRST_FOUR: [i32; 8] = [-1, -1, -1, -1, 0, 0, 0, 0];
    const AFTER_FIRST: [i32; 8] = [0, -1, -1, -1, -1, -1, -1, -1];

    /// A sequential block's plan for `kernel` (annex §C.4), deciding the full-or-DC choice on its
    /// coefficients.
    #[inline(always)]
    pub(super) fn plan_sequential<T: Rows>(t: T, x: &[i32; 64], kernel: super::IdctKernel) -> Plan {
        match kernel {
            super::IdctKernel::Dc => Plan::Dc(dc_sample(x[0])),
            super::IdctKernel::Full => Plan::Transform { sparse: true },
            super::IdctKernel::FullOrDc => match plan_rows(t, &rows_i32(t, x, false)) {
                Some(v) => Plan::Dc(v),
                None => Plan::Transform { sparse: false },
            },
        }
    }

    /// `Some(the DC sample)` when every AC coefficient of the block whose rows are `rows` is zero.
    #[inline(always)]
    pub(super) fn plan_rows<T: Rows>(t: T, rows: &[T::Row; 8]) -> Option<u8> {
        let [r0, r1, r2, r3, r4, r5, r6, r7] = *rows;
        let ac = (r0 & t.load(&AFTER_FIRST)) | r1 | r2 | r3 | r4 | r5 | r6 | r7;
        (T::nonzero_lanes(ac) == 0).then(|| dc_sample(T::first_lane(r0)))
    }

    /// The rows of a block of dequantised coefficients; for the 4 × 4 kernel only the top-left
    /// 4 × 4 (the rest zero, as the scalar 4 × 4 kernel leaves it out).
    #[inline(always)]
    pub(super) fn rows_i32<T: Rows>(t: T, x: &[i32; 64], sparse: bool) -> [T::Row; 8] {
        let zero = t.splat(0);
        let first_four = t.load(&FIRST_FOUR);
        let mut rows = [zero; 8];
        for (r, (slot, source)) in rows.iter_mut().zip(x.as_chunks::<8>().0).enumerate() {
            let row = t.load(source);
            *slot = match (sparse, r < 4) {
                (false, _) => row,
                (true, true) => row & first_four,
                (true, false) => zero,
            };
        }
        rows
    }

    /// The quantisation table's rows.
    #[inline(always)]
    pub(super) fn rows_quant<T: Rows>(t: T, quant: &[i32; 64]) -> [T::Row; 8] {
        let mut rows = [t.splat(0); 8];
        for (slot, source) in rows.iter_mut().zip(quant.as_chunks::<8>().0) {
            *slot = t.load(source);
        }
        rows
    }

    /// A progressive block's rows dequantised: `int32(c) × Q[n]`.
    #[inline(always)]
    pub(super) fn rows_dequantised<T: Rows>(
        t: T,
        coefficients: &[i16; 64],
        quant: &[T::Row; 8],
    ) -> [T::Row; 8] {
        let mut rows = [t.splat(0); 8];
        for ((slot, source), q) in rows
            .iter_mut()
            .zip(coefficients.as_chunks::<8>().0)
            .zip(quant)
        {
            *slot = t.widen_i16(source).mul(*q);
        }
        rows
    }

    /// The eight output rows of one block, clamped, into `out` at `at`, rows `stride` apart.
    #[inline(always)]
    pub(super) fn store<T: Rows>(rows: [T::Row; 8], out: &mut [u8], at: usize, stride: usize) {
        let [r0, r1, r2, r3, r4, r5, r6, r7] = rows;
        let pairs = [
            T::narrow_u8_saturating(r0, r1),
            T::narrow_u8_saturating(r2, r3),
            T::narrow_u8_saturating(r4, r5),
            T::narrow_u8_saturating(r6, r7),
        ];
        for (p, bytes) in pairs.iter().enumerate() {
            let (upper, lower) = bytes.split_at(8);
            for (r, line) in [(2 * p, upper), (2 * p + 1, lower)] {
                let start = at + r * stride;
                if let Some(slot) = out.get_mut(start..start + 8) {
                    slot.copy_from_slice(line);
                }
            }
        }
    }

    /// Blocks that need the transform, two at a time in the halves of 16-lane registers; an odd
    /// last block runs alone in 8 lanes.
    #[cfg(target_arch = "x86_64")]
    pub(super) struct Pairs {
        t: Avx512,
        wide: Constants<I32x16>,
        narrow: Constants<I32x8>,
        pending: Option<([I32x8; 8], bool, usize)>,
    }

    #[cfg(target_arch = "x86_64")]
    impl Pairs {
        #[inline(always)]
        pub(super) fn new(t: Avx512) -> Self {
            let narrow = t.avx2();
            Self {
                t,
                wide: Constants::new(|v| t.i32x16_splat(v)),
                narrow: Constants::new(|v| narrow.i32x8_splat(v)),
                pending: None,
            }
        }

        /// A block's rows (already masked when `sparse`), to be written at `at`.
        #[inline(always)]
        pub(super) fn push(
            &mut self,
            rows: [I32x8; 8],
            sparse: bool,
            at: usize,
            out: &mut [u8],
            stride: usize,
        ) {
            let Some((first, first_sparse, first_at)) = self.pending.take() else {
                self.pending = Some((rows, sparse, at));
                return;
            };
            let mut joined = [self.wide.zero; 8];
            for ((slot, a), b) in joined.iter_mut().zip(first).zip(rows) {
                *slot = self.t.i32x16_join(a, b);
            }
            // The 4 × 4 kernel equals the full one on its masked rows, so a pair takes the sparse
            // form only when both are sparse.
            let samples = if first_sparse && sparse {
                transform::<_, true>(joined, &self.wide)
            } else {
                transform::<_, false>(joined, &self.wide)
            };
            for (r, row) in samples.iter().enumerate() {
                let bytes = row.narrow_u8_saturating();
                let (a, b) = bytes.split_at(8);
                for (start, line) in [(first_at + r * stride, a), (at + r * stride, b)] {
                    if let Some(slot) = out.get_mut(start..start + 8) {
                        slot.copy_from_slice(line);
                    }
                }
            }
        }

        /// The odd block left, if any.
        #[inline(always)]
        pub(super) fn finish(mut self, out: &mut [u8], stride: usize) {
            if let Some((rows, sparse, at)) = self.pending.take() {
                let samples = if sparse {
                    transform::<_, true>(rows, &self.narrow)
                } else {
                    transform::<_, false>(rows, &self.narrow)
                };
                store::<Avx2>(samples, out, at, stride);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tenta_cpu_simd::Isa;

    fn stream(seed: u64) -> impl FnMut() -> u64 {
        let mut state = seed;
        move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        }
    }

    /// A coefficient of one of several regimes: photographic, dequantised 16-bit extremes where the
    /// 32-bit arithmetic wraps, any 32-bit value, mostly zero.
    fn coefficient(r: u64, regime: u64) -> i32 {
        match regime % 5 {
            0 => ((r % 2048) as i32 - 1024) >> ((r >> 40) % 8),
            1 => (r as i32) >> (r >> 59),
            2 => ((r % 65536) as i32 - 32768) * ((r >> 32) % 256) as i32,
            3 => r as i32,
            _ => {
                if r.is_multiple_of(7) {
                    (r >> 8) as i32
                } else {
                    0
                }
            }
        }
    }

    fn levels() -> impl Iterator<Item = Isa> {
        let isa = Isa::detect();
        isa.available_levels()
            .filter_map(move |level| isa.restricted_to(level))
    }

    #[test]
    fn the_inverse_dct_rows_equal_the_scalar_definition_at_every_level() {
        let mut next = stream(0x9E37_79B9_7F4A_7C15);
        for round in 0..3_000_u64 {
            let width = 1 + (next() % 9) as usize;
            let mut blocks: Vec<[i32; 64]> = (0..width)
                .map(|_| std::array::from_fn(|_| coefficient(next(), round)))
                .collect();
            // Counts across the three kernels; the 4 × 4 and DC kernels see garbage outside what
            // they read, which they must ignore exactly as the scalar code does.
            let counts: Vec<u8> = (0..width).map(|_| (next() % 65) as u8).collect();
            for (x, n) in blocks.iter_mut().zip(&counts) {
                if next().is_multiple_of(3) {
                    x[1..].fill(0);
                }
                if *n > 10 && next().is_multiple_of(2) {
                    x[1..].fill(0);
                }
            }
            let stride = 8 * width + (next() % 5) as usize;
            let mut expected = vec![0x5A_u8; stride * 8];
            let mut expected_blocks = blocks.clone();
            SequentialRow {
                blocks: &mut expected_blocks,
                counts: &counts,
                out: &mut expected,
                at: 0,
                stride,
            }
            .scalar();
            for isa in levels() {
                let mut out = vec![0x5A_u8; stride * 8];
                let mut copy = blocks.clone();
                isa.dispatch(SequentialRow {
                    blocks: &mut copy,
                    counts: &counts,
                    out: &mut out,
                    at: 0,
                    stride,
                });
                assert_eq!(out, expected, "round {round} {:?}", isa.level());
                assert_eq!(copy, expected_blocks, "cleared: round {round}");
            }
            let planes: Vec<[i16; 64]> = (0..width)
                .map(|_| {
                    let sparse = next().is_multiple_of(2);
                    std::array::from_fn(|i| {
                        if sparse && i > 0 {
                            0
                        } else {
                            coefficient(next(), round) as i16
                        }
                    })
                })
                .collect();
            let quant: [i32; 64] =
                std::array::from_fn(|_| (next() % 65536) as i32 >> (next() % 16));
            let mut expected = vec![0xA5_u8; stride * 8];
            ProgressiveRow {
                blocks: &planes,
                quant: &quant,
                out: &mut expected,
                at: 0,
                stride,
            }
            .scalar();
            for isa in levels() {
                let mut out = vec![0xA5_u8; stride * 8];
                isa.dispatch(ProgressiveRow {
                    blocks: &planes,
                    quant: &quant,
                    out: &mut out,
                    at: 0,
                    stride,
                });
                assert_eq!(out, expected, "progressive round {round} {:?}", isa.level());
            }
        }
    }

    #[test]
    fn upsampling_and_colour_equal_the_scalar_definitions_at_every_level() {
        use super::super::output::ColourModel;
        let mut next = stream(0x2545_F491_4F6C_DD1D);
        for width in (0..140).chain([255, 256, 257, 1023, 4097]) {
            for _ in 0..4 {
                let row = |next: &mut dyn FnMut() -> u64| -> Vec<u8> {
                    let flat = next().is_multiple_of(4);
                    (0..width)
                        .map(|_| if flat { 255 } else { next() as u8 })
                        .collect()
                };
                let (a, b, c) = (row(&mut next), row(&mut next), row(&mut next));
                let mut expected = vec![7_u8; 2 * width + 3];
                vertical(&a, &b, &mut expected);
                for isa in levels() {
                    let mut out = vec![7_u8; 2 * width + 3];
                    isa.dispatch(Vertical {
                        near: &a,
                        far: &b,
                        out: &mut out,
                    });
                    assert_eq!(out, expected, "vertical {width} {:?}", isa.level());
                }
                let mut expected = vec![7_u8; 2 * width + 3];
                horizontal(&a, &mut expected);
                for isa in levels() {
                    let mut out = vec![7_u8; 2 * width + 3];
                    isa.dispatch(Horizontal {
                        input: &a,
                        out: &mut out,
                    });
                    assert_eq!(out, expected, "horizontal {width} {:?}", isa.level());
                }
                for model in [ColourModel::YCbCr, ColourModel::Rgb, ColourModel::Grey] {
                    for n in [width, width.saturating_sub(3)] {
                        let mut expected = vec![9_u8; 3 * width + 2];
                        Colour {
                            model,
                            planes: [&a, &b, &c],
                            n,
                            out: &mut expected,
                        }
                        .scalar();
                        for isa in levels() {
                            let mut out = vec![9_u8; 3 * width + 2];
                            isa.dispatch(Colour {
                                model,
                                planes: [&a, &b, &c],
                                n,
                                out: &mut out,
                            });
                            assert_eq!(out, expected, "{model:?} {width} {n} {:?}", isa.level());
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn colour_covers_every_sample_triple_extreme() {
        use super::super::output::ColourModel;
        // Every (Cb, Cr) pair with luma at its ends and middle, sixteen pixels per row.
        let mut y = Vec::new();
        let mut cb = Vec::new();
        let mut cr = Vec::new();
        for luma in [0_u8, 1, 127, 128, 254, 255] {
            for b in 0..=255_u8 {
                for r in 0..=255_u8 {
                    y.push(luma);
                    cb.push(b);
                    cr.push(r);
                }
            }
        }
        let n = y.len();
        let mut expected = vec![0_u8; 3 * n];
        Colour {
            model: ColourModel::YCbCr,
            planes: [&y, &cb, &cr],
            n,
            out: &mut expected,
        }
        .scalar();
        for isa in levels() {
            let mut out = vec![0_u8; 3 * n];
            isa.dispatch(Colour {
                model: ColourModel::YCbCr,
                planes: [&y, &cb, &cr],
                n,
                out: &mut out,
            });
            assert!(out == expected, "{:?}", isa.level());
        }
    }

    /// Runs one sequential row at every level and compares each with the scalar definition.
    fn assert_sequential_equal(blocks: &[[i32; 64]], counts: &[u8], label: &str) {
        let stride = 8 * blocks.len();
        let mut expected = vec![0x33_u8; stride * 8];
        let mut expected_blocks = blocks.to_vec();
        SequentialRow {
            blocks: &mut expected_blocks,
            counts,
            out: &mut expected,
            at: 0,
            stride,
        }
        .scalar();
        for isa in levels() {
            let mut out = vec![0x33_u8; stride * 8];
            let mut copy = blocks.to_vec();
            isa.dispatch(SequentialRow {
                blocks: &mut copy,
                counts,
                out: &mut out,
                at: 0,
                stride,
            });
            assert_eq!(out, expected, "{label} {:?}", isa.level());
        }
    }

    /// The row pass adds `ROW_ROUND` before its shift by 17, so a constant off by one changes a
    /// sample only when the sum's low 17 bits are all ones, about once in 2^17 samples. The
    /// intermediate values must be odd to get there, which needs several nonzero columns and rows.
    /// This sweeps about 200 thousand small-coefficient blocks (about 13 million samples, about a
    /// hundred boundary hits) in eight- and nine-block rows, pairs of 16 lanes and an odd
    /// block left over; a mutation of any one level's constant fails it.
    #[test]
    fn the_row_rounding_boundary_is_identical_at_every_level() {
        let mut next = stream(0x0123_4567_89AB_CDEF);
        for blocks_per_row in [8_usize, 9] {
            for _ in 0..12_000 {
                let blocks: Vec<[i32; 64]> = (0..blocks_per_row)
                    .map(|_| {
                        let span = 1 + next() % 60;
                        std::array::from_fn(|i| {
                            // Mostly the first three rows and columns, as in photographic blocks.
                            if i % 8 < 3 && i / 8 < 3 || next().is_multiple_of(16) {
                                (next() % (2 * span + 1)) as i32 - span as i32
                            } else {
                                0
                            }
                        })
                    })
                    .collect();
                let counts = vec![64_u8; blocks_per_row];
                assert_sequential_equal(&blocks, &counts, "boundary");
            }
        }
    }

    fn extreme_coefficient(next: &mut dyn FnMut() -> u64, quant: i32) -> i32 {
        let r = next();
        let c: i32 = match r % 6 {
            0 => 2047,
            1 => -2047,
            2 => 32767,
            3 => -32768,
            4 => 0,
            _ => ((r >> 8) % 4095) as i32 - 2047,
        };
        c.wrapping_mul(quant)
    }

    fn extreme_idct_round(next: &mut dyn FnMut() -> u64, round: u64) {
        let width = 1 + (next() % 11) as usize;
        let quant: [i32; 64] = std::array::from_fn(|_| match round % 3 {
            0 => 65535,
            1 => 1 + (next() % 65535) as i32,
            _ => {
                if next().is_multiple_of(2) {
                    65535
                } else {
                    1
                }
            }
        });
        let mut blocks: Vec<[i32; 64]> = (0..width)
            .map(|_| std::array::from_fn(|i| extreme_coefficient(next, quant[i])))
            .collect();
        let counts: Vec<u8> = (0..width)
            .map(|_| match next() % 5 {
                0 => 0,
                1 => 1,
                2 => 10,
                3 => 11,
                _ => (next() % 65) as u8,
            })
            .collect();
        for x in &mut blocks {
            if next().is_multiple_of(4) {
                x[1..].fill(0);
            }
        }
        let at = (next() % 7) as usize;
        let stride = 8 * width + (next() % 3) as usize;
        // Sometimes a short output that clips the last rows and columns.
        let len = if next().is_multiple_of(4) {
            at + stride * 7 + (next() % 8) as usize
        } else {
            at + stride * 8 + 8
        };
        let mut expected = vec![0x33_u8; len];
        let mut expected_blocks = blocks.clone();
        SequentialRow {
            blocks: &mut expected_blocks,
            counts: &counts,
            out: &mut expected,
            at,
            stride,
        }
        .scalar();
        for isa in levels() {
            let mut out = vec![0x33_u8; len];
            let mut copy = blocks.clone();
            isa.dispatch(SequentialRow {
                blocks: &mut copy,
                counts: &counts,
                out: &mut out,
                at,
                stride,
            });
            assert_eq!(out, expected, "sequential round {round} {:?}", isa.level());
            assert_eq!(copy, expected_blocks, "cleared: round {round}");
        }
        let planes: Vec<[i16; 64]> = (0..width)
            .map(|_| {
                let dc_only = next().is_multiple_of(3);
                std::array::from_fn(|i| {
                    if dc_only && i > 0 {
                        0
                    } else {
                        match next() % 5 {
                            0 => i16::MAX,
                            1 => i16::MIN,
                            2 => 2047,
                            3 => -2047,
                            _ => next() as i16,
                        }
                    }
                })
            })
            .collect();
        let mut expected = vec![0x44_u8; len];
        ProgressiveRow {
            blocks: &planes,
            quant: &quant,
            out: &mut expected,
            at,
            stride,
        }
        .scalar();
        for isa in levels() {
            let mut out = vec![0x44_u8; len];
            isa.dispatch(ProgressiveRow {
                blocks: &planes,
                quant: &quant,
                out: &mut out,
                at,
                stride,
            });
            assert_eq!(out, expected, "progressive round {round} {:?}", isa.level());
        }
    }

    #[test]
    fn the_inverse_dct_of_extreme_coefficients_is_identical_at_every_level() {
        let mut next = stream(0xDEAD_BEEF_1234_5678);
        for round in 0..2_000_u64 {
            extreme_idct_round(&mut next, round);
        }
    }

    #[test]
    #[ignore = "long randomized variant; run with --ignored"]
    fn the_inverse_dct_of_extreme_coefficients_is_identical_at_every_level_long() {
        let mut next = stream(0xDEAD_BEEF_1234_5678);
        for round in 0..200_000_u64 {
            extreme_idct_round(&mut next, round);
        }
    }

    fn filter_and_colour_width(next: &mut dyn FnMut() -> u64, width: usize, trials: u64) {
        use super::super::output::ColourModel;
        for trial in 0..trials {
            let plane = |next: &mut dyn FnMut() -> u64, w: usize| -> Vec<u8> {
                match next() % 4 {
                    0 => vec![255; w],
                    1 => vec![0; w],
                    2 => (0..w).map(|i| if i % 2 == 0 { 0 } else { 255 }).collect(),
                    _ => (0..w).map(|_| next() as u8).collect(),
                }
            };
            let a = plane(next, width);
            // Planes of possibly different lengths.
            let width_b = if trial % 3 == 0 {
                width.saturating_sub((next() % 20) as usize)
            } else {
                width
            };
            let b = plane(next, width_b);
            let width_c = width + (next() % 3) as usize;
            let c = plane(next, width_c);
            for len in [
                2 * width,
                (2 * width).saturating_sub(1),
                (2 * width).saturating_sub(17),
                2 * width + 5,
            ] {
                let mut expected = vec![7_u8; len];
                vertical(&a, &b, &mut expected);
                for isa in levels() {
                    let mut out = vec![7_u8; len];
                    isa.dispatch(Vertical {
                        near: &a,
                        far: &b,
                        out: &mut out,
                    });
                    assert_eq!(out, expected, "vertical {width} {len} {:?}", isa.level());
                }
                let mut expected = vec![7_u8; len];
                horizontal(&a, &mut expected);
                for isa in levels() {
                    let mut out = vec![7_u8; len];
                    isa.dispatch(Horizontal {
                        input: &a,
                        out: &mut out,
                    });
                    assert_eq!(out, expected, "horizontal {width} {len} {:?}", isa.level());
                }
            }
            for model in [ColourModel::YCbCr, ColourModel::Rgb, ColourModel::Grey] {
                for n in [width, width + 5, width.saturating_sub(1), width / 2] {
                    for len in [3 * width, (3 * width).saturating_sub(2), 3 * width + 4] {
                        let mut expected = vec![9_u8; len];
                        Colour {
                            model,
                            planes: [&a, &b, &c],
                            n,
                            out: &mut expected,
                        }
                        .scalar();
                        for isa in levels() {
                            let mut out = vec![9_u8; len];
                            isa.dispatch(Colour {
                                model,
                                planes: [&a, &b, &c],
                                n,
                                out: &mut out,
                            });
                            assert_eq!(
                                out,
                                expected,
                                "{model:?} width {width} n {n} len {len} {:?}",
                                isa.level()
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn odd_widths_and_short_outputs_are_identical_at_every_level() {
        let mut next = stream(0x1357_9BDF_2468_ACE0);
        for width in 0..=200_usize {
            filter_and_colour_width(&mut next, width, 4);
        }
    }

    #[test]
    #[ignore = "long randomized variant; run with --ignored"]
    fn odd_widths_and_short_outputs_are_identical_at_every_level_long() {
        let mut next = stream(0x1357_9BDF_2468_ACE0);
        for width in 0..=200_usize {
            filter_and_colour_width(&mut next, width, 20);
        }
    }
}
