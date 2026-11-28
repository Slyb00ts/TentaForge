// =============================================================================
// File: resize.rs
// Description: `resize-q8` v1 (processors.md §3.3): TentaFlow's one resizer, a half-pixel bilinear plan in binary64 with Q8 integer weights, a horizontal pass into u8 rows (only the rows the vertical pass reads), then a vertical pass; its two passes as kernels dispatched through `tenta-cpu-simd`, the same bits at every level.
// Example: let small = resize_q8(&rgb, 1280, 720, 640, 640)?;
// =============================================================================

#[cfg(target_arch = "aarch64")]
use tenta_cpu_simd::Neon;
#[cfg(target_arch = "x86_64")]
use tenta_cpu_simd::{Avx2, Avx512};
use tenta_cpu_simd::{Isa, SimdKernel};

use crate::refusal::TensorProcessorRefusal;

use crate::frame::{FrameFormat, frame_length};

/// One destination index of an axis: the left source index and the right weight in `[0, 256]`.
/// The right source index is `min(left + 1, src − 1)`, so it is not stored.
#[derive(Clone, Copy, Debug)]
struct Tap {
    left: usize,
    right_weight: u32,
}

/// The plan for one axis, mapping `src` pixels to `dst` pixels (§3.3). `left` never decreases
/// with the destination index, which is what lets the vertical pass keep only two rows.
fn axis_plan(src: usize, dst: usize) -> impl Iterator<Item = Tap> {
    let scale = src as f64 / dst as f64;
    let last = src.saturating_sub(1);
    (0..dst).map(move |d| {
        let mut position = (d as f64 + 0.5) * scale - 0.5;
        if position < 0.0 {
            position = 0.0;
        }
        let left = position.floor();
        let fraction = position - left;
        // Round half away from zero (`f64::round`), as TentaFlow writes it. `fraction · 256`
        // is a multiple of 2⁻⁴⁵ here, so this equals the oracle's `floor(v + 0.5)`.
        let right_weight = (fraction * 256.0).round().clamp(0.0, 256.0) as u32;
        Tap {
            left: (left as usize).min(last),
            right_weight,
        }
    })
}

/// `(a · w_left + b · w_right + 128) ≫ 8`, the one blend of both passes.
#[inline(always)]
pub(crate) fn blend(a: u8, b: u8, right_weight: u32) -> u8 {
    let left_weight = 256 - right_weight;
    // At most (255 · 256 + 128) ≫ 8 = 255.
    ((u32::from(a) * left_weight + u32::from(b) * right_weight + 128) >> 8) as u8
}

/// **One axis of the plan as the kernels read it** (TF-P02-080 prepare): for each destination
/// index its left source index, its right source index `min(left + 1, src − 1)` and its right
/// weight (at most 256). The same numbers as [`axis_plan`], with the right index computed.
pub(crate) fn axis_taps(src: usize, dst: usize) -> impl Iterator<Item = (usize, usize, u16)> {
    let last = src.saturating_sub(1);
    // The weight is at most 256.
    axis_plan(src, dst)
        .map(move |tap| (tap.left, (tap.left + 1).min(last), tap.right_weight as u16))
}

/// **The horizontal pass's taps over a row of packed pixels**: for each destination pixel the
/// byte offsets of its two source pixels in the row, and its right weight repeated in both 16-bit
/// halves (`w · 0x0001_0001`, the form the vector bodies spread over a pixel's bytes).
#[derive(Clone, Debug, Default)]
pub(crate) struct ColumnTaps {
    a: Vec<i32>,
    b: Vec<i32>,
    w: Vec<i32>,
    /// Per group of eight taps: whether every right pixel directly follows its left one
    /// (`b = a + 3`), so one eight-byte read holds both.
    adjacent: Vec<bool>,
}

/// The bytes [`ColumnTaps`] of `dst` destination pixels hold.
#[must_use]
pub(crate) const fn column_taps_bytes(dst: u64) -> u64 {
    12 * dst + dst.div_ceil(8)
}

impl ColumnTaps {
    /// Taps of `count` destination pixels, `tap(d)` giving each one's left and right source pixel
    /// index in the row and its right weight; `None` when an allocation is refused or a tap is
    /// missing or out of the 32-bit offset range.
    pub(crate) fn new(
        count: usize,
        mut tap: impl FnMut(usize) -> Option<(usize, usize, u16)>,
    ) -> Option<ColumnTaps> {
        let mut taps = ColumnTaps::default();
        taps.a.try_reserve_exact(count).ok()?;
        taps.b.try_reserve_exact(count).ok()?;
        taps.w.try_reserve_exact(count).ok()?;
        taps.adjacent.try_reserve_exact(count.div_ceil(8)).ok()?;
        for d in 0..count {
            let (a, b, w) = tap(d)?;
            taps.a.push(i32::try_from(a.checked_mul(3)?).ok()?);
            taps.b.push(i32::try_from(b.checked_mul(3)?).ok()?);
            taps.w.push(i32::from(w.min(256)) * 0x0001_0001);
        }
        for (a, b) in taps.a.chunks(8).zip(taps.b.chunks(8)) {
            taps.adjacent
                .push(a.iter().zip(b).all(|(a, b)| a.checked_add(3) == Some(*b)));
        }
        Some(taps)
    }
}

/// The scalar horizontal pass of taps `from..` into `out` (three bytes per tap): the
/// definition every vector body is held to.
#[inline(always)]
fn horizontal_scalar(source: &[u8], taps: &ColumnTaps, out: &mut [u8], from: usize) {
    let pixels = out.as_chunks_mut::<3>().0.iter_mut().skip(from);
    let offsets = taps.a.iter().zip(&taps.b).zip(&taps.w).skip(from);
    for (pixel, ((a, b), w)) in pixels.zip(offsets) {
        // `w` holds the weight in each 16-bit half; the weight is at most 256.
        let weight = (*w & 0x1FF) as u32;
        let (a, b) = (*a as usize, *b as usize);
        let (Some(x), Some(y)) = (source.get(a..a + 3), source.get(b..b + 3)) else {
            continue;
        };
        for ((o, x), y) in pixel.iter_mut().zip(x).zip(y) {
            *o = blend(*x, *y, weight);
        }
    }
}

/// **The horizontal pass of one row** (§3.3): `out` (three bytes per tap) from the packed pixels
/// of `source` at the taps' offsets. `source` starts at the row's first byte and may run on past
/// the row: the vector bodies read four bytes per pixel, so a pixel whose fourth byte is past
/// `source` is computed by the scalar body. Every level computes [`blend`] on the same operands.
pub(crate) struct HorizontalTaps<'a> {
    pub(crate) source: &'a [u8],
    pub(crate) taps: &'a ColumnTaps,
    pub(crate) out: &'a mut [u8],
}

impl SimdKernel for HorizontalTaps<'_> {
    type Output = ();

    #[inline(always)]
    fn scalar(self) {
        horizontal_scalar(self.source, self.taps, self.out, 0);
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx2(self, t: Avx2) {
        use tenta_cpu_simd::x86_pixel::I16x16;
        // The bytes of the left pixel (0–2) and of the right one (3–5) of an eight-byte read, in
        // 16-bit lanes, for the two reads of each 128-bit half; the fourth lane of each pixel is
        // zero.
        const LEFT: [u8; 16] = [
            0, 0x80, 1, 0x80, 2, 0x80, 0x80, 0x80, 8, 0x80, 9, 0x80, 10, 0x80, 0x80, 0x80,
        ];
        const RIGHT: [u8; 16] = [
            3, 0x80, 4, 0x80, 5, 0x80, 0x80, 0x80, 11, 0x80, 12, 0x80, 13, 0x80, 0x80, 0x80,
        ];
        let (source, taps) = (self.source, self.taps);
        let k256 = t.i16x16_splat(256);
        let k128 = t.i16x16_splat(128);
        // `(x · (256 − w) + y · w + 128) ≫ 8` in 16-bit lanes; every partial sum is at most
        // 255 · 256 + 128 < 2¹⁶, so the wrapping lanes hold it exactly.
        let blend = |x: I16x16, y: I16x16, w: I16x16| {
            (x.mul_lo(k256 - w) + y.mul_lo(w) + k128).shift_right_logical(8)
        };
        let groups = taps
            .a
            .as_chunks::<8>()
            .0
            .iter()
            .zip(taps.b.as_chunks::<8>().0)
            .zip(taps.w.as_chunks::<8>().0)
            .zip(&taps.adjacent);
        let (chunks, _) = self.out.as_chunks_mut::<24>();
        let mut done = 0;
        for (out, (((a, b), w), adjacent)) in chunks.iter_mut().zip(groups) {
            let weights = t.i32x8_load(w);
            let pair = |half: &[i32]| half.first_chunk::<4>().copied().unwrap_or([0; 4]);
            let (low, high) = a.split_at(4);
            let reads = if *adjacent {
                t.i64x4_gather_u8x8(source, &pair(low))
                    .zip(t.i64x4_gather_u8x8(source, &pair(high)))
            } else {
                None
            };
            if let Some((r0, r1)) = reads {
                // One read per pixel holds both of its source pixels.
                let w0 = weights.permute(&[0, 0, 1, 1, 2, 2, 3, 3]).as_i16();
                let w1 = weights.permute(&[4, 4, 5, 5, 6, 6, 7, 7]).as_i16();
                let p0 = blend(r0.select_bytes(&LEFT), r0.select_bytes(&RIGHT), w0);
                let p1 = blend(r1.select_bytes(&LEFT), r1.select_bytes(&RIGHT), w1);
                *out = I16x16::pack_u8_saturating(p0, p1)
                    .permute(&[0, 1, 4, 5, 2, 3, 6, 7])
                    .low_three_bytes();
            } else if let (Some(x), Some(y)) = (
                t.i32x8_gather_u8x4(source, a),
                t.i32x8_gather_u8x4(source, b),
            ) {
                let [w0, w1] = weights.repeat_halves();
                let [x0, x1] = x.widen_bytes();
                let [y0, y1] = y.widen_bytes();
                *out = I16x16::pack_u8_saturating(blend(x0, y0, w0), blend(x1, y1, w1))
                    .low_three_bytes();
            } else {
                // A pixel at the very end of `source`: this group is computed by the scalar body.
                let group = TapGroup { a, b, w };
                group.scalar(source, out);
            }
            done += 8;
        }
        horizontal_scalar(source, taps, self.out, done);
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx512(self, t: Avx512) {
        // The gathers dominate and Zen 4 splits 512-bit work: the AVX2 body.
        self.avx2(t.avx2());
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn neon(self, t: Neon) {
        // NEON has no gather: each tap's two source pixels are read as four bytes each into a
        // group's lanes (pixel `j` in lanes `4 j ..= 4 j + 3`), blended as the AVX2 body blends,
        // and the fourth byte of each pixel dropped.
        use tenta_cpu_simd::neon_pixel::I16x16;
        let (source, taps) = (self.source, self.taps);
        let k256 = t.i16x16_splat(256);
        let k128 = t.i16x16_splat(128);
        let blend = |x: I16x16, y: I16x16, w: I16x16| {
            (x.mul_lo(k256 - w) + y.mul_lo(w) + k128).shift_right_logical(8)
        };
        let read = |offset: i32| {
            source
                .get(usize::try_from(offset).ok()?..)
                .and_then(<[u8]>::first_chunk::<4>)
                .copied()
        };
        let groups = taps
            .a
            .as_chunks::<8>()
            .0
            .iter()
            .zip(taps.b.as_chunks::<8>().0)
            .zip(taps.w.as_chunks::<8>().0);
        let (chunks, _) = self.out.as_chunks_mut::<24>();
        let mut done = 0;
        for (out, ((a, b), w)) in chunks.iter_mut().zip(groups) {
            let mut x = [[0_u8; 4]; 8];
            let mut y = [[0_u8; 4]; 8];
            let mut weights = [[0_i16; 4]; 8];
            let mut whole = true;
            for (((a, b), w), ((x, y), weights)) in a
                .iter()
                .zip(b)
                .zip(w)
                .zip(x.iter_mut().zip(y.iter_mut()).zip(weights.iter_mut()))
            {
                let (Some(left), Some(right)) = (read(*a), read(*b)) else {
                    whole = false;
                    break;
                };
                (*x, *y) = (left, right);
                // `w` holds the weight (at most 256) in each 16-bit half.
                *weights = [(*w & 0x1FF) as i16; 4];
            }
            if !whole {
                // A pixel at the very end of `source`: this group is computed by the scalar body.
                TapGroup { a, b, w }.scalar(source, out);
                done += 8;
                continue;
            }
            let (x, y, weights) = (x.as_flattened(), y.as_flattened(), weights.as_flattened());
            let mut bytes = [0_u8; 32];
            for ((half, (x, y)), weights) in bytes
                .as_chunks_mut::<16>()
                .0
                .iter_mut()
                .zip(x.as_chunks::<16>().0.iter().zip(y.as_chunks::<16>().0))
                .zip(weights.as_chunks::<16>().0)
            {
                *half = blend(
                    t.i16x16_widen_u8(x),
                    t.i16x16_widen_u8(y),
                    t.i16x16_load(weights),
                )
                .narrow_u8_saturating();
            }
            for (pixel, four) in out
                .as_chunks_mut::<3>()
                .0
                .iter_mut()
                .zip(bytes.as_chunks::<4>().0)
            {
                pixel.copy_from_slice(&four[..3]);
            }
            done += 8;
        }
        horizontal_scalar(source, taps, self.out, done);
    }
}

/// Eight taps of a vector group, for the scalar body of a group the gather refused.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
struct TapGroup<'a> {
    a: &'a [i32; 8],
    b: &'a [i32; 8],
    w: &'a [i32; 8],
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
impl TapGroup<'_> {
    #[inline(always)]
    fn scalar(&self, source: &[u8], out: &mut [u8; 24]) {
        let pixels = out.as_chunks_mut::<3>().0.iter_mut();
        for (pixel, ((a, b), w)) in pixels.zip(self.a.iter().zip(self.b).zip(self.w)) {
            let weight = (*w & 0x1FF) as u32;
            let (a, b) = (*a as usize, *b as usize);
            let (Some(x), Some(y)) = (source.get(a..a + 3), source.get(b..b + 3)) else {
                continue;
            };
            for ((o, x), y) in pixel.iter_mut().zip(x).zip(y) {
                *o = blend(*x, *y, weight);
            }
        }
    }
}

/// **The vertical pass of one row** (§3.3): `out[i] = blend(upper[i], lower[i], weight)` over
/// their common length.
pub(crate) struct BlendRows<'a> {
    pub(crate) upper: &'a [u8],
    pub(crate) lower: &'a [u8],
    pub(crate) weight: u32,
    pub(crate) out: &'a mut [u8],
}

#[inline(always)]
fn blend_rows_scalar(upper: &[u8], lower: &[u8], weight: u32, out: &mut [u8]) {
    for ((o, x), y) in out.iter_mut().zip(upper).zip(lower) {
        *o = blend(*x, *y, weight);
    }
}

impl SimdKernel for BlendRows<'_> {
    type Output = ();

    #[inline(always)]
    fn scalar(self) {
        blend_rows_scalar(self.upper, self.lower, self.weight, self.out);
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx2(self, t: Avx2) {
        let n = self.out.len().min(self.upper.len()).min(self.lower.len());
        let bulk = n - n % 16;
        // The weight is at most 256 (both fit a 16-bit lane).
        let right = self.weight.min(256) as i16;
        let (wl, wr) = (t.i16x16_splat(256 - right), t.i16x16_splat(right));
        let k128 = t.i16x16_splat(128);
        let (out, tail) = self.out.split_at_mut(bulk.min(self.out.len()));
        for ((o, x), y) in out
            .as_chunks_mut::<16>()
            .0
            .iter_mut()
            .zip(self.upper.as_chunks::<16>().0)
            .zip(self.lower.as_chunks::<16>().0)
        {
            let (x, y) = (t.i16x16_widen_u8(x), t.i16x16_widen_u8(y));
            *o = (x.mul_lo(wl) + y.mul_lo(wr) + k128)
                .shift_right_logical(8)
                .narrow_u8_saturating();
        }
        blend_rows_scalar(
            self.upper.get(bulk..).unwrap_or_default(),
            self.lower.get(bulk..).unwrap_or_default(),
            self.weight,
            tail,
        );
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx512(self, t: Avx512) {
        let n = self.out.len().min(self.upper.len()).min(self.lower.len());
        let bulk = n - n % 32;
        let right = self.weight.min(256) as i16;
        let (wl, wr) = (t.i16x32_splat(256 - right), t.i16x32_splat(right));
        let k128 = t.i16x32_splat(128);
        let (out, tail) = self.out.split_at_mut(bulk.min(self.out.len()));
        for ((o, x), y) in out
            .as_chunks_mut::<32>()
            .0
            .iter_mut()
            .zip(self.upper.as_chunks::<32>().0)
            .zip(self.lower.as_chunks::<32>().0)
        {
            let (x, y) = (t.i16x32_widen_u8(x), t.i16x32_widen_u8(y));
            *o = (x.mul_lo(wl) + y.mul_lo(wr) + k128)
                .shift_right_logical(8)
                .narrow_u8_saturating();
        }
        BlendRows {
            upper: self.upper.get(bulk..).unwrap_or_default(),
            lower: self.lower.get(bulk..).unwrap_or_default(),
            weight: self.weight,
            out: tail,
        }
        .avx2(t.avx2());
    }
}

/// Resizes a packed three-channel frame from `sw × sh` to `dw × dh` (§3.3). When the sizes are
/// equal on both axes, the output is an exact copy.
///
/// Every channel is blended the same way, so the stage does not care whether the bytes are R G B
/// or B G R. There is no antialiasing on downscale.
///
/// **Only the source rows the vertical pass reads are passed horizontally** (TF-P02-080 CPU image
/// path, slice A): destination row `d` blends the horizontal passes of source rows `left(d)` and
/// `min(left(d) + 1, sh − 1)`, so at most `2 · dh` of the `sh` rows are ever needed. They are
/// computed when first needed into two row buffers, `left` never decreasing with `d`; every
/// output byte is the same formula on the same operands as passing every row first, so the result
/// is bit-identical to the full two-pass definition while its work and memory no longer grow
/// with the source height. Both passes run as kernels at the CPU's configured level, every level
/// computing the same bits.
///
/// # Errors
/// `FrameExtent` when either image exceeds the frame limits; `FrameLength` when `data` is not
/// `sw · sh · 3` bytes.
pub fn resize_q8(
    data: &[u8],
    sw: usize,
    sh: usize,
    dw: usize,
    dh: usize,
) -> Result<Vec<u8>, TensorProcessorRefusal> {
    resize_q8_at(data, sw, sh, dw, dh, Isa::configured())
}

/// [`resize_q8`] with its kernels at `isa`'s level (tests force each level).
///
/// # Errors
/// As [`resize_q8`].
pub fn resize_q8_at(
    data: &[u8],
    sw: usize,
    sh: usize,
    dw: usize,
    dh: usize,
    isa: Isa,
) -> Result<Vec<u8>, TensorProcessorRefusal> {
    let source = frame_length(
        FrameFormat::Rgb8,
        u32::try_from(sw).map_err(|_| TensorProcessorRefusal::FrameExtent)?,
        u32::try_from(sh).map_err(|_| TensorProcessorRefusal::FrameExtent)?,
    )?;
    let destination = frame_length(
        FrameFormat::Rgb8,
        u32::try_from(dw).map_err(|_| TensorProcessorRefusal::FrameExtent)?,
        u32::try_from(dh).map_err(|_| TensorProcessorRefusal::FrameExtent)?,
    )?;
    if u64::try_from(data.len()).ok() != Some(source) {
        return Err(TensorProcessorRefusal::FrameLength);
    }
    let line = dw
        .checked_mul(3)
        .ok_or(TensorProcessorRefusal::FrameExtent)?;
    let destination_length =
        usize::try_from(destination).map_err(|_| TensorProcessorRefusal::FrameExtent)?;
    if (sw, sh) == (dw, dh) {
        return Ok(data.to_vec());
    }
    let mut taps = axis_taps(sw, dw);
    let columns =
        ColumnTaps::new(dw, |_| taps.next()).ok_or(TensorProcessorRefusal::FrameExtent)?;
    let row_bytes = sw * 3;
    // `upper` holds the horizontal pass of source row `upper_at`, `lower` that of `lower_at`.
    let mut upper = vec![0_u8; line];
    let mut lower = vec![0_u8; line];
    let (mut upper_at, mut lower_at) = (None, None);
    let mut resized = vec![0_u8; destination_length];
    let pass = |row: usize, out: &mut [u8]| {
        isa.dispatch(HorizontalTaps {
            source: data.get(row * row_bytes..).unwrap_or_default(),
            taps: &columns,
            out,
        });
    };
    for ((top, bottom, weight), out) in axis_taps(sh, dh).zip(resized.chunks_exact_mut(line)) {
        if upper_at != Some(top) {
            if lower_at == Some(top) {
                core::mem::swap(&mut upper, &mut lower);
                lower_at = None;
            } else {
                pass(top, &mut upper);
            }
            upper_at = Some(top);
        }
        if lower_at != Some(bottom) {
            if bottom == top {
                lower.copy_from_slice(&upper);
            } else {
                pass(bottom, &mut lower);
            }
            lower_at = Some(bottom);
        }
        isa.dispatch(BlendRows {
            upper: &upper,
            lower: &lower,
            weight: u32::from(weight),
            out,
        });
    }
    Ok(resized)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plan(src: usize, dst: usize) -> Vec<Tap> {
        axis_plan(src, dst).collect()
    }

    #[test]
    fn the_plan_is_half_pixel_and_clamped() {
        // 2 → 1: position (0.5 · 2) − 0.5 = 0.5, left 0, weight 128.
        let plan1 = plan(2, 1);
        assert_eq!((plan1[0].left, plan1[0].right_weight), (0, 128));
        // 1 → 5: positions below zero become zero, and every index is clamped to the one source
        // pixel (the last position, 0.4, keeps its weight 102 and blends that pixel with itself).
        let plan5 = plan(1, 5);
        assert!(plan5.iter().all(|t| t.left == 0));
        assert_eq!(plan5[4].right_weight, 102);
        // 3 → 2: positions 0.25 and 1.75; the last left index is 1, its right index 2.
        let plan2 = plan(3, 2);
        assert_eq!((plan2[0].left, plan2[0].right_weight), (0, 64));
        assert_eq!((plan2[1].left, plan2[1].right_weight), (1, 192));
        assert_eq!(axis_taps(3, 2).nth(1), Some((1, 2, 192)));
        assert_eq!(axis_taps(1, 5).nth(4), Some((0, 0, 102)));
    }

    #[test]
    fn the_blend_rounds_with_plus_128() {
        // (0 · 128 + 1 · 128 + 128) ≫ 8 = 1: without the +128 it would be 0.
        assert_eq!(blend(0, 1, 128), 1);
        assert_eq!(blend(255, 255, 77), 255);
        assert_eq!(blend(10, 20, 0), 10);
        assert_eq!(blend(10, 20, 256), 20);
    }

    /// A xorshift stream.
    fn stream(seed: u64) -> impl FnMut() -> u64 {
        let mut state = seed;
        move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        }
    }

    /// **Both kernels compute the scalar definition's bits at every level**, on random rows and
    /// arbitrary taps (mirrored, repeated, at both ends of the source, every weight 0–256), at
    /// lengths around the vector widths.
    ///
    /// **Mutations.** Drop the `+ 128`, use `255 − w` for the left weight, or skip the scalar
    /// group of a refused gather: a level differs from the scalar body.
    #[test]
    fn the_resize_kernels_compute_the_same_bits_at_every_level() {
        let isa = Isa::detect();
        let mut next = stream(0x5EED_0F0E_512E);
        for round in 0..3_000 {
            let pixels = 1 + (next() % 90) as usize;
            let source: Vec<u8> = (0..3 * pixels).map(|_| next() as u8).collect();
            let count = (next() % 70) as usize;
            let taps = ColumnTaps::new(count, |d| {
                let (a, b) = match round % 3 {
                    0 => ((next() as usize) % pixels, (next() as usize) % pixels),
                    1 => (pixels - 1 - d % pixels, pixels - 1 - (d + 1) % pixels),
                    _ => (d % pixels, (d % pixels + 1).min(pixels - 1)),
                };
                Some((a, b, (next() % 257) as u16))
            })
            .unwrap();
            let mut expected = vec![0x5A_u8; 3 * count + 5];
            horizontal_scalar(&source, &taps, &mut expected, 0);
            let rows: Vec<u8> = (0..2 * (count + 40)).map(|_| next() as u8).collect();
            let (upper, lower) = rows.split_at(count + 40);
            let weight = (next() % 257) as u32;
            let mut blended = vec![0xA5_u8; count + 40];
            blend_rows_scalar(upper, lower, weight, &mut blended);
            for level in isa.available_levels() {
                let at = isa.restricted_to(level).unwrap();
                let mut out = vec![0x5A_u8; 3 * count + 5];
                at.dispatch(HorizontalTaps {
                    source: &source,
                    taps: &taps,
                    out: &mut out,
                });
                assert_eq!(out, expected, "{} round {round}", level.name());
                let mut out = vec![0xA5_u8; count + 40];
                at.dispatch(BlendRows {
                    upper,
                    lower,
                    weight,
                    out: &mut out,
                });
                assert_eq!(out, blended, "{} round {round}", level.name());
            }
        }
    }
}
