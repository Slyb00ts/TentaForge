// =============================================================================
// File: normalise.rs
// Description: `normalise` v1 (processors.md §3.5): `((p / divisor) − mean[c]) / std[c]` in binary32, laid out NCHW, batch 1, little-endian, with the profile's channel order.
// Example: let tensor = normalise(&canvas, ChannelOrder::Rgb, 640, 640, &spec)?;
// =============================================================================

#[cfg(target_arch = "x86_64")]
use tenta_cpu_simd::{Avx2, Avx512};
use tenta_cpu_simd::{Isa, SimdKernel};

use crate::frame::{FrameFormat, frame_length};
use crate::refusal::TensorProcessorRefusal;

/// A channel order: of a profile's tensor, or of a canvas's bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChannelOrder {
    /// R G B.
    Rgb,
    /// B G R.
    Bgr,
}

/// **What the input stage writes for a canvas byte** (ADR-0045 amendment of 2026-11-30, the byte input): the normalised
/// binary32 value, or the byte itself for a graph whose first nodes normalise it
/// ([`crate::byte_graph::with_byte_input`]). Either way the tensor is three planes in the profile's channel order, the
/// padding included.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputElement {
    /// `((byte / divisor) − mean[c]) / std[c]`, four bytes little-endian.
    F32,
    /// The canvas byte.
    Byte,
}

impl InputElement {
    /// The bytes of one element of the tensor.
    #[must_use]
    pub const fn width(self) -> usize {
        match self {
            InputElement::F32 => 4,
            InputElement::Byte => 1,
        }
    }
}

/// A profile's normalisation: three binary32 constants per channel and the channel order its
/// graph wants.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NormaliseSpec {
    /// The divisor.
    pub divisor: f32,
    /// The mean per output channel.
    pub mean: [f32; 3],
    /// The standard deviation per output channel.
    pub std: [f32; 3],
    /// The channel order of the tensor.
    pub order: ChannelOrder,
}

/// **The normalisation as the kernels read it** (TF-P02-080 prepare): for each output channel the
/// binary32 value of every byte and the canvas channel it reads (`c`, or `2 − c` when the canvas
/// and the tensor orders differ). The value depends only on the byte and the channel, so it is
/// computed once per byte value: the same bits as computing it per pixel.
#[derive(Clone, Debug)]
pub(crate) struct NormaliseTables {
    pub(crate) values: [[f32; 256]; 3],
    pub(crate) channels: [usize; 3],
    /// What a plane holds for a byte: its value of `values`, or the byte.
    pub(crate) element: InputElement,
}

impl NormaliseTables {
    /// The tables of `spec` for a canvas laid out in `canvas_order`.
    pub(crate) fn new(
        spec: &NormaliseSpec,
        canvas_order: ChannelOrder,
        element: InputElement,
    ) -> NormaliseTables {
        let flip = canvas_order != spec.order;
        let mut values = [[0_f32; 256]; 3];
        for (c, table) in values.iter_mut().enumerate() {
            let (mean, std) = (
                spec.mean.get(c).copied().unwrap_or(0.0),
                spec.std.get(c).copied().unwrap_or(1.0),
            );
            for (byte, entry) in (0_u8..=255).zip(table.iter_mut()) {
                *entry = ((f32::from(byte) / spec.divisor) - mean) / std;
            }
        }
        // Output channel `c` reads canvas channel `c`, or `2 − c` when the orders differ.
        let channels = if flip { [2, 1, 0] } else { [0, 1, 2] };
        NormaliseTables {
            values,
            channels,
            element,
        }
    }

    /// What a plane of output channel `c` holds for canvas byte `byte`: the element's bytes first
    /// ([`InputElement::width`] of them).
    #[inline]
    pub(crate) fn element_bytes(&self, c: usize, byte: u8) -> [u8; 4] {
        match self.element {
            InputElement::F32 => self.bytes(c, byte),
            InputElement::Byte => [byte, 0, 0, 0],
        }
    }

    /// The little-endian bytes of output channel `c`'s value of canvas byte `byte`.
    #[inline]
    pub(crate) fn bytes(&self, c: usize, byte: u8) -> [u8; 4] {
        self.values
            .get(c)
            .and_then(|t| t.get(usize::from(byte)))
            .copied()
            .unwrap_or(0.0)
            .to_le_bytes()
    }
}

/// **Normalises a run of packed pixels into the three planes** (each `4 · n` bytes, little-endian
/// binary32), every level looking up the same table entry for the same byte and channel.
pub(crate) struct NormaliseRow<'a> {
    pub(crate) pixels: &'a [u8],
    pub(crate) tables: &'a NormaliseTables,
    pub(crate) planes: [&'a mut [u8]; 3],
}

/// **A run of packed pixels as three planes of bytes** (each `n` bytes): output channel `c` is the canvas channel the
/// tables name for it. No arithmetic: one definition at every level.
#[inline]
pub(crate) fn planar_bytes(pixels: &[u8], tables: &NormaliseTables, planes: [&mut [u8]; 3]) {
    let flipped = tables.channels != [0, 1, 2];
    let [first, second, third] = planes;
    let pixels = pixels.as_chunks::<3>().0;
    for (((pixel, a), b), c) in pixels
        .iter()
        .zip(first.iter_mut())
        .zip(second.iter_mut())
        .zip(third.iter_mut())
    {
        let [x, y, z] = *pixel;
        (*a, *b, *c) = if flipped { (z, y, x) } else { (x, y, z) };
    }
}

/// The scalar definition from pixel `from` on.
#[inline(always)]
fn normalise_scalar(pixels: &[u8], tables: &NormaliseTables, planes: [&mut [u8]; 3], from: usize) {
    let pixels = pixels.as_chunks::<3>().0.get(from..).unwrap_or_default();
    for (c, plane) in planes.into_iter().enumerate() {
        let channel = tables.channels.get(c).copied().unwrap_or(c);
        let out = plane
            .as_chunks_mut::<4>()
            .0
            .get_mut(from..)
            .unwrap_or_default();
        for (value, pixel) in out.iter_mut().zip(pixels) {
            *value = tables.bytes(c, pixel.get(channel).copied().unwrap_or(0));
        }
    }
}

impl SimdKernel for NormaliseRow<'_> {
    type Output = ();

    #[inline(always)]
    fn scalar(self) {
        normalise_scalar(self.pixels, self.tables, self.planes, 0);
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx2(self, t: Avx2) {
        let NormaliseRow {
            pixels,
            tables,
            planes: [p0, p1, p2],
        } = self;
        let groups = pixels.as_chunks::<48>().0;
        let mut done = 0;
        let outs = p0
            .as_chunks_mut::<64>()
            .0
            .iter_mut()
            .zip(p1.as_chunks_mut::<64>().0.iter_mut())
            .zip(p2.as_chunks_mut::<64>().0.iter_mut());
        for (group, ((o0, o1), o2)) in groups.iter().zip(outs) {
            let split = t.deinterleave3_u8(group);
            for ((out, table), channel) in [o0, o1, o2]
                .into_iter()
                .zip(&tables.values)
                .zip(tables.channels)
            {
                let bytes = split.get(channel).copied().unwrap_or([0; 16]);
                let (low, high) = bytes.split_at(8);
                let (out_low, out_high) = out.split_at_mut(32);
                for (half, out) in [(low, out_low), (high, out_high)] {
                    let (Some(half), Some(out)) =
                        (half.first_chunk::<8>(), out.first_chunk_mut::<32>())
                    else {
                        continue;
                    };
                    t.f32x8_lookup256(table, t.i32x8_widen_u8(half))
                        .store_le_bytes(out);
                }
            }
            done += 16;
        }
        normalise_scalar(pixels, tables, [p0, p1, p2], done);
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx512(self, t: Avx512) {
        let NormaliseRow {
            pixels,
            tables,
            planes: [p0, p1, p2],
        } = self;
        let groups = pixels.as_chunks::<48>().0;
        let mut done = 0;
        let outs = p0
            .as_chunks_mut::<64>()
            .0
            .iter_mut()
            .zip(p1.as_chunks_mut::<64>().0.iter_mut())
            .zip(p2.as_chunks_mut::<64>().0.iter_mut());
        for (group, ((o0, o1), o2)) in groups.iter().zip(outs) {
            let split = t.deinterleave3_u8(group);
            for ((out, table), channel) in [o0, o1, o2]
                .into_iter()
                .zip(&tables.values)
                .zip(tables.channels)
            {
                let bytes = split.get(channel).copied().unwrap_or([0; 16]);
                t.f32x16_lookup256(table, t.i32x16_widen_u8(&bytes))
                    .store_le_bytes(out);
            }
            done += 16;
        }
        normalise_scalar(pixels, tables, [p0, p1, p2], done);
    }
}

/// Normalises a packed three-channel `width × height` canvas into an NCHW binary32 tensor, as
/// little-endian bytes (`12 · width · height` of them).
///
/// Output channel `c` reads canvas channel `c` when the canvas and the tensor have the same order,
/// and `2 − c` otherwise. A `bgr8` frame is therefore never swapped: the resize and the fit treat
/// every channel alike and fill the pad with one byte, so fitting the B G R bytes and reading them
/// flipped here gives exactly the tensor of swapping first (processors.md §3.1, and no copy).
///
/// The value depends only on the byte and the channel, so it is computed once per byte value: the
/// same bits as computing it per pixel. The rows run as a kernel at the CPU's configured level,
/// every level looking up the same values.
///
/// # Errors
/// `FrameExtent` for an image outside the frame limits; `FrameLength` when the canvas is not
/// exactly `width · height · 3` bytes.
pub fn normalise(
    canvas: &[u8],
    canvas_order: ChannelOrder,
    width: usize,
    height: usize,
    spec: &NormaliseSpec,
) -> Result<Vec<u8>, TensorProcessorRefusal> {
    let canvas_length = frame_length(
        FrameFormat::Rgb8,
        u32::try_from(width).map_err(|_| TensorProcessorRefusal::FrameExtent)?,
        u32::try_from(height).map_err(|_| TensorProcessorRefusal::FrameExtent)?,
    )?;
    if u64::try_from(canvas.len()).ok() != Some(canvas_length) {
        return Err(TensorProcessorRefusal::FrameLength);
    }
    let plane = width
        .checked_mul(height)
        .ok_or(TensorProcessorRefusal::FrameExtent)?;
    let tensor_length = usize::try_from(canvas_length)
        .ok()
        .and_then(|n| n.checked_mul(4))
        .ok_or(TensorProcessorRefusal::FrameExtent)?;
    let mut tensor = vec![0_u8; tensor_length];
    let tables = NormaliseTables::new(spec, canvas_order, InputElement::F32);
    let isa = Isa::configured();
    // Blocks of pixels, each written plane by plane (TF-P02-080 CPU image path, slice A): the
    // block's canvas bytes stay in L1 across the three planes.
    const BLOCK: usize = 2048;
    let (first, rest) = tensor.split_at_mut(plane * 4);
    let (second, third) = rest.split_at_mut(plane * 4);
    let pixels = canvas.get(..plane * 3).unwrap_or_default();
    let blocks = pixels
        .chunks(BLOCK * 3)
        .zip(first.chunks_mut(BLOCK * 4))
        .zip(second.chunks_mut(BLOCK * 4))
        .zip(third.chunks_mut(BLOCK * 4));
    for (((source, o0), o1), o2) in blocks {
        isa.dispatch(NormaliseRow {
            pixels: source,
            tables: &tables,
            planes: [o0, o1, o2],
        });
    }
    Ok(tensor)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The kernel looks up the scalar definition's bits at every level**, both channel orders,
    /// at lengths around the vector widths.
    ///
    /// **Mutation.** Read canvas channel `c` whatever the orders: the flipped case differs.
    #[test]
    fn the_normalise_kernel_computes_the_same_bits_at_every_level() {
        let isa = Isa::detect();
        let spec = NormaliseSpec {
            divisor: 255.0,
            mean: [0.485, 0.456, 0.406],
            std: [0.229, 0.224, 0.225],
            order: ChannelOrder::Rgb,
        };
        let mut state = 0x1234_5678_9ABC_DEF1_u64;
        for n in 0..100 {
            let pixels: Vec<u8> = (0..3 * n)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    state as u8
                })
                .collect();
            for order in [ChannelOrder::Rgb, ChannelOrder::Bgr] {
                let tables = NormaliseTables::new(&spec, order, InputElement::F32);
                let mut expected = vec![vec![0x77_u8; 4 * n + 3]; 3];
                for (i, pixel) in pixels.as_chunks::<3>().0.iter().enumerate() {
                    for (c, plane) in expected.iter_mut().enumerate() {
                        let channel = if order == spec.order { c } else { 2 - c };
                        let value = ((f32::from(pixel[channel]) / spec.divisor) - spec.mean[c])
                            / spec.std[c];
                        plane[4 * i..4 * i + 4].copy_from_slice(&value.to_le_bytes());
                    }
                }
                for level in isa.available_levels() {
                    let at = isa.restricted_to(level).unwrap();
                    let mut out = vec![vec![0x77_u8; 4 * n + 3]; 3];
                    let [o0, o1, o2] = &mut out[..] else {
                        unreachable!()
                    };
                    at.dispatch(NormaliseRow {
                        pixels: &pixels,
                        tables: &tables,
                        planes: [o0, o1, o2],
                    });
                    assert_eq!(out, expected, "{} n={n} {order:?}", level.name());
                }
            }
        }
    }
}
