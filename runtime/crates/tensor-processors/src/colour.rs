// =============================================================================
// File: colour.rs
// Description: `nv12-rgb` v1 (processors.md §3.2): TentaFlow's NV12 formula in binary32, nearest chroma, BT.601 or BT.709, limited or full range, written in the order it is computed.
// Example: let rgb = nv12_to_rgb(&frame)?;
// =============================================================================

use crate::frame::{Frame, FrameFormat};
use crate::refusal::TensorProcessorRefusal;

/// The colour matrix of an NV12 frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColourMatrix {
    /// `kr = 0.299`, `kb = 0.114`.
    Bt601,
    /// `kr = 0.2126`, `kb = 0.0722`.
    Bt709,
}

/// The value range of an NV12 frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColourRange {
    /// Luma 16–235, chroma 16–240.
    Limited,
    /// Every byte value.
    Full,
}

/// How an NV12 frame's bytes are to be read. Part of the request: TentaFlow's default (BT.709,
/// limited) belongs to the caller's profile, not to this stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Nv12Colour {
    /// The matrix.
    pub matrix: ColourMatrix,
    /// The range.
    pub range: ColourRange,
}

/// The per-frame constants of the conversion, each rounded to binary32 exactly as §3.2 writes it.
struct Conversion {
    /// `Y → y` for every byte value.
    luma: [f32; 256],
    /// `U → cb` and `V → cr` for every byte value (one formula for both).
    chroma: [f32; 256],
    /// `2 · (1 − kr)`.
    red: f32,
    /// `2 · (1 − kb)`.
    blue: f32,
    /// `((2 · kr) · (1 − kr)) / kg`.
    green_from_red: f32,
    /// `((2 · kb) · (1 − kb)) / kg`.
    green_from_blue: f32,
}

impl Conversion {
    fn new(colour: Nv12Colour) -> Self {
        let (kr, kb) = match colour.matrix {
            ColourMatrix::Bt601 => (0.299_f32, 0.114_f32),
            ColourMatrix::Bt709 => (0.2126_f32, 0.0722_f32),
        };
        let kg = (1.0 - kr) - kb;
        let (luma_offset, luma_range, chroma_range) = match colour.range {
            ColourRange::Full => (0.0_f32, 255.0_f32, 255.0_f32),
            ColourRange::Limited => (16.0_f32, 219.0_f32, 224.0_f32),
        };
        let mut luma = [0.0_f32; 256];
        let mut chroma = [0.0_f32; 256];
        for ((byte, y), c) in (0_u8..=255).zip(luma.iter_mut()).zip(chroma.iter_mut()) {
            let value = f32::from(byte);
            // Full range divides the byte itself; `Y − 0` is exact, so one table serves both.
            *y = (value - luma_offset) / luma_range;
            *c = (value - 128.0) / chroma_range;
        }
        Self {
            luma,
            chroma,
            red: 2.0 * (1.0 - kr),
            blue: 2.0 * (1.0 - kb),
            green_from_red: ((2.0 * kr) * (1.0 - kr)) / kg,
            green_from_blue: ((2.0 * kb) * (1.0 - kb)) / kg,
        }
    }

    /// One pixel from its `y`, `cb` and `cr`.
    fn pixel(&self, y: f32, cb: f32, cr: f32) -> [u8; 3] {
        let r = y + self.red * cr;
        let b = y + self.blue * cb;
        let g = (y - self.green_from_red * cr) - self.green_from_blue * cb;
        [to_byte(r), to_byte(g), to_byte(b)]
    }

    fn lookup(table: &[f32; 256], byte: u8) -> f32 {
        table.get(usize::from(byte)).copied().unwrap_or(0.0)
    }
}

/// Clamp to `[0, 1]`, then `trunc(c · 255 + 0.5)`, both in binary32. `f32::clamp` is the
/// contract's two comparisons (`if c < lo`, then `if c > hi`); the value here is always finite.
fn to_byte(c: f32) -> u8 {
    // In [0.5, 255.5]: the truncating conversion is the contract's `trunc`.
    (c.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

/// One pixel of the conversion, from its three bytes (the goldens' `nv12-pixel` lines).
#[must_use]
pub fn nv12_pixel(y: u8, u: u8, v: u8, colour: Nv12Colour) -> [u8; 3] {
    let conversion = Conversion::new(colour);
    conversion.pixel(
        Conversion::lookup(&conversion.luma, y),
        Conversion::lookup(&conversion.chroma, u),
        Conversion::lookup(&conversion.chroma, v),
    )
}

/// An NV12 frame converted to packed `rgb8`. The pixel at `(x, y)` reads U and V at
/// `(x ≫ 1, y ≫ 1)` of the chroma plane: nearest, no interpolation.
///
/// # Errors
/// [`TensorProcessorRefusal::FrameFormat`] when the frame is not NV12.
pub fn nv12_to_rgb(frame: &Frame<'_>) -> Result<Vec<u8>, TensorProcessorRefusal> {
    let FrameFormat::Nv12(colour) = frame.format() else {
        return Err(TensorProcessorRefusal::FrameFormat);
    };
    let conversion = Conversion::new(colour);
    // `Frame::new` checked the sides (even, at most 16,384) and the exact length.
    let width = frame.width() as usize;
    let height = frame.height() as usize;
    let (luma, chroma) = frame.data().split_at(width * height);
    let mut rgb = vec![0_u8; width * height * 3];
    let luma_rows = luma.chunks_exact(width);
    let out_rows = rgb.chunks_exact_mut(width * 3);
    // Each chroma row (width bytes: width / 2 pairs of U, V) serves two luma rows.
    let chroma_rows = chroma.chunks_exact(width).flat_map(|row| [row, row]);
    for ((luma_row, out_row), chroma_row) in luma_rows.zip(out_rows).zip(chroma_rows) {
        let pairs = chroma_row.as_chunks::<2>().0.iter().flat_map(|uv| [uv, uv]);
        for ((&y, out), uv) in luma_row
            .iter()
            .zip(out_row.as_chunks_mut::<3>().0.iter_mut())
            .zip(pairs)
        {
            let [u, v] = *uv;
            let pixel = conversion.pixel(
                Conversion::lookup(&conversion.luma, y),
                Conversion::lookup(&conversion.chroma, u),
                Conversion::lookup(&conversion.chroma, v),
            );
            for (o, p) in out.iter_mut().zip(pixel) {
                *o = p;
            }
        }
    }
    Ok(rgb)
}
