// =============================================================================
// File: frame.rs
// Description: The decoded frames a processor accepts (processors.md §3.1): packed rgb8, bgr8 and NV12, their limits, and the exact byte length each must have.
// Example: let frame = Frame::new(FrameFormat::Rgb8, 1280, 720, &bytes)?;
// =============================================================================

use crate::colour::Nv12Colour;
use crate::refusal::TensorProcessorRefusal;

/// The largest frame side, in pixels.
pub const MAX_FRAME_SIDE: u32 = 16_384;

/// The largest frame area, `2²⁶` pixels (64 megapixels: 192 MiB as `rgb8`). Every way into the
/// server admits frames of at most 48 MiB besides (pm-decisions.md S4-4, revision 4); this is the
/// processor's own bound.
pub const MAX_FRAME_PIXELS: u64 = 1 << 26;

/// A frame's pixel format. Rows are packed: there is no row stride or padding in v1, so a camera
/// frame with padded rows is repacked by the caller (decision S4-21).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameFormat {
    /// Row-major, three bytes per pixel, R G B.
    Rgb8,
    /// The same, B G R.
    Bgr8,
    /// A full-resolution Y plane, then an interleaved U V plane at half width and half height;
    /// both sides even. The matrix and the range are part of the request, never guessed (§3.2).
    Nv12(Nv12Colour),
}

/// The exact byte length of a `width × height` frame of `format`, or the rule it breaks
/// (processors.md §3.1, §8). The extent is checked first, as the oracle checks it.
///
/// # Errors
/// [`TensorProcessorRefusal::FrameExtent`] for a side of 0 or above [`MAX_FRAME_SIDE`], an area above
/// [`MAX_FRAME_PIXELS`] or an odd NV12 side.
pub fn frame_length(
    format: FrameFormat,
    width: u32,
    height: u32,
) -> Result<u64, TensorProcessorRefusal> {
    let sides = 1..=MAX_FRAME_SIDE;
    let pixels = u64::from(width) * u64::from(height);
    if !sides.contains(&width) || !sides.contains(&height) || pixels > MAX_FRAME_PIXELS {
        return Err(TensorProcessorRefusal::FrameExtent);
    }
    match format {
        FrameFormat::Rgb8 | FrameFormat::Bgr8 => Ok(pixels * 3),
        FrameFormat::Nv12(_) => {
            if !width.is_multiple_of(2) || !height.is_multiple_of(2) {
                return Err(TensorProcessorRefusal::FrameExtent);
            }
            Ok(pixels + (u64::from(width) / 2) * (u64::from(height) / 2) * 2)
        }
    }
}

/// A decoded frame, borrowed from the request that owns it. Constructed only through
/// [`Frame::new`], so a frame that exists has passed every limit.
#[derive(Clone, Copy, Debug)]
pub struct Frame<'a> {
    format: FrameFormat,
    width: u32,
    height: u32,
    data: &'a [u8],
}

impl<'a> Frame<'a> {
    /// Checks a frame against its limits and its exact length. Nothing is allocated.
    ///
    /// # Errors
    /// `FrameExtent` (see [`frame_length`]), then `FrameLength` when `data` is not exactly the
    /// format's length.
    pub fn new(
        format: FrameFormat,
        width: u32,
        height: u32,
        data: &'a [u8],
    ) -> Result<Self, TensorProcessorRefusal> {
        let length = frame_length(format, width, height)?;
        if u64::try_from(data.len()).ok() != Some(length) {
            return Err(TensorProcessorRefusal::FrameLength);
        }
        Ok(Self {
            format,
            width,
            height,
            data,
        })
    }

    /// The format.
    #[must_use]
    pub const fn format(&self) -> FrameFormat {
        self.format
    }

    /// The width in pixels.
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// The height in pixels.
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// The bytes, exactly [`frame_length`] of them.
    #[must_use]
    pub const fn data(&self) -> &'a [u8] {
        self.data
    }
}
