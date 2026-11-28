// =============================================================================
// File: ocr.rs
// Description: The host stages between PP-OCR detection and recognition: the quadrilateral crop (ocr-crop v1) and the recognizer's input canvas (ppocr-rec-input v1).
// Example: let crop = crop_quad(&rgb, width, height, quad)?; let input = recognition_input(&crop)?;
// =============================================================================

//! **The crop and the recognizer's input** (TF-P02-080, S8; owner decision 2026-11-01).
//!
//! `ocr-crop` v1 follows PaddleOCR's `get_rotate_crop_image`: the crop is `cw × ch` pixels with `cw` the longer of the quadrilateral's top and bottom
//! edges and `ch` the longer of its left and right edges, both truncated toward zero (at least 1); destination pixel `(u, v)` samples the source at the
//! projective image of `(u / cw, v / ch)` of the unit square onto the quadrilateral (corner order top-left, top-right, bottom-right, bottom-left); the
//! sample is bilinear in binary64 with the border replicated, rounded half up to a byte. PaddleOCR samples cubically: this is a recorded difference. A crop
//! with `ch / cw >= 1.5` (binary32 division) is rotated a quarter turn counter-clockwise, as `np.rot90` does.
//!
//! `ppocr-rec-input` v1 is the profile row of processors.md §7: stretch to height 48 and the width of [`recognition_width_on`] with `resize-q8` v1, then
//! `((p / 255) - 0.5) / 0.5` in binary32 into the left of a 3 × 48 × 1280 canvas whose right part is 0.

use crate::ctc::recognition_width_on;
use crate::frame::{FrameFormat, frame_length};
use crate::refusal::TensorProcessorRefusal;
use crate::resize::resize_q8;

/// The recognizer's input height.
pub const REC_HEIGHT: usize = 48;
/// The recognizer's input canvas width: 1280 (`T = 160` time steps). The pinned model is dynamic; the load binds it to this width. A
/// 320-wide canvas squeezed any line wider than 6.7 times its height until its text was lost (measured on the OCR sample, five lines of
/// which two were read), and 1280 read all five.
pub const REC_CANVAS: usize = 1280;
/// The bytes of one recognizer input: `3 × 48 × 1280` binary32 values.
pub const REC_INPUT_BYTES: usize = 3 * REC_HEIGHT * REC_CANVAS * 4;

/// A cropped text line: packed `rgb8`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Crop {
    /// `3 · width · height` bytes, rows top to bottom.
    pub rgb: Vec<u8>,
    /// The width in pixels.
    pub width: u32,
    /// The height in pixels.
    pub height: u32,
}

fn distance(a: (f32, f32), b: (f32, f32)) -> f64 {
    let (dx, dy) = (
        f64::from(a.0) - f64::from(b.0),
        f64::from(a.1) - f64::from(b.1),
    );
    (dx * dx + dy * dy).sqrt()
}

/// Crops the quadrilateral `quad` (top-left, top-right, bottom-right, bottom-left, in the image's pixels) out of the upright `rgb8` image.
///
/// # Errors
/// `FrameExtent` for an image or crop outside the frame limits or a degenerate or non-finite quadrilateral; `FrameLength` when `image` is not
/// `3 · width · height` bytes.
pub fn crop_quad(
    image: &[u8],
    width: u32,
    height: u32,
    quad: [(f32, f32); 4],
) -> Result<Crop, TensorProcessorRefusal> {
    let source = frame_length(FrameFormat::Rgb8, width, height)?;
    if u64::try_from(image.len()).ok() != Some(source) {
        return Err(TensorProcessorRefusal::FrameLength);
    }
    if quad.iter().any(|p| !p.0.is_finite() || !p.1.is_finite()) {
        return Err(TensorProcessorRefusal::FrameExtent);
    }
    let [p0, p1, p2, p3] = quad;
    let crop_width = distance(p0, p1).max(distance(p2, p3)).trunc().max(1.0);
    let crop_height = distance(p0, p3).max(distance(p1, p2)).trunc().max(1.0);
    // checked against the frame limits before any arithmetic on them
    if crop_width > f64::from(crate::frame::MAX_FRAME_SIDE)
        || crop_height > f64::from(crate::frame::MAX_FRAME_SIDE)
    {
        return Err(TensorProcessorRefusal::FrameExtent);
    }
    let (cw, ch) = (crop_width as u32, crop_height as u32);
    let length = frame_length(FrameFormat::Rgb8, cw, ch)?;
    let length = usize::try_from(length).map_err(|_| TensorProcessorRefusal::FrameExtent)?;

    // the projective map of the unit square onto the quadrilateral (Heckbert)
    let (x, y) = (
        [
            f64::from(p0.0),
            f64::from(p1.0),
            f64::from(p2.0),
            f64::from(p3.0),
        ],
        [
            f64::from(p0.1),
            f64::from(p1.1),
            f64::from(p2.1),
            f64::from(p3.1),
        ],
    );
    let (dx1, dx2, dx3) = (x[1] - x[2], x[3] - x[2], x[0] - x[1] + x[2] - x[3]);
    let (dy1, dy2, dy3) = (y[1] - y[2], y[3] - y[2], y[0] - y[1] + y[2] - y[3]);
    let (g, h) = if dx3 == 0.0 && dy3 == 0.0 {
        (0.0, 0.0)
    } else {
        let denominator = dx1 * dy2 - dy1 * dx2;
        if denominator == 0.0 {
            return Err(TensorProcessorRefusal::FrameExtent);
        }
        (
            (dx3 * dy2 - dy3 * dx2) / denominator,
            (dx1 * dy3 - dy1 * dx3) / denominator,
        )
    };
    let (a, b, c) = (x[1] - x[0] + g * x[1], x[3] - x[0] + h * x[3], x[0]);
    let (d, e, f) = (y[1] - y[0] + g * y[1], y[3] - y[0] + h * y[3], y[0]);

    let mut rgb = Vec::new();
    rgb.try_reserve_exact(length)
        .map_err(|_| TensorProcessorRefusal::FrameExtent)?;
    let (w, h_) = (width as usize, height as usize);
    for v in 0..ch {
        for u in 0..cw {
            let (s, t) = (f64::from(u) / f64::from(cw), f64::from(v) / f64::from(ch));
            let w_ = g * s + h * t + 1.0;
            let (sx, sy) = ((a * s + b * t + c) / w_, (d * s + e * t + f) / w_);
            if !sx.is_finite() || !sy.is_finite() {
                return Err(TensorProcessorRefusal::FrameExtent);
            }
            // bilinear, border replicated
            let fx = sx.clamp(0.0, (w - 1) as f64);
            let fy = sy.clamp(0.0, (h_ - 1) as f64);
            let (x0, y0) = (fx.floor(), fy.floor());
            let (tx, ty) = (fx - x0, fy - y0);
            let (x0, y0) = (x0 as usize, y0 as usize);
            let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h_ - 1));
            for channel in 0..3 {
                let at = |xx: usize, yy: usize| {
                    f64::from(
                        image
                            .get((yy * w + xx) * 3 + channel)
                            .copied()
                            .unwrap_or_default(),
                    )
                };
                let top = at(x0, y0) * (1.0 - tx) + at(x1, y0) * tx;
                let bottom = at(x0, y1) * (1.0 - tx) + at(x1, y1) * tx;
                let value = top * (1.0 - ty) + bottom * ty;
                rgb.push((value + 0.5).floor().clamp(0.0, 255.0) as u8);
            }
        }
    }
    let crop = Crop {
        rgb,
        width: cw,
        height: ch,
    };
    // a tall crop is a vertical line of text: a quarter turn counter-clockwise
    if ch as f32 / cw as f32 >= 1.5 {
        return Ok(rotate_counter_clockwise(&crop));
    }
    Ok(crop)
}

/// `np.rot90` of a crop: the result is `height × width`, its pixel `(row i, column j)` the source's `(row j, column width − 1 − i)`.
fn rotate_counter_clockwise(crop: &Crop) -> Crop {
    let (w, h) = (crop.width as usize, crop.height as usize);
    let mut rgb = Vec::with_capacity(crop.rgb.len());
    for i in 0..w {
        for j in 0..h {
            let at = (j * w + (w - 1 - i)) * 3;
            rgb.extend_from_slice(crop.rgb.get(at..at + 3).unwrap_or_default());
        }
    }
    Crop {
        rgb,
        width: crop.height,
        height: crop.width,
    }
}

/// The recognizer's input for one crop: `3 × 48 × 1280` binary32 values, little-endian, channel-major.
///
/// # Errors
/// `FrameExtent` or `FrameLength` for a crop that is not a legal frame.
pub fn recognition_input(crop: &Crop) -> Result<Vec<u8>, TensorProcessorRefusal> {
    let content = recognition_width_on(crop.width, crop.height, REC_CANVAS as u32)? as usize;
    let resized = resize_q8(
        &crop.rgb,
        crop.width as usize,
        crop.height as usize,
        content,
        REC_HEIGHT,
    )?;
    let mut out = Vec::new();
    out.try_reserve_exact(REC_INPUT_BYTES)
        .map_err(|_| TensorProcessorRefusal::FrameExtent)?;
    for channel in 0..3 {
        for row in 0..REC_HEIGHT {
            for column in 0..REC_CANVAS {
                let value = if column < content {
                    let byte = resized
                        .get((row * content + column) * 3 + channel)
                        .copied()
                        .unwrap_or_default();
                    ((f32::from(byte) / 255.0) - 0.5) / 0.5
                } else {
                    0.0
                };
                out.extend_from_slice(&value.to_le_bytes());
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gradient(width: u32, height: u32) -> Vec<u8> {
        (0..height)
            .flat_map(|y| (0..width).flat_map(move |x| [x as u8, y as u8, (x + y) as u8]))
            .collect()
    }

    /// **An axis-aligned quadrilateral on whole pixels is the sub-image itself.**
    /// Mutation caught: a half-pixel offset in the map; swapped axes.
    #[test]
    fn an_aligned_quad_is_a_plain_copy() {
        let image = gradient(40, 30);
        let crop = crop_quad(
            &image,
            40,
            30,
            [(4.0, 6.0), (24.0, 6.0), (24.0, 16.0), (4.0, 16.0)],
        )
        .unwrap();
        assert_eq!((crop.width, crop.height), (20, 10));
        for v in 0..10_usize {
            for u in 0..20_usize {
                let at = ((6 + v) * 40 + 4 + u) * 3;
                assert_eq!(
                    crop.rgb[(v * 20 + u) * 3..][..3],
                    image[at..at + 3],
                    "({u},{v})"
                );
            }
        }
    }

    /// **A tall crop is turned a quarter turn counter-clockwise.**
    /// Mutation caught: clockwise turn; no turn.
    #[test]
    fn a_tall_crop_is_rotated() {
        let image = gradient(40, 40);
        let crop = crop_quad(
            &image,
            40,
            40,
            [(4.0, 4.0), (10.0, 4.0), (10.0, 24.0), (4.0, 24.0)],
        )
        .unwrap();
        // 6 × 20 before the turn, 20 × 6 after
        assert_eq!((crop.width, crop.height), (20, 6));
        // the turned crop's top-left is the source crop's top-right pixel (column 5, row 0)
        assert_eq!(crop.rgb[..3], image[((4) * 40 + 4 + 5) * 3..][..3]);
    }

    /// **The recognizer's canvas: the content normalised, the rest zero; the width is the contract's.**
    #[test]
    fn the_recognition_input_pads_with_zero() {
        let crop = Crop {
            rgb: vec![255; 96 * 48 * 3],
            width: 96,
            height: 48,
        };
        let input = recognition_input(&crop).unwrap();
        assert_eq!(input.len(), REC_INPUT_BYTES);
        let value = |c: usize, y: usize, x: usize| {
            let at = ((c * REC_HEIGHT + y) * REC_CANVAS + x) * 4;
            f32::from_le_bytes(input[at..at + 4].try_into().unwrap())
        };
        // 96 × 48 stretches to width 96: white is (1 - 0.5) / 0.5 = 1
        assert_eq!(value(0, 0, 0), 1.0);
        assert_eq!(value(2, 47, 95), 1.0);
        assert_eq!(value(1, 10, 96), 0.0);
        assert_eq!(value(0, 0, 1279), 0.0);
    }

    /// **Hostile inputs are refused, not trusted.**
    #[test]
    fn hostile_quads_refuse() {
        let image = gradient(8, 8);
        let nan = [(f32::NAN, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)];
        assert!(crop_quad(&image, 8, 8, nan).is_err());
        let huge = [(0.0, 0.0), (1e9, 0.0), (1e9, 1.0), (0.0, 1.0)];
        assert!(crop_quad(&image, 8, 8, huge).is_err());
        assert!(crop_quad(&image[..10], 8, 8, [(0.0, 0.0); 4]).is_err());
    }
}
