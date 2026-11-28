// =============================================================================
// File: fit.rs
// Description: `fit` v1 (processors.md §3.4): stretch, letterbox centred (binary32 scale, round half away) and letterbox top-left (binary64 ratio, truncation), each with the geometry record the back-map (§5.6) reads.
// Example: let (canvas, geometry) = fit(&rgb, 1280, 720, &FitSpec { kind: FitKind::Stretch, side: 640, pad: 0 })?;
// =============================================================================

use crate::refusal::TensorProcessorRefusal;
use crate::resize::resize_q8;

use crate::frame::{FrameFormat, frame_length};

/// How a frame is placed on the square network canvas.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FitKind {
    /// The whole canvas, aspect not kept (YuNet).
    Stretch,
    /// Aspect kept, `scale = min(side/w, side/h)` in binary32, centred (SCRFD, YOLO face, pose).
    LetterboxCentred,
    /// Aspect kept, `r = min(side/w, side/h)` in binary64, truncated, top-left (YOLOX).
    LetterboxTopLeft,
}

/// A fit and its canvas: the side and, for a letterbox, the pad byte.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FitSpec {
    /// The fit.
    pub kind: FitKind,
    /// The canvas side.
    pub side: u32,
    /// The byte every channel of the canvas outside the content holds (unused by `Stretch`).
    pub pad: u8,
}

/// The geometry record of a fit: everything the back-map needs, and nothing else.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Geometry {
    /// `stretch`: the frame and the side.
    Stretch {
        /// Frame width.
        w: u32,
        /// Frame height.
        h: u32,
        /// Canvas side.
        side: u32,
    },
    /// `letterbox-centred`.
    LetterboxCentred {
        /// Frame width.
        w: u32,
        /// Frame height.
        h: u32,
        /// Canvas side.
        side: u32,
        /// The binary32 scale (§3.4); the back-map divides by it, widened (§5.6).
        scale: f32,
        /// Content width.
        nw: u32,
        /// Content height.
        nh: u32,
        /// Content left edge.
        px: u32,
        /// Content top edge.
        py: u32,
    },
    /// `letterbox-topleft`.
    LetterboxTopLeft {
        /// Frame width.
        w: u32,
        /// Frame height.
        h: u32,
        /// Canvas side.
        side: u32,
        /// Content width.
        nw: u32,
        /// Content height.
        nh: u32,
    },
}

impl Geometry {
    /// The frame's width and height.
    #[must_use]
    pub const fn frame(&self) -> (u32, u32) {
        match *self {
            Self::Stretch { w, h, .. }
            | Self::LetterboxCentred { w, h, .. }
            | Self::LetterboxTopLeft { w, h, .. } => (w, h),
        }
    }

    /// Maps a point in network-input pixels back to frame pixels, in binary64 (§5.6).
    #[must_use]
    pub fn back_map(&self, x: f64, y: f64) -> (f64, f64) {
        match *self {
            Self::Stretch { w, h, side } => (
                (x / f64::from(side)) * f64::from(w),
                (y / f64::from(side)) * f64::from(h),
            ),
            Self::LetterboxCentred { scale, px, py, .. } => {
                let scale = f64::from(scale);
                ((x - f64::from(px)) / scale, (y - f64::from(py)) / scale)
            }
            // The truncated content size, as TentaFlow divides (the YOLOX demo divides by `r`).
            Self::LetterboxTopLeft { w, h, nw, nh, .. } => (
                (x / f64::from(nw)) * f64::from(w),
                (y / f64::from(nh)) * f64::from(h),
            ),
        }
    }
}

/// Round half away from zero, for the non-negative binary32 products of §3.4. `v + 0.5` is exact
/// in binary64 for any binary32 `v`, so `floor(v + 0.5)` is the contract's rounding.
fn round_half_away(v: f32) -> u64 {
    (f64::from(v) + 0.5).floor() as u64
}

/// The geometry record of fitting a `w × h` frame with `spec`, without any pixel (§3.4).
///
/// # Errors
/// `FrameExtent` when the frame or the square canvas exceeds the frame limits.
pub fn geometry(w: u32, h: u32, spec: &FitSpec) -> Result<Geometry, TensorProcessorRefusal> {
    let side = spec.side;
    frame_length(FrameFormat::Rgb8, w, h)?;
    frame_length(FrameFormat::Rgb8, side, side)?;
    Ok(match spec.kind {
        FitKind::Stretch => Geometry::Stretch { w, h, side },
        FitKind::LetterboxCentred => {
            // `side` and the frame sides converted to binary32 first, then divided in binary32.
            let side32 = side as f32;
            let scale = (side32 / w as f32).min(side32 / h as f32);
            let content = |n: u32| round_half_away(n as f32 * scale).max(1);
            // A product of a binary32 side and a scale at most side/n rounds to at most `side`,
            // so the content always fits and the offsets are the contract's floor division.
            let nw = u32::try_from(content(w)).unwrap_or(side).min(side);
            let nh = u32::try_from(content(h)).unwrap_or(side).min(side);
            Geometry::LetterboxCentred {
                w,
                h,
                side,
                scale,
                nw,
                nh,
                px: (side - nw) / 2,
                py: (side - nh) / 2,
            }
        }
        FitKind::LetterboxTopLeft => {
            let r = (f64::from(side) / f64::from(w)).min(f64::from(side) / f64::from(h));
            let content = |n: u32| ((f64::from(n) * r) as u32).clamp(1, side);
            Geometry::LetterboxTopLeft {
                w,
                h,
                side,
                nw: content(w),
                nh: content(h),
            }
        }
    })
}

/// Fits a packed three-channel `w × h` frame onto a `side × side` canvas (§3.4): the content is
/// the `resize-q8` of the frame to its content size, copied at its offset, the rest the pad byte.
/// Channel order passes through unchanged.
///
/// # Errors
/// As [`resize_q8`]: `FrameExtent` for an image outside the frame limits, `FrameLength` for a
/// wrong length.
pub fn fit(
    data: &[u8],
    w: u32,
    h: u32,
    spec: &FitSpec,
) -> Result<(Vec<u8>, Geometry), TensorProcessorRefusal> {
    let geometry = geometry(w, h, spec)?;
    let side = spec.side as usize;
    let canvas_length = usize::try_from(frame_length(FrameFormat::Rgb8, spec.side, spec.side)?)
        .map_err(|_| TensorProcessorRefusal::FrameExtent)?;
    let (nw, nh, px, py) = match geometry {
        Geometry::Stretch { .. } => {
            let canvas = resize_q8(data, w as usize, h as usize, side, side)?;
            return Ok((canvas, geometry));
        }
        Geometry::LetterboxCentred { nw, nh, px, py, .. } => (nw, nh, px, py),
        Geometry::LetterboxTopLeft { nw, nh, .. } => (nw, nh, 0, 0),
    };
    let content = resize_q8(data, w as usize, h as usize, nw as usize, nh as usize)?;
    let mut canvas = vec![spec.pad; canvas_length];
    let rows = canvas.chunks_exact_mut(side * 3).skip(py as usize);
    for (row, source) in rows.zip(content.chunks_exact(nw as usize * 3)) {
        if let Some(destination) = row.get_mut(px as usize * 3..) {
            for (d, s) in destination.iter_mut().zip(source) {
                *d = *s;
            }
        }
    }
    Ok((canvas, geometry))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_centred_scale_is_binary32_and_the_topleft_size_truncates() {
        // processors.md §9, golden `m3 fit-scale-binary32`: binary64 would give nh = 63.
        let spec = FitSpec {
            kind: FitKind::LetterboxCentred,
            side: 640,
            pad: 0,
        };
        let Geometry::LetterboxCentred { nw, nh, px, py, .. } = geometry(5888, 575, &spec).unwrap()
        else {
            unreachable!()
        };
        assert_eq!((nw, nh, px, py), (640, 62, 0, 289));
        // 1280 × 720 into 416, top-left: r = 0.325, 720 · r = 234 exactly.
        let spec = FitSpec {
            kind: FitKind::LetterboxTopLeft,
            side: 416,
            pad: 114,
        };
        assert_eq!(
            geometry(1280, 720, &spec).unwrap(),
            Geometry::LetterboxTopLeft {
                w: 1280,
                h: 720,
                side: 416,
                nw: 416,
                nh: 234
            }
        );
        // 1000 × 700 into 416: 700 · 0.416 = 291.2, truncated to 291 (rounding would also give
        // 291); 17 × 2000: 17 · 0.208 = 3.536 truncates to 3, where rounding gives 4.
        let Geometry::LetterboxTopLeft { nw, .. } = geometry(17, 2000, &spec).unwrap() else {
            unreachable!()
        };
        assert_eq!(nw, 3);
    }

    #[test]
    fn the_back_map_divides_by_the_binary32_scale() {
        let spec = FitSpec {
            kind: FitKind::LetterboxCentred,
            side: 640,
            pad: 0,
        };
        let g = geometry(1000, 700, &spec).unwrap();
        let Geometry::LetterboxCentred { scale, nw, py, .. } = g else {
            unreachable!()
        };
        // The binary32 scale 0.64 is not nw / w exactly, and the map uses the former.
        assert_eq!((scale.to_bits(), nw, py), (0x3F23_D70A, 640, 96));
        let (x, y) = g.back_map(320.0, 96.0 + 224.0);
        assert_eq!(x, 320.0 / f64::from(scale));
        assert_ne!(x, 320.0 / (640.0 / 1000.0));
        assert_eq!(y, 224.0 / f64::from(scale));
    }
}
