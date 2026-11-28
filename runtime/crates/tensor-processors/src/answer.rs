// =============================================================================
// File: answer.rs
// Description: The answer of a detector (processors.md §5, §5.6): every kept box and keypoint mapped back to frame pixels in binary64, clamped to the frame, then rounded to binary32 once, checked finite and written with +0.0 for a zero.
// Example: let detections = finish(&kept, &geometry)?;
// =============================================================================

use crate::fit::Geometry;
use crate::nms::{Candidate, CandidatePayload};
use crate::refusal::TensorProcessorRefusal;

/// A keypoint of an answer, in frame pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AnswerKeypoint {
    /// x, in `[0, w]`.
    pub x: f32,
    /// y, in `[0, h]`.
    pub y: f32,
    /// Its score, when the decoder has one.
    pub score: Option<f32>,
}

/// What a detection carries besides its box.
#[derive(Clone, Debug, PartialEq)]
pub enum DetectionPayload {
    /// Nothing.
    None,
    /// Keypoints in decoder order; an absent one is `None`.
    Keypoints(Vec<Option<AnswerKeypoint>>),
    /// A class index.
    Class(u32),
}

/// One detection: binary32 values, all finite, no negative zero, the box `(x1, y1, x2, y2)` in
/// frame pixels and inside the frame.
#[derive(Clone, Debug, PartialEq)]
pub struct Detection {
    /// The score.
    pub score: f32,
    /// The box.
    pub bbox: [f32; 4],
    /// The payload.
    pub payload: DetectionPayload,
}

/// The clamp of §5 (revision 3): two comparisons, then a zero result written as `+0.0`, so the sign
/// of zero never depends on the language or the platform. It only ever sees finite values.
fn clamp(x: f64, lo: f64, hi: f64) -> f64 {
    let x = if x < lo {
        lo
    } else if x > hi {
        hi
    } else {
        x
    };
    if x == 0.0 { 0.0 } else { x }
}

/// The final binary32 rounding of an answer value (§5, rule 4): it must be finite **after** the
/// rounding, and a zero is written as `+0.0`.
fn out32(v: f64) -> Result<f32, TensorProcessorRefusal> {
    let r = v as f32;
    if !r.is_finite() {
        return Err(TensorProcessorRefusal::NonFiniteAnswer);
    }
    Ok(if r == 0.0 { 0.0 } else { r })
}

/// Maps NMS's kept candidates back to the frame (§5.6), in NMS order. Box corners and keypoints
/// are clamped to `[0, w] × [0, h]`, so every coordinate is finite in binary32 for any finite
/// input; every coordinate and score is rounded to binary32 once, at the end.
///
/// # Errors
/// [`TensorProcessorRefusal::NonFiniteAnswer`] if a value is not finite after the rounding: an internal
/// error, never an answer.
pub fn finish(
    kept: &[Candidate],
    geometry: &Geometry,
) -> Result<Vec<Detection>, TensorProcessorRefusal> {
    let (w, h) = geometry.frame();
    let (w, h) = (f64::from(w), f64::from(h));
    let point = |x: f64, y: f64| {
        let (x, y) = geometry.back_map(x, y);
        (clamp(x, 0.0, w), clamp(y, 0.0, h))
    };
    kept.iter()
        .map(|candidate| {
            let [x1, y1, x2, y2] = candidate.bbox;
            let (x1, y1) = point(x1, y1);
            let (x2, y2) = point(x2, y2);
            let payload = match &candidate.payload {
                CandidatePayload::None => DetectionPayload::None,
                CandidatePayload::Class(class) => DetectionPayload::Class(*class),
                CandidatePayload::Keypoints(points) => DetectionPayload::Keypoints(
                    points
                        .iter()
                        .map(|p| {
                            p.map(|p| {
                                let (x, y) = point(p.x, p.y);
                                Ok(AnswerKeypoint {
                                    x: out32(x)?,
                                    y: out32(y)?,
                                    score: p.score.map(|s| out32(f64::from(s))).transpose()?,
                                })
                            })
                            .transpose()
                        })
                        .collect::<Result<_, _>>()?,
                ),
            };
            Ok(Detection {
                score: out32(f64::from(candidate.score))?,
                bbox: [out32(x1)?, out32(y1)?, out32(x2)?, out32(y2)?],
                payload,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_zero_is_written_as_plus_zero_and_overflow_is_an_internal_error() {
        assert_eq!(clamp(-0.0, 0.0, 10.0).to_bits(), 0);
        assert_eq!(clamp(-5.0, 0.0, 10.0), 0.0);
        assert_eq!(clamp(12.0, 0.0, 10.0), 10.0);
        assert_eq!(out32(-0.0).map(f32::to_bits), Ok(0));
        assert_eq!(out32(1e39), Err(TensorProcessorRefusal::NonFiniteAnswer));
        // Finite in binary64, +∞ after rounding: the check comes after the rounding.
        assert_eq!(out32(3.5e38), Err(TensorProcessorRefusal::NonFiniteAnswer));
    }
}
