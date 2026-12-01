// =============================================================================
// File: hand.rs
// Description: `decode-palm` v1 (MediaPipe's palm detector: anchors, boxes and seven palm keypoints) and `decode-hand` v1 (MediaPipe's hand landmarks: 21 keypoints and the hand's presence), on the host.
// Example: let palms = decode_palm(&[regressors, logits], 192, &spec, 0.5)?;
// =============================================================================

//! **The two networks of a hand** (TF-P02-104; the contract is `decisions/ADR-0045-amendment-2026-12-01-hand-profiles.md`). MediaPipe's
//! palm detector and hand landmark model, as the OpenCV zoo exports them, end in plain tensors: the detector in one row of regressions
//! and one score logit an anchor, the landmark model in the keypoints' coordinates and the hand's presence. Their profiles cut away the
//! exports' first node (a transpose of an NHWC image) and decode the tensors here.

use crate::nms::{Candidate, CandidateKeypoint, CandidatePayload};
use crate::refusal::{PortMismatch, TensorProcessorRefusal};
use tenta_numerics::tenta_exp;

/// One layer of anchors: its stride in canvas pixels and the anchors a cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AnchorLayer {
    /// The cell's side in canvas pixels.
    pub stride: u32,
    /// The anchors of a cell, consecutive in the outputs.
    pub per_cell: u32,
}

/// The anchors of a palm detector and the keypoints of a palm.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PalmSpec {
    /// The layers in output order; within a layer the cells are row-major and a cell's anchors consecutive.
    pub layers: &'static [AnchorLayer],
    /// The keypoints a row carries after its box.
    pub keypoints: u32,
}

impl PalmSpec {
    /// The anchors of a canvas of `side`, or `None` where it overflows.
    #[must_use]
    pub fn anchors(&self, side: u32) -> Option<u64> {
        self.layers.iter().try_fold(0_u64, |sum, layer| {
            let cells = u64::from(side.checked_div(layer.stride)?);
            sum.checked_add(
                cells
                    .checked_mul(cells)?
                    .checked_mul(u64::from(layer.per_cell))?,
            )
        })
    }
}

/// The keypoints of a hand landmark model's answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HandSpec {
    /// The keypoints.
    pub keypoints: u32,
    /// The values a keypoint is given (`x`, `y`, and a depth this decode does not read).
    pub values: u32,
}

fn shape_error(port: usize) -> TensorProcessorRefusal {
    TensorProcessorRefusal::ProfilePorts {
        port,
        mismatch: PortMismatch::Shape,
    }
}

fn count_error(ports: usize) -> TensorProcessorRefusal {
    TensorProcessorRefusal::ProfilePorts {
        port: ports,
        mismatch: PortMismatch::Count,
    }
}

/// The little-endian binary32 values of a port of `count` values, or the port's shape refusal.
fn values(bytes: &[u8], count: usize, port: usize) -> Result<Vec<f32>, TensorProcessorRefusal> {
    if count.checked_mul(4) != Some(bytes.len()) {
        return Err(shape_error(port));
    }
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect())
}

/// **The palms of a palm detector's two outputs**, in canvas pixels, before suppression.
///
/// Output 0 holds a row of `4 + 2 · keypoints` values an anchor, output 1 one score logit an anchor, the anchors in [`PalmSpec::layers`]'
/// order. Anchor `a` of cell `(y, x)` of a layer of stride `s` is centred at `((x + 0.5) · s, (y + 0.5) · s)`. For its row `r` and logit
/// `l`, all in binary64 from the binary32 values:
/// - score `σ = 1 / (1 + tenta-exp(−l))`, rounded to binary32, kept when it is finite and `σ ≥ score_threshold`;
/// - box centre `(ax + r₀, ay + r₁)`, width `r₂`, height `r₃`, corners `c ∓ w · 0.5`; a corner that is not finite drops the anchor;
/// - keypoint `k` at `(ax + r₄₊₂ₖ, ay + r₅₊₂ₖ)`, with no score of its own.
///
/// # Errors
/// `FrameExtent` for an invalid canvas; `ProfilePorts` for another count of outputs or a byte length that is not the anchors'.
pub fn decode_palm(
    outputs: &[&[u8]],
    side: u32,
    spec: &PalmSpec,
    score_threshold: f32,
) -> Result<Vec<Candidate>, TensorProcessorRefusal> {
    crate::frame::frame_length(crate::frame::FrameFormat::Rgb8, side, side)?;
    let &[rows, logits] = outputs else {
        return Err(count_error(2));
    };
    let anchors = spec
        .anchors(side)
        .and_then(|anchors| usize::try_from(anchors).ok())
        .filter(|anchors| *anchors > 0)
        .ok_or(shape_error(0))?;
    let width = (spec.keypoints as usize)
        .checked_mul(2)
        .and_then(|points| points.checked_add(4))
        .ok_or(shape_error(0))?;
    let rows = values(rows, anchors.checked_mul(width).ok_or(shape_error(0))?, 0)?;
    let logits = values(logits, anchors, 1)?;
    let mut centres = Vec::with_capacity(anchors);
    for layer in spec.layers {
        let cells = side / layer.stride;
        let stride = f64::from(layer.stride);
        for y in 0..cells {
            for x in 0..cells {
                let centre = ((f64::from(x) + 0.5) * stride, (f64::from(y) + 0.5) * stride);
                centres.extend((0..layer.per_cell).map(|_| centre));
            }
        }
    }
    let mut candidates = Vec::new();
    for ((row, logit), (ax, ay)) in rows.chunks_exact(width).zip(&logits).zip(centres) {
        let score = (1.0 / (1.0 + tenta_exp(-f64::from(*logit)))) as f32;
        if !(score.is_finite() && score >= score_threshold) {
            continue;
        }
        let at = |index: usize| row.get(index).copied().map_or(f64::NAN, f64::from);
        let (cx, cy, w, h) = (ax + at(0), ay + at(1), at(2), at(3));
        let bbox = [cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5];
        if !bbox.iter().all(|v| v.is_finite()) {
            continue;
        }
        let keypoints = row
            .get(4..)
            .unwrap_or_default()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&[x, y]| {
                let (x, y) = (ax + f64::from(x), ay + f64::from(y));
                (x.is_finite() && y.is_finite()).then_some(CandidateKeypoint { x, y, score: None })
            })
            .collect();
        candidates.push(Candidate {
            score,
            bbox,
            group: 0,
            payload: CandidatePayload::Keypoints(keypoints),
        });
    }
    Ok(candidates)
}

/// **The hand of a hand landmark model's two outputs**, in canvas pixels, or no candidate.
///
/// Output 0 holds `values` binary32 values a keypoint, its `x` and `y` in canvas pixels first; output 1 the hand's presence, a
/// probability. The presence is the candidate's score: below `score_threshold`, or not finite, there is no candidate. Each keypoint is
/// `(x, y)` in binary64, with no score of its own; the box is their bounds.
///
/// # Errors
/// `FrameExtent` for an invalid canvas; `ProfilePorts` for another count of outputs or a byte length that is not the spec's;
/// `NonFiniteAnswer` where a keypoint of a present hand is not finite.
pub fn decode_hand(
    outputs: &[&[u8]],
    side: u32,
    spec: &HandSpec,
    score_threshold: f32,
) -> Result<Vec<Candidate>, TensorProcessorRefusal> {
    crate::frame::frame_length(crate::frame::FrameFormat::Rgb8, side, side)?;
    let &[points, presence] = outputs else {
        return Err(count_error(2));
    };
    let stride = spec.values as usize;
    let count = (spec.keypoints as usize)
        .checked_mul(stride)
        .filter(|count| *count > 0 && stride >= 2)
        .ok_or(shape_error(0))?;
    let points = values(points, count, 0)?;
    let score = values(presence, 1, 1)?.first().copied().unwrap_or(f32::NAN);
    if !(score.is_finite() && score >= score_threshold) {
        return Ok(Vec::new());
    }
    let mut keypoints = Vec::with_capacity(spec.keypoints as usize);
    let mut bbox = [
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    ];
    for point in points.chunks_exact(stride) {
        let (x, y) = match point {
            [x, y, ..] => (f64::from(*x), f64::from(*y)),
            _ => (f64::NAN, f64::NAN),
        };
        if !(x.is_finite() && y.is_finite()) {
            return Err(TensorProcessorRefusal::NonFiniteAnswer);
        }
        bbox[0] = bbox[0].min(x);
        bbox[1] = bbox[1].min(y);
        bbox[2] = bbox[2].max(x);
        bbox[3] = bbox[3].max(y);
        keypoints.push(Some(CandidateKeypoint { x, y, score: None }));
    }
    Ok(vec![Candidate {
        score,
        bbox,
        group: 0,
        payload: CandidatePayload::Keypoints(keypoints),
    }])
}
