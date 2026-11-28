// =============================================================================
// File: nms.rs
// Description: `nms` v1 (processors.md §4.2): candidates in network pixels, a stable descending order by binary32 score, the 5,000-candidate cap, and greedy suppression at IoU ≥ threshold within a group, the IoU in binary64.
// Example: let Suppressed { kept, cut } = nms(candidates, 0.3, MAX_CANDIDATES);
// =============================================================================

use std::cmp::Ordering;

/// The candidate cap (§4.2): OpenCV's `top_k`. Not a refusal: it bounds NMS at
/// `K · (K − 1) / 2 = 12,497,500` IoU evaluations, and the answer reports how many it cut.
pub const MAX_CANDIDATES: usize = 5_000;

/// A keypoint in network pixels, binary64, with its own score when the decoder has one. Its
/// coordinates and score are finite (processors.md §5, rule 3).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CandidateKeypoint {
    /// x.
    pub x: f64,
    /// y.
    pub y: f64,
    /// The keypoint's score, for decoders that have one (YOLO pose).
    pub score: Option<f32>,
}

/// What a candidate carries besides its box.
#[derive(Clone, Debug, PartialEq)]
pub enum CandidatePayload {
    /// Nothing.
    None,
    /// Keypoints in decoder order; an absent keypoint is `None` (§5, rule 3).
    Keypoints(Vec<Option<CandidateKeypoint>>),
    /// A class index (YOLOX).
    Class(u32),
}

/// One candidate: a finite binary32 score, a finite binary64 box `(x1, y1, x2, y2)` in network
/// pixels, the NMS group and a payload.
#[derive(Clone, Debug, PartialEq)]
pub struct Candidate {
    /// The score, compared after rounding to binary32.
    pub score: f32,
    /// The box.
    pub bbox: [f64; 4],
    /// The NMS group: candidates of different groups never suppress each other.
    pub group: u32,
    /// The payload.
    pub payload: CandidatePayload,
}

/// What NMS kept, in its order, and how many candidates the cap cut.
#[derive(Clone, Debug, PartialEq)]
pub struct Suppressed {
    /// The kept candidates: descending score, stable.
    pub kept: Vec<Candidate>,
    /// Candidates beyond the cap, never considered.
    pub cut: usize,
}

/// `b` when `b > a`, else `a`: Python's `max`, so a tie keeps the first argument.
fn larger(a: f64, b: f64) -> f64 {
    if b > a { b } else { a }
}

/// `b` when `b < a`, else `a`: Python's `min`.
fn smaller(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

/// The intersection over union of two boxes in binary64 (§4.2): no `+1` on any length, and 0 when
/// the union is not greater than 0.
#[must_use]
pub fn iou(a: &[f64; 4], b: &[f64; 4]) -> f64 {
    let [ax1, ay1, ax2, ay2] = *a;
    let [bx1, by1, bx2, by2] = *b;
    let width = larger(smaller(ax2, bx2) - larger(ax1, bx1), 0.0);
    let height = larger(smaller(ay2, by2) - larger(ay1, by1), 0.0);
    let inter = width * height;
    let area_a = larger(ax2 - ax1, 0.0) * larger(ay2 - ay1, 0.0);
    let area_b = larger(bx2 - bx1, 0.0) * larger(by2 - by1, 0.0);
    let union = area_a + area_b - inter;
    if union > 0.0 { inter / union } else { 0.0 }
}

/// Greedy NMS (§4.2). Candidates are sorted by descending score, **stably**, with IEEE equality:
/// equal scores, `−0.0` and `+0.0` among them, keep their decode order. The first `cap` are kept
/// for suppression; a candidate is dropped when its IoU with an already kept candidate of the same
/// group is `≥ threshold`.
#[must_use]
pub fn nms(mut candidates: Vec<Candidate>, threshold: f64, cap: usize) -> Suppressed {
    // Scores are finite (every decoder drops a non-finite one), so the comparison is total here;
    // `sort_by` is stable.
    candidates.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(Ordering::Equal));
    let cut = candidates.len().saturating_sub(cap);
    candidates.truncate(cap);
    let mut kept: Vec<Candidate> = Vec::new();
    for candidate in candidates {
        let suppressed = kept
            .iter()
            .any(|k| k.group == candidate.group && iou(&k.bbox, &candidate.bbox) >= threshold);
        if !suppressed {
            kept.push(candidate);
        }
    }
    Suppressed { kept, cut }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_iou_has_no_plus_one_and_zero_area_is_zero() {
        let unit = [0.0, 0.0, 10.0, 10.0];
        assert_eq!(iou(&unit, &unit), 1.0);
        assert_eq!(iou(&unit, &[10.0, 0.0, 20.0, 10.0]), 0.0);
        assert_eq!(iou(&[5.0, 5.0, 5.0, 5.0], &[5.0, 5.0, 5.0, 5.0]), 0.0);
        assert_eq!(iou(&unit, &[0.0, 0.0, 10.0, 3.0]), 0.3);
    }
}
