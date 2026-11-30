// =============================================================================
// File: decode.rs
// Description: YuNet, SCRFD, YOLO and YOLOX decoders (processors.md §5) with the score, threshold and non-finite rules of §4.3 and §5: graph outputs read as binary32, boxes and landmarks derived in binary64, candidates in network pixels.
// Example: let candidates = decode_yunet(&outputs, 640, 0.5_f32)?;
// =============================================================================

use crate::nms::{Candidate, CandidateKeypoint, CandidatePayload};
use crate::refusal::{PortMismatch, TensorProcessorRefusal};
use tenta_numerics::tenta_exp;

/// YuNet's output ports, in port order: `cls`, `obj`, `bbox`, `kps` for strides 8, 16 and 32
/// (photos/capture-results.md; the ONNX file's own output order). Each with its values per anchor.
pub const YUNET_PORTS: [(&str, usize); 12] = [
    ("cls_8", 1),
    ("cls_16", 1),
    ("cls_32", 1),
    ("obj_8", 1),
    ("obj_16", 1),
    ("obj_32", 1),
    ("bbox_8", 4),
    ("bbox_16", 4),
    ("bbox_32", 4),
    ("kps_8", 10),
    ("kps_16", 10),
    ("kps_32", 10),
];

/// YuNet's strides.
const STRIDES: [u32; 3] = [8, 16, 32];

/// Clamps to `[0, 1]` with the contract's two comparisons, which is exactly what `f32::clamp`
/// does (`if v < lo`, then `if v > hi`, so `−0.0` stays `−0.0` as in the oracle): `+∞` becomes 1
/// and `−∞` 0, so an infinite `cls` or `obj` counts like any other value, as in TentaFlow (§5.1).
/// A NaN never reaches it.
fn clamp_unit(v: f32) -> f32 {
    v.clamp(0.0, 1.0)
}

/// YuNet's score (§5.1, revision 2): `√(f32(clamp(cls, 0, 1) · clamp(obj, 0, 1)))`, the product
/// rounded to binary32 and then the correctly rounded binary32 square root, as TentaFlow computes
/// it. `None` when `cls` or `obj` is NaN: the cell is dropped.
#[must_use]
pub fn yunet_score(cls: f32, obj: f32) -> Option<f32> {
    if cls.is_nan() || obj.is_nan() {
        return None;
    }
    Some((clamp_unit(cls) * clamp_unit(obj)).sqrt())
}

/// §4.3: a score is kept when it is finite and `score ≥ threshold`, both binary32.
fn passes(score: f32, threshold: f32) -> bool {
    score.is_finite() && score >= threshold
}

/// A keypoint, or `None` when a derived coordinate is not finite (§5, rule 3).
fn landmark(x: f64, y: f64) -> Option<CandidateKeypoint> {
    (x.is_finite() && y.is_finite()).then_some(CandidateKeypoint { x, y, score: None })
}

/// Little-endian binary32 values.
fn values(bytes: &[u8]) -> impl Iterator<Item = f32> + '_ {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| f32::from_le_bytes(*w))
}

fn shape_error(port: usize) -> TensorProcessorRefusal {
    TensorProcessorRefusal::ProfilePorts {
        port,
        mismatch: PortMismatch::Shape,
    }
}

fn check_length(
    bytes: &[u8],
    count: usize,
    width: usize,
    port: usize,
) -> Result<(), TensorProcessorRefusal> {
    let expected = count.checked_mul(width).and_then(|n| n.checked_mul(4));
    if expected != Some(bytes.len()) {
        return Err(shape_error(port));
    }
    Ok(())
}

fn at(bytes: &[u8], index: usize) -> f32 {
    let Some(start) = index.checked_mul(4) else {
        return f32::NAN;
    };
    let Some(end) = start.checked_add(4) else {
        return f32::NAN;
    };
    match bytes.get(start..end) {
        Some([a, b, c, d]) => f32::from_le_bytes([*a, *b, *c, *d]),
        _ => f32::NAN,
    }
}

fn canvas(side: u32) -> Result<(), TensorProcessorRefusal> {
    crate::frame::frame_length(crate::frame::FrameFormat::Rgb8, side, side).map(|_| ())
}

/// The decoded YuNet candidates, in network-input pixels and in decode order: strides 8, 16, 32,
/// each grid row-major (§5.1).
///
/// - Score: [`yunet_score`], kept by `passes` at `score_threshold`.
/// - Box: `cx = (gx + b₀) · s`, `cy = (gy + b₁) · s`, `w = tenta-exp(b₂) · s`,
///   `h = tenta-exp(b₃) · s`; corners `c ∓ w · 0.5`; all binary64. A non-finite corner drops the
///   cell before NMS (§5, rule 2).
/// - Landmarks: five points `((gx + k₂ⱼ) · s, (gy + k₂ⱼ₊₁) · s)`; a non-finite one is absent.
///
/// `outputs` are the twelve ports of [`YUNET_PORTS`], in that order, as little-endian bytes.
///
/// # Errors
/// `FrameExtent` for an invalid canvas; [`TensorProcessorRefusal::ProfilePorts`] when the outputs
/// are not twelve, or a port's length is not its anchors times its values.
pub fn decode_yunet(
    outputs: &[&[u8]],
    side: u32,
    score_threshold: f32,
) -> Result<Vec<Candidate>, TensorProcessorRefusal> {
    canvas(side)?;
    let &[
        cls8,
        cls16,
        cls32,
        obj8,
        obj16,
        obj32,
        bbox8,
        bbox16,
        bbox32,
        kps8,
        kps16,
        kps32,
    ] = outputs
    else {
        return Err(TensorProcessorRefusal::ProfilePorts {
            port: YUNET_PORTS.len(),
            mismatch: PortMismatch::Count,
        });
    };
    let strides = [
        (cls8, obj8, bbox8, kps8),
        (cls16, obj16, bbox16, kps16),
        (cls32, obj32, bbox32, kps32),
    ];
    // Every length first, so that a short port refuses before any candidate is built.
    for (index, (cls, obj, bbox, kps)) in strides.iter().enumerate() {
        let grid = (side / STRIDES.get(index).copied().unwrap_or(1)) as usize;
        let anchors = grid * grid;
        for (port, (bytes, width)) in [(cls, 1), (obj, 1), (bbox, 4), (kps, 10)]
            .iter()
            .enumerate()
        {
            if bytes.len() != anchors * width * 4 {
                return Err(TensorProcessorRefusal::ProfilePorts {
                    port: port * 3 + index,
                    mismatch: PortMismatch::Shape,
                });
            }
        }
    }
    let mut candidates = Vec::new();
    for ((cls, obj, bbox, kps), stride) in strides.into_iter().zip(STRIDES) {
        let grid = side / stride;
        let s = f64::from(stride);
        let cells = values(cls)
            .zip(values(obj))
            .zip(bbox.as_chunks::<16>().0.iter())
            .zip(kps.as_chunks::<40>().0.iter());
        for (i, (((c, o), b), k)) in (0_u32..).zip(cells) {
            let Some(score) = yunet_score(c, o) else {
                continue;
            };
            if !passes(score, score_threshold) {
                continue;
            }
            let gx = f64::from(i % grid);
            let gy = f64::from(i / grid);
            let mut b = values(b).map(f64::from);
            let (b0, b1, b2, b3) = (
                b.next().unwrap_or(f64::NAN),
                b.next().unwrap_or(f64::NAN),
                b.next().unwrap_or(f64::NAN),
                b.next().unwrap_or(f64::NAN),
            );
            let cx = (gx + b0) * s;
            let cy = (gy + b1) * s;
            let w = tenta_exp(b2) * s;
            let h = tenta_exp(b3) * s;
            let bbox = [cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5];
            if !bbox.iter().all(|v| v.is_finite()) {
                continue;
            }
            let mut points = [0.0_f64; 10];
            for (point, v) in points.iter_mut().zip(values(k)) {
                *point = f64::from(v);
            }
            let landmarks = points
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&[x, y]| landmark((gx + x) * s, (gy + y) * s))
                .collect();
            candidates.push(Candidate {
                score,
                bbox,
                group: 0,
                payload: CandidatePayload::Keypoints(landmarks),
            });
        }
    }
    Ok(candidates)
}

/// SCRFD's nine output names in graph port order, at strides 8, 16 and 32.
pub const SCRFD_PORTS: [(&str, usize); 9] = [
    ("443", 1),
    ("468", 1),
    ("493", 1),
    ("446", 4),
    ("471", 4),
    ("496", 4),
    ("449", 10),
    ("474", 10),
    ("499", 10),
];

/// Decodes SCRFD's cell-major pairs of anchors, with centres at each cell's top-left (§5.2).
///
/// # Errors
/// `FrameExtent` for an invalid canvas; `ProfilePorts` for a count or byte-length mismatch.
pub fn decode_scrfd(
    outputs: &[&[u8]],
    side: u32,
    score_threshold: f32,
) -> Result<Vec<Candidate>, TensorProcessorRefusal> {
    canvas(side)?;
    let &[sc8, sc16, sc32, b8, b16, b32, k8, k16, k32] = outputs else {
        return Err(TensorProcessorRefusal::ProfilePorts {
            port: 9,
            mismatch: PortMismatch::Count,
        });
    };
    let heads = [(sc8, b8, k8), (sc16, b16, k16), (sc32, b32, k32)];
    for (i, ((score, bbox, kps), stride)) in heads.iter().zip(STRIDES).enumerate() {
        let grid = (side / stride) as usize;
        let anchors = grid * grid * 2;
        check_length(score, anchors, 1, i)?;
        check_length(bbox, anchors, 4, i + 3)?;
        check_length(kps, anchors, 10, i + 6)?;
    }
    let mut candidates = Vec::new();
    for ((scores, boxes, points), stride) in heads.into_iter().zip(STRIDES) {
        let grid = side / stride;
        let s = f64::from(stride);
        for (i, ((score, bbox), kps)) in (0_u32..).zip(
            values(scores)
                .zip(boxes.as_chunks::<16>().0.iter())
                .zip(points.as_chunks::<40>().0.iter()),
        ) {
            if !passes(score, score_threshold) {
                continue;
            }
            let cx = f64::from((i / 2) % grid) * s;
            let cy = f64::from((i / 2) / grid) * s;
            let mut ds = values(bbox).map(f64::from);
            let bbox = [
                cx - ds.next().unwrap_or(f64::NAN) * s,
                cy - ds.next().unwrap_or(f64::NAN) * s,
                cx + ds.next().unwrap_or(f64::NAN) * s,
                cy + ds.next().unwrap_or(f64::NAN) * s,
            ];
            if !bbox.iter().all(|v| v.is_finite()) {
                continue;
            }
            let landmarks = kps
                .as_chunks::<8>()
                .0
                .iter()
                .map(|pair| {
                    let mut xy = values(pair).map(f64::from);
                    landmark(
                        cx + xy.next().unwrap_or(f64::NAN) * s,
                        cy + xy.next().unwrap_or(f64::NAN) * s,
                    )
                })
                .collect();
            candidates.push(Candidate {
                score,
                bbox,
                group: 0,
                payload: CandidatePayload::Keypoints(landmarks),
            });
        }
    }
    Ok(candidates)
}

/// The output layout declared by a YOLO profile (§5.3), never guessed from a run's bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum YoloLayout {
    /// `[1, attrs, anchors]`.
    AttributesFirst,
    /// `[1, anchors, attrs]`.
    AnchorsFirst,
}

/// The declared YOLO keypoints and their minimum (§5.3).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct YoloSpec {
    /// Output layout.
    pub layout: YoloLayout,
    /// Zero for face boxes, five for face landmarks, seventeen for pose.
    pub keypoints: usize,
    /// Pose uses `Some(0.2_f32)`; face landmarks use `None`.
    pub keypoint_minimum: Option<f32>,
}

/// Decodes in-graph YOLO boxes and optional triplet keypoints (§5.3), before NMS and back-map.
///
/// # Errors
/// `ProfilePorts` if the declared shape overflows or differs from the output byte length.
pub fn decode_yolo(
    output: &[u8],
    anchors: usize,
    spec: YoloSpec,
    score_threshold: f32,
) -> Result<Vec<Candidate>, TensorProcessorRefusal> {
    let attrs = spec
        .keypoints
        .checked_mul(3)
        .and_then(|n| n.checked_add(5))
        .ok_or_else(|| shape_error(0))?;
    check_length(output, anchors, attrs, 0)?;
    let mut candidates = Vec::with_capacity(anchors);
    for n in 0..anchors {
        let value = |a: usize| {
            at(
                output,
                match spec.layout {
                    YoloLayout::AttributesFirst => a * anchors + n,
                    YoloLayout::AnchorsFirst => n * attrs + a,
                },
            )
        };
        let score = value(4);
        if !passes(score, score_threshold) {
            continue;
        }
        let (cx, cy, w, h) = (
            f64::from(value(0)),
            f64::from(value(1)),
            f64::from(value(2)),
            f64::from(value(3)),
        );
        let bbox = [cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5];
        if !bbox.iter().all(|v| v.is_finite()) {
            continue;
        }
        let points = (0..spec.keypoints)
            .map(|j| {
                let (x, y, v) = (
                    f64::from(value(5 + 3 * j)),
                    f64::from(value(6 + 3 * j)),
                    value(7 + 3 * j),
                );
                if !v.is_finite() || spec.keypoint_minimum.is_some_and(|minimum| v < minimum) {
                    return None;
                }
                landmark(x, y).map(|mut point| {
                    point.score = Some(v);
                    point
                })
            })
            .collect();
        candidates.push(Candidate {
            score,
            bbox,
            group: 0,
            payload: CandidatePayload::Keypoints(points),
        });
    }
    Ok(candidates)
}

/// A kept YOLOX class and its NMS output-label group (§5.4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct YoloClass {
    /// COCO class index.
    pub class: u32,
    /// Classes with the same output label share this suppression group.
    pub group: u32,
}

/// **`decode-classes` v1**: a classifier's one output, `[1, classes]` scores, as one candidate a class.
///
/// The probabilities are the softmax of the scores in binary64: `e[k] = tenta-exp(x[k] - m)` with `m` the largest score,
/// their sum taken in class order from zero, `p[k] = e[k] / sum`, then rounded to binary32. A class whose probability is at
/// or above the threshold is a candidate: its score the probability, its box the whole canvas (the classifier saw the whole
/// image), its payload the class. The candidates come in descending score, a tie in class order; nothing suppresses them.
///
/// # Errors
/// `FrameExtent` for an invalid canvas; `ProfilePorts` for a byte-length mismatch; `NonFiniteAnswer` where a score is not
/// a number or is infinite: a classifier that answers no number has no answer.
pub fn decode_classes(
    output: &[u8],
    classes: u32,
    side: u32,
    score_threshold: f32,
) -> Result<Vec<Candidate>, TensorProcessorRefusal> {
    canvas(side)?;
    check_length(output, classes as usize, 1, 0)?;
    let scores: Vec<f64> = values(output).map(f64::from).collect();
    if scores.is_empty() || scores.iter().any(|score| !score.is_finite()) {
        return Err(TensorProcessorRefusal::NonFiniteAnswer);
    }
    let largest = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let powers: Vec<f64> = scores
        .iter()
        .map(|score| tenta_exp(score - largest))
        .collect();
    let mut sum = 0.0_f64;
    for power in &powers {
        sum += power;
    }
    let extent = f64::from(side);
    let mut candidates: Vec<Candidate> = (0_u32..)
        .zip(&powers)
        .map(|(class, power)| (class, (power / sum) as f32))
        .filter(|(_, probability)| passes(*probability, score_threshold))
        .map(|(class, probability)| Candidate {
            score: probability,
            bbox: [0.0, 0.0, extent, extent],
            group: class,
            payload: CandidatePayload::Class(class),
        })
        .collect();
    // stable: equal probabilities stay in class order
    candidates.sort_by(|a, b| b.score.total_cmp(&a.score));
    Ok(candidates)
}

/// Decodes YOLOX's anchor-major `[1, A, 85]` (§5.4). `None` keeps all winning classes in group
/// zero; a deployment's keep set maps each winning class to its output-label group.
///
/// # Errors
/// `FrameExtent` for an invalid canvas; `ProfilePorts` for a byte-length mismatch.
pub fn decode_yolox(
    output: &[u8],
    side: u32,
    score_threshold: f32,
    keep: Option<&[YoloClass]>,
) -> Result<Vec<Candidate>, TensorProcessorRefusal> {
    canvas(side)?;
    let anchors: usize = STRIDES
        .into_iter()
        .map(|s| {
            let g = (side / s) as usize;
            g * g
        })
        .sum();
    check_length(output, anchors, 85, 0)?;
    let mut rows = output.as_chunks::<{ 85 * 4 }>().0.iter();
    let mut candidates = Vec::with_capacity(anchors);
    for stride in STRIDES {
        let grid = side / stride;
        let s = f64::from(stride);
        for gy in 0..grid {
            for gx in 0..grid {
                let Some(row) = rows.next() else {
                    return Err(shape_error(0));
                };
                let obj = at(row, 4);
                if !passes(obj, score_threshold) {
                    continue;
                }
                let mut best = None;
                let mut best_value = 0.0_f32;
                for (class, value) in (0_u32..).zip(values(row).skip(5)) {
                    if value > best_value {
                        best = Some(class);
                        best_value = value;
                    }
                }
                let Some(class) = best else {
                    continue;
                };
                let score = obj * best_value;
                if !passes(score, score_threshold) {
                    continue;
                }
                let group = match keep {
                    None => 0,
                    Some(classes) => match classes.iter().find(|entry| entry.class == class) {
                        Some(entry) => entry.group,
                        None => continue,
                    },
                };
                let cx = (f64::from(at(row, 0)) + f64::from(gx)) * s;
                let cy = (f64::from(at(row, 1)) + f64::from(gy)) * s;
                let w = tenta_exp(f64::from(at(row, 2))) * s;
                let h = tenta_exp(f64::from(at(row, 3))) * s;
                let bbox = [cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5];
                if bbox.iter().all(|v| v.is_finite()) {
                    candidates.push(Candidate {
                        score,
                        bbox,
                        group,
                        payload: CandidatePayload::Class(class),
                    });
                }
            }
        }
    }
    Ok(candidates)
}
