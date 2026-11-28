// =============================================================================
// File: db.rs
// Description: `decode-db` v1 (the PP-OCR text detector's post-processing, after PaddleOCR's DBPostProcess): a probability map to oriented text boxes. Threshold, border following, minimum-area rectangle, box score, unclip, reading order; project-owned, integer and binary64 arithmetic only, so every host answers the same boxes for the same map.
// Example: let boxes = decode_db(&map_bytes, 960, 0.6, &DbSpec::PPOCR)?;
// =============================================================================

use crate::nms::{Candidate, CandidateKeypoint, CandidatePayload};
use crate::refusal::{PortMismatch, TensorProcessorRefusal};

/// The constants of one DB post-processor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DbSpec {
    /// A pixel is foreground when its probability is above this (`thresh`).
    pub threshold: f32,
    /// The ratio of the unclip distance: `area * ratio / perimeter`.
    pub unclip_ratio: f64,
    /// A box whose shorter side is below this is dropped, and below `min_size + 2` after the unclip.
    pub min_size: f64,
    /// The most contours considered, in the order the border following finds them.
    pub max_candidates: usize,
}

impl DbSpec {
    /// PP-OCRv5 mobile detection: `thresh 0.3`, `unclip_ratio 1.5`, `min_size 3`, `max_candidates 1000`.
    pub const PPOCR: DbSpec = DbSpec {
        threshold: 0.3,
        unclip_ratio: 1.5,
        min_size: 3.0,
        max_candidates: 1000,
    };
}

/// A point in map pixels.
type P = (f64, f64);

/// The rectangle of a point set: its four corners as PaddleOCR orders them (top-left, top-right,
/// bottom-right, bottom-left by the x-sorted rule of `get_mini_boxes`) and its two side lengths.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Rect {
    corners: [P; 4],
    long: f64,
    short: f64,
}

/// The directions around a pixel, clockwise on the screen from east: `(row, column)` steps.
const AROUND: [(i32, i32); 8] = [
    (0, 1),
    (1, 1),
    (1, 0),
    (1, -1),
    (0, -1),
    (-1, -1),
    (-1, 0),
    (-1, 1),
];

#[allow(clippy::indexing_slicing)] // the chain is non-empty with two or more points where it is indexed
/// The convex hull of integer points (Andrew's monotone chain, strictly convex, counter-clockwise).
fn hull(points: &mut Vec<(i32, i32)>) -> Vec<(i32, i32)> {
    points.sort_unstable();
    points.dedup();
    if points.len() < 3 {
        return points.clone();
    }
    let cross = |o: (i32, i32), a: (i32, i32), b: (i32, i32)| -> i64 {
        i64::from(a.0 - o.0) * i64::from(b.1 - o.1) - i64::from(a.1 - o.1) * i64::from(b.0 - o.0)
    };
    let mut lower: Vec<(i32, i32)> = Vec::new();
    for &p in points.iter() {
        while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 0 {
            lower.pop();
        }
        lower.push(p);
    }
    let mut upper: Vec<(i32, i32)> = Vec::new();
    for &p in points.iter().rev() {
        while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 0 {
            upper.pop();
        }
        upper.push(p);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

#[allow(clippy::indexing_slicing)] // four corners, indices 0..=3
/// PaddleOCR's `get_mini_boxes` order of four corners: sort by x, then pick each side's top point
/// first.
fn paddle_order(mut corners: [P; 4]) -> [P; 4] {
    corners.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (i1, i4) = if corners[1].1 > corners[0].1 {
        (0, 1)
    } else {
        (1, 0)
    };
    let (i2, i3) = if corners[3].1 > corners[2].1 {
        (2, 3)
    } else {
        (3, 2)
    };
    [corners[i1], corners[i2], corners[i3], corners[i4]]
}

#[allow(clippy::indexing_slicing)] // the hull index is taken modulo its length
/// The minimum-area rectangle of a point set: for each edge of the convex hull, the rectangle
/// aligned with it; the smallest area wins (the first on a tie).
fn min_area_rect(points: &mut Vec<(i32, i32)>) -> Rect {
    let hull = hull(points);
    let to_f = |p: (i32, i32)| (f64::from(p.0), f64::from(p.1));
    if hull.len() < 2 {
        let p = hull.first().map_or((0.0, 0.0), |p| to_f(*p));
        return Rect {
            corners: [p; 4],
            long: 0.0,
            short: 0.0,
        };
    }
    let mut best: Option<(f64, Rect)> = None;
    for i in 0..hull.len() {
        let a = to_f(hull[i]);
        let b = to_f(hull[(i + 1) % hull.len()]);
        let (dx, dy) = (b.0 - a.0, b.1 - a.1);
        let length = (dx * dx + dy * dy).sqrt();
        if length == 0.0 {
            continue;
        }
        let (ux, uy) = (dx / length, dy / length);
        let (vx, vy) = (-uy, ux);
        let (mut lo_u, mut hi_u, mut lo_v, mut hi_v) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
        for &q in &hull {
            let q = to_f(q);
            let (pu, pv) = (q.0 * ux + q.1 * uy, q.0 * vx + q.1 * vy);
            lo_u = lo_u.min(pu);
            hi_u = hi_u.max(pu);
            lo_v = lo_v.min(pv);
            hi_v = hi_v.max(pv);
        }
        let (width, height) = (hi_u - lo_u, hi_v - lo_v);
        let area = width * height;
        if best.as_ref().is_none_or(|(least, _)| area < *least) {
            let at = |pu: f64, pv: f64| (pu * ux + pv * vx, pu * uy + pv * vy);
            best = Some((
                area,
                Rect {
                    corners: paddle_order([
                        at(lo_u, lo_v),
                        at(hi_u, lo_v),
                        at(hi_u, hi_v),
                        at(lo_u, hi_v),
                    ]),
                    long: width.max(height),
                    short: width.min(height),
                },
            ));
        }
    }
    best.map_or(
        Rect {
            corners: [to_f(hull[0]); 4],
            long: 0.0,
            short: 0.0,
        },
        |(_, rect)| rect,
    )
}

#[allow(clippy::indexing_slicing)] // the window is clipped to the map and the quadrilateral has four corners
/// The mean probability inside a rectangle (PaddleOCR's `box_score_fast`): the box's bounding
/// window clipped to the map, the corners truncated to integers relative to the window, a pixel
/// counted when it lies inside or on the quadrilateral; the sum in binary64, row-major.
fn box_score(map: &[f32], side: usize, corners: &[P; 4]) -> f32 {
    let last = side as f64 - 1.0;
    let clip = |v: f64| v.clamp(0.0, last);
    let min_x = corners.iter().map(|c| c.0).fold(f64::MAX, f64::min);
    let max_x = corners.iter().map(|c| c.0).fold(f64::MIN, f64::max);
    let min_y = corners.iter().map(|c| c.1).fold(f64::MAX, f64::min);
    let max_y = corners.iter().map(|c| c.1).fold(f64::MIN, f64::max);
    let (x0, x1) = (clip(min_x.floor()) as i64, clip(max_x.ceil()) as i64);
    let (y0, y1) = (clip(min_y.floor()) as i64, clip(max_y.ceil()) as i64);
    let quad: Vec<(i64, i64)> = corners
        .iter()
        .map(|c| ((c.0 - x0 as f64) as i64, (c.1 - y0 as f64) as i64))
        .collect();
    let (mut sum, mut count) = (0.0_f64, 0_u64);
    for y in y0..=y1 {
        for x in x0..=x1 {
            let (px, py) = (x - x0, y - y0);
            let (mut positive, mut negative) = (false, false);
            for k in 0..4 {
                let (a, b) = (quad[k], quad[(k + 1) % 4]);
                let cross = (b.0 - a.0) * (py - a.1) - (b.1 - a.1) * (px - a.0);
                positive |= cross > 0;
                negative |= cross < 0;
            }
            if !(positive && negative) {
                sum += f64::from(map[(y as usize) * side + x as usize]);
                count += 1;
            }
        }
    }
    if count == 0 {
        0.0
    } else {
        (sum / count as f64) as f32
    }
}

#[allow(clippy::indexing_slicing)] // the label image has a frame of one pixel and every index is a neighbour of an interior pixel
/// Every border of the foreground (outer borders and hole borders, Suzuki and Abe 1985), in the
/// order its starting pixel is met in raster order; `visit` gets the border's pixels (x, y)
/// and says whether to go on. The image has a zero frame of one pixel. A border pixel is `(x, y)`, i.e. (column, row).
fn borders(mask: &[u8], side: usize, mut visit: impl FnMut(&mut Vec<(i32, i32)>) -> bool) {
    let stride = side + 2;
    let at = |i: i32, j: i32| (i as usize) * stride + j as usize;
    let mut f: Vec<i32> = vec![0; stride * stride];
    for i in 0..side {
        for j in 0..side {
            f[(i + 1) * stride + j + 1] = i32::from(mask[i * side + j] != 0);
        }
    }
    let mut nbd = 1_i32;
    let mut points: Vec<(i32, i32)> = Vec::new();
    for i in 1..=side as i32 {
        for j in 1..=side as i32 {
            let value = f[at(i, j)];
            if value == 0 {
                continue;
            }
            // the first neighbour examined, as a direction index into AROUND
            let from = if value == 1 && f[at(i, j - 1)] == 0 {
                4 // an outer border: start from the west pixel
            } else if value >= 1 && f[at(i, j + 1)] == 0 {
                0 // a hole border: start from the east pixel
            } else {
                continue;
            };
            nbd += 1;
            points.clear();
            points.push((j - 1, i - 1));
            let neighbour = |d: usize| (i + AROUND[d].0, j + AROUND[d].1);
            // (3.1) clockwise around (i, j) from `from`, the first non-zero pixel
            let first = (0..8)
                .map(|k| (from + k) % 8)
                .find(|d| f[at(neighbour(*d).0, neighbour(*d).1)] != 0);
            match first {
                None => f[at(i, j)] = -nbd,
                Some(d) => {
                    let (i1, j1) = neighbour(d);
                    let (mut i2, mut j2) = (i1, j1);
                    let (mut i3, mut j3) = (i, j);
                    loop {
                        // (3.3) counter-clockwise around (i3, j3) after (i2, j2), the first non-zero pixel
                        let direction = AROUND
                            .iter()
                            .position(|s| (i3 + s.0, j3 + s.1) == (i2, j2))
                            .unwrap_or(0);
                        let mut east_examined_zero = false;
                        let mut found = (i3, j3);
                        for k in 1..=8 {
                            let d = (direction + 8 - (k % 8)) % 8;
                            let (ni, nj) = (i3 + AROUND[d].0, j3 + AROUND[d].1);
                            if f[at(ni, nj)] != 0 {
                                found = (ni, nj);
                                break;
                            }
                            if d == 0 {
                                east_examined_zero = true;
                            }
                        }
                        let (i4, j4) = found;
                        // (3.4)
                        if east_examined_zero {
                            f[at(i3, j3)] = -nbd;
                        } else if f[at(i3, j3)] == 1 {
                            f[at(i3, j3)] = nbd;
                        }
                        points.push((j3 - 1, i3 - 1));
                        // (3.5)
                        if (i4, j4) == (i, j) && (i3, j3) == (i1, j1) {
                            break;
                        }
                        (i2, j2) = (i3, j3);
                        (i3, j3) = (i4, j4);
                    }
                }
            }
            if !visit(&mut points) {
                return;
            }
        }
    }
}

/// `decode-db` v1: the probability map (`side × side` binary32, little-endian) to oriented text boxes, in reading order.
///
/// Per border of the map `pixel > threshold`: the minimum-area rectangle; dropped when its shorter side is under `min_size`;
/// its score is the mean probability inside it (a non-finite probability reads as zero), dropped when under
/// `box_threshold`; unclipped by `area * unclip_ratio / perimeter` on every side (the rectangle grown, exactly, where PaddleOCR
/// offsets the polygon with Clipper and rounds to integers), dropped when its shorter side is under `min_size + 2`. A box is a
/// candidate whose bounding box is the quadrilateral's and whose four keypoints are its corners (top-left, top-right,
/// bottom-right, bottom-left), in map pixels. The order is PaddleOCR's `sorted_boxes`.
///
/// # Errors
/// `ProfilePorts` when the output is not `side × side` binary32 values.
pub fn decode_db(
    output: &[u8],
    side: u32,
    box_threshold: f32,
    spec: &DbSpec,
) -> Result<Vec<Candidate>, TensorProcessorRefusal> {
    let side = side as usize;
    let count = side
        .checked_mul(side)
        .ok_or(TensorProcessorRefusal::ProfilePorts {
            port: 0,
            mismatch: PortMismatch::Shape,
        })?;
    if output.len() != count * 4 {
        return Err(TensorProcessorRefusal::ProfilePorts {
            port: 0,
            mismatch: PortMismatch::Shape,
        });
    }
    let map: Vec<f32> = output
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| {
            let v = f32::from_le_bytes(*chunk);
            if v.is_finite() { v } else { 0.0 }
        })
        .collect();
    let mask: Vec<u8> = map.iter().map(|v| u8::from(*v > spec.threshold)).collect();
    let mut found: Vec<([P; 4], f32)> = Vec::new();
    let mut seen = 0_usize;
    borders(&mask, side, |points| {
        seen += 1;
        let rect = min_area_rect(points);
        if rect.short >= spec.min_size {
            let score = box_score(&map, side, &rect.corners);
            if score >= box_threshold {
                let distance =
                    rect.long * rect.short * spec.unclip_ratio / (2.0 * (rect.long + rect.short));
                // the rectangle grown by `distance` on every side, in its own frame
                let centre = (
                    rect.corners.iter().map(|c| c.0).sum::<f64>() / 4.0,
                    rect.corners.iter().map(|c| c.1).sum::<f64>() / 4.0,
                );
                let grown = grow(&rect.corners, centre, distance);
                let short = (rect.short + 2.0 * distance).min(rect.long + 2.0 * distance);
                if short >= spec.min_size + 2.0 {
                    found.push((paddle_order(grown), score));
                }
            }
        }
        seen < spec.max_candidates
    });
    let mut boxes = sorted_boxes(found);
    Ok(boxes
        .drain(..)
        .map(|(corners, score)| {
            let xs = corners.iter().map(|c| c.0);
            let ys = corners.iter().map(|c| c.1);
            Candidate {
                score,
                bbox: [
                    xs.clone().fold(f64::MAX, f64::min),
                    ys.clone().fold(f64::MAX, f64::min),
                    xs.fold(f64::MIN, f64::max),
                    ys.fold(f64::MIN, f64::max),
                ],
                group: 0,
                payload: CandidatePayload::Keypoints(
                    corners
                        .iter()
                        .map(|c| {
                            Some(CandidateKeypoint {
                                x: c.0,
                                y: c.1,
                                score: None,
                            })
                        })
                        .collect(),
                ),
            }
        })
        .collect())
}

/// The corners of a rectangle moved `distance` away from its centre along each of its own axes.
fn grow(corners: &[P; 4], centre: P, distance: f64) -> [P; 4] {
    // the edge vectors of the ordered corners: top (0 -> 1) and left (0 -> 3)
    let unit = |a: P, b: P| {
        let (dx, dy) = (b.0 - a.0, b.1 - a.1);
        let length = (dx * dx + dy * dy).sqrt();
        if length == 0.0 {
            (0.0, 0.0)
        } else {
            (dx / length, dy / length)
        }
    };
    let (ux, uy) = unit(corners[0], corners[1]);
    let (vx, vy) = unit(corners[0], corners[3]);
    let mut grown = *corners;
    for corner in &mut grown {
        let (dx, dy) = (corner.0 - centre.0, corner.1 - centre.1);
        let along_u = dx * ux + dy * uy;
        let along_v = dx * vx + dy * vy;
        let su = if along_u >= 0.0 { 1.0 } else { -1.0 };
        let sv = if along_v >= 0.0 { 1.0 } else { -1.0 };
        *corner = (
            corner.0 + su * distance * ux + sv * distance * vx,
            corner.1 + su * distance * uy + sv * distance * vy,
        );
    }
    grown
}

#[allow(clippy::indexing_slicing)] // the indices are bounded by the loop over the vector
/// PaddleOCR's `sorted_boxes`: by the top-left corner's `(y, x)`, then a pass that swaps neighbours less than ten pixels
/// apart in `y` when the later one is left of the earlier.
fn sorted_boxes(mut boxes: Vec<([P; 4], f32)>) -> Vec<([P; 4], f32)> {
    boxes.sort_by(|a, b| {
        a.0[0]
            .1
            .total_cmp(&b.0[0].1)
            .then(a.0[0].0.total_cmp(&b.0[0].0))
    });
    for i in 0..boxes.len().saturating_sub(1) {
        for j in (0..=i).rev() {
            if (boxes[j + 1].0[0].1 - boxes[j].0[0].1).abs() < 10.0
                && boxes[j + 1].0[0].0 < boxes[j].0[0].0
            {
                boxes.swap(j, j + 1);
            } else {
                break;
            }
        }
    }
    boxes
}

#[cfg(test)]
#[allow(clippy::indexing_slicing, clippy::unwrap_used)]
mod tests {
    use super::*;

    fn map_of(side: usize, fill: impl Fn(usize, usize) -> f32) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(side * side * 4);
        for y in 0..side {
            for x in 0..side {
                bytes.extend_from_slice(&fill(x, y).to_le_bytes());
            }
        }
        bytes
    }

    fn corners_of(candidate: &Candidate) -> Vec<(f64, f64)> {
        match &candidate.payload {
            CandidatePayload::Keypoints(points) => points
                .iter()
                .map(|p| p.map(|p| (p.x, p.y)).unwrap())
                .collect(),
            _ => panic!("keypoints"),
        }
    }

    /// **A filled rectangle gives one box, unclipped by `area * 1.5 / perimeter`**: 40 x 10 pixels at (20, 30) is a
    /// rectangle of the pixel centres 39 x 9; `d = 39 * 9 * 1.5 / 96`.
    #[test]
    fn one_rectangle_one_box() {
        let side = 100;
        let map = map_of(side, |x, y| {
            if (20..60).contains(&x) && (30..40).contains(&y) {
                0.9
            } else {
                0.0
            }
        });
        let boxes = decode_db(&map, 100, 0.6, &DbSpec::PPOCR).unwrap();
        assert_eq!(boxes.len(), 1);
        let d = 39.0 * 9.0 * 1.5 / (2.0 * (39.0 + 9.0));
        let want = [
            (20.0 - d, 30.0 - d),
            (59.0 + d, 30.0 - d),
            (59.0 + d, 39.0 + d),
            (20.0 - d, 39.0 + d),
        ];
        for (got, want) in corners_of(&boxes[0]).iter().zip(want) {
            assert!(
                (got.0 - want.0).abs() < 1e-9 && (got.1 - want.1).abs() < 1e-9,
                "{got:?} {want:?}"
            );
        }
        assert!((f64::from(boxes[0].score) - 0.9).abs() < 1e-6);
    }

    /// **Low probability, a thin sliver and a weak mean are dropped; the threshold is strict**: a pixel equal to the
    /// threshold is background.
    #[test]
    fn weak_thin_and_threshold_equal_regions_are_dropped() {
        let side = 100;
        let weak = map_of(side, |x, y| {
            if (20..60).contains(&x) && (30..40).contains(&y) {
                0.5
            } else {
                0.0
            }
        });
        assert!(
            decode_db(&weak, 100, 0.6, &DbSpec::PPOCR)
                .unwrap()
                .is_empty()
        );
        let thin = map_of(side, |x, y| {
            if (20..60).contains(&x) && (30..32).contains(&y) {
                0.9
            } else {
                0.0
            }
        });
        assert!(
            decode_db(&thin, 100, 0.6, &DbSpec::PPOCR)
                .unwrap()
                .is_empty()
        );
        let at_threshold = map_of(side, |x, y| {
            if (20..60).contains(&x) && (30..40).contains(&y) {
                0.3
            } else {
                0.0
            }
        });
        assert!(
            decode_db(&at_threshold, 100, 0.0, &DbSpec::PPOCR)
                .unwrap()
                .is_empty()
        );
    }

    /// **Reading order**: boxes in the same band are left to right, bands top to bottom.
    #[test]
    fn boxes_come_in_reading_order() {
        let side = 120;
        let map = map_of(side, |x, y| {
            let block =
                |x0: usize, y0: usize| (x0..x0 + 30).contains(&x) && (y0..y0 + 12).contains(&y);
            if block(70, 10) || block(10, 12) || block(10, 80) {
                0.95
            } else {
                0.0
            }
        });
        let boxes = decode_db(&map, 120, 0.6, &DbSpec::PPOCR).unwrap();
        assert_eq!(boxes.len(), 3);
        let tops: Vec<(i64, i64)> = boxes
            .iter()
            .map(|b| {
                (
                    corners_of(b)[0].0.round() as i64,
                    corners_of(b)[0].1.round() as i64,
                )
            })
            .collect();
        assert!(
            tops[0].0 < tops[1].0 && tops[1].0 > 0 && tops[2].1 > tops[1].1,
            "{tops:?}"
        );
    }

    /// **A tilted bar gives a tilted box**: the minimum-area rectangle follows the bar, and the box is not axis-aligned.
    #[test]
    fn a_tilted_bar_is_a_tilted_box() {
        let side = 120;
        let map = map_of(side, |x, y| {
            // a bar along y = x, 8 pixels thick
            let (xf, yf) = (x as f64, y as f64);
            let along = (xf + yf) / 2f64.sqrt();
            let across = (xf - yf) / 2f64.sqrt();
            if (30.0..110.0).contains(&along) && across.abs() < 4.0 {
                0.9
            } else {
                0.0
            }
        });
        let boxes = decode_db(&map, 120, 0.6, &DbSpec::PPOCR).unwrap();
        assert_eq!(boxes.len(), 1);
        let c = corners_of(&boxes[0]);
        assert!((c[0].0 - c[3].0).abs() > 2.0, "{c:?}");
    }

    /// **A hole in a blob gives a second border whose weak interior is dropped by its score**, so a ring yields one box.
    #[test]
    fn a_ring_yields_one_box() {
        let side = 100;
        let map = map_of(side, |x, y| {
            let outer = (20..70).contains(&x) && (20..60).contains(&y);
            let inner = (35..55).contains(&x) && (30..50).contains(&y);
            if outer && !inner { 0.9 } else { 0.0 }
        });
        let boxes = decode_db(&map, 100, 0.6, &DbSpec::PPOCR).unwrap();
        assert_eq!(boxes.len(), 1);
    }

    /// **The output must be `side x side` binary32; a non-finite probability reads as zero.**
    #[test]
    fn the_shape_is_checked_and_non_finite_reads_as_zero() {
        assert!(decode_db(&[0; 12], 100, 0.6, &DbSpec::PPOCR).is_err());
        let map = map_of(20, |_, _| f32::NAN);
        assert!(decode_db(&map, 20, 0.6, &DbSpec::PPOCR).unwrap().is_empty());
    }

    /// **An isolated pixel and a one-pixel line are borders the filter drops**, never a panic.
    #[test]
    fn degenerate_borders_are_dropped() {
        let side = 40;
        let map = map_of(side, |x, y| {
            if (x == 5 && y == 5) || (y == 20 && (3..30).contains(&x)) {
                0.9
            } else {
                0.0
            }
        });
        assert!(decode_db(&map, 40, 0.0, &DbSpec::PPOCR).unwrap().is_empty());
    }
}
