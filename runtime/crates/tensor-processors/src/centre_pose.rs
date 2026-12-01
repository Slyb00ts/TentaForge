// =============================================================================
// File: centre_pose.rs
// Description: `decode-centre-pose` v1: one person's keypoints from a centre map, keypoint heatmaps, regressions and offsets (MoveNet's own decode, on the host).
// Example: let person = decode_centre_pose(&[centre, heat, regress, offset], 192, &spec, 0.2)?;
// =============================================================================

//! **`decode-centre-pose` v1** (TF-P02-104; the contract is `decisions/ADR-0045-amendment-2026-12-01-graph-cut.md`, decision 5). A
//! single-pose CenterNet export (MoveNet) ends in nodes that pick the person's centre cell, read each keypoint's regression there, weigh
//! the keypoint's heatmap by the distance from that regression, pick its largest cell and refine it by the cell's offset. This is that
//! decode, operation for operation in binary32 and in the nodes' order, over the four maps the profile's cut hands out:
//!
//! 0. `centre`, `grid · grid` values: the centre score of each cell, already weighted by the model's own table of distances from the grid's
//!    middle (the cut keeps that product in the graph);
//! 1. `heat`, `[keypoints, grid, grid]`: each keypoint's probability a cell;
//! 2. `regress`, `[2 · keypoints, grid, grid]`: for keypoint `k`, plane `2k` its row and plane `2k + 1` its column, relative to the cell;
//! 3. `offset`, the same shape: the refinement within the picked cell.
//!
//! A map is row-major, the planes of a tensor in order.

use crate::nms::{Candidate, CandidateKeypoint, CandidatePayload};
use crate::refusal::{PortMismatch, TensorProcessorRefusal};

/// The maps of a centre-pose head and the constants of its decode.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CentrePoseSpec {
    /// The side of every map, in cells.
    pub grid: u32,
    /// The keypoints of a person.
    pub keypoints: u32,
    /// What is added to a cell's distance from a keypoint's regression before the heatmap is divided by it.
    pub reach: f32,
    /// A keypoint whose probability is below this is absent from the answer.
    pub keypoint_minimum: f32,
}

fn shape_error(port: usize) -> TensorProcessorRefusal {
    TensorProcessorRefusal::ProfilePorts {
        port,
        mismatch: PortMismatch::Shape,
    }
}

/// The little-endian binary32 values of a port of `planes` maps, or the port's shape refusal.
fn map(
    bytes: &[u8],
    planes: usize,
    cells: usize,
    port: usize,
) -> Result<Vec<f32>, TensorProcessorRefusal> {
    let expected = planes
        .checked_mul(cells)
        .and_then(|count| count.checked_mul(4));
    if expected != Some(bytes.len()) {
        return Err(shape_error(port));
    }
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect())
}

/// The index of the first largest value (`ArgMax` with `select_last_index` 0). A value that is not a number is never the largest;
/// where no value exceeds negative infinity (every one is that or no number), the first index.
fn first_largest(values: impl Iterator<Item = f32>) -> usize {
    let mut best = (0, f32::NEG_INFINITY);
    for (index, value) in values.enumerate() {
        if value > best.1 {
            best = (index, value);
        }
    }
    best.0
}

/// **The one person of a centre-pose head**, in canvas pixels, or no candidate.
///
/// 1. The centre cell `(cy, cx)` is the first largest value of `centre`.
/// 2. For keypoint `k`, `ry = f32(cy) + regress[2k][cy][cx]` and `rx = f32(cx) + regress[2k + 1][cy][cx]`.
/// 3. Its cell `(ky, kx)` is the first largest of `heat[k][y][x] / (sqrt(dy · dy + dx · dx) + reach)` over the grid, with
///    `dy = f32(y) − ry` and `dx = f32(x) − rx`: every product, the sum (the row's square first), the root, the sum with `reach` and the
///    quotient rounded to binary32, as the model's own nodes compute them.
/// 4. Its score is `heat[k][ky][kx]`; its place is `(f32(ky) + offset[2k][ky][kx]) · (1 / grid)` down and
///    `(f32(kx) + offset[2k + 1][ky][kx]) · (1 / grid)` across, in binary32, a share of the canvas, which the canvas's side makes pixels in
///    binary64.
///
/// A keypoint whose score is below [`CentrePoseSpec::keypoint_minimum`], or is not a number, is absent. The candidate's score is the mean
/// of the present keypoints' scores (their sum in keypoint order from zero, in binary32, over their count) and its box their bounds; with
/// no keypoint present, or a score below `score_threshold`, there is no candidate.
///
/// # Errors
/// `FrameExtent` for an invalid canvas; `ProfilePorts` for another count of outputs, a byte length that is not its map's, or a spec with
/// no cell or no keypoint; `NonFiniteAnswer` where a present keypoint's place is not finite.
pub fn decode_centre_pose(
    outputs: &[&[u8]],
    side: u32,
    spec: &CentrePoseSpec,
    score_threshold: f32,
) -> Result<Vec<Candidate>, TensorProcessorRefusal> {
    crate::frame::frame_length(crate::frame::FrameFormat::Rgb8, side, side)?;
    let &[centre, heat, regress, offset] = outputs else {
        return Err(TensorProcessorRefusal::ProfilePorts {
            port: 4,
            mismatch: PortMismatch::Count,
        });
    };
    let grid = spec.grid as usize;
    let keypoints = spec.keypoints as usize;
    let cells = grid.checked_mul(grid).filter(|cells| *cells > 0);
    let (Some(cells), true) = (cells, keypoints > 0) else {
        return Err(shape_error(0));
    };
    let pairs = keypoints.checked_mul(2).ok_or(shape_error(2))?;
    let centre = map(centre, 1, cells, 0)?;
    let heat = map(heat, keypoints, cells, 1)?;
    let regress = map(regress, pairs, cells, 2)?;
    let offset = map(offset, pairs, cells, 3)?;

    let middle = first_largest(centre.iter().copied());
    let (cy, cx) = (middle / grid, middle % grid);
    let scale = 1.0_f32 / spec.grid as f32;
    let extent = f64::from(side);
    let mut points: Vec<Option<CandidateKeypoint>> = Vec::with_capacity(keypoints);
    // a keypoint's heatmap, its two regression planes and its two offset planes; every index below is under `cells`
    let at = |plane: &[f32], index: usize| plane.get(index).copied().unwrap_or(f32::NAN);
    let keypoint_maps = heat
        .chunks_exact(cells)
        .zip(regress.chunks_exact(2 * cells))
        .zip(offset.chunks_exact(2 * cells));
    for ((plane, regress), offset) in keypoint_maps {
        let (regress_y, regress_x) = regress.split_at(cells);
        let (offset_y, offset_x) = offset.split_at(cells);
        let ry = cy as f32 + at(regress_y, middle);
        let rx = cx as f32 + at(regress_x, middle);
        let cell = first_largest(plane.chunks_exact(grid).enumerate().flat_map(|(y, row)| {
            let dy = y as f32 - ry;
            let rows = dy * dy;
            row.iter().enumerate().map(move |(x, value)| {
                let dx = x as f32 - rx;
                value / ((rows + dx * dx).sqrt() + spec.reach)
            })
        }));
        let score = at(plane, cell);
        if score.is_nan() || score < spec.keypoint_minimum {
            points.push(None);
            continue;
        }
        let y = ((cell / grid) as f32 + at(offset_y, cell)) * scale;
        let x = ((cell % grid) as f32 + at(offset_x, cell)) * scale;
        let (x, y) = (f64::from(x) * extent, f64::from(y) * extent);
        if !(x.is_finite() && y.is_finite() && score.is_finite()) {
            return Err(TensorProcessorRefusal::NonFiniteAnswer);
        }
        points.push(Some(CandidateKeypoint {
            x,
            y,
            score: Some(score),
        }));
    }
    let present: Vec<CandidateKeypoint> = points.iter().flatten().copied().collect();
    if present.is_empty() {
        return Ok(Vec::new());
    }
    let mut sum = 0.0_f32;
    for point in &present {
        sum += point.score.unwrap_or(0.0);
    }
    let score = sum / present.len() as f32;
    if !(score.is_finite() && score >= score_threshold) {
        return Ok(Vec::new());
    }
    let mut bbox = [
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    ];
    for point in &present {
        bbox[0] = bbox[0].min(point.x);
        bbox[1] = bbox[1].min(point.y);
        bbox[2] = bbox[2].max(point.x);
        bbox[3] = bbox[3].max(point.y);
    }
    Ok(vec![Candidate {
        score,
        bbox,
        group: 0,
        payload: CandidatePayload::Keypoints(points),
    }])
}
