// =============================================================================
// File: nemochonk.rs
// Description: A CPU reference of NemoChonk Nano's vision tower (its `pixtral` mmproj, ADR-0016 amendment of 2026-12-23) at any patch grid: patch rows in raster order to the merged 3072-wide image rows with a break row behind each merged row but the last. The oracle every backend's Nano tower is compared with.
// Example: let rows = nemochonk_rows(path, &[(grid_w, grid_h, &patches)])?;
// =============================================================================

//! The graph of llama.cpp's `tools/mtmd/models/pixtral.cpp` (8f3abefc), in this crate's numerics
//! (binary64 sums, one binary32 rounding an output):
//!
//! 1. The patch embedding, one stride-`patch` convolution without a bias, and `v.pre_ln` (RMS).
//! 2. Each block: RMS norm, Q, K and V products of their own, a rotary over adjacent channel pairs
//!    ([`rotate`]), full non-causal attention, the output product and the residual; RMS norm, `down(up(x) *
//!    silu(gate(x)))` and the residual. There is no norm behind the last block.
//! 3. `mm.input_norm` (RMS); the four patches of a merged cell read as one row, **inside each channel**
//!    (`channel * 4 + lane`); `mm.patch_merger`, `mm.1`, GELU (tanh), `mm.2`; the break rows.

use std::path::Path;

use crate::ops::{self, Finish};
use crate::weights::{MmprojTensors, as_count, document, float, zeroed};
use crate::{MERGE, StoredMatrix, VisionError};

/// The tower's geometry and constants.
#[derive(Clone, Copy)]
struct NemoChonkShape {
    hidden: usize,
    heads: usize,
    ffn: usize,
    blocks: usize,
    /// The most patches a side.
    side: usize,
    output_width: usize,
    epsilon: f32,
    rope_theta: f64,
}

/// One block's weights.
struct NemoChonkBlock {
    ln1: Vec<f32>,
    q: StoredMatrix,
    k: StoredMatrix,
    v: StoredMatrix,
    out: StoredMatrix,
    ln2: Vec<f32>,
    up: StoredMatrix,
    gate: StoredMatrix,
    down: StoredMatrix,
}

/// **The tower**: every weight as the file stores it.
struct NemoChonkTower {
    shape: NemoChonkShape,
    patch: StoredMatrix,
    pre_norm: Vec<f32>,
    blocks: Vec<NemoChonkBlock>,
    input_norm: Vec<f32>,
    merger: StoredMatrix,
    up: StoredMatrix,
    down: StoredMatrix,
    break_row: Vec<f32>,
}

/// `x / sqrt(mean(x²) + epsilon) * gain` over rows of `gain.len()` (ggml's `ggml_rms_norm`, then the gain).
fn rms_norm(x: &[f32], gain: &[f32], epsilon: f32) -> Result<Vec<f32>, VisionError> {
    if gain.is_empty() || !x.len().is_multiple_of(gain.len()) {
        return Err(VisionError::Parts("an RMS norm's lengths"));
    }
    let mut y = zeroed(x.len())?;
    for (row, out) in x
        .chunks_exact(gain.len())
        .zip(y.chunks_exact_mut(gain.len()))
    {
        let inverse = 1.0 / (ops::dot(row, row) / gain.len() as f64 + f64::from(epsilon)).sqrt();
        for ((out, value), gain) in out.iter_mut().zip(row).zip(gain) {
            *out = (f64::from(*value) * inverse * f64::from(*gain)) as f32;
        }
    }
    Ok(y)
}

/// **The rotary on one head** at patch (`row`, `column`): channels `2 j` and `2 j + 1` turn together, the
/// first half of the pairs by the row and the second by the column. With `n` pairs, pair `j` of the first
/// half turns by `row * theta^(-2 j / n)` and of the second by `column * theta^(-(2 (j - n / 2) + 1) / n)`.
fn rotate(head: &mut [f32], row: usize, column: usize, theta: f64) {
    let pairs = head.len() / 2;
    let section = pairs / 2;
    for (pair, [a, b]) in head.as_chunks_mut::<2>().0.iter_mut().enumerate() {
        let (position, step) = if pair < section {
            (row, 2 * pair)
        } else {
            (column, 2 * (pair - section) + 1)
        };
        let angle = position as f64 * theta.powf(-(step as f64) / pairs as f64);
        let (sin, cos) = angle.sin_cos();
        let (x, y) = (f64::from(*a), f64::from(*b));
        *a = (x * cos - y * sin) as f32;
        *b = (x * sin + y * cos) as f32;
    }
}

/// **Loads the tower of the mmproj at `path` and runs each window**: its width and height in patches, both even, and its
/// patch rows in raster order, as `tenta_tensor_processors::longest_edge_patches` writes them. Answers a window's merged
/// rows in reading order, a break row behind each row of them but the last.
///
/// # Errors
/// [`VisionError`] naming the file, metadata key or tensor that does not fit, or for a grid or buffer that does not.
pub fn nemochonk_rows(
    path: impl AsRef<Path>,
    windows: &[(usize, usize, &[f32])],
) -> Result<Vec<Vec<f32>>, VisionError> {
    let tower = NemoChonkTower::load(path.as_ref())?;
    windows
        .iter()
        .map(|&(grid_w, grid_h, patches)| tower.forward(grid_w, grid_h, patches))
        .collect()
}

/// A product with no bias.
fn product(x: &[f32], matrix: &StoredMatrix, finish: Finish<'_>) -> Result<Vec<f32>, VisionError> {
    ops::linear(x, matrix, &zeroed(matrix.outputs())?, finish)
}

impl NemoChonkTower {
    /// Loads the tower of a `pixtral` mmproj GGUF (`F32`, `BF16`, `F16` and `Q8_0` tensors), every
    /// tensor's dimensions checked against the geometry the metadata names.
    fn load(path: &Path) -> Result<Self, VisionError> {
        let read = document(path, "pixtral", "is not pixtral")?;
        let Some(document) = read.document() else {
            return Err(VisionError::Gguf(format!("{:?}", read.refusal())));
        };
        let of = |key| as_count(document, key);
        let patch = of("clip.vision.patch_size")?;
        let shape = NemoChonkShape {
            hidden: of("clip.vision.embedding_length")?,
            heads: of("clip.vision.attention.head_count")?,
            ffn: of("clip.vision.feed_forward_length")?,
            blocks: of("clip.vision.block_count")?,
            side: of("clip.vision.image_size")?
                .checked_div(patch)
                .unwrap_or(0),
            output_width: of("clip.vision.projection_dim")?,
            epsilon: float(document, "clip.vision.attention.layer_norm_epsilon")?,
            rope_theta: f64::from(float(document, "clip.rope.freq_base")?),
        };
        if shape.heads == 0
            || !shape.hidden.is_multiple_of(shape.heads * 4)
            || of("clip.vision.spatial_merge_size")? != MERGE
        {
            return Err(VisionError::Parts("the geometry is not a Nano tower's"));
        }
        let mut source = MmprojTensors::open(path, document)?;
        let (h, f, out) = (shape.hidden, shape.ffn, shape.output_width);
        let (values, p) = (patch * patch * 3, patch as u64);
        let taps = source.values("v.patch_embd.weight", &[p, p, 3, h as u64])?;
        let mut blocks = Vec::with_capacity(shape.blocks);
        for block in 0..shape.blocks {
            let name = |suffix: &str| format!("v.blk.{block}.{suffix}.weight");
            blocks.push(NemoChonkBlock {
                ln1: source.values(&name("ln1"), &[h as u64])?,
                q: source.matrix(&name("attn_q"), h, h)?,
                k: source.matrix(&name("attn_k"), h, h)?,
                v: source.matrix(&name("attn_v"), h, h)?,
                out: source.matrix(&name("attn_out"), h, h)?,
                ln2: source.values(&name("ln2"), &[h as u64])?,
                up: source.matrix(&name("ffn_up"), h, f)?,
                gate: source.matrix(&name("ffn_gate"), h, f)?,
                down: source.matrix(&name("ffn_down"), f, h)?,
            });
        }
        Ok(Self {
            shape,
            patch: StoredMatrix::from_f32(values, h, taps)?,
            pre_norm: source.values("v.pre_ln.weight", &[h as u64])?,
            blocks,
            input_norm: source.values("mm.input_norm.weight", &[h as u64])?,
            merger: source.matrix("mm.patch_merger.weight", MERGE * MERGE * h, h)?,
            up: source.matrix("mm.1.weight", h, out)?,
            down: source.matrix("mm.2.weight", out, out)?,
            break_row: source.values("v.token_embd.img_break", &[out as u64])?,
        })
    }

    /// Runs one image window. A grid or buffer that does not fit is refused before anything is computed.
    fn forward(
        &self,
        grid_w: usize,
        grid_h: usize,
        patches: &[f32],
    ) -> Result<Vec<f32>, VisionError> {
        let shape = &self.shape;
        if grid_w == 0 || grid_h == 0 {
            return Err(VisionError::GridEmpty { grid_w, grid_h });
        }
        if grid_w > shape.side || grid_h > shape.side {
            return Err(VisionError::GridTooLarge { grid_w, grid_h });
        }
        if !grid_w.is_multiple_of(MERGE) || !grid_h.is_multiple_of(MERGE) {
            return Err(VisionError::GridNotEven { grid_w, grid_h });
        }
        let tokens = grid_w * grid_h;
        let expected = tokens * self.patch.inputs();
        if patches.len() != expected {
            return Err(VisionError::PatchLength {
                expected,
                found: patches.len(),
            });
        }
        if !patches.iter().all(|value| value.is_finite()) {
            return Err(VisionError::NonFiniteInput);
        }
        let (hidden, head) = (shape.hidden, shape.hidden / shape.heads.max(1));
        let norm = |x: &[f32], gain: &[f32]| rms_norm(x, gain, shape.epsilon);
        let mut x = norm(
            &product(patches, &self.patch, Finish::None)?,
            &self.pre_norm,
        )?;
        for block in &self.blocks {
            let normed = norm(&x, &block.ln1)?;
            let mut fused = zeroed(tokens * 3 * hidden)?;
            for (part, matrix) in [&block.q, &block.k, &block.v].into_iter().enumerate() {
                let rows = product(&normed, matrix, Finish::None)?;
                for (token, (to, row)) in fused
                    .chunks_exact_mut(3 * hidden)
                    .zip(rows.chunks_exact(hidden))
                    .enumerate()
                {
                    for (to, from) in to
                        .chunks_exact_mut(hidden)
                        .nth(part)
                        .into_iter()
                        .flat_map(|to| to.chunks_exact_mut(head))
                        .zip(row.chunks_exact(head))
                    {
                        to.copy_from_slice(from);
                        if part < 2 {
                            rotate(to, token / grid_w, token % grid_w, shape.rope_theta);
                        }
                    }
                }
            }
            let attended = ops::attention(&fused, (hidden, head), tokens)?;
            x = product(&attended, &block.out, Finish::Residual(&x))?;
            let normed = norm(&x, &block.ln2)?;
            let mut up = product(&normed, &block.up, Finish::None)?;
            for (up, gate) in up
                .iter_mut()
                .zip(product(&normed, &block.gate, Finish::None)?)
            {
                let gate = f64::from(gate);
                *up = (f64::from(*up) * gate / (1.0 + (-gate).exp())) as f32;
            }
            x = product(&up, &block.down, Finish::Residual(&x))?;
        }
        let normed = norm(&x, &self.input_norm)?;
        let (across, down) = (grid_w / MERGE, grid_h / MERGE);
        let mut cells = zeroed(across * down * MERGE * MERGE * hidden)?;
        for (index, cell) in cells.chunks_exact_mut(MERGE * MERGE * hidden).enumerate() {
            let first = (index / across * grid_w + index % across) * MERGE;
            for (lane, patch) in [first, first + 1, first + grid_w, first + grid_w + 1]
                .into_iter()
                .enumerate()
            {
                let row = normed.chunks_exact(hidden).nth(patch).unwrap_or_default();
                for (to, value) in cell.iter_mut().skip(lane).step_by(MERGE * MERGE).zip(row) {
                    *to = *value;
                }
            }
        }
        let merged = product(&cells, &self.merger, Finish::None)?;
        let rows = product(
            &product(&merged, &self.up, Finish::Gelu)?,
            &self.down,
            Finish::None,
        )?;
        let mut answer = Vec::with_capacity(rows.len() + down * shape.output_width);
        for (index, line) in rows.chunks_exact(across * shape.output_width).enumerate() {
            if index > 0 {
                answer.extend_from_slice(&self.break_row);
            }
            answer.extend_from_slice(line);
        }
        Ok(answer)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matrix(inputs: usize, outputs: usize, value: impl Fn(usize, usize) -> f32) -> StoredMatrix {
        let values = (0..outputs)
            .flat_map(|o| (0..inputs).map(move |i| (o, i)))
            .map(|(o, i)| value(o, i))
            .collect();
        StoredMatrix::from_f32(inputs, outputs, values).expect("a matrix")
    }

    /// **A tower of no block shows the merge and the breaks**: a patch is one-hot in the channel its first pixel
    /// says, the merger reads one lane of one channel, and the rows are the merged cells in reading order with the
    /// break behind each line but the last.
    #[test]
    fn merged_cells_read_their_lanes_inside_a_channel() {
        let hidden = 4;
        let shape = NemoChonkShape {
            hidden,
            heads: 1,
            ffn: 4,
            blocks: 0,
            side: 8,
            output_width: 2,
            epsilon: 0.0,
            rope_theta: 10_000.0,
        };
        // the pre-norm divides a one-hot row by its own root mean square, one half
        let tower = |lane: usize, channel: usize| NemoChonkTower {
            shape,
            patch: matrix(3, hidden, |o, i| f32::from(u8::from(o == i))),
            pre_norm: vec![0.5; hidden],
            blocks: Vec::new(),
            input_norm: vec![0.5; hidden],
            merger: matrix(4 * hidden, hidden, |o, i| {
                f32::from(u8::from(o == 0 && i == 4 * channel + lane)) * 64.0
            }),
            up: matrix(hidden, 2, |o, i| f32::from(u8::from(o == 0 && i == 0))),
            down: matrix(2, 2, |o, i| f32::from(u8::from(o == i))),
            break_row: vec![-1.0, -2.0],
        };
        // a 4 x 4 grid whose patch (2, 1) alone is of channel 1: the lower-left cell's second lane
        let mut patches = vec![0.0_f32; 16 * 3];
        for (index, patch) in patches.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            patch[usize::from(index == 2 * 4 + 1)] = 1.0;
        }
        let rows = tower(1, 1).forward(4, 4, &patches).expect("rows");
        assert_eq!(rows.len(), 5 * 2);
        assert_eq!(rows[4..6], [-1.0, -2.0], "the break behind the first line");
        assert_eq!([rows[0], rows[2], rows[8]], [0.0; 3]);
        assert!(
            (rows[6] - 64.0).abs() < 1e-4,
            "the lower-left cell: {}",
            rows[6]
        );
        let other = tower(2, 1).forward(4, 4, &patches).expect("rows");
        assert_eq!(other[6], 0.0, "another lane of the cell");
        assert!(tower(0, 0).forward(3, 4, &patches[..36]).is_err());
    }

    /// **The pinned mmproj answers the NumPy control's rows** on its 2 x 4 grid (run by hand): every value within
    /// what one binary32 rounding an operator leaves behind thirty blocks.
    #[test]
    #[ignore = "reads the 1.8 GB Nano mmproj and its NumPy trajectory"]
    fn the_nano_mmproj_answers_the_numpy_control() {
        let path = tenta_test_models::path("whole/mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf");
        let mean = [0.481_454_67_f32, 0.457_827_5, 0.408_210_72].map(f64::from);
        let std = [0.268_629_55_f32, 0.261_302_6, 0.275_777_1].map(f64::from);
        let pixel = |patch: usize, value: usize| {
            let (channel, y, x) = (value / 196, value / 14 % 14, value % 14);
            let index = ((patch / 2 * 14 + y) * 28 + patch % 2 * 14 + x) * 3 + channel;
            (((index * 37 % 251) as f64 / 255.0 - mean[channel]) / std[channel]) as f32
        };
        let patches: Vec<f32> = (0..8)
            .flat_map(|patch| (0..588).map(move |value| (patch, value)))
            .map(|(patch, value)| pixel(patch, value))
            .collect();
        let rows = nemochonk_rows(path, &[(2, 4, &patches)])
            .expect("rows")
            .concat();
        let control = std::fs::read(tenta_test_models::path("whole/vision.bin")).expect("control");
        let control = &control.as_chunks::<8>().0[30 * 8 * 2048..];
        assert_eq!((rows.len(), control.len()), (3 * 3072, 3 * 3072));
        let (mut worst, mut largest) = (0.0_f64, 0.0_f64);
        for (value, wanted) in rows.iter().zip(control) {
            let wanted = f64::from_le_bytes(*wanted);
            worst = worst.max((f64::from(*value) - wanted).abs());
            largest = largest.max(wanted.abs());
        }
        println!("nano tower oracle: worst {worst:e} of values up to {largest}");
        assert!(worst < 1e-4 * largest, "worst {worst}");
    }
}
