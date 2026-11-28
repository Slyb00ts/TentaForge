// =============================================================================
// File: position.rs
// Description: The merge-group order of the patch rows (index to grid row and column and back) and the learned position table interpolated to a patch grid as llama.cpp's `resize_position_embeddings` does it (bilinear, aligned corners).
// Example: let (row, col) = merge_group_position(index, grid_w);
// =============================================================================

//! **Merge-group order.** The patches of a window are not in raster order: for each merged cell in
//! row-major order come its 2 x 2 patches, row-major (`qwen3vl.cpp` lines 18-31, the permutation of the
//! convolution output, and the `positions` input of `clip.cpp` for `PROJECTOR_TYPE_QWEN3VL`). Patch
//! index `i` is merged cell `i / 4`, and within it patch `i % 4` is `(dy, dx) = (i % 4 / 2, i % 2)`.
//!
//! **Position table.** `v.position_embd.weight` is `[hidden, side * side]`: row `y * side + x` is the
//! learned embedding of grid cell `(x, y)`. When the patch grid is the table's own size the table is
//! used as it is; otherwise it is interpolated to `grid_w x grid_h` by ggml's bilinear upscale with
//! `GGML_SCALE_FLAG_ALIGN_CORNERS` (`ggml_compute_forward_upscale_f32`), then the interpolated grid is
//! taken in merge-group order like the patches. The coordinate arithmetic is ggml's, in binary32:
//! `sf = (grid - 1) / (side - 1)`, source coordinate `x = i / sf`, `x0 = floor(x)`, `x1 = x0 + 1`, both
//! clamped to the table, `dx = x - x0` clamped to `[0, 1]`. The blend
//! `a (1 - dx)(1 - dy) + b dx (1 - dy) + c (1 - dx) dy + d dx dy` is taken in binary64 and left there
//! (ggml rounds it to binary32; the oracle adds it to the patch embedding before its one rounding).

use crate::{MERGE, VisionError};

/// The grid `(row, col)` of the patch at `index` in merge-group order, for a grid `grid_w` patches
/// wide (even).
#[must_use]
pub const fn merge_group_position(index: usize, grid_w: usize) -> (usize, usize) {
    let group = MERGE * MERGE;
    let cells_per_row = if grid_w / MERGE == 0 {
        1
    } else {
        grid_w / MERGE
    };
    let cell = index / group;
    let within = index % group;
    let (cell_y, cell_x) = (cell / cells_per_row, cell % cells_per_row);
    let (dy, dx) = (within / MERGE, within % MERGE);
    (cell_y * MERGE + dy, cell_x * MERGE + dx)
}

/// The merge-group index of the patch at grid `(row, col)`, for a grid `grid_w` patches wide (even).
/// The inverse of [`merge_group_position`].
#[must_use]
pub const fn merge_group_index(row: usize, col: usize, grid_w: usize) -> usize {
    let cells_per_row = grid_w / MERGE;
    let cell = (row / MERGE) * cells_per_row + col / MERGE;
    cell * MERGE * MERGE + (row % MERGE) * MERGE + col % MERGE
}

/// Every patch's grid `(row, col)`, in merge-group order.
#[must_use]
pub fn merge_group_coordinates(grid_w: usize, grid_h: usize) -> Vec<(usize, usize)> {
    (0..grid_w * grid_h)
        .map(|index| merge_group_position(index, grid_w))
        .collect()
}

/// ggml's aligned-corners source coordinate of destination index `i`: the lower source index, the
/// upper one and the fraction between them.
fn source_coordinate(i: usize, destination: usize, source: usize) -> (usize, usize, f32) {
    // `sf = ne > 1 && ne0 > 1 ? (ne - 1) / (ne0 - 1) : ne / ne0`, all binary32.
    let sf = if destination > 1 && source > 1 {
        (destination - 1) as f32 / (source - 1) as f32
    } else {
        destination as f32 / source as f32
    };
    let x = i as f32 / sf;
    let floor = x.floor();
    let last = source.saturating_sub(1);
    // `(int64_t) floorf(x)`, clamped to `[0, source - 1]`; `x` is never negative here.
    let x0 = if floor <= 0.0 {
        0
    } else {
        (floor as usize).min(last)
    };
    let x1 = (x0 + 1).min(last);
    let dx = (x - x0 as f32).clamp(0.0, 1.0);
    (x0, x1, dx)
}

/// The position table interpolated to `grid_w x grid_h`, in **raster** order (row `y * grid_w + x`,
/// `hidden` values each), binary64. At the table's own size it is the table, value for value.
///
/// # Errors
/// [`VisionError::Parts`] for a table that is not `side * side * hidden` long,
/// [`VisionError::Allocation`] when the rows cannot be allocated.
pub fn interpolate_table(
    table: &[f32],
    side: usize,
    hidden: usize,
    grid_w: usize,
    grid_h: usize,
) -> Result<Vec<f64>, VisionError> {
    if table.len() != side * side * hidden || side == 0 {
        return Err(VisionError::Parts(
            "the position table is not side * side * hidden",
        ));
    }
    let len = grid_w * grid_h * hidden;
    let mut out = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|_| VisionError::Allocation)?;
    let row = |index: usize| table.get(index * hidden..(index + 1) * hidden);
    if grid_w == side && grid_h == side {
        out.extend(table.iter().map(|v| f64::from(*v)));
        return Ok(out);
    }
    for gy in 0..grid_h {
        let (y0, y1, dy) = source_coordinate(gy, grid_h, side);
        let dy = f64::from(dy);
        for gx in 0..grid_w {
            let (x0, x1, dx) = source_coordinate(gx, grid_w, side);
            let dx = f64::from(dx);
            let (Some(a), Some(b), Some(c), Some(d)) = (
                row(y0 * side + x0),
                row(y0 * side + x1),
                row(y1 * side + x0),
                row(y1 * side + x1),
            ) else {
                return Err(VisionError::Parts("a position row is out of the table"));
            };
            for (((a, b), c), d) in a.iter().zip(b).zip(c).zip(d) {
                let value = f64::from(*a) * (1.0 - dx) * (1.0 - dy)
                    + f64::from(*b) * dx * (1.0 - dy)
                    + f64::from(*c) * (1.0 - dx) * dy
                    + f64::from(*d) * dx * dy;
                out.push(value);
            }
        }
    }
    Ok(out)
}
