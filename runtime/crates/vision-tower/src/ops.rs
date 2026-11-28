// =============================================================================
// File: ops.rs
// Description: The tower's operators in the oracle's numerics (binary64 accumulation, one binary32 rounding per output): dot product, threaded linear layer with a fused finish, LayerNorm, GELU (tanh form), the vision rotary, full attention and the patch embedding.
// Example: let y = ops::linear(&x, &matrix, &bias, Finish::Gelu)?;
// =============================================================================

use std::num::NonZeroUsize;
use std::thread;

use crate::weights::{TowerParts, zeroed};
use crate::{TowerShape, VisionError};

/// `sqrt(2 / pi)` and the cubic coefficient of the tanh form of GELU (ggml's `ggml_gelu`).
const SQRT_2_OVER_PI: f64 = 0.797_884_560_802_865_4;
const GELU_COEF_A: f64 = 0.044_715;

/// The tanh form of GELU in binary64: `0.5 x (1 + tanh(sqrt(2/pi) x (1 + 0.044715 x^2)))`.
#[must_use]
pub(crate) fn gelu(x: f64) -> f64 {
    0.5 * x * (1.0 + (SQRT_2_OVER_PI * x * (1.0 + GELU_COEF_A * x * x)).tanh())
}

/// The sum of the exact binary64 products of `a` and `b`: element `i` into partial sum `i mod 4`,
/// the partials added as `(p0 + p1) + (p2 + p3)`, then the tail (`len mod 4` elements) in order.
#[must_use]
pub(crate) fn dot(a: &[f32], b: &[f32]) -> f64 {
    let mut lanes = [0.0_f64; 4];
    let (chunks_a, tail_a) = a.as_chunks::<4>();
    let (chunks_b, tail_b) = b.as_chunks::<4>();
    for ([x0, x1, x2, x3], [y0, y1, y2, y3]) in chunks_a.iter().zip(chunks_b) {
        let [l0, l1, l2, l3] = &mut lanes;
        *l0 += f64::from(*x0) * f64::from(*y0);
        *l1 += f64::from(*x1) * f64::from(*y1);
        *l2 += f64::from(*x2) * f64::from(*y2);
        *l3 += f64::from(*x3) * f64::from(*y3);
    }
    let [l0, l1, l2, l3] = lanes;
    let mut sum = (l0 + l1) + (l2 + l3);
    for (x, y) in tail_a.iter().zip(tail_b) {
        sum += f64::from(*x) * f64::from(*y);
    }
    sum
}

/// What a linear layer does to `dot + bias` before its one rounding.
#[derive(Clone, Copy)]
pub(crate) enum Finish<'a> {
    None,
    /// GELU of the sum.
    Gelu,
    /// The sum plus the residual stream (same shape as the output).
    Residual(&'a [f32]),
}

fn worker_count(tokens: usize) -> usize {
    let available = thread::available_parallelism().map_or(1, NonZeroUsize::get);
    available.min(tokens).max(1)
}

/// `y[t][o] = round(finish(dot(w_o, x_t) + bias[o]))` for every token `t` of `x` (rows of
/// `matrix.inputs()`), in token-range chunks on every available core. A chunk widens each weight row
/// once and runs it over its tokens, so a token's answer does not depend on the chunking.
pub(crate) fn linear(
    x: &[f32],
    matrix: &crate::StoredMatrix,
    bias: &[f32],
    finish: Finish<'_>,
) -> Result<Vec<f32>, VisionError> {
    let (n_in, n_out) = (matrix.inputs(), matrix.outputs());
    if n_in == 0 || !x.len().is_multiple_of(n_in) || bias.len() != n_out {
        return Err(VisionError::Parts("a linear layer's input or bias length"));
    }
    let tokens = x.len() / n_in;
    if let Finish::Residual(residual) = finish
        && residual.len() != tokens * n_out
    {
        return Err(VisionError::Parts("a residual's length"));
    }
    let mut y = zeroed(tokens * n_out)?;
    if tokens == 0 {
        return Ok(y);
    }
    let per_worker = tokens.div_ceil(worker_count(tokens));
    let outcome = thread::scope(|scope| {
        let handles: Vec<_> = x
            .chunks(per_worker * n_in)
            .zip(y.chunks_mut(per_worker * n_out))
            .enumerate()
            .map(|(chunk, (x_chunk, y_chunk))| {
                scope.spawn(move || -> Result<(), VisionError> {
                    let first = chunk * per_worker;
                    let mut row = zeroed(n_in)?;
                    for (o, b) in bias.iter().enumerate() {
                        if !matrix.row_into(o, &mut row) {
                            return Err(VisionError::Parts("a weight row is out of range"));
                        }
                        let b = f64::from(*b);
                        for (t, (x_t, y_t)) in x_chunk
                            .chunks_exact(n_in)
                            .zip(y_chunk.chunks_exact_mut(n_out))
                            .enumerate()
                        {
                            let mut sum = dot(&row, x_t) + b;
                            sum = match finish {
                                Finish::None => sum,
                                Finish::Gelu => gelu(sum),
                                Finish::Residual(residual) => {
                                    let r = residual
                                        .get((first + t) * n_out + o)
                                        .copied()
                                        .unwrap_or(f32::NAN);
                                    sum + f64::from(r)
                                }
                            };
                            if let Some(out) = y_t.get_mut(o) {
                                *out = sum as f32;
                            }
                        }
                    }
                    Ok(())
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().unwrap_or(Err(VisionError::Worker)))
            .collect::<Result<Vec<()>, VisionError>>()
    });
    outcome.map(|_| y)
}

/// LayerNorm over rows of `width`: mean and (biased) variance in binary64,
/// `y = (x - mean) / sqrt(var + eps) * weight + bias`, rounded once (ggml's `ggml_norm`, then the
/// weight and bias).
pub(crate) fn layer_norm(
    x: &[f32],
    width: usize,
    weight: &[f32],
    bias: &[f32],
    eps: f32,
) -> Result<Vec<f32>, VisionError> {
    if width == 0 || !x.len().is_multiple_of(width) || weight.len() != width || bias.len() != width
    {
        return Err(VisionError::Parts("a LayerNorm's lengths"));
    }
    let mut y = zeroed(x.len())?;
    let n = width as f64;
    for (x_row, y_row) in x.chunks_exact(width).zip(y.chunks_exact_mut(width)) {
        let mean = x_row.iter().map(|v| f64::from(*v)).sum::<f64>() / n;
        let var = x_row
            .iter()
            .map(|v| {
                let d = f64::from(*v) - mean;
                d * d
            })
            .sum::<f64>()
            / n;
        let inv = 1.0 / (var + f64::from(eps)).sqrt();
        for (((out, v), w), b) in y_row.iter_mut().zip(x_row).zip(weight).zip(bias) {
            *out = ((f64::from(*v) - mean) * inv * f64::from(*w) + f64::from(*b)) as f32;
        }
    }
    Ok(y)
}

/// The vision rotary on one head of `2 * n` channels (`n = head_dim / 2` rotated pairs): pair `j`
/// is channels `j` and `j + n` (ggml `GGML_ROPE_TYPE_VISION`, `rotate_pairs(ne0, n_dims)`). Pairs
/// `j < n / 2` turn by `row * theta^(-2 j / n)`, pairs `j >= n / 2` by
/// `col * theta^(-2 (j - n / 2) / n)`: each section restarts its frequencies (`indep_sects`), the
/// first section reads the patch row and the second the patch column (the `positions` input is
/// `(y, x, y, x)`; sections `head_dim / 4` each, so the third and fourth are never reached).
/// `x0' = x0 cos - x1 sin`, `x1' = x0 sin + x1 cos` in binary64, each rounded once.
pub(crate) fn rotate_head(head: &mut [f32], row: usize, col: usize, theta: f64) {
    let n = head.len() / 2;
    let section = n / 2;
    let (first, second) = head.split_at_mut(n);
    for (j, (a, b)) in first.iter_mut().zip(second.iter_mut()).enumerate() {
        let (position, k) = if j < section {
            (row, j)
        } else {
            (col, j - section)
        };
        let angle = position as f64 * theta.powf(-2.0 * k as f64 / n as f64);
        let (sin, cos) = angle.sin_cos();
        let (x0, x1) = (f64::from(*a), f64::from(*b));
        *a = (x0 * cos - x1 * sin) as f32;
        *b = (x0 * sin + x1 * cos) as f32;
    }
}

/// Rotates every head of Q and K in a fused QKV buffer (`3 * hidden` per token; Q first, then K),
/// token `t` at grid `coords[t]`.
pub(crate) fn rotate_qk(qkv: &mut [f32], shape: &TowerShape, coords: &[(usize, usize)]) {
    let hidden = shape.hidden;
    let head_dim = shape.head_dim();
    for (token, &(row, col)) in qkv.chunks_exact_mut(3 * hidden).zip(coords) {
        let (qk, _) = token.split_at_mut(2 * hidden);
        for head in qk.chunks_exact_mut(head_dim) {
            rotate_head(head, row, col, shape.rope_theta);
        }
    }
}

/// Full (non-causal) attention over every token of the window, each head on its own: scores
/// `q . k / sqrt(head_dim)`, softmax and the weighted sum of values in binary64, each output value
/// rounded once. `qkv` holds `tokens` rows of `3 * hidden` (Q, K, V); the answer `tokens` rows of
/// `hidden`, head `h` at `h * head_dim`.
pub(crate) fn attention(
    qkv: &[f32],
    shape: &TowerShape,
    tokens: usize,
) -> Result<Vec<f32>, VisionError> {
    let hidden = shape.hidden;
    let head_dim = shape.head_dim();
    let stride = 3 * hidden;
    if qkv.len() != tokens * stride || head_dim == 0 {
        return Err(VisionError::Parts("an attention input's length"));
    }
    let scale = 1.0 / (head_dim as f64).sqrt();
    let mut out = zeroed(tokens * hidden)?;
    if tokens == 0 {
        return Ok(out);
    }
    let per_worker = tokens.div_ceil(worker_count(tokens));
    let outcome = thread::scope(|scope| {
        let handles: Vec<_> = qkv
            .chunks(per_worker * stride)
            .zip(out.chunks_mut(per_worker * hidden))
            .map(|(q_rows, out_rows)| {
                scope.spawn(move || -> Result<(), VisionError> {
                    let mut scores: Vec<f64> = Vec::new();
                    scores
                        .try_reserve_exact(tokens)
                        .map_err(|_| VisionError::Allocation)?;
                    let mut acc = vec![0.0_f64; head_dim];
                    for (q_row, out_row) in q_rows
                        .chunks_exact(stride)
                        .zip(out_rows.chunks_exact_mut(hidden))
                    {
                        for (h, out_head) in out_row.chunks_exact_mut(head_dim).enumerate() {
                            let head = h * head_dim..(h + 1) * head_dim;
                            let Some(q) = q_row.get(head.clone()) else {
                                return Err(VisionError::Parts("a query head"));
                            };
                            scores.clear();
                            let mut max = f64::NEG_INFINITY;
                            for key_row in qkv.chunks_exact(stride) {
                                let Some(k) = key_row.get(hidden + head.start..hidden + head.end)
                                else {
                                    return Err(VisionError::Parts("a key head"));
                                };
                                let s = dot(q, k) * scale;
                                max = max.max(s);
                                scores.push(s);
                            }
                            let mut total = 0.0_f64;
                            for s in &mut scores {
                                *s = (*s - max).exp();
                                total += *s;
                            }
                            acc.iter_mut().for_each(|a| *a = 0.0);
                            for (p, value_row) in scores.iter().zip(qkv.chunks_exact(stride)) {
                                let Some(v) =
                                    value_row.get(2 * hidden + head.start..2 * hidden + head.end)
                                else {
                                    return Err(VisionError::Parts("a value head"));
                                };
                                for (a, v) in acc.iter_mut().zip(v) {
                                    *a += p * f64::from(*v);
                                }
                            }
                            for (o, a) in out_head.iter_mut().zip(&acc) {
                                *o = (a / total) as f32;
                            }
                        }
                    }
                    Ok(())
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().unwrap_or(Err(VisionError::Worker)))
            .collect::<Result<Vec<()>, VisionError>>()
    });
    outcome.map(|_| out)
}

/// The patch embedding of every token, in merge-group order: `round(conv0 . p + conv1 . p + bias +
/// position)`, the position row the interpolated table's at the token's grid cell (`positions` is in
/// raster order, `grid_w` wide).
pub(crate) fn patch_embedding(
    parts: &TowerParts,
    patches: &[f32],
    coords: &[(usize, usize)],
    positions: &[f64],
    grid_w: usize,
) -> Result<Vec<f32>, VisionError> {
    let shape = &parts.shape;
    let (hidden, values) = (shape.hidden, shape.patch_values());
    let mut x = zeroed(coords.len() * hidden)?;
    for ((patch, &(row, col)), x_row) in patches
        .chunks_exact(values)
        .zip(coords)
        .zip(x.chunks_exact_mut(hidden))
    {
        let cell = row * grid_w + col;
        let Some(position) = positions.get(cell * hidden..(cell + 1) * hidden) else {
            return Err(VisionError::Parts("a position row is out of range"));
        };
        for ((((out, w0), w1), b), pos) in x_row
            .iter_mut()
            .zip(parts.patch_weight0.chunks_exact(values))
            .zip(parts.patch_weight1.chunks_exact(values))
            .zip(&parts.patch_bias)
            .zip(position)
        {
            *out = (dot(w0, patch) + dot(w1, patch) + f64::from(*b) + pos) as f32;
        }
    }
    Ok(x)
}
