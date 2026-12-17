// =============================================================================
// File: math.rs
// Description: The CPU oracle's arithmetic in f32: a matrix product a row of weights at a time over threads, RMS norm, SiLU, the rotation, attention over a segment or a cache, Snake.
// Example: linear(&x, tokens, &weight, Some(&bias), &mut y);
// =============================================================================

//! Every sum runs in eight lanes over the index modulo eight, the lanes then added in a fixed tree, so a
//! value is the same whatever the thread count or the batch: a row of the output is a function of its own
//! input row and the weights. This is the oracle's order, not a backend's: a backend is held to it by a
//! bound, not by bits (ADR-0071).

use crate::weights::WeightMatrix;

/// The lanes of every sum.
const SUM_LANES: usize = 8;

/// `Σ a·b` in eight lanes, added as ((0+4)+(2+6)) + ((1+5)+(3+7)).
#[must_use]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut lanes = [0.0f32; SUM_LANES];
    let (left, left_rest) = a.as_chunks::<SUM_LANES>();
    let (right, right_rest) = b.as_chunks::<SUM_LANES>();
    for (x, y) in left.iter().zip(right) {
        for ((lane, p), q) in lanes.iter_mut().zip(x).zip(y) {
            *lane += p * q;
        }
    }
    for ((lane, p), q) in lanes.iter_mut().zip(left_rest).zip(right_rest) {
        *lane += p * q;
    }
    let [l0, l1, l2, l3, l4, l5, l6, l7] = lanes;
    ((l0 + l4) + (l2 + l6)) + ((l1 + l5) + (l3 + l7))
}

/// `Σ a²` in the same lanes.
#[must_use]
pub fn sum_of_squares(a: &[f32]) -> f32 {
    dot(a, a)
}

/// The worker threads of a product.
fn threads() -> usize {
    std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1)
}

/// **`y = x Wᵀ + b`** for `tokens` rows of `x` (each `weight.cols` wide), `y` `tokens × weight.rows`.
pub fn linear(
    x: &[f32],
    tokens: usize,
    weight: &WeightMatrix,
    bias: Option<&[f32]>,
    y: &mut [f32],
) {
    let rows = weight.rows;
    let cols = weight.cols;
    let workers = threads().min(rows.max(1));
    let per = rows.div_ceil(workers.max(1));
    let parts: Vec<(usize, Vec<f32>)> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|worker| {
                scope.spawn(move || {
                    let first = worker * per;
                    let last = (first + per).min(rows);
                    let mut row = vec![0.0f32; cols];
                    let mut out = vec![0.0f32; last.saturating_sub(first) * tokens];
                    for (index, r) in (first..last).enumerate() {
                        weight.row_into(r, &mut row);
                        let add = bias.and_then(|b| b.get(r)).copied().unwrap_or(0.0);
                        for (token, input) in x.chunks_exact(cols).take(tokens).enumerate() {
                            if let Some(slot) = out.get_mut(index * tokens + token) {
                                *slot = dot(input, &row) + add;
                            }
                        }
                    }
                    (first, out)
                })
            })
            .collect();
        handles
            .into_iter()
            .filter_map(|handle| handle.join().ok())
            .collect()
    });
    for (first, out) in parts {
        for (index, values) in out.chunks_exact(tokens.max(1)).enumerate() {
            for (token, value) in values.iter().enumerate() {
                if let Some(slot) = y.get_mut(token * rows + first + index) {
                    *slot = *value;
                }
            }
        }
    }
}

/// The product into a new buffer.
#[must_use]
pub fn linear_new(
    x: &[f32],
    tokens: usize,
    weight: &WeightMatrix,
    bias: Option<&[f32]>,
) -> Vec<f32> {
    let mut y = vec![0.0; tokens * weight.rows];
    linear(x, tokens, weight, bias, &mut y);
    y
}

/// **RMS norm** of every `weight.len()`-wide row: `x / sqrt(mean(x²) + eps) · weight`.
pub fn rms_norm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let width = weight.len().max(1);
    for (input, output) in x.chunks_exact(width).zip(out.chunks_exact_mut(width)) {
        let scale = 1.0 / (sum_of_squares(input) / width as f32 + eps).sqrt();
        for ((o, v), w) in output.iter_mut().zip(input).zip(weight) {
            *o = (v * scale) * w;
        }
    }
}

/// `x · sigmoid(x)`.
#[must_use]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Rotates every `head_dim`-wide head of `x` in place, NeoX's halves.
pub fn rotate(x: &mut [f32], head_dim: usize, cos: &[f32], sin: &[f32]) {
    let half = head_dim / 2;
    for head in x.chunks_exact_mut(head_dim.max(1)) {
        let (low, high) = head.split_at_mut(half);
        for (((a, b), c), s) in low.iter_mut().zip(high.iter_mut()).zip(cos).zip(sin) {
            let (x0, x1) = (*a, *b);
            *a = x0 * c - x1 * s;
            *b = x1 * c + x0 * s;
        }
    }
}

/// **One query row's attention** over `keys`/`values` (`count` positions of `kv_width`), its `heads` heads
/// grouped onto `kv_heads`, scaled by `1/sqrt(head_dim)`, softmax in `f32`.
#[allow(clippy::too_many_arguments)]
pub fn attend(
    query: &[f32],
    keys: &[f32],
    values: &[f32],
    count: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    out: &mut [f32],
) {
    let kv_width = kv_heads * head_dim;
    let group = heads / kv_heads.max(1);
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut scores = vec![0.0f32; count];
    for (head, (q, o)) in query
        .chunks_exact(head_dim)
        .zip(out.chunks_exact_mut(head_dim))
        .enumerate()
        .take(heads)
    {
        let kv = head / group.max(1);
        let mut highest = f32::NEG_INFINITY;
        for (score, key) in scores.iter_mut().zip(keys.chunks_exact(kv_width)) {
            let k = key
                .get(kv * head_dim..(kv + 1) * head_dim)
                .unwrap_or_default();
            *score = dot(q, k) * scale;
            highest = highest.max(*score);
        }
        let mut total = 0.0f32;
        for score in &mut scores {
            *score = (*score - highest).exp();
            total += *score;
        }
        o.fill(0.0);
        for (score, value) in scores.iter().zip(values.chunks_exact(kv_width)) {
            let weight = score / total;
            let v = value
                .get(kv * head_dim..(kv + 1) * head_dim)
                .unwrap_or_default();
            for (slot, x) in o.iter_mut().zip(v) {
                *slot += weight * x;
            }
        }
    }
}

/// **Snake**: `x + 1/(α + 1e-9) · sin²(α x)`.
#[must_use]
pub fn snake(x: f32, alpha: f32) -> f32 {
    let s = (alpha * x).sin();
    x + (1.0 / (alpha + 1e-9)) * (s * s)
}

#[cfg(test)]
mod tests {
    use super::{dot, linear_new, rotate};
    use crate::weights::WeightMatrix;

    #[test]
    fn a_product_is_the_same_whatever_the_rows_beside_it() {
        let weight =
            WeightMatrix::of_f32(3, 20, (0..60).map(|v| (v as f32 * 0.37).sin()).collect());
        let x: Vec<f32> = (0..40).map(|v| (v as f32 * 0.11).cos()).collect();
        let both = linear_new(&x, 2, &weight, Some(&[1.0, 2.0, 3.0]));
        let second = linear_new(&x[20..], 1, &weight, Some(&[1.0, 2.0, 3.0]));
        assert_eq!(&both[3..], &second[..]);
        assert_eq!(both[0], dot(&x[..20], &weight.to_f32()[..20]) + 1.0);
    }

    #[test]
    fn rotation_turns_the_halves() {
        let mut x = vec![1.0, 0.0, 0.0, 1.0];
        rotate(&mut x, 4, &[0.0, 1.0], &[1.0, 0.0]);
        assert_eq!(x, vec![0.0, 0.0, 1.0, 1.0]);
    }
}
