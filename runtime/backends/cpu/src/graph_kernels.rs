// =============================================================================
// File: graph_kernels.rs
// Description: The CPU kernels of the ten onnx-graph v1 entries (TF-P02-080 S3, contract 3.2):
//              binary32 arithmetic in the reference's per-element order, over little-endian bytes.
// Example: conv_f32(&x, x_dims, &w, w_dims, bias, params, &mut out)
// =============================================================================

//! **Bit for bit with the reference, written separately from it** (decision S3-1, ADR-0002). The
//! reference (`tenta_reference::onnx`) walks one output element at a time. These kernels walk the
//! kernel taps outermost and the output plane innermost, which is the loop order a vector unit
//! wants, yet each output element still sums its products in the contract's order: channel of the
//! group, then kernel row, then kernel column, then the bias. So the two are independent
//! programs that must land on the same bits, and controls C5 and C6 check that they do.
//!
//! **No allocation per run.** Every kernel reads its operands and writes its result in place, in
//! byte slices the arena, the weights region or the caller lend it. Values are little-endian; the
//! conversions are safe `from_le_bytes`/`to_le_bytes` (the crate denies `unsafe`).
//!
//! **No fused multiply-add.** `acc + x * w` rounds the product before the sum in Rust; nothing
//! here calls `mul_add`.

/// The most dimensions a value has (ADR-0045).
pub const MAX_RANK: usize = 8;

/// Dimensions as a fixed array plus a rank, so a kernel needs no allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dims {
    pub rank: usize,
    pub extent: [u64; MAX_RANK],
}

impl Dims {
    /// Dimensions from a slice of at most [`MAX_RANK`] extents.
    #[must_use]
    pub fn of(dims: &[u64]) -> Option<Self> {
        if dims.len() > MAX_RANK {
            return None;
        }
        let mut extent = [1_u64; MAX_RANK];
        for (slot, value) in extent.iter_mut().zip(dims) {
            *slot = *value;
        }
        Some(Self {
            rank: dims.len(),
            extent,
        })
    }

    pub(crate) fn get(&self, axis: usize) -> u64 {
        self.extent.get(axis).copied().unwrap_or(1)
    }

    /// The element count, checked.
    #[must_use]
    pub fn count(&self) -> Option<u64> {
        self.extent
            .iter()
            .take(self.rank)
            .try_fold(1_u64, |a, d| a.checked_mul(*d))
    }

    /// Row-major strides in elements.
    fn strides(&self) -> [u64; MAX_RANK] {
        let mut strides = [0_u64; MAX_RANK];
        let mut step = 1_u64;
        for axis in (0..self.rank).rev() {
            if let Some(slot) = strides.get_mut(axis) {
                *slot = step;
            }
            step = step.saturating_mul(self.get(axis));
        }
        strides
    }
}

fn idx(value: u64) -> usize {
    usize::try_from(value).unwrap_or(usize::MAX)
}

fn load_f32(bytes: &[u8], index: usize) -> f32 {
    let at = index.saturating_mul(4);
    bytes
        .get(at..at + 4)
        .and_then(|b| b.try_into().ok())
        .map_or(0.0, f32::from_le_bytes)
}

fn store_f32(bytes: &mut [u8], index: usize, value: f32) {
    let at = index.saturating_mul(4);
    if let Some(slot) = bytes.get_mut(at..at + 4) {
        slot.copy_from_slice(&value.to_le_bytes());
    }
}

/// Conv-11 parameters (contract 3.2): `pads` = `[top, left, bottom, right]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConvParams {
    pub group: u64,
    pub kernel: [u64; 2],
    pub pads: [u64; 4],
    pub strides: [u64; 2],
    /// Version 6: the dilation of each kernel axis; `[1, 1]` for every head before it.
    pub dilations: [u64; 2],
}

/// Conv-11 on f32, NCHW: `out[n,m,oh,ow]` starts at `+0.0`; for each channel `c` of `m`'s group,
/// kernel row `i`, kernel column `j` (that order), `out += f32(x · w)` where a padding position has
/// `x = +0.0`; then `out += b[m]`. The kernel taps are the outer loops and the output plane the
/// inner one; each element's sum keeps the contract's order.
#[allow(clippy::too_many_arguments)]
pub fn conv_f32(
    x: &[u8],
    xd: Dims,
    w: &[u8],
    wd: Dims,
    bias: Option<&[u8]>,
    params: ConvParams,
    out: &mut [u8],
    od: Dims,
) {
    let plane_bytes = idx(od.get(2) * od.get(3)) * 4;
    for plane in 0..idx(xd.get(0) * wd.get(0)) {
        let Some(target) = out.get_mut(plane * plane_bytes..(plane + 1) * plane_bytes) else {
            return;
        };
        conv_plane_f32(x, xd, w, wd, bias, params, od, plane, target);
    }
}

/// Output plane `plane` (`n · m_total + m`) of [`conv_f32`], written to the start of `out` (`ho · wo` elements). The planes are
/// independent, so a cut into planes is the whole kernel's bits; within a plane each element's sum is the contract's order.
#[allow(clippy::too_many_arguments)]
pub fn conv_plane_f32(
    x: &[u8],
    xd: Dims,
    w: &[u8],
    wd: Dims,
    bias: Option<&[u8]>,
    params: ConvParams,
    od: Dims,
    plane: usize,
    out: &mut [u8],
) {
    let (c_, h_, w_) = (xd.get(1), xd.get(2), xd.get(3));
    let (m_, cg) = (wd.get(0), wd.get(1));
    let (kh, kw) = (params.kernel[0], params.kernel[1]);
    let (ho, wo) = (od.get(2), od.get(3));
    let (pt, pl) = (params.pads[0], params.pads[1]);
    let (sh, sw) = (params.strides[0].max(1), params.strides[1].max(1));
    let (dh, dw) = (params.dilations[0].max(1), params.dilations[1].max(1));
    let per_group = m_ / params.group.max(1);
    let (n, m) = (plane as u64 / m_.max(1), plane as u64 % m_.max(1));
    let g = m / per_group.max(1);
    let plane_in = h_ * w_;
    let wo_len = idx(wo);
    let bias_value = bias.map(|b| load_f32(b, idx(m)));
    for oh in 0..ho {
        let Some(row_out) = out.get_mut(idx(oh * wo) * 4..(idx(oh * wo) + wo_len) * 4) else {
            return;
        };
        row_out.fill(0);
        for c in 0..cg {
            let x_base = (n * c_ + g * cg + c) * plane_in;
            for i in 0..kh {
                // The input row this output row reads at tap `i`, if any.
                let row = (oh * sh + i * dh).checked_sub(pt).filter(|r| *r < h_);
                for j in 0..kw {
                    let tap = load_f32(w, idx(((m * cg + c) * kh + i) * kw + j));
                    // The output columns whose input column is inside the row: `ow · sw + j · dw − pl ∈ [0, w_)`.
                    let shift = j * dw;
                    let low = if shift >= pl {
                        0
                    } else {
                        (pl - shift).div_ceil(sw)
                    };
                    let high = if w_ + pl > shift {
                        ((w_ + pl - 1 - shift) / sw + 1).min(wo)
                    } else {
                        0
                    };
                    let (low, high) = if row.is_some() {
                        (low.min(wo), high.max(low.min(wo)))
                    } else {
                        (wo, wo)
                    };
                    let padded = 0.0_f32 * tap;
                    let (low, high) = (idx(low), idx(high));
                    let slots = row_out.as_chunks_mut::<4>().0;
                    let (head, rest) = slots.split_at_mut(low.min(slots.len()));
                    let (body, tail) = rest.split_at_mut((high - low).min(rest.len()));
                    for slot in head.iter_mut().chain(tail.iter_mut()) {
                        *slot = (f32::from_le_bytes(*slot) + padded).to_le_bytes();
                    }
                    let first_col = low as u64 * sw + shift;
                    let at = x_base + row.unwrap_or(0) * w_ + first_col.saturating_sub(pl);
                    if sw == 1 {
                        // contiguous input columns
                        let inputs = x.get(idx(at) * 4..).unwrap_or(&[]).as_chunks::<4>().0;
                        for (slot, input) in body.iter_mut().zip(inputs) {
                            *slot = (f32::from_le_bytes(*slot) + f32::from_le_bytes(*input) * tap)
                                .to_le_bytes();
                        }
                        // an input shorter than its shape reads zeros
                        for slot in body.iter_mut().skip(inputs.len()) {
                            *slot = (f32::from_le_bytes(*slot) + padded).to_le_bytes();
                        }
                    } else {
                        for (k, slot) in body.iter_mut().enumerate() {
                            let value = load_f32(x, idx(at + k as u64 * sw)) * tap;
                            *slot = (f32::from_le_bytes(*slot) + value).to_le_bytes();
                        }
                    }
                }
            }
        }
        if let Some(b) = bias_value {
            for slot in row_out.as_chunks_mut::<4>().0 {
                *slot = (f32::from_le_bytes(*slot) + b).to_le_bytes();
            }
        }
    }
}

/// MaxPool-11 on f32 (contract 3.2): row-major scan of the window, padding skipped; a NaN makes the
/// result NaN; otherwise the first of equal values wins.
pub fn maxpool_f32(
    x: &[u8],
    xd: Dims,
    kernel: [u64; 2],
    pads: [u64; 4],
    strides: [u64; 2],
    out: &mut [u8],
    od: Dims,
) {
    let (h_, w_) = (xd.get(2), xd.get(3));
    let (ho, wo) = (od.get(2), od.get(3));
    let planes = xd.get(0) * xd.get(1);
    for plane in 0..planes {
        let x_base = plane * h_ * w_;
        let out_base = plane * ho * wo;
        for oh in 0..ho {
            for ow in 0..wo {
                let mut best = f32::NEG_INFINITY;
                let mut nan = false;
                for i in 0..kernel[0] {
                    let Some(r) = (oh * strides[0] + i)
                        .checked_sub(pads[0])
                        .filter(|r| *r < h_)
                    else {
                        continue;
                    };
                    for j in 0..kernel[1] {
                        let Some(c) = (ow * strides[1] + j)
                            .checked_sub(pads[1])
                            .filter(|c| *c < w_)
                        else {
                            continue;
                        };
                        let v = load_f32(x, idx(x_base + r * w_ + c));
                        if v.is_nan() {
                            nan = true;
                        } else if v > best {
                            best = v;
                        }
                    }
                }
                store_f32(
                    out,
                    idx(out_base + oh * wo + ow),
                    if nan { f32::NAN } else { best },
                );
            }
        }
    }
}

/// Resize-11 (nearest, asymmetric, floor) for any element width: source index per axis
/// `clamp(⌊i / scale⌋, 0, d − 1)`, the division in binary64, computed when it is needed.
pub fn resize_nearest(x: &[u8], xd: Dims, scales: &[u32], width: usize, out: &mut [u8], od: Dims) {
    let in_strides = xd.strides();
    let count = od.count().unwrap_or(0);
    let mut coord = [0_u64; MAX_RANK];
    for flat in 0..count {
        let mut source = 0_u64;
        for axis in 0..od.rank {
            let scale = f64::from(f32::from_bits(scales.get(axis).copied().unwrap_or(0)));
            #[allow(clippy::cast_precision_loss)]
            let position = (coord[axis] as f64 / scale).floor();
            let limit = xd.get(axis).saturating_sub(1);
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let index = if position <= 0.0 {
                0
            } else if position >= limit as f64 {
                limit
            } else {
                position as u64
            };
            source += index * in_strides[axis];
        }
        copy_element(x, idx(source), out, idx(flat), width);
        advance(&mut coord, &od);
    }
}

/// Resize-11 (linear, half_pixel) of `[N, C, H, W]` f32, plane by plane: the scalar definition
/// (`tenta_schedule::graph::resize_linear_plane` over the taps of `resize_linear_axis`; ADR-0045 amendment of
/// 2026-12-01). `false` when the shapes or the scales are not the admitted ones (admission refused them before).
pub fn resize_linear_f32(x: &[u8], xd: Dims, scales: &[u32], out: &mut [u8], od: Dims) -> bool {
    use tenta_schedule::graph::{resize_linear_axis, resize_linear_plane};
    let (&[.., sh, sw], 4, 4) = (scales, xd.rank, od.rank) else {
        return false;
    };
    let (Some(rows), Some(columns)) = (
        resize_linear_axis(xd.get(2), od.get(2), f32::from_bits(sh)),
        resize_linear_axis(xd.get(3), od.get(3), f32::from_bits(sw)),
    ) else {
        return false;
    };
    let width = idx(xd.get(3));
    let plane_in = idx(xd.get(2)) * width * 4;
    let plane_out = rows.len() * columns.len() * 4;
    if plane_in == 0 || plane_out == 0 {
        return true;
    }
    let mut plane = Vec::with_capacity(plane_in / 4);
    for (source, target) in x
        .chunks_exact(plane_in)
        .zip(out.chunks_exact_mut(plane_out))
    {
        plane.clear();
        plane.extend(
            source
                .as_chunks::<4>()
                .0
                .iter()
                .map(|bytes| f32::from_le_bytes(*bytes)),
        );
        let result = resize_linear_plane(&plane, width, &rows, &columns);
        for (slot, value) in target.as_chunks_mut::<4>().0.iter_mut().zip(result) {
            *slot = value.to_le_bytes();
        }
    }
    true
}

fn advance(coord: &mut [u64; MAX_RANK], dims: &Dims) {
    for axis in (0..dims.rank).rev() {
        coord[axis] += 1;
        if coord[axis] < dims.get(axis) {
            return;
        }
        coord[axis] = 0;
    }
}

fn copy_element(from: &[u8], source: usize, to: &mut [u8], target: usize, width: usize) {
    let s = source.saturating_mul(width);
    let t = target.saturating_mul(width);
    if let (Some(src), Some(dst)) = (from.get(s..s + width), to.get_mut(t..t + width)) {
        dst.copy_from_slice(src);
    }
}

/// The element type of an Add.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AddKind {
    F32,
    I32,
    I64,
}

/// Add-7 with multidirectional broadcast (contract 3.2): f32 `f32(a + b)`; integers wrap.
pub fn add(kind: AddKind, a: &[u8], ad: Dims, b: &[u8], bd: Dims, out: &mut [u8], od: Dims) {
    let rank = od.rank;
    let align = |d: &Dims| -> ([u64; MAX_RANK], [u64; MAX_RANK]) {
        let shift = rank - d.rank;
        let strides = d.strides();
        let mut extent = [1_u64; MAX_RANK];
        let mut step = [0_u64; MAX_RANK];
        for axis in 0..d.rank {
            extent[shift + axis] = d.get(axis);
            step[shift + axis] = if d.get(axis) == 1 { 0 } else { strides[axis] };
        }
        (extent, step)
    };
    let (_, a_step) = align(&ad);
    let (_, b_step) = align(&bd);
    let count = od.count().unwrap_or(0);
    let mut coord = [0_u64; MAX_RANK];
    for flat in 0..count {
        let (mut ia, mut ib) = (0_u64, 0_u64);
        for axis in 0..rank {
            ia += coord[axis] * a_step[axis];
            ib += coord[axis] * b_step[axis];
        }
        let (ia, ib, at) = (idx(ia), idx(ib), idx(flat));
        match kind {
            AddKind::F32 => store_f32(out, at, load_f32(a, ia) + load_f32(b, ib)),
            AddKind::I32 => {
                let get = |s: &[u8], i: usize| {
                    s.get(i * 4..i * 4 + 4)
                        .and_then(|v| v.try_into().ok())
                        .map_or(0, i32::from_le_bytes)
                };
                let sum = get(a, ia).wrapping_add(get(b, ib));
                if let Some(slot) = out.get_mut(at * 4..at * 4 + 4) {
                    slot.copy_from_slice(&sum.to_le_bytes());
                }
            }
            AddKind::I64 => {
                let get = |s: &[u8], i: usize| {
                    s.get(i * 8..i * 8 + 8)
                        .and_then(|v| v.try_into().ok())
                        .map_or(0, i64::from_le_bytes)
                };
                let sum = get(a, ia).wrapping_add(get(b, ib));
                if let Some(slot) = out.get_mut(at * 8..at * 8 + 8) {
                    slot.copy_from_slice(&sum.to_le_bytes());
                }
            }
        }
        advance(&mut coord, &od);
    }
}

/// Relu-6 (contract 3.2): `x` if `x > 0` or NaN, else `+0.0`.
pub fn relu_f32(x: &[u8], out: &mut [u8], count: usize) {
    for i in 0..count {
        let v = load_f32(x, i);
        store_f32(out, i, if v > 0.0 || v.is_nan() { v } else { 0.0 });
    }
}

/// Sigmoid-6 (contract 3.2, semantics `sigmoid-6-s3-v2`): `1 / (1 + exp(−x))` in binary64, rounded
/// once to binary32, with the `exp` of `tenta-exp` v1 (TF-P02-080 decision S6-14): the same bits on
/// every host, and the reference's.
pub fn sigmoid_f32(x: &[u8], out: &mut [u8], count: usize) {
    for i in 0..count {
        let v = load_f32(x, i);
        let r = if v.is_nan() {
            v
        } else {
            #[allow(clippy::cast_possible_truncation)]
            let s = (1.0_f64 / (1.0_f64 + tenta_numerics::tenta_exp(-f64::from(v)))) as f32;
            s
        };
        store_f32(out, i, r);
    }
}

/// BatchNormalization-9, inference form (ADR-0045 amendment of 2026-11-01, `batchnormalization-9-s10-v1`): per element of
/// channel `c`, in `f32` and each operation rounded (no fused operations): `d = x - mean[c]`, `t = sqrt(var[c] + epsilon)`,
/// `q = d / t`, `y = q * scale[c] + b[c]` (the product rounded, then the sum).
#[allow(clippy::too_many_arguments)]
pub fn batchnorm_f32(
    x: &[u8],
    xd: Dims,
    scale: &[u8],
    bias: &[u8],
    mean: &[u8],
    var: &[u8],
    epsilon: f32,
    out: &mut [u8],
) {
    let channels = idx(xd.get(1));
    let plane: usize = (2..xd.rank).map(|axis| idx(xd.get(axis))).product();
    let count = idx(xd.get(0)) * channels * plane;
    for i in 0..count {
        let c = (i / plane.max(1)) % channels.max(1);
        let d = load_f32(x, i) - load_f32(mean, c);
        let t = (load_f32(var, c) + epsilon).sqrt();
        let q = d / t;
        let y = q * load_f32(scale, c) + load_f32(bias, c);
        store_f32(out, i, y);
    }
}

/// The partials of the fixed GlobalAveragePool reduction: always 256, never a function of the plane's size, the batch, the seats or the target.
const POOL_PARTIALS: usize = 256;

/// **The fixed binary32 mean of one plane** (the reduction definition of `evidence/TF-P02-104/graph-globalavgpool-fixed-order-sm86-20261105.md`, the same on every backend): element `i` goes to
/// partial `i % 256`, each partial an `f32` accumulator from `+0.0` adding its elements in ascending order; per group of 32 partials the butterfly `q[l] = q[l] + q[l ^ d]` for `d` = 16, 8, 4, 2, 1
/// (lane 0 is the group's sum); the eight group sums added left to right; one division by the plane's element count as `f32` (not a multiplication by a reciprocal). Every operation is a
/// separate binary32 add or divide, nearest even, no fused multiply-add and no reassociation, so the bits are a function of the plane alone.
fn pool_mean(plane: &[f32]) -> f32 {
    let mut partial = [0.0_f32; POOL_PARTIALS];
    for chunk in plane.chunks(POOL_PARTIALS) {
        for (acc, value) in partial.iter_mut().zip(chunk) {
            *acc += *value;
        }
    }
    let mut sum = 0.0_f32;
    for (group, lanes) in partial.as_chunks::<32>().0.iter().enumerate() {
        let mut q = [0.0_f32; 32];
        q.copy_from_slice(lanes);
        for d in [16_usize, 8, 4, 2, 1] {
            let before = q;
            for l in 0..32 {
                q[l] = before[l] + before[l ^ d];
            }
        }
        if group == 0 {
            sum = q[0];
        } else {
            sum += q[0];
        }
    }
    #[allow(clippy::cast_precision_loss)]
    let divisor = plane.len() as f32;
    sum / divisor
}

/// GlobalAveragePool-1 (`globalaveragepool-1-s10-v1`): per `(n, c)` the fixed binary32 mean of the `H * W` elements ([`pool_mean`]).
pub fn global_average_pool_f32(x: &[u8], xd: Dims, out: &mut [u8]) {
    let planes = idx(xd.get(0)) * idx(xd.get(1));
    let plane = idx(xd.get(2)) * idx(xd.get(3));
    let mut values = vec![0.0_f32; plane];
    for p in 0..planes {
        for (i, value) in values.iter_mut().enumerate() {
            *value = load_f32(x, p * plane + i);
        }
        store_f32(out, p, pool_mean(&values));
    }
}

/// HardSigmoid-6 (`hardsigmoid-6-s10-v1`): `max(0, min(1, (alpha * x) + beta))`, the product rounded and then the sum rounded;
/// `min` and `max` return the other operand when one is `NaN`, so a `NaN` input gives `1.0`.
pub fn hardsigmoid_f32(x: &[u8], alpha: f32, beta: f32, out: &mut [u8], count: usize) {
    for i in 0..count {
        let v = alpha * load_f32(x, i) + beta;
        let t = if v > 1.0 || v.is_nan() { 1.0 } else { v };
        store_f32(out, i, if t > 0.0 { t } else { 0.0 });
    }
}

/// ConvTranspose-11 of the admitted subset (`convtranspose-11-s10-v1`): one group, no padding, kernel equal to stride, so each
/// output pixel `(oh, ow)` has one term per input channel, `x[n, c, oh / kh, ow / kw] * w[c, m, oh % kh, ow % kw]`, summed over
/// `c` ascending from `+0.0` as `acc + f32(x * w)`, then the bias.
#[allow(clippy::too_many_arguments)]
pub fn conv_transpose_f32(
    x: &[u8],
    xd: Dims,
    w: &[u8],
    wd: Dims,
    bias: Option<&[u8]>,
    kernel: [u64; 2],
    out: &mut [u8],
    od: Dims,
) {
    let (n_, c_, h_, w_) = (xd.get(0), xd.get(1), xd.get(2), xd.get(3));
    let m_ = wd.get(1);
    let (kh, kw) = (kernel[0].max(1), kernel[1].max(1));
    let (ho, wo) = (od.get(2), od.get(3));
    for n in 0..n_ {
        for m in 0..m_ {
            for oh in 0..ho {
                for ow in 0..wo {
                    let (ih, iw) = (oh / kh, ow / kw);
                    let (th, tw) = (oh % kh, ow % kw);
                    let mut acc = 0.0_f32;
                    for c in 0..c_ {
                        let xv = load_f32(x, idx(((n * c_ + c) * h_ + ih) * w_ + iw));
                        let wv = load_f32(w, idx(((c * m_ + m) * kh + th) * kw + tw));
                        acc += xv * wv;
                    }
                    if let Some(bias) = bias {
                        acc += load_f32(bias, idx(m));
                    }
                    store_f32(out, idx(((n * m_ + m) * ho + oh) * wo + ow), acc);
                }
            }
        }
    }
}

/// A broadcast elementwise binary operation on f32 (Add's broadcast), `op` applied to the rounded operands.
pub fn binary_f32(
    op: fn(f32, f32) -> f32,
    a: &[u8],
    ad: Dims,
    b: &[u8],
    bd: Dims,
    out: &mut [u8],
    od: Dims,
) {
    let rank = od.rank;
    let steps = |d: &Dims| -> [u64; MAX_RANK] {
        let shift = rank - d.rank;
        let strides = d.strides();
        let mut step = [0_u64; MAX_RANK];
        for axis in 0..d.rank {
            step[shift + axis] = if d.get(axis) == 1 { 0 } else { strides[axis] };
        }
        step
    };
    let (a_step, b_step) = (steps(&ad), steps(&bd));
    let count = od.count().unwrap_or(0);
    let mut coord = [0_u64; MAX_RANK];
    for flat in 0..count {
        let (mut ia, mut ib) = (0_u64, 0_u64);
        for axis in 0..rank {
            ia += coord[axis] * a_step[axis];
            ib += coord[axis] * b_step[axis];
        }
        store_f32(
            out,
            idx(flat),
            op(load_f32(a, idx(ia)), load_f32(b, idx(ib))),
        );
        advance(&mut coord, &od);
    }
}

/// The coordinates of flat output element `first` in `od`, and each operand's element offset there (`steps` are the operands'
/// per-axis element strides, zero on a broadcast axis).
fn range_coordinates(od: &Dims, first: u64) -> [u64; MAX_RANK] {
    let mut coord = [0_u64; MAX_RANK];
    let mut rest = first;
    for axis in (0..od.rank).rev() {
        let extent = od.get(axis).max(1);
        coord[axis] = rest % extent;
        rest /= extent;
    }
    coord
}

/// The per-axis element strides of an operand broadcast to `rank` axes: zero where it has extent one or is missing.
fn range_steps(d: &Dims, rank: usize) -> [u64; MAX_RANK] {
    let shift = rank - d.rank;
    let strides = d.strides();
    let mut step = [0_u64; MAX_RANK];
    for axis in 0..d.rank {
        step[shift + axis] = if d.get(axis) == 1 { 0 } else { strides[axis] };
    }
    step
}

/// [`binary_f32`] for the output elements `first..first + count` only, written to `out[0..]` (element `first` at byte zero), with
/// the operation inlined and the runs along the last axis done as flat loops the compiler vectorises; each element is `op` of
/// the same two rounded operands, so the bits are [`binary_f32`]'s. An operand extent not wholly inside its buffer reads zeros
/// there, as the scalar road does.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub fn binary_f32_range<F: Fn(f32, f32) -> f32 + Copy>(
    op: F,
    a: &[u8],
    ad: Dims,
    b: &[u8],
    bd: Dims,
    out: &mut [u8],
    od: Dims,
    first: usize,
    count: usize,
) {
    let rank = od.rank;
    if rank == 0 || count == 0 {
        if count > 0 {
            store_f32(out, 0, op(load_f32(a, 0), load_f32(b, 0)));
        }
        return;
    }
    let (a_step, b_step) = (range_steps(&ad, rank), range_steps(&bd, rank));
    let last = rank - 1;
    let width = idx(od.get(last)).max(1);
    let mut coord = range_coordinates(&od, first as u64);
    let mut done = 0;
    while done < count {
        let (mut ia, mut ib) = (0_u64, 0_u64);
        for axis in 0..rank {
            ia += coord[axis] * a_step[axis];
            ib += coord[axis] * b_step[axis];
        }
        let run = (width - idx(coord[last])).min(count - done);
        let (ia, ib) = (idx(ia), idx(ib));
        let target = out.get_mut(done * 4..(done + run) * 4);
        let a_run = (a_step[last] != 0)
            .then(|| a.get(ia * 4..(ia + run) * 4))
            .flatten();
        let b_run = (b_step[last] != 0)
            .then(|| b.get(ib * 4..(ib + run) * 4))
            .flatten();
        match (target, a_run, b_run) {
            (Some(t), Some(x), Some(y)) if a_step[last] == 1 && b_step[last] == 1 => {
                for ((o, p), q) in t
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(x.as_chunks::<4>().0.iter())
                    .zip(y.as_chunks::<4>().0.iter())
                {
                    let r = op(f32::from_le_bytes(*p), f32::from_le_bytes(*q));
                    o.copy_from_slice(&r.to_le_bytes());
                }
            }
            (Some(t), Some(x), None) if a_step[last] == 1 && b_step[last] == 0 => {
                let q = load_f32(b, ib);
                for (o, p) in t
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(x.as_chunks::<4>().0.iter())
                {
                    let r = op(f32::from_le_bytes(*p), q);
                    o.copy_from_slice(&r.to_le_bytes());
                }
            }
            (Some(t), None, Some(y)) if a_step[last] == 0 && b_step[last] == 1 => {
                let p = load_f32(a, ia);
                for (o, q) in t
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(y.as_chunks::<4>().0.iter())
                {
                    let r = op(p, f32::from_le_bytes(*q));
                    o.copy_from_slice(&r.to_le_bytes());
                }
            }
            _ => {
                for k in 0..run {
                    let (xa, xb) = (ia + k * idx(a_step[last]), ib + k * idx(b_step[last]));
                    store_f32(out, done + k, op(load_f32(a, xa), load_f32(b, xb)));
                }
            }
        }
        done += run;
        // advance by `run` elements: the last axis, then the carries
        coord[last] += run as u64;
        for axis in (0..rank).rev() {
            if coord[axis] < od.get(axis) {
                break;
            }
            coord[axis] = 0;
            if axis > 0 {
                coord[axis - 1] += 1;
            }
        }
    }
}

/// Mul-7 for `first..first + count` ([`binary_f32_range`]).
#[allow(clippy::too_many_arguments)]
pub fn mul_f32_range(
    a: &[u8],
    ad: Dims,
    b: &[u8],
    bd: Dims,
    out: &mut [u8],
    od: Dims,
    first: usize,
    count: usize,
) {
    binary_f32_range(|p, q| p * q, a, ad, b, bd, out, od, first, count);
}

/// Div-7 for `first..first + count` ([`binary_f32_range`]).
#[allow(clippy::too_many_arguments)]
pub fn div_f32_range(
    a: &[u8],
    ad: Dims,
    b: &[u8],
    bd: Dims,
    out: &mut [u8],
    od: Dims,
    first: usize,
    count: usize,
) {
    binary_f32_range(|p, q| p / q, a, ad, b, bd, out, od, first, count);
}

/// Sub-7 for `first..first + count` ([`binary_f32_range`]).
#[allow(clippy::too_many_arguments)]
pub fn sub_f32_range(
    a: &[u8],
    ad: Dims,
    b: &[u8],
    bd: Dims,
    out: &mut [u8],
    od: Dims,
    first: usize,
    count: usize,
) {
    binary_f32_range(|p, q| p - q, a, ad, b, bd, out, od, first, count);
}

/// Add-7 on `f32` for `first..first + count` ([`binary_f32_range`]).
#[allow(clippy::too_many_arguments)]
pub fn add_f32_range(
    a: &[u8],
    ad: Dims,
    b: &[u8],
    bd: Dims,
    out: &mut [u8],
    od: Dims,
    first: usize,
    count: usize,
) {
    binary_f32_range(|p, q| p + q, a, ad, b, bd, out, od, first, count);
}

/// `tenta-erf` v2 on `N` lanes written without a data-dependent branch: both polynomials are evaluated and the lane's result is
/// selected, which is the scalar function's value for every input (the unselected polynomial only computes a value nobody
/// reads; no operation traps). Every step is the scalar function's one rounded binary32 operation, so the compiler can run the
/// lanes in vector registers without changing a bit.
#[inline(always)]
fn erf_lanes<const N: usize>(x: &[f32; N]) -> [f32; N] {
    let near_top =
        f32::from_bits(tenta_numerics::ERF_NEAR_BITS[tenta_numerics::ERF_NEAR_BITS.len() - 1]);
    let far_top =
        f32::from_bits(tenta_numerics::ERF_FAR_BITS[tenta_numerics::ERF_FAR_BITS.len() - 1]);
    let scale = f32::from_bits(tenta_numerics::ERF_FAR_SCALE_BITS);
    let shift = f32::from_bits(tenta_numerics::ERF_FAR_SHIFT_BITS);
    let saturation = f32::from_bits(tenta_numerics::ERF_SATURATION_BITS);
    let mut out = [0.0_f32; N];
    for (slot, &v) in out.iter_mut().zip(x) {
        let bits = v.to_bits();
        let sign = bits & 0x8000_0000;
        let a = f32::from_bits(bits & 0x7FFF_FFFF);
        // near polynomial
        let t = a * a * 2.0 - 1.0;
        let mut near = near_top;
        for c in tenta_numerics::ERF_NEAR_BITS.iter().rev().skip(1) {
            near *= t;
            near += f32::from_bits(*c);
        }
        let near = a * near;
        // far polynomial
        let tf = a * scale - shift;
        let mut far = far_top;
        for c in tenta_numerics::ERF_FAR_BITS.iter().rev().skip(1) {
            far *= tf;
            far += f32::from_bits(*c);
        }
        let far = if far > 1.0 { 1.0 } else { far };
        let y = if a >= saturation {
            1.0
        } else if a < 1.0 {
            near
        } else {
            far
        };
        let y = f32::from_bits(y.to_bits() | sign);
        *slot = if v.is_nan() { v } else { y };
    }
    out
}

/// Erf-13 over `count` elements through [`erf_lanes`]: the bits of [`erf_f32`], computed eight lanes at a time.
pub fn erf_f32_lanes(x: &[u8], out: &mut [u8], count: usize) {
    let blocks = count / 8;
    for blk in 0..blocks {
        let Some(src) = x.get(blk * 32..(blk + 1) * 32) else {
            break;
        };
        let lanes: [f32; 8] = std::array::from_fn(|j| {
            f32::from_le_bytes([src[4 * j], src[4 * j + 1], src[4 * j + 2], src[4 * j + 3]])
        });
        let r = erf_lanes(&lanes);
        if let Some(dst) = out.get_mut(blk * 32..(blk + 1) * 32) {
            for (j, v) in r.iter().enumerate() {
                dst[4 * j..4 * j + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
    }
    for i in blocks * 8..count {
        store_f32(out, i, tenta_numerics::tenta_erf_f32(load_f32(x, i)));
    }
}

/// Sub-7 (`sub-7-s11-v1`): the rounded difference, Add's broadcast.
pub fn sub_f32(a: &[u8], ad: Dims, b: &[u8], bd: Dims, out: &mut [u8], od: Dims) {
    binary_f32(|p, q| p - q, a, ad, b, bd, out, od);
}

/// Div-7 (`div-7-s11-v1`): the rounded IEEE quotient, Add's broadcast.
pub fn div_f32(a: &[u8], ad: Dims, b: &[u8], bd: Dims, out: &mut [u8], od: Dims) {
    binary_f32(|p, q| p / q, a, ad, b, bd, out, od);
}

/// Sqrt-6: the IEEE square root.
pub fn sqrt_f32(x: &[u8], out: &mut [u8], count: usize) {
    for i in 0..count {
        store_f32(out, i, load_f32(x, i).sqrt());
    }
}

/// Pow-7 of the admitted subset (the exponent is 2.0): `x * x`.
pub fn square_f32(x: &[u8], out: &mut [u8], count: usize) {
    for i in 0..count {
        let v = load_f32(x, i);
        store_f32(out, i, v * v);
    }
}

/// ReduceSum-13 over the last axis (`reducesum-13-s13-v1`): the row summed in ascending order from `+0.0`, each addition rounded; ReduceMean without its division.
pub fn reduce_sum_last_f32(x: &[u8], xd: Dims, out: &mut [u8]) {
    let n = idx(xd.get(xd.rank.saturating_sub(1)));
    let rows = xd.count().map_or(0, |c| idx(c) / n.max(1));
    for r in 0..rows {
        let mut sum = 0.0_f32;
        for i in 0..n {
            sum += load_f32(x, r * n + i);
        }
        store_f32(out, r, sum);
    }
}

/// LayerNormalization-17 over the last axis (`layernormalization-17-s17-v1`): per row `mean = sum / n`, `d = x - mean`, `var = (sum of d * d) / n`,
/// `s = sqrt(var + epsilon)`, `y = ((x - mean) / s) * scale (+ bias)`; each sum ascending from `+0.0`, every operation separately rounded
/// (no fused multiply-add), the root and the divisions correctly rounded binary32.
pub fn layer_norm_f32(
    x: &[u8],
    xd: Dims,
    scale: &[u8],
    bias: Option<&[u8]>,
    epsilon: u32,
    out: &mut [u8],
) {
    let n = idx(xd.get(xd.rank.saturating_sub(1)));
    let rows = xd.count().map_or(0, |c| idx(c) / n.max(1));
    for r in 0..rows {
        layer_norm_row(
            x,
            n,
            r,
            scale,
            bias,
            epsilon,
            out.get_mut(r * n * 4..).unwrap_or(&mut []),
        );
    }
}

/// Row `r` of [`layer_norm_f32`] (rows of `n` elements), written to the start of `out`.
pub fn layer_norm_row(
    x: &[u8],
    n: usize,
    r: usize,
    scale: &[u8],
    bias: Option<&[u8]>,
    epsilon: u32,
    out: &mut [u8],
) {
    #[allow(clippy::cast_precision_loss)]
    let divisor = n as f32;
    let epsilon = f32::from_bits(epsilon);
    let mut sum = 0.0_f32;
    for i in 0..n {
        sum += load_f32(x, r * n + i);
    }
    let mean = sum / divisor;
    let mut squares = 0.0_f32;
    for i in 0..n {
        let d = load_f32(x, r * n + i) - mean;
        squares += d * d;
    }
    let root = (squares / divisor + epsilon).sqrt();
    for i in 0..n {
        let d = load_f32(x, r * n + i) - mean;
        let mut y = d / root * load_f32(scale, i);
        if let Some(bias) = bias {
            y += load_f32(bias, i);
        }
        store_f32(out, i, y);
    }
}

/// ReduceMean-11 over the last axis (`reducemean-11-s11-v1`): the row summed in ascending order from `+0.0`, each addition
/// rounded, then divided by the extent as `f32`.
pub fn reduce_mean_last_f32(x: &[u8], xd: Dims, out: &mut [u8]) {
    let n = idx(xd.get(xd.rank.saturating_sub(1)));
    let rows = xd.count().map_or(0, |c| idx(c) / n.max(1));
    #[allow(clippy::cast_precision_loss)]
    let divisor = n as f32;
    for r in 0..rows {
        let mut sum = 0.0_f32;
        for i in 0..n {
            sum += load_f32(x, r * n + i);
        }
        store_f32(out, r, sum / divisor);
    }
}

/// The pick of row `r` of rows of `n` elements: the one definition of the rule, `GreedyPickRepr::of_row`.
fn pick_row(x: &[u8], n: usize, r: usize) -> tenta_device::plugin::repr::GreedyPickRepr {
    let row: Vec<f32> = (0..n).map(|i| load_f32(x, r * n + i)).collect();
    tenta_device::plugin::repr::GreedyPickRepr::of_row(&row)
}

/// ArgMax-11 over the last axis (`argmax-11-s11-v1`, `keepdims` 1, `select_last_index` 0): the token of `GreedyPickRepr::of_row` as an `int64`
/// per row, little-endian: the lowest index of the largest element, a NaN never the largest, 4294967295 for a row holding no number.
pub fn arg_max_last_f32(x: &[u8], xd: Dims, out: &mut [u8]) {
    let n = idx(xd.get(xd.rank.saturating_sub(1)));
    let rows = xd.count().map_or(0, |c| idx(c) / n.max(1));
    for r in 0..rows {
        let token = u64::from(pick_row(x, n, r).token);
        if let Some(slot) = out.get_mut(r * 8..r * 8 + 8) {
            slot.copy_from_slice(&token.to_le_bytes());
        }
    }
}

/// ReduceMax-11 over the last axis (`reducemax-11-s11-v1`, `keepdims` 1): the value of `GreedyPickRepr::of_row` per row: the first of the equal
/// largest elements, negative infinity for a row holding no number.
pub fn reduce_max_last_f32(x: &[u8], xd: Dims, out: &mut [u8]) {
    let n = idx(xd.get(xd.rank.saturating_sub(1)));
    let rows = xd.count().map_or(0, |c| idx(c) / n.max(1));
    for r in 0..rows {
        store_f32(out, r, f32::from_bits(pick_row(x, n, r).value));
    }
}

/// Softmax-11 over the last axis (`softmax-11-s11-v1`): `m` the row maximum (the first element, then each greater one),
/// `e_i = exp(x_i - m)` with the difference rounded to `f32` and `tenta-exp` v1 in binary64 rounded once to `f32`, `s` the sum of
/// the `e_i` in ascending order from `+0.0`, `y_i = e_i / s`.
pub fn softmax_last_f32(x: &[u8], xd: Dims, out: &mut [u8]) {
    let n = idx(xd.get(xd.rank.saturating_sub(1)));
    let rows = xd.count().map_or(0, |c| idx(c) / n.max(1));
    for r in 0..rows {
        softmax_row(x, n, r, out.get_mut(r * n * 4..).unwrap_or(&mut []));
    }
}

/// Row `r` of [`softmax_last_f32`] (rows of `n` elements), written to the start of `out`.
pub fn softmax_row(x: &[u8], n: usize, r: usize, out: &mut [u8]) {
    let mut m = load_f32(x, r * n);
    for i in 1..n {
        let v = load_f32(x, r * n + i);
        if v > m {
            m = v;
        }
    }
    let mut sum = 0.0_f32;
    for i in 0..n {
        #[allow(clippy::cast_possible_truncation)]
        let e = tenta_numerics::tenta_exp(f64::from(load_f32(x, r * n + i) - m)) as f32;
        store_f32(out, i, e);
        sum += e;
    }
    for i in 0..n {
        store_f32(out, i, load_f32(out, i) / sum);
    }
}

/// MatMul-9 (`matmul-9-s11-v1`) on ranks 2 to 4, the batch axes broadcast: `C[.., m, n] = sum_k A[.., m, k] * B[.., k, n]`
/// as `acc + f32(a * b)` from `+0.0`, `k` ascending.
pub fn matmul_f32(a: &[u8], ad: Dims, b: &[u8], bd: Dims, out: &mut [u8], od: Dims) {
    if let Some(plan) = MatMulPlan::new(a, ad, b, bd, out.len(), od) {
        // the lane road: every operand extent is inside its buffer
        let row_bytes = plan.n * 4;
        let mut rest = &mut *out;
        let mut at = 0;
        while at < plan.rows() {
            let rows = plan.group_rows(at);
            let mut outs: [&mut [u8]; MM_ROWS] = std::array::from_fn(|_| <&mut [u8]>::default());
            for slot in outs.iter_mut().take(rows) {
                let (head, tail) = std::mem::take(&mut rest).split_at_mut(row_bytes);
                *slot = head;
                rest = tail;
            }
            plan.group(a, b, at, rows, &mut outs);
            at += rows;
        }
        return;
    }
    // an operand extent not wholly inside its buffer reads zeros there: the scalar road
    let (m_, n_) = (od.get(od.rank - 2), od.get(od.rank - 1));
    let k_ = ad.get(ad.rank - 1);
    let batch_rank = od.rank - 2;
    let batches: u64 = (0..batch_rank).map(|axis| od.get(axis)).product();
    for batch in 0..batches {
        let (oa, ob) = batch_offsets(&ad, &bd, &od, batch);
        for m in 0..m_ {
            for n in 0..n_ {
                let mut acc = 0.0_f32;
                for k in 0..k_ {
                    let av = load_f32(a, idx(oa + m * k_ + k));
                    let bv = load_f32(b, idx(ob + k * n_ + n));
                    acc += av * bv;
                }
                store_f32(out, idx((batch * m_ + m) * n_ + n), acc);
            }
        }
    }
}

/// The element offsets of batch `batch` in A and in B: the batch coordinates (last batch axis fastest; a missing or unit axis
/// reads coordinate 0) times each operand's strides.
fn batch_offsets(ad: &Dims, bd: &Dims, od: &Dims, batch: u64) -> (u64, u64) {
    let batch_rank = od.rank - 2;
    let mut coord = [0_u64; MAX_RANK];
    let mut rest = batch;
    for axis in (0..batch_rank).rev() {
        let extent = od.get(axis).max(1);
        coord[axis] = rest % extent;
        rest /= extent;
    }
    let offset = |d: &Dims| -> u64 {
        let strides = d.strides();
        let own = d.rank - 2;
        let mut offset = 0;
        for (axis, stride) in strides.iter().take(own).enumerate() {
            let at = batch_rank - own + axis;
            if d.get(axis) != 1 {
                offset += coord[at] * stride;
            }
        }
        offset
    };
    (offset(ad), offset(bd))
}

/// Output rows a lane block carries (A is read once per row, B once per block row).
pub const MM_ROWS: usize = 4;

/// One block of `MR` rows by `NR` columns written to the rows `outs` from column `col`: every output element is its own
/// accumulator, `acc + f32(a * b)` from `+0.0` with `k` ascending, exactly [`matmul_f32`]'s scalar sequence; the lanes run along
/// `n`, never along `k`, and Rust never contracts the multiply and the add into a fused operation.
#[inline(always)]
fn matmul_block<const MR: usize, const NR: usize>(
    a: &[u8],
    b: &[u8],
    outs: &mut [&mut [u8]; MM_ROWS],
    at: (usize, usize, usize),
    shape: (usize, usize),
) {
    let (a_row, b_col, col) = at;
    let (n_, k_) = shape;
    let mut acc = [[0.0_f32; NR]; MR];
    for k in 0..k_ {
        let bytes = &b[(b_col + k * n_) * 4..(b_col + k * n_ + NR) * 4];
        let bv: [f32; NR] = std::array::from_fn(|j| {
            f32::from_le_bytes([
                bytes[4 * j],
                bytes[4 * j + 1],
                bytes[4 * j + 2],
                bytes[4 * j + 3],
            ])
        });
        for (r, row) in acc.iter_mut().enumerate() {
            let p = (a_row + r * k_ + k) * 4;
            let av = f32::from_le_bytes([a[p], a[p + 1], a[p + 2], a[p + 3]]);
            for (cell, bj) in row.iter_mut().zip(bv) {
                *cell += av * bj;
            }
        }
    }
    for (row, out) in acc.iter().zip(outs.iter_mut()) {
        if let Some(target) = out.get_mut(col * 4..(col + NR) * 4) {
            for (slot, value) in target.as_chunks_mut::<4>().0.iter_mut().zip(row) {
                *slot = value.to_le_bytes();
            }
        }
    }
}

/// A block of fewer than [`MM_ROWS`] rows.
fn matmul_rows_tail<const NR: usize>(
    a: &[u8],
    b: &[u8],
    outs: &mut [&mut [u8]; MM_ROWS],
    at: (usize, usize, usize),
    shape: (usize, usize),
    rows: usize,
) {
    match rows {
        1 => matmul_block::<1, NR>(a, b, outs, at, shape),
        2 => matmul_block::<2, NR>(a, b, outs, at, shape),
        _ => matmul_block::<3, NR>(a, b, outs, at, shape),
    }
}

/// A MatMul whose every operand extent is wholly inside its buffer, cut by output rows (`batches * m` rows of `n` elements, the
/// batches one after another): [`MatMulPlan::group`] computes up to [`MM_ROWS`] consecutive rows of one batch, each element the
/// scalar sequence of [`matmul_f32`], so any cut of the rows gives the whole call's bits.
#[derive(Clone, Copy, Debug)]
pub struct MatMulPlan {
    ad: Dims,
    bd: Dims,
    od: Dims,
    m: usize,
    /// Output columns.
    pub n: usize,
    k: usize,
    batches: usize,
}

impl MatMulPlan {
    /// The plan, or `None` when an operand (or the output, `out_len` bytes) is shorter than its shape needs, or the shapes are
    /// not those of a MatMul.
    #[must_use]
    pub fn new(
        a: &[u8],
        ad: Dims,
        b: &[u8],
        bd: Dims,
        out_len: usize,
        od: Dims,
    ) -> Option<MatMulPlan> {
        if od.rank < 2 || ad.rank < 2 || bd.rank < 2 {
            return None;
        }
        let m = usize::try_from(od.get(od.rank - 2)).ok()?;
        let n = usize::try_from(od.get(od.rank - 1)).ok()?;
        let k = usize::try_from(ad.get(ad.rank - 1)).ok()?;
        let batches =
            usize::try_from((0..od.rank - 2).map(|axis| od.get(axis)).product::<u64>()).ok()?;
        let fits = |len: usize, start: u64, count: usize| -> bool {
            usize::try_from(start)
                .ok()
                .and_then(|s| s.checked_add(count))
                .and_then(|e| e.checked_mul(4))
                .is_some_and(|bytes| bytes <= len)
        };
        for batch in 0..batches as u64 {
            let (oa, ob) = batch_offsets(&ad, &bd, &od, batch);
            if !fits(a.len(), oa, m.checked_mul(k)?) || !fits(b.len(), ob, k.checked_mul(n)?) {
                return None;
            }
        }
        if out_len < batches.checked_mul(m)?.checked_mul(n)?.checked_mul(4)? {
            return None;
        }
        Some(MatMulPlan {
            ad,
            bd,
            od,
            m,
            n,
            k,
            batches,
        })
    }

    /// The output rows over all batches.
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.batches * self.m
    }

    /// Multiply-adds of the whole call.
    #[must_use]
    pub const fn work(&self) -> usize {
        self.batches
            .saturating_mul(self.m)
            .saturating_mul(self.n)
            .saturating_mul(self.k)
    }

    /// The rows of the group starting at global row `row`: up to [`MM_ROWS`], never across a batch.
    #[must_use]
    pub fn group_rows(&self, row: usize) -> usize {
        (self.m - row % self.m.max(1))
            .min(MM_ROWS)
            .min(self.rows() - row)
    }

    /// Rows `row..row + rows` (global, one batch, `rows` at most [`MM_ROWS`], as [`MatMulPlan::group_rows`] says) into `outs`,
    /// one slice of `n` elements a row.
    pub fn group(
        &self,
        a: &[u8],
        b: &[u8],
        row: usize,
        rows: usize,
        outs: &mut [&mut [u8]; MM_ROWS],
    ) {
        let (m, n, k) = (self.m.max(1), self.n, self.k);
        let (batch, first) = (row / m, row % m);
        let (oa, ob) = batch_offsets(&self.ad, &self.bd, &self.od, batch as u64);
        let (oa, ob) = (
            usize::try_from(oa).unwrap_or(0),
            usize::try_from(ob).unwrap_or(0),
        );
        let mut col = 0;
        while col < n {
            let at = (oa + first * k, ob + col, col);
            let shape = (n, k);
            let left = n - col;
            let used = if rows == MM_ROWS {
                if left >= 16 {
                    matmul_block::<4, 16>(a, b, outs, at, shape);
                    16
                } else if left >= 4 {
                    matmul_block::<4, 4>(a, b, outs, at, shape);
                    4
                } else {
                    matmul_block::<4, 1>(a, b, outs, at, shape);
                    1
                }
            } else if left >= 16 {
                matmul_rows_tail::<16>(a, b, outs, at, shape, rows);
                16
            } else {
                matmul_rows_tail::<1>(a, b, outs, at, shape, rows);
                1
            };
            col += used;
        }
    }
}

/// AveragePool-11 of the admitted subset (`averagepool-11-s11-v1`: no padding, no ceil): per output the window summed in
/// row-major order from `+0.0` and divided by the window's element count as `f32`.
pub fn averagepool_f32(
    x: &[u8],
    xd: Dims,
    kernel: [u64; 2],
    strides: [u64; 2],
    out: &mut [u8],
    od: Dims,
) {
    let (h_, w_) = (xd.get(2), xd.get(3));
    let (ho, wo) = (od.get(2), od.get(3));
    let planes = xd.get(0) * xd.get(1);
    #[allow(clippy::cast_precision_loss)]
    let divisor = (kernel[0] * kernel[1]) as f32;
    for plane in 0..planes {
        let x_base = plane * h_ * w_;
        let out_base = plane * ho * wo;
        for oh in 0..ho {
            for ow in 0..wo {
                let mut sum = 0.0_f32;
                for i in 0..kernel[0] {
                    for j in 0..kernel[1] {
                        let (r, c) = (oh * strides[0] + i, ow * strides[1] + j);
                        sum += load_f32(x, idx(x_base + r * w_ + c));
                    }
                }
                store_f32(out, idx(out_base + oh * wo + ow), sum / divisor);
            }
        }
    }
}

/// Transpose-1 for any element width.
pub fn transpose(x: &[u8], xd: Dims, perm: &[usize], width: usize, out: &mut [u8], od: Dims) {
    let in_strides = xd.strides();
    let count = od.count().unwrap_or(0);
    let mut coord = [0_u64; MAX_RANK];
    for flat in 0..count {
        let mut source = 0_u64;
        for (axis, p) in perm.iter().enumerate().take(od.rank) {
            source += coord[axis] * in_strides.get(*p).copied().unwrap_or(0);
        }
        copy_element(x, idx(source), out, idx(flat), width);
        advance(&mut coord, &od);
    }
}

/// [`transpose`] for the output elements `first..first + count`, written to `out[0..]` (element `first` at byte zero): the
/// source offset steps along the last output axis by that axis' source stride, with no coordinate walk per element. An element
/// outside its buffer is skipped, as in [`transpose`].
#[allow(clippy::too_many_arguments)]
pub fn transpose_range(
    x: &[u8],
    xd: Dims,
    perm: &[usize],
    width: usize,
    out: &mut [u8],
    od: Dims,
    first: usize,
    count: usize,
) {
    let rank = od.rank;
    if rank == 0 || count == 0 {
        if count > 0 {
            copy_element(x, 0, out, 0, width);
        }
        return;
    }
    let in_strides = xd.strides();
    let mut step = [0_u64; MAX_RANK];
    for (axis, p) in perm.iter().enumerate().take(rank) {
        step[axis] = in_strides.get(*p).copied().unwrap_or(0);
    }
    let last = rank - 1;
    let line = idx(od.get(last)).max(1);
    let mut coord = range_coordinates(&od, first as u64);
    let mut done = 0;
    while done < count {
        let mut source = 0_u64;
        for axis in 0..rank {
            source += coord[axis] * step[axis];
        }
        let run = (line - idx(coord[last])).min(count - done);
        let stride = idx(step[last]);
        let mut at = idx(source);
        if width == 4 {
            for j in 0..run {
                if let (Some(src), Some(dst)) = (
                    x.get(at * 4..).and_then(<[u8]>::first_chunk::<4>),
                    out.get_mut((done + j) * 4..)
                        .and_then(<[u8]>::first_chunk_mut::<4>),
                ) {
                    *dst = *src;
                }
                at += stride;
            }
        } else {
            for j in 0..run {
                copy_element(x, at, out, done + j, width);
                at += stride;
            }
        }
        done += run;
        coord[last] += run as u64;
        for axis in (0..rank).rev() {
            if coord[axis] < od.get(axis) {
                break;
            }
            coord[axis] = 0;
            if axis > 0 {
                coord[axis - 1] += 1;
            }
        }
    }
}

/// Reshape-5 and Identity-1: a byte copy.
pub fn copy(x: &[u8], out: &mut [u8], bytes: usize) {
    if let (Some(src), Some(dst)) = (x.get(..bytes), out.get_mut(..bytes)) {
        dst.copy_from_slice(src);
    }
}

// ---- the entries of `onnx-graph` version 2 (ADR-0045 amendment of 2026-11-01), not yet registered -------------------

/// Mul-7 on f32 with multidirectional broadcast (version 2): `f32(a * b)`, one IEEE binary32 product rounded once,
/// denormals kept, a NaN operand giving a NaN. The broadcast is Add's.
pub fn mul_f32(a: &[u8], ad: Dims, b: &[u8], bd: Dims, out: &mut [u8], od: Dims) {
    let rank = od.rank;
    let steps = |d: &Dims| -> [u64; MAX_RANK] {
        let shift = rank - d.rank;
        let strides = d.strides();
        let mut step = [0_u64; MAX_RANK];
        for axis in 0..d.rank {
            step[shift + axis] = if d.get(axis) == 1 { 0 } else { strides[axis] };
        }
        step
    };
    let (a_step, b_step) = (steps(&ad), steps(&bd));
    let count = od.count().unwrap_or(0);
    let mut coord = [0_u64; MAX_RANK];
    for flat in 0..count {
        let (mut ia, mut ib) = (0_u64, 0_u64);
        for axis in 0..rank {
            ia += coord[axis] * a_step[axis];
            ib += coord[axis] * b_step[axis];
        }
        store_f32(out, idx(flat), load_f32(a, idx(ia)) * load_f32(b, idx(ib)));
        advance(&mut coord, &od);
    }
}

/// Concat-13 for any element width (version 2): the operands joined along `axis` (already non-negative, below the
/// rank); every operand has the output extents except on `axis`. A single operand is a copy. Bytes are copied, so a
/// NaN keeps its payload.
pub fn concat(operands: &[(&[u8], Dims)], axis: usize, width: usize, out: &mut [u8], od: Dims) {
    let outer: u64 = (0..axis).map(|a| od.get(a)).product();
    let inner: u64 = (axis + 1..od.rank).map(|a| od.get(a)).product();
    let total_axis = od.get(axis);
    let mut axis_at = 0_u64;
    for (data, dims) in operands {
        let len = dims.get(axis);
        let chunk = idx(len * inner) * width;
        for o in 0..outer {
            let from = idx(o * len * inner) * width;
            let to = idx((o * total_axis + axis_at) * inner) * width;
            if let (Some(src), Some(dst)) =
                (data.get(from..from + chunk), out.get_mut(to..to + chunk))
            {
                dst.copy_from_slice(src);
            }
        }
        axis_at += len;
    }
}

/// What a Slice-13 selects on one axis of extent `dim`: the first element and the count, by the specification rules
/// (a negative `start` or `end` adds `dim`; a positive step clamps both to `[0, dim]`, a negative step clamps `start`
/// to `[0, dim - 1]` and `end` to `[-1, dim - 1]`; `step` is never zero).
#[must_use]
pub fn slice_axis(dim: i64, start: i64, end: i64, step: i64) -> (i64, u64) {
    let wrap = |v: i64| if v < 0 { v.saturating_add(dim) } else { v };
    let (start, end) = (wrap(start), wrap(end));
    if step > 0 {
        let (s, e) = (start.clamp(0, dim), end.clamp(0, dim));
        let len = if e > s { (e - s + step - 1) / step } else { 0 };
        (s, len as u64)
    } else {
        let (s, e) = (start.clamp(0, dim - 1), end.clamp(-1, dim - 1));
        let len = if s > e {
            (s - e + (-step) - 1) / (-step)
        } else {
            0
        };
        (s, len as u64)
    }
}

/// Slice-13 for any element width (version 2) with constant `starts`, `ends`, `axes` and `steps` (`selection` lists
/// `(axis, start, end, step)`, each axis already non-negative): the output extents are [`slice_axis`]'s on each listed
/// axis and the input's on the others. `od` is the output dimensions.
pub fn slice(
    x: &[u8],
    xd: Dims,
    selection: &[(usize, i64, i64, i64)],
    width: usize,
    out: &mut [u8],
    od: Dims,
) {
    let count = od.count().map_or(0, idx);
    slice_range(x, xd, selection, width, out, od, 0, count);
}

/// Output elements `first..first + count` of [`slice`], written to the start of `out`.
#[allow(clippy::too_many_arguments)]
pub fn slice_range(
    x: &[u8],
    xd: Dims,
    selection: &[(usize, i64, i64, i64)],
    width: usize,
    out: &mut [u8],
    od: Dims,
    first_element: usize,
    count: usize,
) {
    let in_strides = xd.strides();
    let mut first = [0_i64; MAX_RANK];
    let mut step = [1_i64; MAX_RANK];
    for &(axis, start, end, by) in selection {
        let (s, _) = slice_axis(
            i64::try_from(xd.get(axis)).unwrap_or(i64::MAX),
            start,
            end,
            by,
        );
        first[axis] = s;
        step[axis] = by;
    }
    let rank = od.rank;
    if rank == 0 {
        if count > 0 {
            copy_element(x, 0, out, 0, width);
        }
        return;
    }
    let last = rank - 1;
    let line = idx(od.get(last)).max(1);
    let mut coord = range_coordinates(&od, first_element as u64);
    let mut done = 0;
    while done < count {
        let mut source = 0_i64;
        for axis in 0..last {
            let at = first[axis] + i64::try_from(coord[axis]).unwrap_or(0) * step[axis];
            source += at * i64::try_from(in_strides[axis]).unwrap_or(0);
        }
        let run = (line - idx(coord[last])).min(count - done);
        let stride = i64::try_from(in_strides[last]).unwrap_or(0);
        for j in 0..run {
            let at =
                first[last] + (i64::try_from(coord[last]).unwrap_or(0) + j as i64) * step[last];
            let element = source + at * stride;
            copy_element(
                x,
                idx(u64::try_from(element).unwrap_or(0)),
                out,
                done + j,
                width,
            );
        }
        done += run;
        coord[last] += run as u64;
        if coord[last] >= od.get(last) {
            coord[last] = 0;
            for axis in (0..last).rev() {
                coord[axis] += 1;
                if coord[axis] < od.get(axis) {
                    break;
                }
                coord[axis] = 0;
            }
        }
    }
}

// ---- version 6 (ADR-0045 amendments of 2026-11-01, Supertonic-3) ------------------------------------------------------------

/// A unary operator through the binary64 definitions of `tenta-numerics`: widen, apply, round once to binary32. The bits of the result
/// are the contract's, and the NVIDIA kernels transcribe the same steps.
pub fn unary_f64_f32(x: &[u8], out: &mut [u8], count: usize, function: fn(f64) -> f64) {
    for i in 0..count {
        store_f32(out, i, function(f64::from(load_f32(x, i))) as f32);
    }
}

/// Erf-13: `tenta-erf` v2, in binary32 throughout (two polynomials, every step one rounded IEEE operation).
pub fn erf_f32(x: &[u8], out: &mut [u8], count: usize) {
    for i in 0..count {
        store_f32(out, i, tenta_numerics::tenta_erf_f32(load_f32(x, i)));
    }
}

/// Tanh-13: `tenta-tanh` v1.
pub fn tanh_f32(x: &[u8], out: &mut [u8], count: usize) {
    unary_f64_f32(x, out, count, tenta_numerics::tenta_tanh);
}

/// Sin-7: `tenta-sin` v1.
pub fn sin_f32(x: &[u8], out: &mut [u8], count: usize) {
    unary_f64_f32(x, out, count, tenta_numerics::tenta_sin);
}

/// Cos-7: `tenta-cos` v1.
pub fn cos_f32(x: &[u8], out: &mut [u8], count: usize) {
    unary_f64_f32(x, out, count, tenta_numerics::tenta_cos);
}

/// Exp-13: `tenta-exp` v1.
pub fn exp_f32(x: &[u8], out: &mut [u8], count: usize) {
    unary_f64_f32(x, out, count, tenta_numerics::tenta_exp);
}

/// Softplus-1: `tenta-softplus` v1.
pub fn softplus_f32(x: &[u8], out: &mut [u8], count: usize) {
    unary_f64_f32(x, out, count, tenta_numerics::tenta_softplus);
}

/// Reciprocal-13: the correctly rounded binary32 quotient `1 / x`.
pub fn reciprocal_f32(x: &[u8], out: &mut [u8], count: usize) {
    for i in 0..count {
        store_f32(out, i, 1.0_f32 / load_f32(x, i));
    }
}

/// Clip-13: `min(max(x, lo), hi)` with an absent bound skipped; a NaN is kept.
pub fn clip_f32(x: &[u8], lo: Option<u32>, hi: Option<u32>, out: &mut [u8], count: usize) {
    let (lo, hi) = (lo.map(f32::from_bits), hi.map(f32::from_bits));
    for i in 0..count {
        let mut v = load_f32(x, i);
        if !v.is_nan() {
            if let Some(lo) = lo
                && v < lo
            {
                v = lo;
            }
            if let Some(hi) = hi
                && v > hi
            {
                v = hi;
            }
        }
        store_f32(out, i, v);
    }
}

/// The element offsets a broadcast operand of dimensions `d` takes at each coordinate of the result `od`.
fn broadcast_steps(d: &Dims, od: &Dims) -> [u64; MAX_RANK] {
    let shift = od.rank.saturating_sub(d.rank);
    let strides = d.strides();
    let mut step = [0_u64; MAX_RANK];
    for (axis, stride) in strides.iter().enumerate().take(d.rank) {
        if let Some(slot) = step.get_mut(shift + axis) {
            *slot = if d.get(axis) == 1 { 0 } else { *stride };
        }
    }
    step
}

/// PRelu-16: `x < 0 ? slope * x : x`, the slope broadcast to `x` (a NaN is returned as it is: `NaN < 0` is false).
pub fn prelu_f32(x: &[u8], xd: Dims, slope: &[u8], sd: Dims, out: &mut [u8], od: Dims) {
    binary_f32(
        |value, s| if value < 0.0 { s * value } else { value },
        x,
        xd,
        slope,
        sd,
        out,
        od,
    );
}

/// Equal-19 on f32 into the bool byte: 1 where the two are equal (`+0 == -0`; a NaN equals nothing), else 0; Add's broadcast.
pub fn equal_f32(a: &[u8], ad: Dims, b: &[u8], bd: Dims, out: &mut [u8], od: Dims) {
    let (a_step, b_step) = (broadcast_steps(&ad, &od), broadcast_steps(&bd, &od));
    let count = od.count().unwrap_or(0);
    let mut coord = [0_u64; MAX_RANK];
    for flat in 0..count {
        let (mut ia, mut ib) = (0_u64, 0_u64);
        for axis in 0..od.rank {
            ia += coord[axis] * a_step[axis];
            ib += coord[axis] * b_step[axis];
        }
        if let Some(slot) = out.get_mut(idx(flat)) {
            *slot = u8::from(load_f32(a, idx(ia)) == load_f32(b, idx(ib)));
        }
        advance(&mut coord, &od);
    }
}

/// Expand-13 (`expand-13-s13-v1`): `x` broadcast to the result (right-aligned, an extent of 1 repeats). A copy: exact.
pub fn expand_f32(x: &[u8], xd: Dims, out: &mut [u8], od: Dims) {
    let step = broadcast_steps(&xd, &od);
    let count = od.count().unwrap_or(0);
    let mut coord = [0_u64; MAX_RANK];
    for flat in 0..count {
        let mut at = 0_u64;
        for axis in 0..od.rank {
            at += coord[axis] * step[axis];
        }
        store_f32(out, idx(flat), load_f32(x, idx(at)));
        advance(&mut coord, &od);
    }
}

/// The row-major strides of `d` (the count of elements one step of an axis skips).
fn strides_of(d: &Dims) -> [u64; MAX_RANK] {
    let mut strides = [1_u64; MAX_RANK];
    for axis in (0..d.rank.saturating_sub(1)).rev() {
        strides[axis] = strides[axis + 1] * d.get(axis + 1);
    }
    strides
}

/// Tile-13 (`tile-13-s13-v1`): `out[c] = x[c mod x.extent]` on every axis. A copy: exact.
pub fn tile_f32(x: &[u8], xd: Dims, out: &mut [u8], od: Dims) {
    let strides = strides_of(&xd);
    let count = od.count().unwrap_or(0);
    let mut coord = [0_u64; MAX_RANK];
    for flat in 0..count {
        let mut at = 0_u64;
        for axis in 0..od.rank {
            at += (coord[axis] % xd.get(axis).max(1)) * strides[axis];
        }
        store_f32(out, idx(flat), load_f32(x, idx(at)));
        advance(&mut coord, &od);
    }
}

/// Pad-19 (`pad-19-s19-v1`): the result is `x` shifted by `before` on each axis. `edge` repeats the border element; otherwise the
/// border is `value` (f32 bits). A copy and a store: exact.
pub fn pad_f32(
    x: &[u8],
    xd: Dims,
    before: &[u64],
    edge: bool,
    value: u32,
    out: &mut [u8],
    od: Dims,
) {
    let count = od.count().map_or(0, idx);
    pad_f32_range(x, xd, before, edge, value, out, od, 0, count);
}

/// Output elements `first..first + count` of [`pad_f32`], written to the start of `out`: the coordinates of the outer axes are
/// taken once a run along the last axis, the elements of the run are the whole kernel's.
#[allow(clippy::too_many_arguments)]
pub fn pad_f32_range(
    x: &[u8],
    xd: Dims,
    before: &[u64],
    edge: bool,
    value: u32,
    out: &mut [u8],
    od: Dims,
    first: usize,
    count: usize,
) {
    let strides = strides_of(&xd);
    let fill = f32::from_bits(value);
    let rank = od.rank;
    if rank == 0 {
        if count > 0 {
            store_f32(out, 0, load_f32(x, 0));
        }
        return;
    }
    let last = rank - 1;
    let line = idx(od.get(last)).max(1);
    let mut coord = range_coordinates(&od, first as u64);
    let mut done = 0;
    while done < count {
        // the outer axes, once
        let mut base = 0_u64;
        let mut inside_outer = true;
        for axis in 0..last {
            let (source, inside) = pad_source(
                coord[axis],
                before.get(axis).copied().unwrap_or(0),
                xd.get(axis),
                edge,
            );
            inside_outer &= inside;
            base += source * strides[axis];
        }
        let shift = before.get(last).copied().unwrap_or(0);
        let extent = xd.get(last);
        let run = (line - idx(coord[last])).min(count - done);
        for j in 0..run {
            let (source, inside) = pad_source(coord[last] + j as u64, shift, extent, edge);
            let element = if inside_outer && inside {
                load_f32(x, idx(base + source * strides[last]))
            } else {
                fill
            };
            store_f32(out, done + j, element);
        }
        done += run;
        coord[last] += run as u64;
        // carry into the outer axes (advance from the end of the run)
        if coord[last] >= od.get(last) {
            coord[last] = 0;
            for axis in (0..last).rev() {
                coord[axis] += 1;
                if coord[axis] < od.get(axis) {
                    break;
                }
                coord[axis] = 0;
            }
        }
    }
}

/// The source coordinate of output coordinate `at` on one axis of a Pad (`shift` before, `extent` of the input) and whether it
/// is inside the input (an `edge` pad repeats the border: always inside).
fn pad_source(at: u64, shift: u64, extent: u64, edge: bool) -> (u64, bool) {
    let relative = at.wrapping_sub(shift);
    // an unsigned compare folds both ends of the window: a position before it wraps past every extent
    if relative < extent {
        (relative, true)
    } else if edge {
        (if at < shift { 0 } else { extent - 1 }, true)
    } else {
        (0, false)
    }
}

/// Gather-11 on axis 0, the embedding lookup of profile version 7 (`gather-11-s8-v1`): `out` is, for each little-endian `int64` index in `ids`, the row of
/// the f32 table `[rows, row]` it names (a negative index counts once from the end); an index outside `[-rows, rows)` gives a row of `+0.0`. A copy: exact.
pub fn embedding_f32(table: &[u8], rows: u64, row: usize, ids: &[u8], out: &mut [u8]) {
    for (k, chunk) in ids.as_chunks::<8>().0.iter().enumerate() {
        let id = i64::from_le_bytes(*chunk);
        let id = if id < 0 {
            id.saturating_add(i64::try_from(rows).unwrap_or(i64::MAX))
        } else {
            id
        };
        let at = u64::try_from(id).ok().filter(|id| *id < rows);
        for column in 0..row {
            let value = at.map_or(0.0, |id| {
                load_f32(table, (id as usize).saturating_mul(row) + column)
            });
            store_f32(out, k * row + column, value);
        }
    }
}

/// Constant-11, the list node of profile version 7 (ADR-0045 amendment of 2026-11-01, static integer subgraphs): the list's elements, bit for
/// bit, in row-major order.
pub fn constant_list_f32(values: &[u32], out: &mut [u8]) {
    for (flat, bits) in values.iter().enumerate() {
        store_f32(out, flat, f32::from_bits(*bits));
    }
}

/// ConstantOfShape-9 with a float `value` (`constantofshape-9-s9-v1`): every element is `value` (f32 bits). A store: exact.
pub fn fill_f32(value: u32, out: &mut [u8], count: usize) {
    let element = f32::from_bits(value);
    for flat in 0..count {
        store_f32(out, flat, element);
    }
}

/// Where-16: `condition != 0 ? x : y` over f32, the three broadcast to the result.
#[allow(clippy::too_many_arguments)]
pub fn where_f32(
    condition: &[u8],
    cd: Dims,
    x: &[u8],
    xd: Dims,
    y: &[u8],
    yd: Dims,
    out: &mut [u8],
    od: Dims,
) {
    let count = od.count().map_or(0, idx);
    where_f32_range(condition, cd, x, xd, y, yd, out, od, 0, count);
}

/// Output elements `first..first + count` of [`where_f32`], written to the start of `out`.
#[allow(clippy::too_many_arguments)]
pub fn where_f32_range(
    condition: &[u8],
    cd: Dims,
    x: &[u8],
    xd: Dims,
    y: &[u8],
    yd: Dims,
    out: &mut [u8],
    od: Dims,
    first: usize,
    count: usize,
) {
    let (c_step, x_step, y_step) = (
        broadcast_steps(&cd, &od),
        broadcast_steps(&xd, &od),
        broadcast_steps(&yd, &od),
    );
    let rank = od.rank;
    if rank == 0 {
        if count > 0 {
            let chosen = if condition.first().copied().unwrap_or(0) != 0 {
                load_f32(x, 0)
            } else {
                load_f32(y, 0)
            };
            store_f32(out, 0, chosen);
        }
        return;
    }
    let last = rank - 1;
    let line = idx(od.get(last)).max(1);
    let mut coord = range_coordinates(&od, first as u64);
    let mut done = 0;
    while done < count {
        let (mut ic, mut ix, mut iy) = (0_u64, 0_u64, 0_u64);
        for axis in 0..rank {
            ic += coord[axis] * c_step[axis];
            ix += coord[axis] * x_step[axis];
            iy += coord[axis] * y_step[axis];
        }
        let run = (line - idx(coord[last])).min(count - done);
        for j in 0..run as u64 {
            let chosen = if condition
                .get(idx(ic + j * c_step[last]))
                .copied()
                .unwrap_or(0)
                != 0
            {
                load_f32(x, idx(ix + j * x_step[last]))
            } else {
                load_f32(y, idx(iy + j * y_step[last]))
            };
            store_f32(out, done + j as usize, chosen);
        }
        done += run;
        coord[last] += run as u64;
        if coord[last] >= od.get(last) {
            coord[last] = 0;
            for axis in (0..last).rev() {
                coord[axis] += 1;
                if coord[axis] < od.get(axis) {
                    break;
                }
                coord[axis] = 0;
            }
        }
    }
}

/// Cast-19 between f32 (ADR code 66) and the byte (100; a bool is the byte 0 or 1): to bool, `x != 0` (a NaN is true); to f32, the byte's
/// value (0.0 or 1.0 for a bool, 0.0 to 255.0 for an image's byte); the same type is a copy.
pub fn cast_f32_u8(x: &[u8], from: u32, to: u32, out: &mut [u8], count: usize) {
    for i in 0..count {
        match (from, to) {
            (66, 100) => {
                if let Some(slot) = out.get_mut(i) {
                    *slot = u8::from(load_f32(x, i) != 0.0);
                }
            }
            // the byte's value: a bool byte is 0 or 1, an image's byte is itself (ADR-0045 amendment of 2026-11-30)
            (100, 66) => store_f32(out, i, f32::from(x.get(i).copied().unwrap_or(0))),
            (66, 66) => store_f32(out, i, load_f32(x, i)),
            _ => {
                if let Some(slot) = out.get_mut(i) {
                    *slot = u8::from(x.get(i).copied().unwrap_or(0) != 0);
                }
            }
        }
    }
}

#[cfg(test)]
mod version_two_tests {
    use super::*;

    fn bytes(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    fn floats(b: &[u8]) -> Vec<f32> {
        b.chunks(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    /// **Mul is one rounded IEEE product with Add's broadcast**: the bias form, the special values and a product that
    /// overflows or underflows to a subnormal.
    /// **Mutation caught:** a fused or flushed product; a broadcast axis read with its stride.
    #[test]
    fn mul_broadcasts_and_rounds_once() {
        let a = bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let b = bytes(&[10.0, 100.0]);
        let mut out = vec![0; 24];
        mul_f32(
            &a,
            Dims::of(&[3, 2]).unwrap(),
            &b,
            Dims::of(&[1, 2]).unwrap(),
            &mut out,
            Dims::of(&[3, 2]).unwrap(),
        );
        assert_eq!(floats(&out), [10.0, 200.0, 30.0, 400.0, 50.0, 600.0]);
        let edge = bytes(&[
            f32::MAX,
            -0.0,
            f32::NAN,
            f32::INFINITY,
            f32::MIN_POSITIVE,
            1e-45,
        ]);
        let two = bytes(&[2.0, 0.0, 1.0, 0.0, 0.25, 0.5]);
        let mut out = vec![0; 24];
        let d = Dims::of(&[6]).unwrap();
        mul_f32(&edge, d, &two, d, &mut out, d);
        let got = floats(&out);
        assert_eq!(got[0], f32::INFINITY, "f32::MAX * 2 overflows");
        assert_eq!(
            got[1].to_bits(),
            (-0.0_f32 * 0.0).to_bits(),
            "-0 * +0 is -0"
        );
        assert!(got[2].is_nan() && got[3].is_nan(), "NaN and inf * 0");
        assert_eq!(
            got[4],
            f32::MIN_POSITIVE * 0.25,
            "an underflow to a subnormal is kept"
        );
        assert_eq!(got[5].to_bits(), (1e-45_f32 * 0.5).to_bits());
    }

    /// **Concat joins along any axis and keeps every byte**, a single operand is a copy.
    #[test]
    fn concat_joins_along_the_axis() {
        let a = bytes(&[1.0, 2.0, 3.0, 4.0]);
        let b = bytes(&[5.0, 6.0]);
        let (ad, bd, od) = (
            Dims::of(&[2, 2]).unwrap(),
            Dims::of(&[2, 1]).unwrap(),
            Dims::of(&[2, 3]).unwrap(),
        );
        let mut out = vec![0; 24];
        concat(&[(&a, ad), (&b, bd)], 1, 4, &mut out, od);
        assert_eq!(floats(&out), [1.0, 2.0, 5.0, 3.0, 4.0, 6.0]);
        let (cd, rows) = (Dims::of(&[1, 2]).unwrap(), Dims::of(&[3, 2]).unwrap());
        let c = bytes(&[7.0, 8.0]);
        let mut out = vec![0; 24];
        concat(&[(&a, ad), (&c, cd)], 0, 4, &mut out, rows);
        assert_eq!(floats(&out), [1.0, 2.0, 3.0, 4.0, 7.0, 8.0]);
        let mut single = vec![0; 16];
        concat(&[(&a, ad)], 1, 4, &mut single, ad);
        assert_eq!(single, a);
        let nan = f32::from_bits(0x7fc0_1234);
        let payload = bytes(&[nan, 1.0]);
        let mut out = vec![0; 8];
        concat(
            &[(&payload, Dims::of(&[2]).unwrap())],
            0,
            4,
            &mut out,
            Dims::of(&[2]).unwrap(),
        );
        assert_eq!(out, payload, "a NaN payload survives");
    }

    /// **Slice follows the specification clamps**, including a negative step.
    /// **Mutation caught:** the negative-step end clamped to 0 instead of -1.
    #[test]
    fn slice_axis_follows_the_specification() {
        assert_eq!(slice_axis(10, 2, 8, 1), (2, 6));
        assert_eq!(slice_axis(10, 2, 8, 3), (2, 2));
        assert_eq!(slice_axis(10, -3, i64::MAX, 1), (7, 3));
        assert_eq!(slice_axis(10, i64::MIN, 4, 1), (0, 4));
        assert_eq!(slice_axis(10, 8, 2, 1), (8, 0), "start past end is empty");
        // a negative step runs down to index 0 inclusive when end is -inf
        assert_eq!(slice_axis(10, 9, i64::MIN, -1), (9, 10));
        assert_eq!(slice_axis(10, -1, -4, -1), (9, 3));
        assert_eq!(slice_axis(10, 100, -100, -2), (9, 5));
    }

    /// **Slice gathers by the first element and the step of each axis**.
    #[test]
    fn slice_picks_the_selected_elements() {
        let x = bytes(&(0..12).map(|v| v as f32).collect::<Vec<_>>());
        let xd = Dims::of(&[3, 4]).unwrap();
        let od = Dims::of(&[2, 2]).unwrap();
        let mut out = vec![0; 16];
        slice(&x, xd, &[(0, 0, 3, 2), (1, 1, 4, 2)], 4, &mut out, od);
        assert_eq!(floats(&out), [1.0, 3.0, 9.0, 11.0]);
        let od = Dims::of(&[3, 2]).unwrap();
        let mut out = vec![0; 24];
        slice(&x, xd, &[(1, -1, i64::MIN, -2)], 4, &mut out, od);
        assert_eq!(floats(&out), [3.0, 1.0, 7.0, 5.0, 11.0, 9.0]);
    }
}

#[cfg(test)]
mod version_three_tests {
    use super::*;

    fn bytes(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    fn floats(b: &[u8]) -> Vec<f32> {
        b.chunks(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    /// **BatchNormalization follows the specification's formula with each operation rounded**: `((x - mean) / sqrt(var + eps))
    /// * scale + b` per channel.
    #[test]
    fn batchnorm_applies_the_formula_per_channel() {
        let x = bytes(&[1.0, 3.0, 5.0, 7.0]);
        let xd = Dims::of(&[1, 2, 1, 2]).unwrap();
        let mut out = vec![0; 16];
        batchnorm_f32(
            &x,
            xd,
            &bytes(&[2.0, 0.5]),
            &bytes(&[1.0, -1.0]),
            &bytes(&[2.0, 6.0]),
            &bytes(&[4.0, 1.0]),
            0.0,
            &mut out,
        );
        // channel 0: (x - 2) / 2 * 2 + 1 = x - 1; channel 1: (x - 6) / 1 * 0.5 - 1
        assert_eq!(floats(&out), [0.0, 2.0, -1.5, -0.5]);
    }

    /// The reduction definition as its written restatement (every `+` and `/` binary32), kept independent of the kernel: 256 partials by `i % 256`, a butterfly of 32 lanes, eight group sums
    /// left to right, one division by `f32(N)`.
    fn restated_mean(plane: &[f32]) -> f32 {
        let mut partial = [0.0_f32; 256];
        for (t, acc) in partial.iter_mut().enumerate() {
            for v in plane.iter().skip(t).step_by(256) {
                *acc += *v;
            }
        }
        let mut warp_sums = [0.0_f32; 8];
        for (w, chunk) in partial.chunks(32).enumerate() {
            let mut lanes = [0.0_f32; 32];
            lanes.copy_from_slice(chunk);
            for d in [16_usize, 8, 4, 2, 1] {
                let before = lanes;
                for l in 0..32 {
                    lanes[l] = before[l] + before[l ^ d];
                }
            }
            warp_sums[w] = lanes[0];
        }
        let mut sum = warp_sums[0];
        for w in &warp_sums[1..] {
            sum += *w;
        }
        sum / plane.len() as f32
    }

    fn pooled(planes: &[Vec<f32>], height: u64, width: u64) -> Vec<f32> {
        let all: Vec<f32> = planes.iter().flatten().copied().collect();
        let mut out = vec![0; planes.len() * 4];
        global_average_pool_f32(
            &bytes(&all),
            Dims::of(&[1, planes.len() as u64, height, width]).unwrap(),
            &mut out,
        );
        floats(&out)
    }

    /// **GlobalAveragePool is the fixed binary32 reduction** (the reduction definition shared with NVIDIA): bit-equal to its written restatement for planes of every size class (1 element, under,
    /// at and over one round of 256 partials, 7x7, 8,192), with data whose sum depends on the order (a large value among small ones), alone and inside a batch of planes.
    ///
    /// **Mutation caught:** a serial sum (the old kernel), a partial count that depends on N, a butterfly in another order, the group sums added in another order, a multiplication by the reciprocal instead
    /// of the division, a plane that reads its neighbour's elements.
    #[test]
    fn global_average_pool_is_the_fixed_binary32_reduction() {
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let unit = ((state >> 11) as f64 / (1_u64 << 53) as f64) as f32;
            if state & 0xf == 0 {
                unit * 1.0e7
            } else {
                unit * 2.0 - 1.0
            }
        };
        for (height, width) in [
            (1_u64, 1_u64),
            (1, 7),
            (1, 255),
            (1, 256),
            (1, 257),
            (3, 171),
            (7, 7),
            (1, 511),
            (1, 513),
            (32, 256),
            (13, 1000),
        ] {
            let n = (height * width) as usize;
            let planes: Vec<Vec<f32>> = (0..3).map(|_| (0..n).map(|_| next()).collect()).collect();
            let got = pooled(&planes, height, width);
            for (index, plane) in planes.iter().enumerate() {
                assert_eq!(
                    got[index].to_bits(),
                    restated_mean(plane).to_bits(),
                    "{height}x{width}, plane {index}"
                );
                // alone, the plane has the same bits as inside the batch
                let solo = pooled(std::slice::from_ref(plane), height, width);
                assert_eq!(
                    solo[0].to_bits(),
                    got[index].to_bits(),
                    "{height}x{width}, plane {index} solo"
                );
            }
        }
    }

    /// **The worked example of the definition**: N = 512, x[0] = 2^24, the other 511 elements 1.0: partial 0 is 2^24, partials 1..255 are 2.0, the sum is 16,777,726.0 and the mean is 0x470000ff
    /// (32768.99609375); the serial sum would give 0x47000000. NaN anywhere is NaN, one infinity is that infinity, two opposite infinities are NaN, and an all-negative-zero plane sums to +0.0.
    #[test]
    fn global_average_pool_matches_the_worked_example_and_the_special_values() {
        let mut plane = vec![1.0_f32; 512];
        plane[0] = 16_777_216.0;
        let got = pooled(&[plane.clone()], 1, 512)[0];
        assert_eq!(got.to_bits(), 0x4700_00ff);
        assert_eq!(restated_mean(&plane).to_bits(), 0x4700_00ff);
        let with = |special: &[(usize, f32)]| {
            let mut plane = vec![1.0_f32; 300];
            for (at, v) in special {
                plane[*at] = *v;
            }
            pooled(&[plane], 1, 300)[0]
        };
        assert!(with(&[(7, f32::NAN)]).is_nan());
        assert_eq!(with(&[(299, f32::INFINITY)]), f32::INFINITY);
        assert_eq!(with(&[(3, f32::NEG_INFINITY)]), f32::NEG_INFINITY);
        assert!(with(&[(3, f32::INFINITY), (260, f32::NEG_INFINITY)]).is_nan());
        let zeros = pooled(&[vec![-0.0_f32; 40]], 1, 40)[0];
        assert_eq!(zeros.to_bits(), 0.0_f32.to_bits(), "partials start at +0.0");
    }

    /// **The shared golden of the reduction definition** (`evidence/TF-P02-104/globalavgpool-reduction-golden.txt`, read by every backend's test): literal planes and generated ones, with the
    /// expected binary32 mean as hex or `nan` (any NaN; payload and sign are not part of the definition).
    #[test]
    fn global_average_pool_matches_the_shared_golden() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../evidence/TF-P02-104/globalavgpool-reduction-golden.txt"
        );
        let text = std::fs::read_to_string(path).expect("the shared golden file");
        let hex = |word: &str| u32::from_str_radix(word, 16).expect("hex word");
        let mut cases = 0;
        for line in text
            .lines()
            .filter(|l| !l.starts_with('#') && !l.is_empty())
        {
            let field: Vec<&str> = line.split(' ').collect();
            let n: usize = field[2].parse().expect("N");
            let (plane, out): (Vec<f32>, &str) = match field[0] {
                "lit" => (
                    field[3]
                        .split(',')
                        .map(|w| f32::from_bits(hex(w)))
                        .collect(),
                    field[4],
                ),
                "gen" => (
                    (0..n)
                        .map(|i| match field[3] {
                            "hash" => f32::from_bits(
                                0x3f00_0000 | ((i as u32).wrapping_mul(2_654_435_761) >> 9),
                            ),
                            "head2p24" if i == 0 => 16_777_216.0,
                            "head2p24" => 1.0,
                            rule => panic!("unknown golden rule {rule}"),
                        })
                        .collect(),
                    field[4],
                ),
                kind => panic!("unknown golden line {kind}"),
            };
            assert_eq!(plane.len(), n, "{}", field[1]);
            let got = pooled(&[plane], 1, n as u64)[0];
            if out == "nan" {
                assert!(got.is_nan(), "{}", field[1]);
            } else {
                assert_eq!(got.to_bits(), hex(out), "{}", field[1]);
            }
            cases += 1;
        }
        assert!(cases >= 17, "the golden holds its seventeen cases");
    }

    /// **The fixed tree's error against the binary64 mean is a few ulp at most**: on the golden's hash plane at sizes of the kind a final feature map has (7x7, 60x60, 240x240) the relative
    /// error is under 2e-7 (about 1.7 ulp of binary32). It is not claimed smaller than the serial sum's on every plane: at 3,600 elements of this data the serial sum happens to land closer.
    #[test]
    fn global_average_pool_is_accurate_against_the_binary64_mean() {
        for n in [49_usize, 3600, 57_600] {
            let plane: Vec<f32> = (0..n)
                .map(|i| {
                    f32::from_bits(0x3f00_0000 | ((i as u32).wrapping_mul(2_654_435_761) >> 9))
                })
                .collect();
            let exact = plane.iter().map(|v| f64::from(*v)).sum::<f64>() / n as f64;
            let tree = f64::from(pooled(std::slice::from_ref(&plane), 1, n as u64)[0]);
            let serial = f64::from(plane.iter().fold(0.0_f32, |sum, v| sum + v) / n as f32);
            let (tree_error, serial_error) =
                ((tree - exact).abs() / exact, (serial - exact).abs() / exact);
            println!("n {n}: tree relative error {tree_error:e}, serial {serial_error:e}");
            assert!(tree_error < 2e-7, "n {n}: tree {tree_error:e}");
        }
    }

    /// **HardSigmoid clamps `alpha * x + beta` to `[0, 1]`; a NaN reads as above one.**
    #[test]
    fn hardsigmoid_clamps_and_reads_nan_as_one() {
        let x = bytes(&[-10.0, 0.0, 1.0, 10.0, f32::NAN]);
        let mut out = vec![0; 20];
        hardsigmoid_f32(&x, 0.25, 0.5, &mut out, 5);
        assert_eq!(floats(&out), [0.0, 0.5, 0.75, 1.0, 1.0]);
    }

    /// **Softmax over the last axis sums to one per row and picks the largest; ReduceMean sums then divides once.**
    #[test]
    fn softmax_and_reduce_mean_follow_their_rules() {
        let x = bytes(&[1.0, 2.0, 3.0, 4.0, 0.0, 0.0, 0.0, 0.0]);
        let xd = Dims::of(&[2, 4]).unwrap();
        let mut out = vec![0; 32];
        softmax_last_f32(&x, xd, &mut out);
        let y = floats(&out);
        assert!((y[..4].iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert!(y[3] > y[2] && y[2] > y[1] && y[1] > y[0]);
        assert_eq!(&y[4..], &[0.25; 4]);
        let mut mean = vec![0; 8];
        reduce_mean_last_f32(&x, xd, &mut mean);
        assert_eq!(floats(&mean), [2.5, 0.0]);
    }

    /// **ArgMax and ReduceMax over the last axis answer the pick rule's conformance rows bit for bit, alone and among other rows**: each row of
    /// `GreedyPickRepr::conformance_rows` as a one-row tensor (the token an `int64`, the value its bits), then every row of one width in a
    /// single tensor; the answers equal the hand-derived ones. This is the oracle the device backends are checked against.
    ///
    /// **Mutation.** Take the last of tied maxima, let a NaN win, answer 0 for a row of NaN: a conformance row differs.
    #[test]
    fn arg_max_and_reduce_max_answer_the_conformance_rows() {
        let rows = tenta_device::plugin::repr::GreedyPickRepr::conformance_rows();
        for (row, token, value) in &rows {
            let x = bytes(row);
            let xd = Dims::of(&[1, row.len() as u64]).unwrap();
            let mut picked = vec![0; 8];
            arg_max_last_f32(&x, xd, &mut picked);
            assert_eq!(
                u64::from_le_bytes(picked.try_into().unwrap()),
                u64::from(*token)
            );
            let mut largest = vec![0; 4];
            reduce_max_last_f32(&x, xd, &mut largest);
            assert_eq!(largest.as_slice(), value.to_le_bytes());
        }
        for width in [1_usize, 2, 3, 4, 10] {
            let group: Vec<_> = rows
                .iter()
                .filter(|(row, _, _)| row.len() == width)
                .collect();
            if group.len() < 2 {
                continue;
            }
            let all: Vec<f32> = group
                .iter()
                .flat_map(|(row, _, _)| row.iter().copied())
                .collect();
            let xd = Dims::of(&[group.len() as u64, width as u64]).unwrap();
            let mut picked = vec![0; 8 * group.len()];
            arg_max_last_f32(&bytes(&all), xd, &mut picked);
            let mut largest = vec![0; 4 * group.len()];
            reduce_max_last_f32(&bytes(&all), xd, &mut largest);
            for (r, (_, token, value)) in group.iter().enumerate() {
                let got: [u8; 8] = picked[r * 8..r * 8 + 8].try_into().unwrap();
                assert_eq!(
                    u64::from_le_bytes(got),
                    u64::from(*token),
                    "row {r} of width {width}"
                );
                assert_eq!(&largest[r * 4..r * 4 + 4], value.to_le_bytes());
            }
        }
    }

    /// **MatMul sums over the inner axis in order; the batch axes broadcast.**
    #[test]
    fn matmul_multiplies_and_broadcasts_the_batch() {
        let a = bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
        let b = bytes(&[1.0, 0.0, 0.0, 1.0]);
        let mut out = vec![0; 32];
        matmul_f32(
            &a,
            Dims::of(&[2, 2, 2]).unwrap(),
            &b,
            Dims::of(&[2, 2]).unwrap(),
            &mut out,
            Dims::of(&[2, 2, 2]).unwrap(),
        );
        assert_eq!(floats(&out), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    }

    /// **The lane road of MatMul is the scalar sequence, bit for bit**: every shape around the block edges, specials included.
    #[test]
    fn matmul_lanes_equal_the_scalar_sequence() {
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for &(m, n, k) in &[
            (1, 1, 1),
            (5, 37, 19),
            (4, 16, 8),
            (7, 33, 64),
            (9, 3, 5),
            (13, 50, 1),
        ] {
            let mut make = |count: usize| -> Vec<f32> {
                (0..count)
                    .map(|_| match next() % 23 {
                        0 => f32::NAN,
                        1 => f32::INFINITY,
                        2 => -0.0,
                        3 => f32::from_bits(1),
                        _ => {
                            f32::from_bits(0x3000_0000 + (next() as u32 % 0x2000_0000))
                                * if next() % 2 == 0 { 1.0 } else { -1.0 }
                        }
                    })
                    .collect()
            };
            let (av, bv) = (make(2 * m * k), make(k * n));
            let (a, b) = (bytes(&av), bytes(&bv));
            let mut out = vec![0; 2 * m * n * 4];
            matmul_f32(
                &a,
                Dims::of(&[2, m as u64, k as u64]).unwrap(),
                &b,
                Dims::of(&[k as u64, n as u64]).unwrap(),
                &mut out,
                Dims::of(&[2, m as u64, n as u64]).unwrap(),
            );
            let got = floats(&out);
            for batch in 0..2 {
                for r in 0..m {
                    for c in 0..n {
                        let mut acc = 0.0_f32;
                        for i in 0..k {
                            acc += av[(batch * m + r) * k + i] * bv[i * n + c];
                        }
                        assert_eq!(
                            got[(batch * m + r) * n + c].to_bits(),
                            acc.to_bits(),
                            "{m}x{n}x{k} at {batch},{r},{c}"
                        );
                    }
                }
            }
        }
    }

    /// **The range transpose is the whole transpose, bit for bit**, for every window.
    #[test]
    fn transpose_range_equals_the_whole_transpose() {
        for (dims, perm) in [
            (vec![2_u64, 3, 5], vec![0_usize, 2, 1]),
            (vec![4, 7], vec![1, 0]),
            (vec![2, 3, 4, 5], vec![0, 2, 3, 1]),
            (vec![3, 2, 5], vec![2, 0, 1]),
            (vec![5], vec![0]),
        ] {
            let xd = Dims::of(&dims).unwrap();
            let od = Dims::of(&perm.iter().map(|p| dims[*p]).collect::<Vec<_>>()).unwrap();
            let n = xd.count().unwrap() as usize;
            for width in [4_usize, 8, 1] {
                let x: Vec<u8> = (0..n * width).map(|i| (i * 7 + 3) as u8).collect();
                let mut want = vec![0; n * width];
                transpose(&x, xd, &perm, width, &mut want, od);
                for (first, count) in [(0, n), (1, n - 1), (n / 3, n / 2), (n - 1, 1)] {
                    let mut got = vec![0; count * width];
                    transpose_range(&x, xd, &perm, width, &mut got, od, first, count);
                    assert_eq!(
                        got,
                        want[first * width..(first + count) * width],
                        "{dims:?} {perm:?} {width} {first} {count}"
                    );
                }
            }
        }
    }

    /// **The lane erf and the range binary kernels are the scalar functions, bit for bit.**
    #[test]
    fn lane_erf_and_range_binaries_equal_the_scalar_kernels() {
        let mut state = 0x2545_F491_4F6C_DD1D_u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        // every sign and exponent with 512 mantissas each, the saturation and one-point neighbours, specials
        let mut inputs: Vec<f32> = Vec::new();
        for high in 0..512_u32 {
            for _ in 0..512 {
                inputs.push(f32::from_bits((high << 23) | (next() as u32 & 0x7F_FFFF)));
            }
        }
        for centre in [1.0_f32, f32::from_bits(tenta_numerics::ERF_SATURATION_BITS)] {
            let c = centre.to_bits();
            for d in 0..64_u32 {
                inputs.push(f32::from_bits(c + d));
                inputs.push(f32::from_bits(c - d));
                inputs.push(-f32::from_bits(c + d));
            }
        }
        inputs.extend([
            0.0,
            -0.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            f32::from_bits(0x7FC0_0001),
            f32::from_bits(0xFFC1_2345),
        ]);
        let x = bytes(&inputs);
        let (mut got, mut want) = (vec![0; x.len()], vec![0; x.len()]);
        erf_f32_lanes(&x, &mut got, inputs.len());
        erf_f32(&x, &mut want, inputs.len());
        assert_eq!(got, want);

        // broadcasts, every range
        let cases: [(&[u64], &[u64], &[u64]); 5] = [
            (&[2, 3, 5], &[2, 3, 5], &[2, 3, 5]),
            (&[2, 3, 5], &[5], &[2, 3, 5]),
            (&[2, 1, 5], &[1, 3, 1], &[2, 3, 5]),
            (&[3, 1], &[1], &[3, 1]),
            (&[], &[4, 3], &[4, 3]),
        ];
        for (ad, bd, od) in cases {
            let (ad, bd, od) = (
                Dims::of(ad).unwrap(),
                Dims::of(bd).unwrap(),
                Dims::of(od).unwrap(),
            );
            let (na, nb, no) = (
                ad.count().unwrap() as usize,
                bd.count().unwrap() as usize,
                od.count().unwrap() as usize,
            );
            let mut make = |n: usize| -> Vec<u8> {
                bytes(
                    &(0..n)
                        .map(|_| {
                            f32::from_bits(0x3000_0000 + (next() as u32 % 0x2000_0000))
                                * if next() % 2 == 0 { 1.0 } else { -1.0 }
                        })
                        .collect::<Vec<_>>(),
                )
            };
            let (a, b) = (make(na), make(nb));
            for (whole, ranged) in [
                (
                    mul_f32 as fn(&[u8], Dims, &[u8], Dims, &mut [u8], Dims),
                    mul_f32_range as fn(&[u8], Dims, &[u8], Dims, &mut [u8], Dims, usize, usize),
                ),
                (div_f32, div_f32_range),
                (sub_f32, sub_f32_range),
            ] {
                let mut want = vec![0; no * 4];
                whole(&a, ad, &b, bd, &mut want, od);
                for (first, count) in [
                    (0, no),
                    (1, no - 1),
                    (no / 3, no / 2),
                    (no - 1, 1),
                    (2, 7.min(no - 2)),
                ] {
                    let mut got = vec![0; count * 4];
                    ranged(&a, ad, &b, bd, &mut got, od, first, count);
                    assert_eq!(
                        got,
                        want[first * 4..(first + count) * 4],
                        "{ad:?} {bd:?} {first} {count}"
                    );
                }
            }
            let mut want = vec![0; no * 4];
            add(AddKind::F32, &a, ad, &b, bd, &mut want, od);
            let mut got = vec![0; no * 4];
            add_f32_range(&a, ad, &b, bd, &mut got, od, 0, no);
            assert_eq!(got, want);
        }
    }

    /// **A transposed convolution with kernel equal to stride writes each input pixel as a weighted block**, summed over the
    /// input channels, the bias last.
    #[test]
    fn conv_transpose_writes_blocks() {
        // two input channels of a 1x2 plane, one filter, a 2x2 kernel
        let x = bytes(&[1.0, 2.0, 10.0, 20.0]);
        let w = bytes(&[1.0, 2.0, 3.0, 4.0, 0.5, 0.5, 0.5, 0.5]);
        let mut out = vec![0; 32];
        conv_transpose_f32(
            &x,
            Dims::of(&[1, 2, 1, 2]).unwrap(),
            &w,
            Dims::of(&[2, 1, 2, 2]).unwrap(),
            Some(&bytes(&[100.0])),
            [2, 2],
            &mut out,
            Dims::of(&[1, 1, 2, 4]).unwrap(),
        );
        // pixel 0 (x = 1, 10): taps 1*[1 2 3 4] + 10*0.5; pixel 1 (x = 2, 20): 2*[1 2 3 4] + 20*0.5; plus 100
        assert_eq!(
            floats(&out),
            [106.0, 107.0, 112.0, 114.0, 108.0, 109.0, 116.0, 118.0]
        );
    }
}

#[cfg(test)]
mod version_six_tests {
    use super::*;

    fn bytes(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn floats(raw: &[u8]) -> Vec<f32> {
        raw.as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()
    }

    /// **The transcendental operators round the binary64 definition once** and keep the special values: erf(0) = 0, erf(inf) = 1, tanh(-inf) = -1,
    /// sin(0) = 0, cos(0) = 1, exp(-inf) = 0, softplus(0) = ln 2; a NaN stays a NaN.
    #[test]
    fn the_transcendental_operators_round_the_definition_once_and_keep_the_specials() {
        let x = bytes(&[0.0, 1.0, -1.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN]);
        let mut out = vec![0; 24];
        erf_f32(&x, &mut out, 6);
        let erf = floats(&out);
        assert_eq!(erf[0], 0.0);
        assert!((erf[1] - 0.842_700_8).abs() < 1e-7 && erf[2] == -erf[1]);
        assert_eq!((erf[3], erf[4]), (1.0, -1.0));
        assert!(erf[5].is_nan());
        tanh_f32(&x, &mut out, 6);
        assert_eq!((floats(&out)[3], floats(&out)[4]), (1.0, -1.0));
        sin_f32(&x, &mut out, 6);
        assert!(floats(&out)[3].is_nan() && floats(&out)[0] == 0.0);
        cos_f32(&x, &mut out, 6);
        assert_eq!(floats(&out)[0], 1.0);
        exp_f32(&x, &mut out, 6);
        assert_eq!((floats(&out)[3], floats(&out)[4]), (f32::INFINITY, 0.0));
        softplus_f32(&x, &mut out, 6);
        assert!((floats(&out)[0] - core::f32::consts::LN_2).abs() < 1e-7);
    }

    /// **Clip, PRelu, Equal, Where and Cast** follow their definitions: an absent bound is skipped, a NaN is kept, `+0 == -0`, a NaN equals nothing, a NaN casts to true.
    #[test]
    fn clip_prelu_equal_where_and_cast_follow_their_definitions() {
        let x = bytes(&[-3.0, -0.5, 0.0, 0.5, 3.0, f32::NAN]);
        let mut out = vec![0; 24];
        clip_f32(
            &x,
            Some((-1.0_f32).to_bits()),
            Some(1.0_f32.to_bits()),
            &mut out,
            6,
        );
        let clipped = floats(&out);
        assert_eq!(&clipped[..5], &[-1.0, -0.5, 0.0, 0.5, 1.0]);
        assert!(clipped[5].is_nan());
        clip_f32(&x, None, Some(0.0_f32.to_bits()), &mut out, 6);
        assert_eq!(floats(&out)[4], 0.0);
        let d6 = Dims::of(&[6]).unwrap();
        let d1 = Dims::of(&[1]).unwrap();
        prelu_f32(&x, d6, &bytes(&[0.25]), d1, &mut out, d6);
        let prelu = floats(&out);
        assert_eq!(&prelu[..5], &[-0.75, -0.125, 0.0, 0.5, 3.0]);
        assert!(prelu[5].is_nan());
        let mut flags = vec![0_u8; 6];
        equal_f32(
            &bytes(&[0.0, 1.0, f32::NAN, -0.0, 2.0, 5.0]),
            d6,
            &bytes(&[-0.0, 1.0, f32::NAN, 0.0, 3.0, 5.0]),
            d6,
            &mut flags,
            d6,
        );
        assert_eq!(flags, [1, 1, 0, 1, 0, 1]);
        where_f32(
            &[1, 0, 1, 0, 1, 0],
            d6,
            &bytes(&[1.0; 6]),
            d6,
            &bytes(&[2.0]),
            d1,
            &mut out,
            d6,
        );
        assert_eq!(floats(&out), [1.0, 2.0, 1.0, 2.0, 1.0, 2.0]);
        cast_f32_u8(&x, 66, 100, &mut flags, 6);
        assert_eq!(flags, [1, 1, 0, 1, 1, 1], "a NaN is true");
        // a byte gives its value: a bool's 0 or 1, an image's 0 to 255
        cast_f32_u8(&[1, 0, 2, 255], 100, 66, &mut out, 4);
        assert_eq!(&floats(&out)[..4], &[1.0, 0.0, 2.0, 255.0]);
    }

    /// **A dilated Conv reads every `dilation`-th input position** and its output extent counts the dilated window.
    #[test]
    fn a_dilated_conv_reads_every_dilation_th_position() {
        // x = 0..10 on one row, kernel [1, 3] of ones dilated by 2, no padding: out[o] = x[o] + x[o+2] + x[o+4]
        let x = bytes(&(0..10).map(|v| v as f32).collect::<Vec<_>>());
        let w = bytes(&[1.0, 1.0, 1.0]);
        let mut out = vec![0; 6 * 4];
        conv_f32(
            &x,
            Dims::of(&[1, 1, 1, 10]).unwrap(),
            &w,
            Dims::of(&[1, 1, 1, 3]).unwrap(),
            None,
            ConvParams {
                group: 1,
                kernel: [1, 3],
                pads: [0; 4],
                strides: [1, 1],
                dilations: [1, 2],
            },
            &mut out,
            Dims::of(&[1, 1, 1, 6]).unwrap(),
        );
        assert_eq!(floats(&out), [6.0, 9.0, 12.0, 15.0, 18.0, 21.0]);
    }
}

#[cfg(test)]
mod version_seven_lookup_tests {
    use super::*;

    /// **The embedding lookup copies the rows the indices name**: a negative index counts once from the end, an index outside `[-rows, rows)` is a row of
    /// zeros (the host checks ids first, so this is a defence). **Mutation caught:** a lookup that wraps twice, or reads past the table.
    #[test]
    fn the_embedding_wraps_once_and_zeroes_what_is_out_of_range() {
        let table: Vec<u8> = (0..12_u32)
            .flat_map(|i| (i as f32 + 0.5).to_le_bytes())
            .collect();
        let ids: Vec<u8> = [2_i64, -1, 4, -5, 0, i64::MAX, i64::MIN]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let mut out = vec![0xAA_u8; 7 * 3 * 4];
        embedding_f32(&table, 4, 3, &ids, &mut out);
        let got: Vec<f32> = out
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        assert_eq!(
            got,
            [
                6.5, 7.5, 8.5, // row 2
                9.5, 10.5, 11.5, // -1 is row 3
                0.0, 0.0, 0.0, // 4 is outside
                0.0, 0.0, 0.0, // -5 is outside
                0.5, 1.5, 2.5, // row 0
                0.0, 0.0, 0.0, // the largest index
                0.0, 0.0, 0.0, // the smallest
            ]
        );
    }
}

/// The range and row kernels of the pool-cut nodes (Pad, Where, Slice, LayerNormalization, Softmax, the general Conv) equal the
/// whole scalar kernels they replaced, whatever the cut (TF-P02-082, version 8 of the cut executor).
#[cfg(test)]
mod cut_node_tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
        /// An f32 with the special values in: zeros, infinities, NaN, subnormals.
        fn float(&mut self) -> f32 {
            match self.below(12) {
                0 => 0.0,
                1 => -0.0,
                2 => f32::INFINITY,
                3 => f32::NEG_INFINITY,
                4 => f32::NAN,
                5 => f32::from_bits(1 + self.below(1000) as u32),
                _ => (self.below(20001) as f32 - 10000.0) / 977.0,
            }
        }
        fn bytes(&mut self, n: usize) -> Vec<u8> {
            (0..n).flat_map(|_| self.float().to_le_bytes()).collect()
        }
    }

    fn dims(d: &[u64]) -> Dims {
        Dims::of(d).unwrap()
    }

    /// The pre-cut Pad, verbatim.
    fn pad_reference(
        x: &[u8],
        xd: Dims,
        before: &[u64],
        edge: bool,
        value: u32,
        out: &mut [u8],
        od: Dims,
    ) {
        let strides = strides_of(&xd);
        let fill = f32::from_bits(value);
        let count = od.count().unwrap_or(0);
        let mut coord = [0_u64; MAX_RANK];
        for flat in 0..count {
            let mut at = 0_u64;
            let mut inside = true;
            for axis in 0..od.rank {
                let shift = before.get(axis).copied().unwrap_or(0);
                let extent = xd.get(axis);
                let relative = coord[axis].wrapping_sub(shift);
                let source = if relative < extent {
                    relative
                } else if edge {
                    if coord[axis] < shift { 0 } else { extent - 1 }
                } else {
                    inside = false;
                    0
                };
                at += source * strides[axis];
            }
            let element = if inside { load_f32(x, idx(at)) } else { fill };
            store_f32(out, idx(flat), element);
            advance(&mut coord, &od);
        }
    }

    /// The pre-cut Where, verbatim.
    #[allow(clippy::too_many_arguments)]
    fn where_reference(
        c: &[u8],
        cd: Dims,
        x: &[u8],
        xd: Dims,
        y: &[u8],
        yd: Dims,
        out: &mut [u8],
        od: Dims,
    ) {
        let (c_step, x_step, y_step) = (
            broadcast_steps(&cd, &od),
            broadcast_steps(&xd, &od),
            broadcast_steps(&yd, &od),
        );
        let count = od.count().unwrap_or(0);
        let mut coord = [0_u64; MAX_RANK];
        for flat in 0..count {
            let (mut ic, mut ix, mut iy) = (0_u64, 0_u64, 0_u64);
            for axis in 0..od.rank {
                ic += coord[axis] * c_step[axis];
                ix += coord[axis] * x_step[axis];
                iy += coord[axis] * y_step[axis];
            }
            let chosen = if c.get(idx(ic)).copied().unwrap_or(0) != 0 {
                load_f32(x, idx(ix))
            } else {
                load_f32(y, idx(iy))
            };
            store_f32(out, idx(flat), chosen);
            advance(&mut coord, &od);
        }
    }

    /// The pre-cut Slice, verbatim.
    fn slice_reference(
        x: &[u8],
        xd: Dims,
        selection: &[(usize, i64, i64, i64)],
        width: usize,
        out: &mut [u8],
        od: Dims,
    ) {
        let in_strides = xd.strides();
        let mut first = [0_i64; MAX_RANK];
        let mut step = [1_i64; MAX_RANK];
        for &(axis, start, end, by) in selection {
            let (s, _) = slice_axis(
                i64::try_from(xd.get(axis)).unwrap_or(i64::MAX),
                start,
                end,
                by,
            );
            first[axis] = s;
            step[axis] = by;
        }
        let count = od.count().unwrap_or(0);
        let mut coord = [0_u64; MAX_RANK];
        for flat in 0..count {
            let mut source = 0_i64;
            for axis in 0..od.rank {
                let at = first[axis] + i64::try_from(coord[axis]).unwrap_or(0) * step[axis];
                source += at * i64::try_from(in_strides[axis]).unwrap_or(0);
            }
            copy_element(
                x,
                idx(u64::try_from(source).unwrap_or(0)),
                out,
                idx(flat),
                width,
            );
            advance(&mut coord, &od);
        }
    }

    /// The pre-cut Conv, verbatim.
    #[allow(clippy::too_many_arguments)]
    fn conv_reference(
        x: &[u8],
        xd: Dims,
        w: &[u8],
        wd: Dims,
        bias: Option<&[u8]>,
        params: ConvParams,
        out: &mut [u8],
        od: Dims,
    ) {
        let (n_, c_, h_, w_) = (xd.get(0), xd.get(1), xd.get(2), xd.get(3));
        let (m_, cg) = (wd.get(0), wd.get(1));
        let (kh, kw) = (params.kernel[0], params.kernel[1]);
        let (ho, wo) = (od.get(2), od.get(3));
        let (pt, pl) = (params.pads[0], params.pads[1]);
        let (sh, sw) = (params.strides[0], params.strides[1]);
        let (dh, dw) = (params.dilations[0].max(1), params.dilations[1].max(1));
        let per_group = m_ / params.group.max(1);
        let plane_out = idx(ho * wo);
        let plane_in = h_ * w_;
        for n in 0..n_ {
            for m in 0..m_ {
                let g = m / per_group.max(1);
                let out_base = idx((n * m_ + m) * ho * wo);
                for o in 0..plane_out {
                    store_f32(out, out_base + o, 0.0);
                }
                for c in 0..cg {
                    let x_base = (n * c_ + g * cg + c) * plane_in;
                    for i in 0..kh {
                        for j in 0..kw {
                            let tap = load_f32(w, idx(((m * cg + c) * kh + i) * kw + j));
                            for oh in 0..ho {
                                let row = (oh * sh + i * dh).checked_sub(pt).filter(|r| *r < h_);
                                for ow in 0..wo {
                                    let col =
                                        (ow * sw + j * dw).checked_sub(pl).filter(|c| *c < w_);
                                    let value = match (row, col) {
                                        (Some(r), Some(c)) => load_f32(x, idx(x_base + r * w_ + c)),
                                        _ => 0.0,
                                    };
                                    let at = out_base + idx(oh * wo + ow);
                                    let sum = load_f32(out, at) + value * tap;
                                    store_f32(out, at, sum);
                                }
                            }
                        }
                    }
                }
                if let Some(bias) = bias {
                    let b = load_f32(bias, idx(m));
                    for o in 0..plane_out {
                        let sum = load_f32(out, out_base + o) + b;
                        store_f32(out, out_base + o, sum);
                    }
                }
            }
        }
    }

    /// Asserts two f32 buffers are equal bit for bit, except that two NaNs are equal whatever their sign and payload: which operand's
    /// payload an addition of two NaNs keeps is the compiler's choice (it may commute the operands) and the ISA's, not the contract's
    /// (the contract fixes the order of the rounded operations, so every non-NaN lane is exact).
    fn assert_same_up_to_nan_payload(got: &[u8], want: &[u8], context: &str) {
        assert_eq!(got.len(), want.len(), "{context}");
        for (i, (g, w)) in got
            .as_chunks::<4>()
            .0
            .iter()
            .zip(want.as_chunks::<4>().0)
            .enumerate()
        {
            let (g, w) = (f32::from_le_bytes(*g), f32::from_le_bytes(*w));
            assert!(
                g.to_bits() == w.to_bits() || (g.is_nan() && w.is_nan()),
                "{context}: element {i}: {:#010x} != {:#010x}",
                g.to_bits(),
                w.to_bits()
            );
        }
    }

    fn cuts(count: usize) -> Vec<(usize, usize)> {
        let mut cuts = vec![
            (0, count),
            (count / 2, count - count / 2),
            (1.min(count), count.saturating_sub(1)),
        ];
        if count > 3 {
            cuts.push((count / 3, count / 5 + 1));
            cuts.push((count - 1, 1));
        }
        cuts
    }

    #[test]
    fn pad_ranges_equal_the_pre_cut_kernel() {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        for &(xs, before, od_extra) in &[
            (&[1_u64, 1, 5][..], &[0_u64, 0, 2][..], &[0_u64, 0, 3][..]),
            (&[2, 3, 4], &[1, 2, 0], &[2, 1, 3]),
            (&[1, 4, 6, 5], &[0, 0, 2, 1], &[0, 0, 1, 2]),
            (&[7], &[3], &[2]),
        ] {
            for edge in [false, true] {
                for value in [0_u32, 0x3fc0_0000, 0x7fc0_0001] {
                    let xd = dims(xs);
                    let od_dims: Vec<u64> = xs
                        .iter()
                        .zip(before)
                        .zip(od_extra)
                        .map(|((e, b), a)| e + b + a)
                        .collect();
                    let od = dims(&od_dims);
                    let x = rng.bytes(idx(xd.count().unwrap()));
                    let count = idx(od.count().unwrap());
                    let mut want = vec![0_u8; count * 4];
                    pad_reference(&x, xd, before, edge, value, &mut want, od);
                    let mut whole = vec![0xa5_u8; count * 4];
                    pad_f32(&x, xd, before, edge, value, &mut whole, od);
                    assert_eq!(whole, want);
                    for (first, n) in cuts(count) {
                        let mut got = vec![0x5a_u8; n * 4];
                        pad_f32_range(&x, xd, before, edge, value, &mut got, od, first, n);
                        assert_eq!(
                            got,
                            want[first * 4..(first + n) * 4],
                            "pad {xs:?} {before:?} edge={edge} cut {first}+{n}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn where_ranges_equal_the_pre_cut_kernel() {
        let mut rng = Rng(0x1234_5678_9abc_def1);
        for (od_dims, cs, xs, ys) in [
            (
                &[2_u64, 3, 5][..],
                &[2_u64, 3, 5][..],
                &[2_u64, 3, 5][..],
                &[1_u64, 1, 5][..],
            ),
            (&[4, 6], &[4, 1], &[1, 6], &[4, 6]),
            (&[1, 3, 4, 5], &[1, 1, 1, 5], &[1, 3, 4, 5], &[3, 1, 1]),
            (&[9], &[1], &[9], &[9]),
        ] {
            let (od, cd, xd, yd) = (dims(od_dims), dims(cs), dims(xs), dims(ys));
            let condition: Vec<u8> = (0..idx(cd.count().unwrap()))
                .map(|_| rng.below(3) as u8)
                .collect();
            let x = rng.bytes(idx(xd.count().unwrap()));
            let y = rng.bytes(idx(yd.count().unwrap()));
            let count = idx(od.count().unwrap());
            let mut want = vec![0_u8; count * 4];
            where_reference(&condition, cd, &x, xd, &y, yd, &mut want, od);
            let mut whole = vec![0xa5_u8; count * 4];
            where_f32(&condition, cd, &x, xd, &y, yd, &mut whole, od);
            assert_eq!(whole, want);
            for (first, n) in cuts(count) {
                let mut got = vec![0x5a_u8; n * 4];
                where_f32_range(&condition, cd, &x, xd, &y, yd, &mut got, od, first, n);
                assert_eq!(
                    got,
                    want[first * 4..(first + n) * 4],
                    "where {od_dims:?} cut {first}+{n}"
                );
            }
        }
    }

    #[test]
    fn slice_ranges_equal_the_pre_cut_kernel() {
        let mut rng = Rng(0xdead_beef_0bad_f00d);
        for (xs, selection) in [
            (&[2_u64, 6, 8][..], vec![(2_usize, 1_i64, 7_i64, 2_i64)]),
            (&[1, 5, 9], vec![(1, 0, 3, 1), (2, 2, 9, 3)]),
            (&[3, 7], vec![(0, -2, 3, 1), (1, 6, 0, -2)]),
            (&[10], vec![(0, 2, 10, 1)]),
        ] {
            for width in [4_usize, 1, 8] {
                let xd = dims(xs);
                let mut od_dims = xs.to_vec();
                for &(axis, start, end, by) in &selection {
                    od_dims[axis] = slice_axis(xs[axis] as i64, start, end, by).1;
                }
                let od = dims(&od_dims);
                let x: Vec<u8> = (0..idx(xd.count().unwrap()) * width)
                    .map(|_| rng.below(256) as u8)
                    .collect();
                let count = idx(od.count().unwrap());
                let mut want = vec![0_u8; count * width];
                slice_reference(&x, xd, &selection, width, &mut want, od);
                let mut whole = vec![0xa5_u8; count * width];
                slice(&x, xd, &selection, width, &mut whole, od);
                assert_eq!(whole, want);
                for (first, n) in cuts(count) {
                    let mut got = vec![0x5a_u8; n * width];
                    slice_range(&x, xd, &selection, width, &mut got, od, first, n);
                    assert_eq!(
                        got,
                        want[first * width..(first + n) * width],
                        "slice {xs:?} cut {first}+{n}"
                    );
                }
            }
        }
    }

    #[test]
    fn layer_norm_and_softmax_rows_equal_the_whole_kernels() {
        let mut rng = Rng(0x0123_4567_89ab_cdef);
        for (rows, n) in [(1_u64, 1_u64), (3, 7), (5, 64), (4, 33)] {
            let xd = dims(&[rows, n]);
            let x = rng.bytes(idx(rows * n));
            let scale = rng.bytes(idx(n));
            let bias = rng.bytes(idx(n));
            for with_bias in [false, true] {
                let bias = with_bias.then_some(&bias[..]);
                let mut whole = vec![0_u8; idx(rows * n) * 4];
                layer_norm_f32(&x, xd, &scale, bias, 0x3727_c5ac, &mut whole);
                for r in 0..idx(rows) {
                    let mut row = vec![0x5a_u8; idx(n) * 4];
                    layer_norm_row(&x, idx(n), r, &scale, bias, 0x3727_c5ac, &mut row);
                    assert_eq!(row, whole[r * idx(n) * 4..(r + 1) * idx(n) * 4]);
                }
            }
            let mut whole = vec![0_u8; idx(rows * n) * 4];
            softmax_last_f32(&x, xd, &mut whole);
            for r in 0..idx(rows) {
                let mut row = vec![0x5a_u8; idx(n) * 4];
                softmax_row(&x, idx(n), r, &mut row);
                assert_eq!(row, whole[r * idx(n) * 4..(r + 1) * idx(n) * 4]);
            }
        }
    }

    #[test]
    fn conv_planes_equal_the_pre_cut_kernel() {
        let mut rng = Rng(0xfeed_face_cafe_beef);
        // (batch, c, h, w, m, group, kernel, pads, strides, dilations)
        for (n, c, h, w, m, group, kernel, pads, strides, dilations) in [
            (
                1_u64,
                4_u64,
                1_u64,
                20_u64,
                4_u64,
                4_u64,
                [1_u64, 5],
                [0_u64, 4, 0, 4],
                [1_u64, 1],
                [1_u64, 2],
            ),
            (2, 3, 5, 7, 6, 1, [3, 3], [1, 1, 1, 1], [1, 2], [1, 1]),
            (1, 2, 4, 9, 2, 2, [1, 7], [0, 9, 0, 9], [1, 1], [1, 3]),
            (1, 1, 6, 6, 3, 1, [2, 2], [0, 0, 0, 0], [2, 2], [1, 1]),
            (1, 2, 3, 3, 2, 1, [1, 1], [2, 2, 2, 2], [1, 1], [1, 1]),
            (1, 1, 1, 5, 1, 1, [1, 5], [0, 2, 0, 2], [1, 1], [1, 2]),
        ] {
            let params = ConvParams {
                group,
                kernel,
                pads,
                strides,
                dilations,
            };
            let (kh, kw) = (kernel[0], kernel[1]);
            let (dh, dw) = (dilations[0], dilations[1]);
            let ho = (h + pads[0] + pads[2] - dh * (kh - 1) - 1) / strides[0] + 1;
            let wo = (w + pads[1] + pads[3] - dw * (kw - 1) - 1) / strides[1] + 1;
            let (xd, wd, od) = (
                dims(&[n, c, h, w]),
                dims(&[m, c / group, kh, kw]),
                dims(&[n, m, ho, wo]),
            );
            let x = rng.bytes(idx(xd.count().unwrap()));
            let wt = rng.bytes(idx(wd.count().unwrap()));
            let b = rng.bytes(idx(m));
            for bias in [None, Some(&b[..])] {
                let len = idx(od.count().unwrap()) * 4;
                let mut want = vec![0_u8; len];
                conv_reference(&x, xd, &wt, wd, bias, params, &mut want, od);
                let mut whole = vec![0xa5_u8; len];
                conv_f32(&x, xd, &wt, wd, bias, params, &mut whole, od);
                assert_same_up_to_nan_payload(&whole, &want, &format!("conv {xd:?} {params:?}"));
                let plane = idx(ho * wo) * 4;
                for p in 0..idx(n * m) {
                    let mut got = vec![0x5a_u8; plane];
                    conv_plane_f32(&x, xd, &wt, wd, bias, params, od, p, &mut got);
                    assert_same_up_to_nan_payload(
                        &got,
                        &want[p * plane..(p + 1) * plane],
                        "conv plane",
                    );
                }
            }
        }
    }
}
