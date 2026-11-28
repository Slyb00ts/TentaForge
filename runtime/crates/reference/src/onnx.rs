// =============================================================================
// File: onnx.rs
// Description: The CPU reference for the ten ONNX entries of TF-P02-080 S3 (contract sections 3
//              and 4): one function per entry over plain slices and dims, and a walker that runs
//              a decoded `onnx-graph` v1 head node by node, re-deriving every shape itself.
// Example: let outputs = run_onnx_graph(&head, &[weight.as_slice()], &[input])?;
// =============================================================================

//! **Independent by construction (ADR-0002).** The reference depends on
//! `tenta-execution-artifact` only for the head's decoded structure. It shares no code with
//! `tenta-schedule` or with any backend: admission, shape derivation and work counting are written
//! again here from the contract, so a backend and the reference that judges it cannot share a
//! mistake.
//!
//! **One exact number per output.** Every entry is defined in IEEE binary32 with round to nearest
//! even and no fused multiply-add (contract 3.1). Rust rounds every `f32` operation and never
//! contracts `a * b + c` on its own, so writing the arithmetic out in the contract's order is the
//! whole implementation. Conv accumulates in one fixed order (channel of the group, kernel row,
//! kernel column), starting from `+0.0`, with every kernel position contributing and a padding
//! position reading `+0.0`; the bias is added last. Sigmoid is the one entry computed in binary64
//! and rounded once. Its `exp` is `tenta-exp` v1 (the function of S4 decision S4-10), adopted for
//! Sigmoid by S6 decision S6-14 and landed in slice S6-A (semantics `sigmoid-6-s3-v2`): the S3
//! contract's class `libm-exp`, which took the platform's `exp`, no longer applies.
//!
//! **Never trust the head.** The walker binds the symbols from the request's input shapes,
//! evaluates every dimension, derives each node's result shape from its operands and its record,
//! and refuses with a typed [`ReferenceRefusal`] whatever it cannot execute exactly: an operation
//! it does not know, a record outside the admitted subset, a declared shape that differs from its
//! own derivation, a value past [`REFERENCE_VALUE_CAP`] or a request past [`REFERENCE_WORK_CAP`].
//! Every shape and every count is checked before any value is computed, so a refused head does no
//! arithmetic and allocates nothing in proportion to the shapes it declares. NaN and infinity are
//! not refused: the entries define them.

use std::fmt;

use tenta_execution_artifact::{
    ONNX_GRAPH_ABSENT, OnnxGraphDimension, OnnxGraphExpression, OnnxGraphField, OnnxGraphHead,
    OnnxGraphOperand,
};

/// Elements per value. YuNet's largest value has 1,638,400 elements, past the LLM operators'
/// `MAX_REFERENCE_ELEMENTS`, so the ONNX reference has its own cap (contract 4.1).
pub const REFERENCE_VALUE_CAP: u64 = 1 << 26;
/// Work units per request (charge table 3.3), the backend's `WORK_CAP`.
pub const REFERENCE_WORK_CAP: u64 = 1 << 36;

/// The tensor dtype codes of ADR-0045 that the reference realizes (contract 2.2).
pub const DTYPE_F32: u32 = 66;
pub const DTYPE_INT64: u32 = 98;
pub const DTYPE_INT32: u32 = 80;
pub const DTYPE_UINT8: u32 = 100;

/// One tensor: a dtype code, its dims and its elements, little-endian.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReferenceTensor {
    pub dtype: u32,
    pub dims: Vec<u64>,
    pub bytes: Vec<u8>,
}

/// Why one entry function cannot produce its result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OperatorRefusal {
    /// The operands' shapes, or the parameters against them, break the entry's rule (N4a).
    OperandShape,
    /// A result extent would be zero, negative or past the integer range (N4b).
    ResultExtent,
    /// A parameter lies outside the entry's domain or the admitted subset (R2, R3).
    Parameter,
    /// A slice's length differs from the element count of its dims.
    Length,
    /// The result would hold more than [`REFERENCE_VALUE_CAP`] elements.
    ValueCap,
}

/// Why [`run_onnx_graph`] refuses a head or a request. Nothing is computed before the last check.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReferenceRefusal {
    /// A request input differs from its port: count, dtype, rank, bounds, a symbol bound twice
    /// differently, its byte length, or its value's declared dims.
    Input { port: usize },
    /// A weight is missing, has an unrealized dtype, or a byte length its dims do not give.
    Weight { weight: usize },
    /// A dimension of this value cannot be evaluated: a value-dependent dimension, an expression
    /// that is missing, unbound, out of order or outside `[1, u64::MAX]`.
    Dimension { value: usize },
    /// The node's operation is not one of the nine executable entries at its version, or the
    /// operand dtype is not realized for it.
    Unsupported { node: usize },
    /// The node's attribute record is missing, belongs to another operation, has another layout,
    /// or holds a value outside the domain or the admitted subset.
    Record { node: usize },
    /// The node's operands or result break the node rules: arity, an absent or unknown operand,
    /// a value read before it is produced, a result produced twice, or mixed dtypes.
    Operands { node: usize },
    /// The entry refuses the node's operand shapes or parameters.
    Operator {
        node: usize,
        refusal: OperatorRefusal,
    },
    /// The head declares a result shape that differs from the reference's own derivation.
    ResultShape { node: usize },
    /// A value would hold more than [`REFERENCE_VALUE_CAP`] elements.
    ValueCap { value: usize },
    /// The request's work units exceed [`REFERENCE_WORK_CAP`].
    WorkCap,
    /// An output port names a value that is never produced, or its row disagrees with the value.
    Output { port: usize },
}

impl fmt::Display for ReferenceRefusal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Input { port } => write!(formatter, "input port {port} does not match the head"),
            Self::Weight { weight } => write!(formatter, "weight {weight} does not match the head"),
            Self::Dimension { value } => {
                write!(
                    formatter,
                    "value {value} has a dimension the reference cannot evaluate"
                )
            }
            Self::Unsupported { node } => {
                write!(formatter, "node {node} is not executable by the reference")
            }
            Self::Record { node } => write!(formatter, "node {node} has an inadmissible record"),
            Self::Operands { node } => write!(formatter, "node {node} breaks the node rules"),
            Self::Operator { node, refusal } => {
                write!(
                    formatter,
                    "node {node} is refused by its entry: {refusal:?}"
                )
            }
            Self::ResultShape { node } => {
                write!(
                    formatter,
                    "node {node} declares a result shape the entry does not produce"
                )
            }
            Self::ValueCap { value } => {
                write!(formatter, "value {value} exceeds the reference value cap")
            }
            Self::WorkCap => write!(formatter, "the request exceeds the reference work cap"),
            Self::Output { port } => write!(formatter, "output port {port} cannot be produced"),
        }
    }
}

impl std::error::Error for ReferenceRefusal {}

// ---- shapes ------------------------------------------------------------------------------------

/// The element count of `dims`, refusing a zero extent and anything past the value cap. A count
/// that passes fits `usize` and every index below it fits `i64`.
fn element_count(dims: &[u64]) -> Result<usize, OperatorRefusal> {
    let mut count: u64 = 1;
    for &extent in dims {
        if extent == 0 {
            return Err(OperatorRefusal::OperandShape);
        }
        count = count
            .checked_mul(extent)
            .filter(|count| *count <= REFERENCE_VALUE_CAP)
            .ok_or(OperatorRefusal::ValueCap)?;
    }
    usize::try_from(count).map_err(|_| OperatorRefusal::ValueCap)
}

/// The element count of a result, refusing a zero extent as `ResultExtent`.
fn result_count(dims: &[u64]) -> Result<usize, OperatorRefusal> {
    if dims.contains(&0) {
        return Err(OperatorRefusal::ResultExtent);
    }
    element_count(dims)
}

/// The operand's element count, which must equal its slice's length.
fn operand_count<T>(data: &[T], dims: &[u64]) -> Result<usize, OperatorRefusal> {
    let count = element_count(dims)?;
    if data.len() != count {
        return Err(OperatorRefusal::Length);
    }
    Ok(count)
}

fn to_usize(value: u64) -> Result<usize, OperatorRefusal> {
    usize::try_from(value).map_err(|_| OperatorRefusal::ValueCap)
}

/// Row-major strides of `dims`, in elements. Callers have bounded the product by the value cap.
fn row_major_strides(dims: &[u64]) -> Vec<usize> {
    let mut strides = vec![0_usize; dims.len()];
    let mut stride = 1_usize;
    for (slot, &extent) in strides.iter_mut().zip(dims).rev() {
        *slot = stride;
        stride = stride.saturating_mul(usize::try_from(extent).unwrap_or(usize::MAX));
    }
    strides
}

/// Calls `visit` with the offsets `Σ index[k] · step[k]` of every position of `extents` in
/// row-major order. `extents` holds at least one position (no zero extent).
fn for_each_offset(extents: &[usize], steps: &[usize], mut visit: impl FnMut(usize)) {
    let rank = extents.len();
    let mut index = vec![0_usize; rank];
    let mut offset = 0_usize;
    loop {
        visit(offset);
        let mut axis = rank;
        loop {
            if axis == 0 {
                return;
            }
            axis -= 1;
            let (Some(slot), Some(&extent), Some(&step)) =
                (index.get_mut(axis), extents.get(axis), steps.get(axis))
            else {
                return;
            };
            *slot += 1;
            offset = offset.wrapping_add(step);
            if *slot < extent {
                break;
            }
            offset = offset.wrapping_sub(step.wrapping_mul(extent));
            *slot = 0;
        }
    }
}

/// One pooled spatial extent, in checked i64 (N4b): `⌊(H + pt + pb − k) / s⌋ + 1`.
fn pooled_extent(
    extent: u64,
    before: i64,
    after: i64,
    kernel: i64,
    stride: i64,
) -> Result<u64, OperatorRefusal> {
    let extent = i64::try_from(extent).map_err(|_| OperatorRefusal::ResultExtent)?;
    let padded = extent
        .checked_add(before)
        .and_then(|padded| padded.checked_add(after))
        .ok_or(OperatorRefusal::ResultExtent)?;
    let span = padded
        .checked_sub(kernel)
        .filter(|span| *span >= 0)
        .ok_or(OperatorRefusal::ResultExtent)?;
    let out = span / stride + 1;
    u64::try_from(out).map_err(|_| OperatorRefusal::ResultExtent)
}

// ---- conv-11 -----------------------------------------------------------------------------------

/// Conv-11's parameters after B3 normalization: `auto_pad = NOTSET` and dilations 1 (R3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Conv2d {
    pub group: i64,
    pub kernel: [i64; 2],
    /// `[top, left, bottom, right]`.
    pub pads: [i64; 4],
    pub strides: [i64; 2],
}

/// Pool and conv window domain (R2): kernel and strides at least 1, pads at least 0.
fn window_domain(
    kernel: [i64; 2],
    pads: [i64; 4],
    strides: [i64; 2],
) -> Result<(), OperatorRefusal> {
    if kernel.iter().any(|k| *k < 1)
        || pads.iter().any(|p| *p < 0)
        || strides.iter().any(|s| *s < 1)
    {
        return Err(OperatorRefusal::Parameter);
    }
    Ok(())
}

fn spatial_extents(
    height: u64,
    width: u64,
    kernel: [i64; 2],
    pads: [i64; 4],
    strides: [i64; 2],
) -> Result<[u64; 2], OperatorRefusal> {
    let [kh, kw] = kernel;
    let [pt, pl, pb, pr] = pads;
    let [sh, sw] = strides;
    Ok([
        pooled_extent(height, pt, pb, kh, sh)?,
        pooled_extent(width, pl, pr, kw, sw)?,
    ])
}

/// The result dims of conv-11 for `X = [N, C, H, W]`, `W = [M, C/group, kh, kw]` and an optional
/// bias of length `bias_length` (N4a, N4b).
///
/// # Errors
/// The first rule the shapes or the parameters break.
pub fn conv2d_dims(
    x_dims: &[u64],
    w_dims: &[u64],
    bias_length: Option<&[u64]>,
    params: &Conv2d,
) -> Result<Vec<u64>, OperatorRefusal> {
    if params.group < 1 {
        return Err(OperatorRefusal::Parameter);
    }
    window_domain(params.kernel, params.pads, params.strides)?;
    let (&[n, c, h, w], &[m, cg, kh, kw]) = (x_dims, w_dims) else {
        return Err(OperatorRefusal::OperandShape);
    };
    let group = u64::try_from(params.group).map_err(|_| OperatorRefusal::Parameter)?;
    let kernel_matches = u64::try_from(params.kernel[0]).ok() == Some(kh)
        && u64::try_from(params.kernel[1]).ok() == Some(kw);
    if !kernel_matches || m % group != 0 || cg.checked_mul(group) != Some(c) {
        return Err(OperatorRefusal::OperandShape);
    }
    if let Some(bias) = bias_length
        && bias != [m]
    {
        return Err(OperatorRefusal::OperandShape);
    }
    let [ho, wo] = spatial_extents(h, w, params.kernel, params.pads, params.strides)?;
    Ok(vec![n, m, ho, wo])
}

/// Conv-11 in binary32, NCHW (contract 3.2): for each output element `acc = +0.0`; over the
/// group's input channels, then the kernel rows, then the kernel columns, every kernel position
/// adds `f32(x · w)` with `x = +0.0` in the padding; then the bias, if any, is added.
///
/// # Errors
/// A shape or parameter rule (see [`conv2d_dims`]), a slice length, or the value cap.
pub fn conv2d_f32(
    x: &[f32],
    x_dims: &[u64],
    w: &[f32],
    w_dims: &[u64],
    bias: Option<&[f32]>,
    params: &Conv2d,
) -> Result<(Vec<f32>, Vec<u64>), OperatorRefusal> {
    let bias_dims = bias.map(|bias| [bias.len() as u64]);
    let out_dims = conv2d_dims(
        x_dims,
        w_dims,
        bias_dims.as_ref().map(<[u64; 1]>::as_slice),
        params,
    )?;
    operand_count(x, x_dims)?;
    operand_count(w, w_dims)?;
    let total = result_count(&out_dims)?;
    let (&[n, c, h, wd], &[m, cg, kh, kw], &[_, _, ho, wo]) = (x_dims, w_dims, out_dims.as_slice())
    else {
        return Err(OperatorRefusal::OperandShape);
    };
    let [n, c, h, wd, m, cg, kh, kw, ho, wo] =
        [n, c, h, wd, m, cg, kh, kw, ho, wo].map(|extent| usize::try_from(extent).unwrap_or(0));
    let [pt, pl, _, _] = params.pads;
    let [sh, sw] = params.strides;
    let group_outputs = m / usize::try_from(params.group).unwrap_or(1).max(1);
    let plane = h * wd;
    let kernel = kh * kw;
    // Each output row's and column's first input coordinate, in i64; the window then steps by one.
    // These are bounded by the checked extent derivation: `o · s ≤ H + pt + pb − k`.
    let row_starts = window_starts(ho, sh, pt)?;
    let col_starts = window_starts(wo, sw, pl)?;
    let mut out = Vec::with_capacity(total);
    for batch in 0..n {
        for channel_out in 0..m {
            let first_input = (channel_out / group_outputs.max(1)) * cg;
            let w_filter = w
                .get(channel_out * cg * kernel..(channel_out + 1) * cg * kernel)
                .ok_or(OperatorRefusal::Length)?;
            let bias_value = match bias {
                Some(bias) => Some(*bias.get(channel_out).ok_or(OperatorRefusal::Length)?),
                None => None,
            };
            for &row_start in &row_starts {
                for &col_start in &col_starts {
                    let mut acc = 0.0_f32;
                    for (channel, w_channel) in w_filter.chunks_exact(kernel.max(1)).enumerate() {
                        let base = (batch * c + first_input + channel) * plane;
                        let x_plane = x.get(base..base + plane).ok_or(OperatorRefusal::Length)?;
                        for (i, w_row) in w_channel.chunks_exact(kw.max(1)).enumerate() {
                            let x_row = row_of(x_plane, row_start + i as i64, wd);
                            for (j, &weight) in w_row.iter().enumerate() {
                                let value = x_row
                                    .and_then(|x_row| at(x_row, col_start + j as i64))
                                    .unwrap_or(0.0);
                                acc += value * weight;
                            }
                        }
                    }
                    if let Some(bias_value) = bias_value {
                        acc += bias_value;
                    }
                    out.push(acc);
                }
            }
        }
    }
    Ok((out, out_dims))
}

/// The first input coordinate of each of `count` windows: `o · stride − pad`, checked.
fn window_starts(count: usize, stride: i64, pad: i64) -> Result<Vec<i64>, OperatorRefusal> {
    (0..count)
        .map(|o| {
            i64::try_from(o)
                .ok()
                .and_then(|o| o.checked_mul(stride))
                .and_then(|start| start.checked_sub(pad))
                .ok_or(OperatorRefusal::ResultExtent)
        })
        .collect()
}

/// Row `row` of a plane `width` wide, or `None` in the padding.
fn row_of<T>(plane: &[T], row: i64, width: usize) -> Option<&[T]> {
    let row = usize::try_from(row).ok()?;
    plane.get(row.checked_mul(width)?..row.checked_add(1)?.checked_mul(width)?)
}

/// Element `column` of a row, or `None` in the padding.
fn at<T: Copy>(row: &[T], column: i64) -> Option<T> {
    row.get(usize::try_from(column).ok()?).copied()
}

// ---- maxpool-11 --------------------------------------------------------------------------------

/// MaxPool-11's parameters after B3 normalization: `auto_pad = NOTSET`, dilations 1,
/// `ceil_mode = 0`, `storage_order = 0` (R3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pool2d {
    pub kernel: [i64; 2],
    /// `[top, left, bottom, right]`, each below its kernel extent (R2).
    pub pads: [i64; 4],
    pub strides: [i64; 2],
}

/// The result dims of maxpool-11 for `X = [N, C, H, W]` (N4a, N4b).
///
/// # Errors
/// The first rule the shape or the parameters break.
pub fn maxpool2d_dims(x_dims: &[u64], params: &Pool2d) -> Result<Vec<u64>, OperatorRefusal> {
    window_domain(params.kernel, params.pads, params.strides)?;
    // Every pad below its kernel extent, so no window lies wholly in padding (review M-2).
    let [kh, kw] = params.kernel;
    if params
        .pads
        .iter()
        .zip([kh, kw, kh, kw])
        .any(|(pad, kernel)| *pad >= kernel)
    {
        return Err(OperatorRefusal::Parameter);
    }
    let &[n, c, h, w] = x_dims else {
        return Err(OperatorRefusal::OperandShape);
    };
    let [ho, wo] = spatial_extents(h, w, params.kernel, params.pads, params.strides)?;
    Ok(vec![n, c, ho, wo])
}

/// MaxPool-11 in binary32 (contract 3.2): `m = −∞`, the window in row-major order with the padding
/// skipped; a NaN makes the result NaN; otherwise `m` takes `v` only when `v > m`, so the first of
/// equal values (and its sign of zero) wins.
///
/// # Errors
/// A shape or parameter rule (see [`maxpool2d_dims`]), a slice length, or the value cap.
pub fn maxpool2d_f32(
    x: &[f32],
    x_dims: &[u64],
    params: &Pool2d,
) -> Result<(Vec<f32>, Vec<u64>), OperatorRefusal> {
    let out_dims = maxpool2d_dims(x_dims, params)?;
    operand_count(x, x_dims)?;
    let total = result_count(&out_dims)?;
    let (&[n, c, h, wd], &[_, _, ho, wo]) = (x_dims, out_dims.as_slice()) else {
        return Err(OperatorRefusal::OperandShape);
    };
    let [n, c, h, wd, ho, wo] = [n, c, h, wd, ho, wo].map(|e| usize::try_from(e).unwrap_or(0));
    let [kh, kw] = params.kernel;
    let [pt, pl, _, _] = params.pads;
    let [sh, sw] = params.strides;
    let row_starts = window_starts(ho, sh, pt)?;
    let col_starts = window_starts(wo, sw, pl)?;
    let plane = h * wd;
    let mut out = Vec::with_capacity(total);
    for x_plane in x.chunks_exact(plane.max(1)).take(n * c) {
        for &row_start in &row_starts {
            for &col_start in &col_starts {
                let mut max = f32::NEG_INFINITY;
                let mut nan = false;
                for i in 0..kh {
                    let Some(x_row) = row_of(x_plane, row_start + i, wd) else {
                        continue;
                    };
                    for j in 0..kw {
                        let Some(value) = at(x_row, col_start + j) else {
                            continue;
                        };
                        if value.is_nan() {
                            nan = true;
                        } else if value > max {
                            max = value;
                        }
                    }
                }
                out.push(if nan { f32::NAN } else { max });
            }
        }
    }
    Ok((out, out_dims))
}

// ---- resize-11 ---------------------------------------------------------------------------------

/// The result dims of resize-11, nearest/asymmetric/floor (contract 3.2, N4a, N4b): per axis
/// `⌊d · scale⌋`, the product in binary64 from the f32 scale, checked finite and below 2⁶⁴ before
/// any conversion (Rust's `f64 as u64` saturates), and at least 1.
///
/// # Errors
/// A scale that is not finite and positive, a scale count other than the rank, or an extent out
/// of range.
pub fn resize_nearest_dims(x_dims: &[u64], scales: &[f32]) -> Result<Vec<u64>, OperatorRefusal> {
    if scales
        .iter()
        .any(|scale| !scale.is_finite() || *scale <= 0.0)
    {
        return Err(OperatorRefusal::Parameter);
    }
    if scales.len() != x_dims.len() {
        return Err(OperatorRefusal::OperandShape);
    }
    x_dims
        .iter()
        .zip(scales)
        .map(|(&extent, &scale)| {
            let product = extent as f64 * f64::from(scale);
            if !product.is_finite() || product >= 18_446_744_073_709_551_616.0 {
                return Err(OperatorRefusal::ResultExtent);
            }
            let floor = product.floor();
            if floor < 1.0 {
                return Err(OperatorRefusal::ResultExtent);
            }
            Ok(floor as u64)
        })
        .collect()
}

/// Resize-11, nearest/asymmetric/floor (contract 3.2): output index `i` of an axis reads source
/// index `clamp(⌊i / scale⌋, 0, d − 1)`, the division in binary64. Elements are copied.
///
/// # Errors
/// See [`resize_nearest_dims`]; a slice length; the value cap.
pub fn resize_nearest<T: Copy>(
    x: &[T],
    x_dims: &[u64],
    scales: &[f32],
) -> Result<(Vec<T>, Vec<u64>), OperatorRefusal> {
    let out_dims = resize_nearest_dims(x_dims, scales)?;
    operand_count(x, x_dims)?;
    let total = result_count(&out_dims)?;
    let strides = row_major_strides(x_dims);
    // Per axis, the source offset of each output index; the walk then sums one per axis.
    let mut maps: Vec<Vec<usize>> = Vec::with_capacity(x_dims.len());
    for ((&extent, &scale), (&out_extent, &stride)) in
        x_dims.iter().zip(scales).zip(out_dims.iter().zip(&strides))
    {
        let last = extent - 1;
        let map = (0..out_extent)
            .map(|i| {
                let source = (i as f64 / f64::from(scale)).floor();
                // `source ≥ 0`, since `i ≥ 0` and `scale > 0`; the comparison precedes the cast.
                let index = if source >= last as f64 {
                    last
                } else {
                    source as u64
                };
                to_usize(index).map(|index| index * stride)
            })
            .collect::<Result<Vec<_>, _>>()?;
        maps.push(map);
    }
    let mut out = Vec::with_capacity(total);
    gather(&maps, 0, 0, x, &mut out)?;
    Ok((out, out_dims))
}

/// Appends `x[offset + Σ maps[k][i_k]]` for every index tuple, in row-major order. The recursion
/// depth is the rank, which the head grammar bounds by 8.
fn gather<T: Copy>(
    maps: &[Vec<usize>],
    axis: usize,
    offset: usize,
    x: &[T],
    out: &mut Vec<T>,
) -> Result<(), OperatorRefusal> {
    let Some(map) = maps.get(axis) else {
        out.push(*x.get(offset).ok_or(OperatorRefusal::Length)?);
        return Ok(());
    };
    for &step in map {
        gather(maps, axis + 1, offset + step, x, out)?;
    }
    Ok(())
}

// ---- add-7 -------------------------------------------------------------------------------------

/// One element of add-7: binary32 rounding for f32, two's-complement wrapping for the integers
/// (contract 3.1: ONNX leaves integer overflow open, so the entry fixes it).
pub trait AddElement: Copy {
    #[must_use]
    fn add_element(self, other: Self) -> Self;
}

impl AddElement for f32 {
    fn add_element(self, other: Self) -> Self {
        self + other
    }
}

impl AddElement for i32 {
    fn add_element(self, other: Self) -> Self {
        self.wrapping_add(other)
    }
}

impl AddElement for i64 {
    fn add_element(self, other: Self) -> Self {
        self.wrapping_add(other)
    }
}

/// The multidirectional broadcast of two shapes, right-aligned: each axis pair equal or one of
/// them 1 (N4a).
///
/// # Errors
/// `OperandShape` when an axis pair is neither.
pub fn broadcast_dims(a: &[u64], b: &[u64]) -> Result<Vec<u64>, OperatorRefusal> {
    let rank = a.len().max(b.len());
    let padded = |dims: &[u64]| -> Vec<u64> {
        let mut out = vec![1; rank - dims.len()];
        out.extend_from_slice(dims);
        out
    };
    padded(a)
        .into_iter()
        .zip(padded(b))
        .map(|(p, q)| match (p, q) {
            _ if p == q => Ok(p),
            (1, q) => Ok(q),
            (p, 1) => Ok(p),
            _ => Err(OperatorRefusal::OperandShape),
        })
        .collect()
}

/// The element steps of an operand of `dims` read at every position of `out_dims`: its row-major
/// stride on an axis it spans, zero on an axis it broadcasts.
fn broadcast_steps(dims: &[u64], out_dims: &[u64]) -> Vec<usize> {
    let lead = out_dims.len() - dims.len().min(out_dims.len());
    let strides = row_major_strides(dims);
    (0..out_dims.len())
        .map(|axis| {
            axis.checked_sub(lead)
                .and_then(|own| Some((*dims.get(own)?, *strides.get(own)?)))
                .map_or(0, |(extent, stride)| if extent == 1 { 0 } else { stride })
        })
        .collect()
}

/// Add-7 with multidirectional broadcast.
///
/// # Errors
/// An incompatible broadcast, a slice length, or the value cap.
pub fn add<T: AddElement>(
    a: &[T],
    a_dims: &[u64],
    b: &[T],
    b_dims: &[u64],
) -> Result<(Vec<T>, Vec<u64>), OperatorRefusal> {
    let out_dims = broadcast_dims(a_dims, b_dims)?;
    operand_count(a, a_dims)?;
    operand_count(b, b_dims)?;
    let total = result_count(&out_dims)?;
    let extents = out_dims
        .iter()
        .map(|&extent| to_usize(extent))
        .collect::<Result<Vec<_>, _>>()?;
    let a_offsets = offsets(&extents, &broadcast_steps(a_dims, &out_dims), total);
    let b_offsets = offsets(&extents, &broadcast_steps(b_dims, &out_dims), total);
    let out = a_offsets
        .iter()
        .zip(&b_offsets)
        .map(|(&i, &j)| match (a.get(i), b.get(j)) {
            (Some(&p), Some(&q)) => Ok(p.add_element(q)),
            _ => Err(OperatorRefusal::Length),
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok((out, out_dims))
}

fn offsets(extents: &[usize], steps: &[usize], total: usize) -> Vec<usize> {
    let mut out = Vec::with_capacity(total);
    for_each_offset(extents, steps, |offset| out.push(offset));
    out
}

// ---- relu-6, sigmoid-6 -------------------------------------------------------------------------

/// Relu-6 (contract 3.2): `x` when `x > 0` or `x` is NaN, else `+0.0`, so `−0.0 → +0.0`.
#[must_use]
pub fn relu_f32(x: &[f32]) -> Vec<f32> {
    x.iter()
        .map(|&value| {
            if value > 0.0 || value.is_nan() {
                value
            } else {
                0.0
            }
        })
        .collect()
}

/// Sigmoid-6 (contract 3.2, semantics `sigmoid-6-s3-v2`): `f32(1 / (1 + exp(−x)))` with the
/// negation, `exp`, the sum and the division in binary64 and one rounding to binary32; NaN stays
/// NaN. The `exp` is the project's `tenta-exp` v1 (TF-P02-080 decision S6-14), a numeric primitive
/// fixed by its contract like IEEE `sqrt`, so the reference is the same on every host; the S4
/// review measured that it changes none of the 2³² binary32 outputs of the earlier glibc `exp`.
#[must_use]
pub fn sigmoid_f32(x: &[f32]) -> Vec<f32> {
    x.iter()
        .map(|&value| {
            if value.is_nan() {
                value
            } else {
                (1.0_f64 / (1.0_f64 + tenta_numerics::tenta_exp(-f64::from(value)))) as f32
            }
        })
        .collect()
}

// ---- transpose-1, reshape-5 --------------------------------------------------------------------

/// Transpose-1: `perm` a permutation of the rank (R2, N4a); the result axis `k` is the operand's
/// axis `perm[k]`.
///
/// # Errors
/// A `perm` that is not a permutation, or whose length is not the rank; a slice length.
pub fn transpose<T: Copy>(
    x: &[T],
    x_dims: &[u64],
    perm: &[i64],
) -> Result<(Vec<T>, Vec<u64>), OperatorRefusal> {
    let axes = permutation(perm)?;
    if axes.len() != x_dims.len() {
        return Err(OperatorRefusal::OperandShape);
    }
    let total = operand_count(x, x_dims)?;
    let strides = row_major_strides(x_dims);
    let mut out_dims = Vec::with_capacity(axes.len());
    let mut extents = Vec::with_capacity(axes.len());
    let mut steps = Vec::with_capacity(axes.len());
    for &axis in &axes {
        let (Some(&extent), Some(&stride)) = (x_dims.get(axis), strides.get(axis)) else {
            return Err(OperatorRefusal::OperandShape);
        };
        out_dims.push(extent);
        extents.push(to_usize(extent)?);
        steps.push(stride);
    }
    let mut out = Vec::with_capacity(total);
    let mut missing = false;
    for_each_offset(&extents, &steps, |offset| match x.get(offset) {
        Some(&value) => out.push(value),
        None => missing = true,
    });
    if missing {
        return Err(OperatorRefusal::Length);
    }
    Ok((out, out_dims))
}

/// `perm` as axis indices, refusing anything but a permutation of `0..perm.len()`.
fn permutation(perm: &[i64]) -> Result<Vec<usize>, OperatorRefusal> {
    let mut seen = vec![false; perm.len()];
    perm.iter()
        .map(|&axis| {
            let axis = usize::try_from(axis).map_err(|_| OperatorRefusal::Parameter)?;
            match seen.get_mut(axis) {
                Some(slot) if !*slot => {
                    *slot = true;
                    Ok(axis)
                }
                _ => Err(OperatorRefusal::Parameter),
            }
        })
        .collect()
}

/// Reshape-5's result dims (R2, N4a): elements of `shape` at least −1 with at most one −1; a `0`
/// copies the operand's extent at its index, which must be below the operand's rank; a −1 takes
/// the element count over the product of the others, which must divide it; without a −1 the
/// product must equal the element count.
///
/// # Errors
/// `Parameter` for a domain error, `OperandShape` for a count or rank mismatch.
pub fn reshape_dims(x_dims: &[u64], shape: &[i64]) -> Result<Vec<u64>, OperatorRefusal> {
    if shape.iter().any(|s| *s < -1) || shape.iter().filter(|s| **s == -1).count() > 1 {
        return Err(OperatorRefusal::Parameter);
    }
    let count = element_count(x_dims)? as u64;
    let mut out = Vec::with_capacity(shape.len());
    let mut inferred = None;
    for (index, &extent) in shape.iter().enumerate() {
        match extent {
            -1 => {
                inferred = Some(index);
                out.push(0);
            }
            0 => out.push(*x_dims.get(index).ok_or(OperatorRefusal::OperandShape)?),
            _ => out.push(u64::try_from(extent).map_err(|_| OperatorRefusal::Parameter)?),
        }
    }
    let known = out
        .iter()
        .enumerate()
        .filter(|(index, _)| Some(*index) != inferred)
        .try_fold(1_u64, |product, (_, extent)| product.checked_mul(*extent));
    match (inferred, known) {
        (Some(index), Some(known)) if known != 0 && count.is_multiple_of(known) => {
            if let Some(slot) = out.get_mut(index) {
                *slot = count / known;
            }
        }
        (None, Some(known)) if known == count => {}
        _ => return Err(OperatorRefusal::OperandShape),
    }
    Ok(out)
}

// ---- the graph walker --------------------------------------------------------------------------

/// A value's elements, typed by its dtype.
#[derive(Clone, Debug)]
enum Data {
    F32(Vec<f32>),
    I64(Vec<i64>),
    I32(Vec<i32>),
    U8(Vec<u8>),
}

impl Data {
    fn decode(dtype: u32, bytes: &[u8]) -> Option<Self> {
        Some(match dtype {
            DTYPE_F32 => Self::F32(
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(le(c)))
                    .collect(),
            ),
            DTYPE_INT64 => Self::I64(
                bytes
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|c| i64::from_le_bytes(le(c)))
                    .collect(),
            ),
            DTYPE_INT32 => Self::I32(
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| i32::from_le_bytes(le(c)))
                    .collect(),
            ),
            DTYPE_UINT8 => Self::U8(bytes.to_vec()),
            _ => return None,
        })
    }

    fn encode(&self) -> Vec<u8> {
        match self {
            Self::F32(values) => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
            Self::I64(values) => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
            Self::I32(values) => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
            Self::U8(values) => values.clone(),
        }
    }
}

/// A chunk of `N` bytes as an array; `chunks_exact` guarantees the length.
fn le<const N: usize>(chunk: &[u8]) -> [u8; N] {
    chunk.try_into().unwrap_or([0; N])
}

fn dtype_width(dtype: u32) -> Option<u64> {
    match dtype {
        DTYPE_F32 | DTYPE_INT32 => Some(4),
        DTYPE_INT64 => Some(8),
        DTYPE_UINT8 => Some(1),
        _ => None,
    }
}

/// One node, checked and ready to run.
#[derive(Clone, Debug)]
enum Kernel {
    Conv(Conv2d),
    MaxPool(Pool2d),
    /// The scales, and the length of the `roi` that `asymmetric` ignores.
    Resize {
        scales: Vec<f32>,
        roi: usize,
    },
    Add,
    Relu,
    Sigmoid,
    Transpose(Vec<i64>),
    Reshape(Vec<i64>),
    Identity,
}

/// One executable entry: the ONNX name and version (`since`), its data operand counts and the
/// dtypes it realizes (contract 2.2).
struct Entry {
    name: &'static str,
    version: u32,
    operands: (usize, usize),
    dtypes: &'static [u32],
}

const FLOAT: &[u32] = &[DTYPE_F32];
const ADDABLE: &[u32] = &[DTYPE_F32, DTYPE_INT32, DTYPE_INT64];
const COPYABLE: &[u32] = &[DTYPE_F32, DTYPE_INT32, DTYPE_INT64, DTYPE_UINT8];

const fn entry(
    name: &'static str,
    version: u32,
    operands: (usize, usize),
    dtypes: &'static [u32],
) -> Entry {
    Entry {
        name,
        version,
        operands,
        dtypes,
    }
}

const ENTRIES: [Entry; 9] = [
    entry("Add", 7, (2, 2), ADDABLE),
    entry("Conv", 11, (2, 3), FLOAT),
    entry("MaxPool", 11, (1, 1), FLOAT),
    entry("Relu", 6, (1, 1), FLOAT),
    entry("Sigmoid", 6, (1, 1), FLOAT),
    entry("Transpose", 1, (1, 1), COPYABLE),
    entry("Reshape", 5, (1, 1), COPYABLE),
    entry("Identity", 1, (1, 1), COPYABLE),
    entry("Resize", 11, (1, 1), COPYABLE),
];

/// `-0.75` as f32 bits: Resize's `cubic_coeff_a` in the admitted subset.
const CUBIC_COEFF_A: u32 = 0xBF40_0000;

/// The record's fields as the operation's layout, refused otherwise (R1, R2, R3).
fn kernel_of(name: &str, fields: &[OnnxGraphField]) -> Option<Kernel> {
    use OnnxGraphField::{Float, Floats, Int, Ints, Spelling};
    let pair = |values: &[i64]| <[i64; 2]>::try_from(values).ok();
    let quad = |values: &[i64]| <[i64; 4]>::try_from(values).ok();
    let notset = |spelling: &str| spelling == "NOTSET";
    match (name, fields) {
        (
            "Conv",
            [
                Spelling(auto_pad),
                Ints(dilations),
                Int(group),
                Ints(kernel),
                Ints(pads),
                Ints(strides),
            ],
        ) if notset(auto_pad) && dilations.as_slice() == [1, 1] => {
            let params = Conv2d {
                group: *group,
                kernel: pair(kernel)?,
                pads: quad(pads)?,
                strides: pair(strides)?,
            };
            (params.group >= 1).then_some(Kernel::Conv(params))
        }
        (
            "MaxPool",
            [
                Spelling(auto_pad),
                Int(0),
                Ints(dilations),
                Ints(kernel),
                Ints(pads),
                Int(0),
                Ints(strides),
            ],
        ) if notset(auto_pad) && dilations.as_slice() == [1, 1] => Some(Kernel::MaxPool(Pool2d {
            kernel: pair(kernel)?,
            pads: quad(pads)?,
            strides: pair(strides)?,
        })),
        (
            "Resize",
            [
                Spelling(transform),
                Float(CUBIC_COEFF_A),
                Int(0),
                Float(extrapolation),
                Spelling(mode),
                Spelling(nearest),
                Floats(roi),
                Floats(scales),
            ],
        ) if transform == "asymmetric"
            && (*extrapolation == 0 || *extrapolation == 0x8000_0000)
            && mode == "nearest"
            && nearest == "floor"
            && roi.iter().all(|bits| f32::from_bits(*bits).is_finite()) =>
        {
            Some(Kernel::Resize {
                scales: scales.iter().map(|bits| f32::from_bits(*bits)).collect(),
                roi: roi.len(),
            })
        }
        ("Transpose", [Ints(perm)]) => Some(Kernel::Transpose(perm.clone())),
        ("Reshape", [Ints(shape)]) => Some(Kernel::Reshape(shape.clone())),
        ("Add", []) => Some(Kernel::Add),
        ("Relu", []) => Some(Kernel::Relu),
        ("Sigmoid", []) => Some(Kernel::Sigmoid),
        ("Identity", []) => Some(Kernel::Identity),
        _ => None,
    }
}

/// A node after the shape pass: its kernel, its data operands and its result.
struct Step {
    kernel: Kernel,
    operands: Vec<usize>,
    result: usize,
}

/// Runs a decoded `onnx-graph` v1 head on one request: binds the symbols from the input shapes,
/// evaluates every dimension, derives and checks every node's result shape and the request's
/// work, then executes the nodes in head order, each value in its own `Vec`. Returns the output
/// ports' tensors in port order; a port may name an input, a weight or a value another port names.
///
/// `weights[k]` holds the bytes of weight `k` (value `input_count + k`), little-endian.
///
/// # Errors
/// The first check that fails, in the order inputs, weights, nodes, outputs, work. A refusal
/// happens before any value is computed.
pub fn run_onnx_graph(
    head: &OnnxGraphHead,
    weights: &[&[u8]],
    inputs: &[ReferenceTensor],
) -> Result<Vec<ReferenceTensor>, ReferenceRefusal> {
    let input_count = head.input_count as usize;
    let weight_count = head.weight_count as usize;
    let first_node_value = input_count + weight_count;
    if first_node_value > head.values.len() {
        return Err(ReferenceRefusal::Weight {
            weight: weight_count,
        });
    }
    if head.inputs.len() != input_count || inputs.len() != input_count {
        return Err(ReferenceRefusal::Input {
            port: input_count.min(inputs.len()).min(head.inputs.len()),
        });
    }

    // 1. Symbols, from the request's input shapes and the port rows.
    let mut symbols: Vec<(u32, u64)> = Vec::new();
    for (port, (row, tensor)) in head.inputs.iter().zip(inputs).enumerate() {
        let refuse = ReferenceRefusal::Input { port };
        let rank = row.rank as usize;
        if tensor.dtype != row.dtype || tensor.dims.len() != rank {
            return Err(refuse);
        }
        for (axis, &extent) in tensor.dims.iter().enumerate() {
            let (Some(&min), Some(&max), Some(&symbol)) =
                (row.min.get(axis), row.max.get(axis), row.symbol.get(axis))
            else {
                return Err(refuse);
            };
            if extent == 0 || extent < min || extent > max {
                return Err(refuse);
            }
            if symbol != 0 {
                match symbols.iter().find(|(bound, _)| *bound == symbol) {
                    Some((_, value)) if *value != extent => return Err(refuse),
                    Some(_) => {}
                    None => symbols.push((symbol, extent)),
                }
            }
        }
    }

    // 2. Every expression, in table order; a child is always an earlier expression.
    let expressions = evaluate_expressions(&head.expressions, &symbols);
    let declared = |value: usize| -> Result<Vec<u64>, ReferenceRefusal> {
        let refuse = ReferenceRefusal::Dimension { value };
        let entry = head.values.get(value).ok_or(refuse)?;
        entry
            .dimensions
            .iter()
            .map(|dimension| match *dimension {
                OnnxGraphDimension::Static(extent) if extent >= 1 => Ok(extent),
                OnnxGraphDimension::Expression(index) => expressions
                    .get(index as usize)
                    .copied()
                    .flatten()
                    .ok_or(refuse),
                _ => Err(refuse),
            })
            .collect()
    };

    let mut dims: Vec<Option<Vec<u64>>> = vec![None; head.values.len()];
    let mut data: Vec<Option<Data>> = vec![None; head.values.len()];
    let dtype_of = |value: usize| head.values.get(value).map(|entry| entry.dtype);

    // 3. Inputs: the declared dims at the bound symbols, the byte length, the value cap.
    for (port, tensor) in inputs.iter().enumerate() {
        let refuse = ReferenceRefusal::Input { port };
        if dtype_of(port) != Some(tensor.dtype) || declared(port)? != tensor.dims {
            return Err(refuse);
        }
        let count =
            element_count(&tensor.dims).map_err(|_| ReferenceRefusal::ValueCap { value: port })?;
        let width = dtype_width(tensor.dtype).ok_or(refuse)?;
        if tensor.bytes.len() as u64 != count as u64 * width {
            return Err(refuse);
        }
        set(
            &mut data,
            port,
            Data::decode(tensor.dtype, &tensor.bytes).ok_or(refuse)?,
        );
        set(&mut dims, port, tensor.dims.clone());
    }

    // 4. Weights: static dims, a realized dtype, the exact byte length.
    if weights.len() != weight_count {
        return Err(ReferenceRefusal::Weight {
            weight: weights.len().min(weight_count),
        });
    }
    for (weight, bytes) in weights.iter().enumerate() {
        let value = input_count + weight;
        let refuse = ReferenceRefusal::Weight { weight };
        let weight_dims = declared(value).map_err(|_| refuse)?;
        let dtype = dtype_of(value).ok_or(refuse)?;
        let width = dtype_width(dtype).ok_or(refuse)?;
        let count =
            element_count(&weight_dims).map_err(|_| ReferenceRefusal::ValueCap { value })?;
        if bytes.len() as u64 != count as u64 * width {
            return Err(refuse);
        }
        set(&mut data, value, Data::decode(dtype, bytes).ok_or(refuse)?);
        set(&mut dims, value, weight_dims);
    }

    // 5. The shape pass: every node's operation, record, operands, result shape and work.
    let mut work: u64 = 0;
    let mut steps = Vec::with_capacity(head.nodes.len());
    for index in 0..head.nodes.len() {
        let step = plan_node(head, index, &dims, &declared)?;
        let result_dims = shape_of(&step, &dims).map_err(|refusal| match refusal {
            OperatorRefusal::ValueCap => ReferenceRefusal::ValueCap { value: step.result },
            refusal => ReferenceRefusal::Operator {
                node: index,
                refusal,
            },
        })?;
        if declared(step.result)? != result_dims {
            return Err(ReferenceRefusal::ResultShape { node: index });
        }
        let node_work = work_of(&step, &dims, &result_dims).ok_or(ReferenceRefusal::WorkCap)?;
        work = work
            .checked_add(node_work)
            .filter(|work| *work <= REFERENCE_WORK_CAP)
            .ok_or(ReferenceRefusal::WorkCap)?;
        set(&mut dims, step.result, result_dims);
        steps.push(step);
    }

    // 6. Outputs: each port's value exists and agrees with its row; copies count as work (P1).
    let mut named: Vec<usize> = Vec::with_capacity(head.outputs.len());
    for (port, (row, value)) in head.outputs.iter().enumerate() {
        let value = *value as usize;
        let refuse = ReferenceRefusal::Output { port };
        let value_dims = dims.get(value).and_then(Option::as_ref).ok_or(refuse)?;
        if dtype_of(value) != Some(row.dtype) || value_dims.len() != row.rank as usize {
            return Err(refuse);
        }
        let in_bounds = value_dims
            .iter()
            .zip(row.min.iter().zip(&row.max))
            .all(|(extent, (min, max))| min <= extent && extent <= max);
        if !in_bounds {
            return Err(refuse);
        }
        if value < first_node_value || named.contains(&value) {
            let count = element_count(value_dims).map_err(|_| refuse)? as u64;
            work = work
                .checked_add(count)
                .filter(|work| *work <= REFERENCE_WORK_CAP)
                .ok_or(ReferenceRefusal::WorkCap)?;
        }
        named.push(value);
    }

    // 7. Execution, in head order; every shape and count above has passed.
    for (index, step) in steps.iter().enumerate() {
        let result = execute(step, &data, &dims).map_err(|refusal| ReferenceRefusal::Operator {
            node: index,
            refusal,
        })?;
        set(&mut data, step.result, result);
    }

    head.outputs
        .iter()
        .enumerate()
        .map(|(port, (row, value))| {
            let value = *value as usize;
            let refuse = ReferenceRefusal::Output { port };
            let tensor_dims = dims.get(value).and_then(Option::as_ref).ok_or(refuse)?;
            let tensor_data = data.get(value).and_then(Option::as_ref).ok_or(refuse)?;
            Ok(ReferenceTensor {
                dtype: row.dtype,
                dims: tensor_dims.clone(),
                bytes: tensor_data.encode(),
            })
        })
        .collect()
}

fn set<T>(slots: &mut [Option<T>], index: usize, value: T) {
    if let Some(slot) = slots.get_mut(index) {
        *slot = Some(value);
    }
}

/// Each expression's value at the bound symbols, or `None` where it cannot be evaluated: an
/// unbound symbol, a child that is not earlier, a result outside `[1, u64::MAX]`.
fn evaluate_expressions(
    expressions: &[OnnxGraphExpression],
    symbols: &[(u32, u64)],
) -> Vec<Option<u64>> {
    let mut values: Vec<Option<u64>> = Vec::with_capacity(expressions.len());
    for (index, expression) in expressions.iter().enumerate() {
        let operand = |operand: OnnxGraphOperand, values: &[Option<u64>]| match operand {
            OnnxGraphOperand::Constant(value) => Some(i128::from(value)),
            OnnxGraphOperand::Expression(child) => {
                let child = child as usize;
                if child >= index {
                    return None;
                }
                values.get(child).copied().flatten().map(i128::from)
            }
        };
        let value = match *expression {
            OnnxGraphExpression::Symbol(symbol) => symbols
                .iter()
                .find(|(bound, _)| *bound == symbol)
                .map(|(_, value)| i128::from(*value)),
            OnnxGraphExpression::FloorDiv(a, divisor) => operand(a, &values)
                .zip((divisor >= 1).then_some(i128::from(divisor)))
                .map(|(a, divisor)| a.div_euclid(divisor)),
            OnnxGraphExpression::CeilDiv(a, divisor) => operand(a, &values)
                .zip((divisor >= 1).then_some(i128::from(divisor)))
                .map(|(a, divisor)| -((-a).div_euclid(divisor))),
            OnnxGraphExpression::Add(a, b) => {
                binary(operand(a, &values), operand(b, &values), i128::checked_add)
            }
            OnnxGraphExpression::Sub(a, b) => {
                binary(operand(a, &values), operand(b, &values), i128::checked_sub)
            }
            OnnxGraphExpression::Mul(a, b) => {
                binary(operand(a, &values), operand(b, &values), i128::checked_mul)
            }
            OnnxGraphExpression::Max(a, b) => {
                binary(operand(a, &values), operand(b, &values), |a, b| {
                    Some(a.max(b))
                })
            }
            OnnxGraphExpression::Min(a, b) => {
                binary(operand(a, &values), operand(b, &values), |a, b| {
                    Some(a.min(b))
                })
            }
        };
        values.push(
            value
                .and_then(|value| u64::try_from(value).ok())
                .filter(|value| *value >= 1),
        );
    }
    values
}

fn binary(
    a: Option<i128>,
    b: Option<i128>,
    op: impl Fn(i128, i128) -> Option<i128>,
) -> Option<i128> {
    op(a?, b?)
}

/// The node's operation, record and operands checked against the executable entries (O1, R1–R3,
/// N1–N3).
fn plan_node(
    head: &OnnxGraphHead,
    index: usize,
    dims: &[Option<Vec<u64>>],
    declared: &impl Fn(usize) -> Result<Vec<u64>, ReferenceRefusal>,
) -> Result<Step, ReferenceRefusal> {
    let node = head
        .nodes
        .get(index)
        .ok_or(ReferenceRefusal::Unsupported { node: index })?;
    let unsupported = ReferenceRefusal::Unsupported { node: index };
    let operands_bad = ReferenceRefusal::Operands { node: index };
    let operation = head
        .operations
        .get(node.operation as usize)
        .ok_or(unsupported)?;
    let entry = ENTRIES
        .iter()
        .find(|entry| entry.name == operation.name && entry.version == operation.version)
        .filter(|_| operation.namespace == "onnx")
        .ok_or(unsupported)?;
    let ((low, high), dtypes) = (entry.operands, entry.dtypes);
    let record = head
        .records
        .get(node.record as usize)
        .filter(|record| record.operation == node.operation)
        .ok_or(ReferenceRefusal::Record { node: index })?;
    let kernel = kernel_of(&operation.name, &record.fields)
        .ok_or(ReferenceRefusal::Record { node: index })?;

    if node.operands.len() < low
        || node.operands.len() > high
        || node.operands.contains(&ONNX_GRAPH_ABSENT)
    {
        return Err(operands_bad);
    }
    let &[result] = node.results.as_slice() else {
        return Err(operands_bad);
    };
    let result = result as usize;
    let first_node_value = head.input_count as usize + head.weight_count as usize;
    if result < first_node_value
        || result >= dims.len()
        || dims.get(result).is_some_and(Option::is_some)
    {
        return Err(operands_bad);
    }
    let operands: Vec<usize> = node.operands.iter().map(|o| *o as usize).collect();
    if operands
        .iter()
        .any(|o| dims.get(*o).is_none_or(Option::is_none))
    {
        return Err(operands_bad);
    }
    let dtype = head.values.get(result).map(|value| value.dtype);
    if operands
        .iter()
        .any(|o| head.values.get(*o).map(|value| value.dtype) != dtype)
    {
        return Err(operands_bad);
    }
    if !dtype.is_some_and(|dtype| dtypes.contains(&dtype)) {
        return Err(unsupported);
    }
    // The result's declared dims must be evaluable before the shape pass compares them.
    declared(result)?;
    Ok(Step {
        kernel,
        operands,
        result,
    })
}

fn operand_dims<'a>(
    step: &Step,
    dims: &'a [Option<Vec<u64>>],
    position: usize,
) -> Result<&'a [u64], OperatorRefusal> {
    step.operands
        .get(position)
        .and_then(|value| dims.get(*value))
        .and_then(Option::as_deref)
        .ok_or(OperatorRefusal::OperandShape)
}

/// The node's result dims, derived from its operands and its record alone (N4).
fn shape_of(step: &Step, dims: &[Option<Vec<u64>>]) -> Result<Vec<u64>, OperatorRefusal> {
    let x = operand_dims(step, dims, 0)?;
    let out = match &step.kernel {
        Kernel::Conv(params) => {
            let bias = if step.operands.len() == 3 {
                Some(operand_dims(step, dims, 2)?)
            } else {
                None
            };
            conv2d_dims(x, operand_dims(step, dims, 1)?, bias, params)?
        }
        Kernel::MaxPool(params) => maxpool2d_dims(x, params)?,
        Kernel::Resize { scales, roi } => {
            // `asymmetric` ignores a present `roi`, but its length must still fit the rank (h44).
            if *roi != 0 && Some(*roi) != x.len().checked_mul(2) {
                return Err(OperatorRefusal::OperandShape);
            }
            resize_nearest_dims(x, scales)?
        }
        Kernel::Add => broadcast_dims(x, operand_dims(step, dims, 1)?)?,
        Kernel::Relu | Kernel::Sigmoid | Kernel::Identity => x.to_vec(),
        Kernel::Transpose(perm) => {
            let axes = permutation(perm)?;
            if axes.len() != x.len() {
                return Err(OperatorRefusal::OperandShape);
            }
            axes.iter()
                .map(|axis| x.get(*axis).copied().ok_or(OperatorRefusal::OperandShape))
                .collect::<Result<_, _>>()?
        }
        Kernel::Reshape(shape) => reshape_dims(x, shape)?,
    };
    result_count(&out)?;
    Ok(out)
}

/// The node's work units (charge table 3.3): Conv `out · (C/g · kh · kw + 1)`, MaxPool
/// `out · kh · kw`, every other entry `out`.
fn work_of(step: &Step, dims: &[Option<Vec<u64>>], out_dims: &[u64]) -> Option<u64> {
    let out = out_dims
        .iter()
        .try_fold(1_u64, |product, extent| product.checked_mul(*extent))?;
    match &step.kernel {
        Kernel::Conv(_) => {
            let w = operand_dims(step, dims, 1).ok()?;
            let per = w
                .get(1..)?
                .iter()
                .try_fold(1_u64, |product, extent| product.checked_mul(*extent))?
                .checked_add(1)?;
            out.checked_mul(per)
        }
        Kernel::MaxPool(params) => {
            let [kh, kw] = params.kernel.map(|k| u64::try_from(k).ok());
            out.checked_mul(kh?)?.checked_mul(kw?)
        }
        _ => Some(out),
    }
}

/// Runs one node over its operands' data.
fn execute(
    step: &Step,
    data: &[Option<Data>],
    dims: &[Option<Vec<u64>>],
) -> Result<Data, OperatorRefusal> {
    let operand = |position: usize| -> Result<(&Data, &[u64]), OperatorRefusal> {
        let value = *step
            .operands
            .get(position)
            .ok_or(OperatorRefusal::OperandShape)?;
        let values = data
            .get(value)
            .and_then(Option::as_ref)
            .ok_or(OperatorRefusal::Length)?;
        Ok((values, operand_dims(step, dims, position)?))
    };
    let (x, x_dims) = operand(0)?;
    let mismatch = OperatorRefusal::Length;
    Ok(match (&step.kernel, x) {
        (Kernel::Conv(params), Data::F32(x)) => {
            let (Data::F32(w), w_dims) = operand(1)? else {
                return Err(mismatch);
            };
            let bias = match step.operands.len() {
                3 => match operand(2)? {
                    (Data::F32(bias), _) => Some(bias.as_slice()),
                    _ => return Err(mismatch),
                },
                _ => None,
            };
            Data::F32(conv2d_f32(x, x_dims, w, w_dims, bias, params)?.0)
        }
        (Kernel::MaxPool(params), Data::F32(x)) => Data::F32(maxpool2d_f32(x, x_dims, params)?.0),
        (Kernel::Relu, Data::F32(x)) => Data::F32(relu_f32(x)),
        (Kernel::Sigmoid, Data::F32(x)) => Data::F32(sigmoid_f32(x)),
        (Kernel::Add, x) => {
            let (y, y_dims) = operand(1)?;
            match (x, y) {
                (Data::F32(a), Data::F32(b)) => Data::F32(add(a, x_dims, b, y_dims)?.0),
                (Data::I32(a), Data::I32(b)) => Data::I32(add(a, x_dims, b, y_dims)?.0),
                (Data::I64(a), Data::I64(b)) => Data::I64(add(a, x_dims, b, y_dims)?.0),
                _ => return Err(mismatch),
            }
        }
        (Kernel::Resize { scales, .. }, x) => map_copy(
            x,
            &ResizeCopy {
                dims: x_dims,
                scales,
            },
        )?,
        (Kernel::Transpose(perm), x) => map_copy(x, &TransposeCopy { dims: x_dims, perm })?,
        (Kernel::Reshape(_) | Kernel::Identity, x) => x.clone(),
        _ => return Err(mismatch),
    })
}

/// Applies a dtype-generic element copy to whichever dtype `x` holds.
fn map_copy(x: &Data, copy: &impl CopyKernel) -> Result<Data, OperatorRefusal> {
    Ok(match x {
        Data::F32(values) => Data::F32(copy.run(values)?),
        Data::I64(values) => Data::I64(copy.run(values)?),
        Data::I32(values) => Data::I32(copy.run(values)?),
        Data::U8(values) => Data::U8(copy.run(values)?),
    })
}

/// A copy over any element type; closures cannot be generic, so the two copies implement this.
trait CopyKernel {
    fn run<T: Copy>(&self, values: &[T]) -> Result<Vec<T>, OperatorRefusal>;
}

struct ResizeCopy<'a> {
    dims: &'a [u64],
    scales: &'a [f32],
}

impl CopyKernel for ResizeCopy<'_> {
    fn run<T: Copy>(&self, values: &[T]) -> Result<Vec<T>, OperatorRefusal> {
        resize_nearest(values, self.dims, self.scales).map(|(out, _)| out)
    }
}

struct TransposeCopy<'a> {
    dims: &'a [u64],
    perm: &'a [i64],
}

impl CopyKernel for TransposeCopy<'_> {
    fn run<T: Copy>(&self, values: &[T]) -> Result<Vec<T>, OperatorRefusal> {
        transpose(values, self.dims, self.perm).map(|(out, _)| out)
    }
}
