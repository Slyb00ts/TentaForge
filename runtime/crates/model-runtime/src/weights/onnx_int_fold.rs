// =============================================================================
// File: weights/onnx_int_fold.rs
// Description: the constant evaluator of ADR-0045's static integer subgraphs amendment: integer
//              constants of up to 1,024 elements and rank four, folded on the host at load.
// Example: gather(&data, &picks), slice(&data, &starts, &ends, &axes, &steps), reshape(&data, &[-1, 2]).
// =============================================================================

//! Every function here is host integer arithmetic on an [`IntTensor`] and gives exactly what the ONNX
//! specification gives for the same operator on the same constants. A result that would break a bound
//! (1,024 elements, rank four) or an element type (an `int32` result outside its range, an `int64`
//! overflow, a division by zero) is a typed [`Fail`] naming the operand, never a wrapped value.

/// The `int32` code of ONNX's element types.
pub(super) const INT32: u32 = 6;
/// The `int64` code of ONNX's element types.
pub(super) const INT64: u32 = 7;

/// The most elements a folded constant keeps.
pub(super) const MAX_ELEMENTS: usize = 1024;
/// The most constant list nodes (a Cast to float of a folded constant) one graph keeps.
pub(super) const MAX_LIST_NODES: usize = 16;
/// The highest rank a folded constant keeps.
pub(super) const MAX_FOLD_RANK: usize = 4;

/// Why a fold did not give a constant, naming the operand or attribute at fault.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Fail {
    Element(&'static str),
    Rank(&'static str),
    Value(&'static str),
    Attribute(&'static str),
}

/// An integer constant: its elements in row-major order, its extents and its element type.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct IntTensor {
    pub ints: Vec<i64>,
    pub dims: Vec<u64>,
    pub dtype: u32,
}

/// The number of elements `dims` hold.
fn product(dims: &[u64]) -> Option<usize> {
    dims.iter()
        .try_fold(1_usize, |n, d| n.checked_mul(usize::try_from(*d).ok()?))
}

/// The row-major stride of every axis of `dims`, in elements.
fn strides(dims: &[u64]) -> Vec<usize> {
    let mut out = vec![1_usize; dims.len()];
    let mut run = 1_usize;
    for (stride, d) in out.iter_mut().zip(dims).rev() {
        *stride = run;
        run = run.saturating_mul(usize::try_from(*d).unwrap_or(usize::MAX));
    }
    out
}

/// The index `value` names along an axis of `len` elements: a negative one counts from the end.
fn wrap(value: i64, len: usize) -> Option<usize> {
    let len = i64::try_from(len).ok()?;
    let at = if value < 0 {
        value.checked_add(len)?
    } else {
        value
    };
    usize::try_from(at).ok().filter(|at| (*at as i64) < len)
}

/// Whether `value` fits the element type.
fn fits(dtype: u32, value: i64) -> bool {
    dtype != INT32 || i32::try_from(value).is_ok()
}

impl IntTensor {
    /// A constant of the given elements, extents and type, within the bounds.
    pub(super) fn new(ints: Vec<i64>, dims: Vec<u64>, dtype: u32) -> Result<Self, Fail> {
        if dims.len() > MAX_FOLD_RANK {
            return Err(Fail::Rank("data"));
        }
        if product(&dims) != Some(ints.len()) {
            return Err(Fail::Value("data"));
        }
        if ints.len() > MAX_ELEMENTS || ints.iter().any(|v| !fits(dtype, *v)) {
            return Err(Fail::Value("data"));
        }
        Ok(Self { ints, dims, dtype })
    }
}

/// `Gather` along axis 0: the rows of `data` the `picks` name, in the shape `picks.dims ++ data.dims[1..]`.
pub(super) fn gather(data: &IntTensor, picks: &IntTensor) -> Result<IntTensor, Fail> {
    let Some((rows, rest)) = data.dims.split_first() else {
        return Err(Fail::Rank("data"));
    };
    let rows = usize::try_from(*rows).map_err(|_| Fail::Value("data"))?;
    let inner = product(rest).ok_or(Fail::Value("data"))?;
    let mut ints = Vec::new();
    for pick in &picks.ints {
        let at = wrap(*pick, rows).ok_or(Fail::Value("indices"))?;
        let from = at * inner;
        ints.extend_from_slice(
            data.ints
                .get(from..from + inner)
                .ok_or(Fail::Value("data"))?,
        );
        if ints.len() > MAX_ELEMENTS {
            return Err(Fail::Value("indices"));
        }
    }
    let mut dims = picks.dims.clone();
    dims.extend_from_slice(rest);
    IntTensor::new(ints, dims, data.dtype)
}

/// `Concat` of equal-rank constants along `axis`.
pub(super) fn concat(parts: &[&IntTensor], axis: i64) -> Result<IntTensor, Fail> {
    let first = parts.first().ok_or(Fail::Value("inputs"))?;
    let rank = first.dims.len();
    let axis = wrap(axis, rank).ok_or(Fail::Attribute("axis"))?;
    for part in parts {
        if part.dtype != first.dtype {
            return Err(Fail::Element("inputs"));
        }
        if part.dims.len() != rank {
            return Err(Fail::Rank("inputs"));
        }
        let same = part
            .dims
            .iter()
            .zip(&first.dims)
            .enumerate()
            .all(|(k, (a, b))| k == axis || a == b);
        if !same {
            return Err(Fail::Value("inputs"));
        }
    }
    let outer = product(first.dims.get(..axis).unwrap_or(&[])).ok_or(Fail::Value("inputs"))?;
    let inner = product(first.dims.get(axis + 1..).unwrap_or(&[])).ok_or(Fail::Value("inputs"))?;
    let mut ints = Vec::new();
    for o in 0..outer {
        for part in parts {
            let extent = usize::try_from(part.dims.get(axis).copied().unwrap_or(0))
                .map_err(|_| Fail::Value("inputs"))?;
            let chunk = extent * inner;
            ints.extend_from_slice(
                part.ints
                    .get(o * chunk..(o + 1) * chunk)
                    .ok_or(Fail::Value("inputs"))?,
            );
            if ints.len() > MAX_ELEMENTS {
                return Err(Fail::Value("inputs"));
            }
        }
    }
    let mut dims = first.dims.clone();
    let total: u64 = parts
        .iter()
        .map(|p| p.dims.get(axis).copied().unwrap_or(0))
        .sum();
    if let Some(d) = dims.get_mut(axis) {
        *d = total;
    }
    IntTensor::new(ints, dims, first.dtype)
}

/// The indices a `Slice` of one axis of `len` elements keeps, as the specification computes them: a negative start or end counts
/// from the end, then both are clamped (to `0..=len` going up, to `-1..=len-1` going down).
fn slice_axis(len: usize, start: i64, end: i64, step: i64) -> Result<Vec<usize>, Fail> {
    if step == 0 {
        return Err(Fail::Value("steps"));
    }
    let len = i64::try_from(len).map_err(|_| Fail::Value("data"))?;
    let norm = |v: i64, low: i64, high: i64| {
        let v = if v < 0 { v.saturating_add(len) } else { v };
        v.clamp(low, high)
    };
    let mut out = Vec::new();
    if step > 0 {
        let (mut at, stop) = (norm(start, 0, len), norm(end, 0, len));
        while at < stop {
            out.push(usize::try_from(at).map_err(|_| Fail::Value("data"))?);
            at = at.saturating_add(step);
        }
    } else {
        let (mut at, stop) = (norm(start, -1, len - 1), norm(end, -1, len - 1));
        while at > stop {
            out.push(usize::try_from(at).map_err(|_| Fail::Value("data"))?);
            at = at.saturating_add(step);
        }
    }
    Ok(out)
}

/// `Slice` with any number of axes, starts, ends and (positive or negative) steps.
pub(super) fn slice(
    data: &IntTensor,
    starts: &[i64],
    ends: &[i64],
    axes: &[i64],
    steps: &[i64],
) -> Result<IntTensor, Fail> {
    let rank = data.dims.len();
    if starts.is_empty() || starts.len() != ends.len() || starts.len() != axes.len() {
        return Err(Fail::Rank("starts"));
    }
    if steps.len() != starts.len() {
        return Err(Fail::Rank("steps"));
    }
    let mut kept: Vec<Vec<usize>> = Vec::with_capacity(rank);
    for d in &data.dims {
        kept.push((0..usize::try_from(*d).map_err(|_| Fail::Value("data"))?).collect());
    }
    let mut seen = vec![false; rank];
    for (((start, end), axis), step) in starts.iter().zip(ends).zip(axes).zip(steps) {
        let at = wrap(*axis, rank).ok_or(Fail::Value("axes"))?;
        if std::mem::replace(seen.get_mut(at).ok_or(Fail::Value("axes"))?, true) {
            return Err(Fail::Value("axes"));
        }
        let len = usize::try_from(data.dims.get(at).copied().unwrap_or(0))
            .map_err(|_| Fail::Value("data"))?;
        if let Some(slot) = kept.get_mut(at) {
            *slot = slice_axis(len, *start, *end, *step)?;
        }
    }
    let dims: Vec<u64> = kept.iter().map(|k| k.len() as u64).collect();
    let total = product(&dims).ok_or(Fail::Value("data"))?;
    if total > MAX_ELEMENTS {
        return Err(Fail::Value("data"));
    }
    let stride = strides(&data.dims);
    let mut ints = Vec::with_capacity(total);
    let mut counter = vec![0_usize; rank];
    for _ in 0..total {
        let mut offset = 0_usize;
        for (picks, (c, s)) in kept.iter().zip(counter.iter().zip(&stride)) {
            offset += picks.get(*c).copied().ok_or(Fail::Value("data"))? * s;
        }
        ints.push(*data.ints.get(offset).ok_or(Fail::Value("data"))?);
        // advance the multi-index, last axis fastest
        for (c, picks) in counter.iter_mut().zip(&kept).rev() {
            *c += 1;
            if *c < picks.len() {
                break;
            }
            *c = 0;
        }
    }
    IntTensor::new(ints, dims, data.dtype)
}

/// `Reshape` (`allowzero` 0): `0` copies the extent at the same position of the input, `-1` is inferred.
pub(super) fn reshape(data: &IntTensor, shape: &[i64]) -> Result<IntTensor, Fail> {
    if shape.is_empty() || shape.len() > MAX_FOLD_RANK {
        return Err(Fail::Rank("shape"));
    }
    let total = data.ints.len();
    let mut dims: Vec<Option<u64>> = Vec::with_capacity(shape.len());
    let mut inferred = None;
    for (k, extent) in shape.iter().enumerate() {
        match *extent {
            0 => dims.push(Some(*data.dims.get(k).ok_or(Fail::Value("shape"))?)),
            -1 => {
                if inferred.replace(k).is_some() {
                    return Err(Fail::Value("shape"));
                }
                dims.push(None);
            }
            e if e > 0 => dims.push(Some(e as u64)),
            _ => return Err(Fail::Value("shape")),
        }
    }
    let known = dims
        .iter()
        .flatten()
        .try_fold(1_usize, |n, d| n.checked_mul(usize::try_from(*d).ok()?))
        .ok_or(Fail::Value("shape"))?;
    if let Some(at) = inferred {
        if known == 0 || !total.is_multiple_of(known) {
            return Err(Fail::Value("shape"));
        }
        if let Some(slot) = dims.get_mut(at) {
            *slot = Some((total / known) as u64);
        }
    } else if known != total {
        return Err(Fail::Value("shape"));
    }
    let dims: Vec<u64> = dims.into_iter().flatten().collect();
    IntTensor::new(data.ints.clone(), dims, data.dtype)
}

/// `Transpose`: `perm` (a permutation of the axes) or, absent, the axes reversed.
pub(super) fn transpose(data: &IntTensor, perm: Option<&[i64]>) -> Result<IntTensor, Fail> {
    let rank = data.dims.len();
    let perm: Vec<usize> = match perm {
        Some(perm) => perm
            .iter()
            .map(|p| usize::try_from(*p).ok().filter(|p| *p < rank))
            .collect::<Option<_>>()
            .ok_or(Fail::Attribute("perm"))?,
        None => (0..rank).rev().collect(),
    };
    let mut seen = vec![false; rank];
    for p in &perm {
        if perm.len() != rank
            || std::mem::replace(seen.get_mut(*p).ok_or(Fail::Attribute("perm"))?, true)
        {
            return Err(Fail::Attribute("perm"));
        }
    }
    let dims: Vec<u64> = perm
        .iter()
        .filter_map(|p| data.dims.get(*p).copied())
        .collect();
    let stride = strides(&data.dims);
    let total = data.ints.len();
    let mut ints = Vec::with_capacity(total);
    let mut counter = vec![0_usize; rank];
    for _ in 0..total {
        let offset: usize = counter
            .iter()
            .zip(&perm)
            .map(|(c, p)| c * stride.get(*p).copied().unwrap_or(0))
            .sum();
        ints.push(*data.ints.get(offset).ok_or(Fail::Value("data"))?);
        for (c, d) in counter.iter_mut().zip(&dims).rev() {
            *c += 1;
            if (*c as u64) < *d {
                break;
            }
            *c = 0;
        }
    }
    IntTensor::new(ints, dims, data.dtype)
}

/// The four arithmetic operators of the evaluator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum IntArithmetic {
    Add,
    Sub,
    Mul,
    /// Truncating toward zero, as the specification states for integers.
    Div,
    /// `Pow`: the base to a non-negative integer exponent, overflow refused (the exponent may be the other integer type).
    Pow,
}

/// The broadcast extent of two shapes, numpy's rule: equal or one on every axis, aligned at the end.
pub(super) fn broadcast_dims(a: &[u64], b: &[u64]) -> Option<Vec<u64>> {
    let rank = a.len().max(b.len());
    let mut out = Vec::with_capacity(rank);
    for back in 0..rank {
        let at = |side: &[u64]| {
            side.len()
                .checked_sub(back + 1)
                .and_then(|k| side.get(k))
                .copied()
                .unwrap_or(1)
        };
        out.push(match (at(a), at(b)) {
            (x, y) if x == y => x,
            (1, y) => y,
            (x, 1) => x,
            _ => return None,
        });
    }
    out.reverse();
    Some(out)
}

/// The stride of every axis of the broadcast shape `out` into a constant of shape `dims` (zero where it repeats).
fn broadcast_strides(dims: &[u64], out: &[u64]) -> Vec<usize> {
    let own = strides(dims);
    (0..out.len())
        .map(|k| {
            let back = out.len() - k;
            match dims.len().checked_sub(back) {
                Some(j) if dims.get(j).copied().unwrap_or(1) != 1 => {
                    own.get(j).copied().unwrap_or(0)
                }
                _ => 0,
            }
        })
        .collect()
}

/// `Add`, `Sub`, `Mul` or `Div` with the numpy broadcast, in the operands' common integer type.
pub(super) fn arithmetic(
    op: IntArithmetic,
    a: &IntTensor,
    b: &IntTensor,
) -> Result<IntTensor, Fail> {
    let pow = op == IntArithmetic::Pow;
    if !matches!(a.dtype, INT32 | INT64)
        || !matches!(b.dtype, INT32 | INT64)
        || (!pow && a.dtype != b.dtype)
    {
        return Err(Fail::Element("A"));
    }
    let dims = broadcast_dims(&a.dims, &b.dims).ok_or(Fail::Value("B"))?;
    let total = product(&dims).ok_or(Fail::Value("B"))?;
    if dims.len() > MAX_FOLD_RANK || total > MAX_ELEMENTS {
        return Err(Fail::Value("B"));
    }
    let (sa, sb) = (
        broadcast_strides(&a.dims, &dims),
        broadcast_strides(&b.dims, &dims),
    );
    let mut ints = Vec::with_capacity(total);
    let mut counter = vec![0_usize; dims.len()];
    for _ in 0..total {
        let ia: usize = counter.iter().zip(&sa).map(|(c, s)| c * s).sum();
        let ib: usize = counter.iter().zip(&sb).map(|(c, s)| c * s).sum();
        let (x, y) = (
            *a.ints.get(ia).ok_or(Fail::Value("A"))?,
            *b.ints.get(ib).ok_or(Fail::Value("B"))?,
        );
        let value = match op {
            IntArithmetic::Add => x.checked_add(y),
            IntArithmetic::Sub => x.checked_sub(y),
            IntArithmetic::Mul => x.checked_mul(y),
            IntArithmetic::Div => x.checked_div(y),
            IntArithmetic::Pow => u32::try_from(y).ok().and_then(|e| x.checked_pow(e)),
        }
        .filter(|v| fits(a.dtype, *v))
        .ok_or(Fail::Value("B"))?;
        ints.push(value);
        for (c, d) in counter.iter_mut().zip(&dims).rev() {
            *c += 1;
            if (*c as u64) < *d {
                break;
            }
            *c = 0;
        }
    }
    IntTensor::new(ints, dims, a.dtype)
}

/// `Cast` between the two integer types: an `int64` outside `int32` is refused.
pub(super) fn cast_int(data: &IntTensor, to: u32) -> Result<IntTensor, Fail> {
    if !matches!(to, INT32 | INT64) {
        return Err(Fail::Attribute("to"));
    }
    IntTensor::new(data.ints.clone(), data.dims.clone(), to)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t(ints: &[i64], dims: &[u64]) -> IntTensor {
        IntTensor::new(ints.to_vec(), dims.to_vec(), INT64).unwrap()
    }

    // the cases an independent Python evaluation of the specification produced (evidence/TF-P02-080/supertonic-v7-20261101/int_fold_cases.py)
    include!("onnx_int_fold_cases.in");

    #[test]
    fn the_vocoder_padding_chain_gives_the_six_pads() {
        // the torch pad list [6, 0, 0, 0, 0, 0] (the last axis first) as ONNX Pad wants it: Concat of [6, 0] and four zeros -> Reshape [-1, 2]
        // -> Slice (axis 0, start -1, end -INT_MAX, step -1: the pairs reversed) -> Transpose -> Reshape [-1]
        let zeros = t(&[0, 0, 0, 0], &[4]);
        let joined = concat(&[&t(&[6, 0], &[2]), &zeros], 0).unwrap();
        assert_eq!(joined.ints, vec![6, 0, 0, 0, 0, 0]);
        let rows = reshape(&joined, &[-1, 2]).unwrap();
        assert_eq!(rows.dims, vec![3, 2]);
        let flipped = slice(&rows, &[-1], &[i64::MIN], &[0], &[-1]).unwrap();
        assert_eq!(flipped.ints, vec![0, 0, 0, 0, 6, 0]);
        let transposed = transpose(&flipped, None).unwrap();
        assert_eq!(transposed.dims, vec![2, 3]);
        assert_eq!(transposed.ints, vec![0, 0, 6, 0, 0, 0]);
        let flat = reshape(&transposed, &[-1]).unwrap();
        assert_eq!(flat.ints, vec![0, 0, 6, 0, 0, 0]);
    }

    #[test]
    fn slice_takes_a_rank_two_constant_along_an_axis() {
        let m = t(&[1, 2, 3, 4, 5, 6], &[2, 3]);
        assert_eq!(
            slice(&m, &[1], &[3], &[1], &[1]).unwrap(),
            t(&[2, 3, 5, 6], &[2, 2])
        );
        assert_eq!(
            slice(&m, &[0], &[3], &[1], &[2]).unwrap(),
            t(&[1, 3, 4, 6], &[2, 2])
        );
        assert_eq!(
            slice(&m, &[-1], &[-3], &[0], &[-1]).unwrap(),
            t(&[4, 5, 6, 1, 2, 3], &[2, 3])
        );
        assert_eq!(
            slice(&m, &[2], &[0], &[1], &[-1]).unwrap(),
            t(&[3, 2, 6, 5], &[2, 2])
        );
    }

    #[test]
    fn transpose_and_reshape_follow_the_specification() {
        let m = t(&[1, 2, 3, 4, 5, 6], &[2, 3]);
        assert_eq!(
            transpose(&m, None).unwrap(),
            t(&[1, 4, 2, 5, 3, 6], &[3, 2])
        );
        let cube = t(&(0..24).collect::<Vec<_>>(), &[2, 3, 4]);
        let moved = transpose(&cube, Some(&[1, 2, 0])).unwrap();
        assert_eq!(moved.dims, vec![3, 4, 2]);
        assert_eq!(moved.ints.get(1), Some(&12));
        assert_eq!(reshape(&cube, &[0, -1]).unwrap().dims, vec![2, 12]);
        assert!(reshape(&cube, &[5, -1]).is_err());
        assert!(reshape(&cube, &[-1, -1]).is_err());
    }

    #[test]
    fn concat_and_gather_work_on_rows() {
        let a = t(&[1, 2, 3, 4], &[2, 2]);
        let b = t(&[5, 6], &[1, 2]);
        assert_eq!(
            concat(&[&a, &b], 0).unwrap(),
            t(&[1, 2, 3, 4, 5, 6], &[3, 2])
        );
        assert_eq!(
            concat(&[&a, &t(&[7, 8], &[2, 1])], 1).unwrap(),
            t(&[1, 2, 7, 3, 4, 8], &[2, 3])
        );
        assert_eq!(
            gather(&a, &t(&[1, -2], &[2])).unwrap(),
            t(&[3, 4, 1, 2], &[2, 2])
        );
        assert!(gather(&a, &t(&[2], &[1])).is_err());
    }

    #[test]
    fn arithmetic_broadcasts_truncates_and_refuses_overflow() {
        let a = t(&[7, -7], &[2, 1]);
        let b = t(&[2, 3], &[1, 2]);
        assert_eq!(
            arithmetic(IntArithmetic::Div, &a, &b).unwrap(),
            t(&[3, 2, -3, -2], &[2, 2])
        );
        assert_eq!(
            arithmetic(IntArithmetic::Add, &a, &b).unwrap(),
            t(&[9, 10, -5, -4], &[2, 2])
        );
        assert!(arithmetic(IntArithmetic::Div, &a, &t(&[0], &[1])).is_err());
        assert!(arithmetic(IntArithmetic::Mul, &t(&[i64::MAX], &[1]), &t(&[2], &[1])).is_err());
        let small = IntTensor::new(vec![i64::from(i32::MAX)], vec![1], INT32).unwrap();
        let one = IntTensor::new(vec![1], vec![1], INT32).unwrap();
        assert!(arithmetic(IntArithmetic::Add, &small, &one).is_err());
    }

    #[test]
    fn casts_between_integers_check_the_range() {
        let big = t(&[i64::from(i32::MAX) + 1], &[1]);
        assert!(cast_int(&big, INT32).is_err());
        assert_eq!(cast_int(&t(&[5], &[1]), INT32).unwrap().dtype, INT32);
    }

    #[test]
    fn the_bounds_are_enforced() {
        let wide = t(&vec![0; MAX_ELEMENTS], &[MAX_ELEMENTS as u64]);
        assert!(concat(&[&wide, &t(&[1], &[1])], 0).is_err());
        assert!(IntTensor::new(vec![0; 2], vec![1, 1, 1, 1, 2], INT64).is_err());
    }
}
