// =============================================================================
// File: layout.rs
// Description: Strided multi-array addressing and element encoding, checked before any byte is touched.
// Example: layout::scatter(&encoded, &[2, 3], &[4, 1], CoreMlArrayType::Float16, bytes)?
// =============================================================================
//! A Core ML multi-array is not necessarily contiguous: its `strides` (in elements) may pad rows,
//! which the Neural Engine does for its outputs (rows padded to 32 elements on the M4, measured in
//! `TF-P02-075`). Every element is therefore addressed
//! through the strides Core ML reports, and the whole addressed range is checked against the
//! buffer size the byte handler is given before one element is read or written.

use crate::error::CoreMlError;
use crate::program::{CoreMlArrayType, f16_bits_to_f32, f32_to_f16_bits};

/// `strides` as `usize`, after checking that every element of `shape` addressed through them (in
/// elements) lies inside `buffer_bytes`. Refuses a rank mismatch, a negative stride and overflow.
fn checked_strides(
    shape: &[usize],
    strides: &[isize],
    element: CoreMlArrayType,
    buffer_bytes: usize,
) -> Result<Vec<usize>, CoreMlError> {
    if shape.len() != strides.len() {
        return Err(CoreMlError::ArrayLayout {
            reason: format!("{} dimensions but {} strides", shape.len(), strides.len()),
        });
    }
    let strides = strides
        .iter()
        .map(|&stride| {
            usize::try_from(stride).map_err(|_| CoreMlError::ArrayLayout {
                reason: format!("negative stride {stride}"),
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let overflow = || CoreMlError::ArrayLayout {
        reason: format!("shape {shape:?} with strides {strides:?} overflows"),
    };
    let count = shape
        .iter()
        .try_fold(1usize, |product, &size| product.checked_mul(size))
        .ok_or_else(overflow)?;
    if count == 0 {
        return Ok(strides);
    }
    let last = shape
        .iter()
        .zip(&strides)
        .try_fold(0usize, |sum, (&size, &stride)| {
            (size - 1)
                .checked_mul(stride)
                .and_then(|term| sum.checked_add(term))
        })
        .ok_or_else(overflow)?;
    let end = last
        .checked_add(1)
        .and_then(|elements| elements.checked_mul(element.bytes()))
        .ok_or_else(overflow)?;
    if end > buffer_bytes {
        return Err(CoreMlError::ArrayLayout {
            reason: format!(
                "shape {shape:?} with strides {strides:?} reaches byte {end} of {buffer_bytes}"
            ),
        });
    }
    Ok(strides)
}

/// Whether `strides` lay `shape` out row-major with no padding, so element `i` is at `i` elements.
pub(crate) fn is_row_major(shape: &[usize], strides: &[usize]) -> bool {
    let mut expected = 1usize;
    for (&size, &stride) in shape.iter().zip(strides).rev() {
        if size > 1 && stride != expected {
            return false;
        }
        expected = expected.saturating_mul(size);
    }
    shape.len() == strides.len()
}

/// Calls `visit(index, byte offset)` for every element of `shape` in row-major logical order,
/// addressed through `strides` (in elements, already checked).
fn for_each_offset(
    shape: &[usize],
    strides: &[usize],
    width: usize,
    mut visit: impl FnMut(usize, usize),
) {
    let count: usize = shape.iter().product();
    if is_row_major(shape, strides) {
        (0..count).for_each(|index| visit(index, index * width));
        return;
    }
    let mut position = vec![0usize; shape.len()];
    let mut offset = 0usize;
    for index in 0..count {
        visit(index, offset * width);
        for axis in (0..shape.len()).rev() {
            // A dimension of one element may carry any stride, so the step can pass `usize::MAX`
            // before it is taken back; wrapping arithmetic restores the offset exactly.
            position[axis] += 1;
            offset = offset.wrapping_add(strides[axis]);
            if position[axis] < shape[axis] {
                break;
            }
            offset = offset.wrapping_sub(strides[axis].wrapping_mul(shape[axis]));
            position[axis] = 0;
        }
    }
}

/// The byte offset of every element of `shape`, in row-major logical order, addressed through
/// `strides` (in elements), after the checks of [`checked_strides`].
#[cfg(test)]
pub(crate) fn byte_offsets(
    shape: &[usize],
    strides: &[isize],
    element: CoreMlArrayType,
    buffer_bytes: usize,
) -> Result<Vec<usize>, CoreMlError> {
    let strides = checked_strides(shape, strides, element, buffer_bytes)?;
    let mut offsets = Vec::new();
    for_each_offset(shape, &strides, element.bytes(), |_, offset| {
        offsets.push(offset)
    });
    Ok(offsets)
}

/// Whether no two elements of `shape` share storage under `strides`: sorted by stride, every
/// dimension of more than one element must step past the whole extent of the ones before it. This
/// is sufficient, not necessary: some legal interleaved layouts (shape `[2, 3]`, strides `[5, 2]`)
/// are refused too, which fails closed.
fn distinct(shape: &[usize], strides: &[usize]) -> bool {
    let mut dimensions: Vec<(usize, usize)> = strides
        .iter()
        .zip(shape)
        .filter(|(_, size)| **size > 1)
        .map(|(&stride, &size)| (stride, size))
        .collect();
    dimensions.sort_unstable();
    let mut extent = 1usize;
    for (stride, size) in dimensions {
        if stride < extent {
            return false;
        }
        extent = stride.saturating_mul(size);
    }
    true
}

/// Writes `encoded` (row-major elements) into `buffer` laid out by `strides`. Refuses what
/// [`checked_strides`] refuses, and strides under which two elements would share storage.
pub(crate) fn scatter(
    encoded: &[u8],
    shape: &[usize],
    strides: &[isize],
    element: CoreMlArrayType,
    buffer: &mut [u8],
) -> Result<(), CoreMlError> {
    let checked = checked_strides(shape, strides, element, buffer.len())?;
    if !distinct(shape, &checked) {
        return Err(CoreMlError::ArrayLayout {
            reason: format!("strides {checked:?} make elements of {shape:?} share storage"),
        });
    }
    let width = element.bytes();
    if is_row_major(shape, &checked) {
        buffer[..encoded.len()].copy_from_slice(encoded);
        return Ok(());
    }
    for_each_offset(shape, &checked, width, |index, offset| {
        buffer[offset..offset + width]
            .copy_from_slice(&encoded[index * width..(index + 1) * width]);
    });
    Ok(())
}

/// Reads the elements of `buffer` laid out by `strides` in row-major logical order, widened to
/// `f32`; refuses what [`checked_strides`] refuses.
pub(crate) fn gather(
    buffer: &[u8],
    shape: &[usize],
    strides: &[isize],
    element: CoreMlArrayType,
) -> Result<Vec<f32>, CoreMlError> {
    let checked = checked_strides(shape, strides, element, buffer.len())?;
    let mut values = Vec::with_capacity(shape.iter().product());
    for_each_offset(shape, &checked, element.bytes(), |_, offset| {
        values.push(decode_element(buffer, offset, element));
    });
    Ok(values)
}

/// `values` as little-endian elements of `element`. Refuses a value that is not finite, or for
/// fp16 rounds beyond ±65504.
pub(crate) fn encode_elements(
    values: &[f32],
    element: CoreMlArrayType,
) -> Result<Vec<u8>, CoreMlError> {
    let mut bytes = Vec::with_capacity(values.len() * element.bytes());
    for (index, &value) in values.iter().enumerate() {
        let refused = || CoreMlError::ValueOutOfRange {
            index,
            value: value.to_string(),
        };
        if !value.is_finite() {
            return Err(refused());
        }
        match element {
            CoreMlArrayType::Float16 => {
                bytes.extend_from_slice(&f32_to_f16_bits(value).ok_or_else(refused)?.to_le_bytes());
            }
            CoreMlArrayType::Float32 => bytes.extend_from_slice(&value.to_le_bytes()),
        }
    }
    Ok(bytes)
}

/// The element of `element` type at `bytes[offset..]`, widened to `f32` exactly.
pub(crate) fn decode_element(bytes: &[u8], offset: usize, element: CoreMlArrayType) -> f32 {
    match element {
        CoreMlArrayType::Float16 => {
            f16_bits_to_f32(u16::from_le_bytes([bytes[offset], bytes[offset + 1]]))
        }
        CoreMlArrayType::Float32 => f32::from_le_bytes([
            bytes[offset],
            bytes[offset + 1],
            bytes[offset + 2],
            bytes[offset + 3],
        ]),
    }
}
