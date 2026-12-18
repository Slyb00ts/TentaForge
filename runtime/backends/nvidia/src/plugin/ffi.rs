// =============================================================================
// File: ffi.rs
// Description: The callee half of the C boundary: reading an in-parameter, writing an
//              out-parameter and lending an out-slice. The plugin's only `unsafe`, each one justified.
// Example: ffi::write_out(out, handle)
// =============================================================================

//! The contract these functions rest on is the ABI's: every `*const T` a plugin receives points to
//! one initialised `T` valid for the duration of the call, and every `*mut T` points to space for
//! one `T` the plugin may write, valid for the duration of the call. Both are checked for null and
//! for alignment before anything is dereferenced, because a caller is the least trusted thing in
//! the process and a contract is not a check. The other unsafe boundary of this crate is
//! `driver::ffi`, the CUDA driver's.

#![allow(unsafe_code)]

/// Reads one value a caller passed in by pointer, or `None` for a pointer that cannot be read.
/// The value is copied out, so nothing borrowed from the caller survives the call.
pub(crate) fn read_in<T: Copy>(pointer: *const T) -> Option<T> {
    if pointer.is_null() || !(pointer as usize).is_multiple_of(std::mem::align_of::<T>()) {
        return None;
    }
    // SAFETY: non-null and aligned for `T`, both checked immediately above. The ABI's contract for
    // every `*const T` is that it points to one initialised `T` valid for the duration of the call,
    // and this function is reachable only from inside such a call. The read copies.
    Some(unsafe { *pointer })
}

/// **The prompt `prefill_speech` names** (ABI 87 group 51), read through the device crate's one reader and admitted against
/// the model's facts `info`: `None` for a pointer or a prompt it refuses. Everything is copied out, so nothing borrowed
/// from the caller survives the call.
pub(crate) fn read_speech_prefill(
    pointer: *const tenta_device::plugin::repr::SpeechPrefillRepr,
    info: &tenta_device::plugin::repr::SpeechPatchesInfoRepr,
) -> Option<tenta_device::plugin::repr::SpeechPrefill> {
    // SAFETY: reachable only from inside the `prefill_speech` call the pointer arrived in; the reader checks the pointer and
    // its three slices for null and alignment, admits the representation before it reads them, and copies all three.
    unsafe { tenta_device::plugin::ffi::read_speech_prefill(pointer, info) }.ok()
}

/// **The side rows `stage_side_rows` names** (ABI 78), read through the device crate's one reader: `None` for a pointer
/// or a payload it refuses. Everything is copied out, so nothing borrowed from the caller survives the call.
pub(crate) fn read_step_side_rows(
    pointer: *const tenta_device::plugin::repr::StepSideRowsRepr,
) -> Option<tenta_device::plugin::repr::StepSideRows> {
    // SAFETY: reachable only from inside the `stage_side_rows` call the pointer arrived in; the reader checks the pointer
    // and admits the representation before it reads either slice, and copies both.
    unsafe { tenta_device::plugin::ffi::read_step_side_rows(pointer) }.ok()
}

/// **The host region group 44's `register_region` names, admitted for registration** (ABI 54): `None` for a null
/// pointer or a range that is not whole 4 KiB pages at a page boundary.
pub(crate) fn region_range(
    region: tenta_device::plugin::repr::MutSliceRepr<u8>,
) -> Option<crate::driver::HostRange> {
    if region.ptr.is_null() {
        return None;
    }
    // SAFETY: the ABI's region rule: the host's region is its readable, writable memory, kept mapped and neither freed
    // nor remapped until `unregister_region` answered `OK` for its id, and no Rust reference of the host's reaches it
    // while it is registered; the registration this range makes is given back before that answer.
    unsafe { crate::driver::HostRange::new(region.ptr, region.len) }.ok()
}

/// Writes one value into an out-parameter; `false` for a pointer that cannot be written.
pub(crate) fn write_out<T>(pointer: *mut T, value: T) -> bool {
    if !can_write(pointer) {
        return false;
    }
    // SAFETY: non-null and aligned for `T`, checked by `can_write` immediately above. The ABI's
    // contract for every `*mut T` is that it points to space for one `T` the callee may write,
    // valid for the duration of the call. `write` neither reads nor drops what was there, which is
    // required because the caller may hand over an uninitialised slot.
    unsafe { pointer.write(value) };
    true
}

/// Whether an out-parameter can be written at all, asked at entry so a call that could not answer
/// never publishes an effect first.
pub(crate) fn can_write<T>(pointer: *mut T) -> bool {
    !pointer.is_null() && (pointer as usize).is_multiple_of(std::mem::align_of::<T>())
}

/// Borrows the caller's in-slice for the duration of one call, or `None` for a descriptor that cannot be read. An
/// empty slice is one of those.
pub(crate) fn with_in_slice<R>(
    slice: tenta_device::plugin::repr::SliceRepr<u8>,
    body: impl FnOnce(&[u8]) -> R,
) -> Option<R> {
    if slice.ptr.is_null() || slice.len == 0 || slice.len > isize::MAX as usize {
        return None;
    }
    (slice.ptr as usize).checked_add(slice.len)?;
    // SAFETY: non-null, of a length that fits `isize` and does not wrap the address space, all checked
    // immediately above; `u8` has no alignment requirement. The ABI's contract for a `SliceRepr<u8>` is that it
    // points to `len` readable bytes valid for the duration of the call, and this function is reachable only from
    // inside such a call. The reference is confined to `body` and does not escape it.
    let values = unsafe { std::slice::from_raw_parts(slice.ptr, slice.len) };
    Some(body(values))
}

/// Lends the caller's out-slice to `body` for the duration of one call, or `None` for a descriptor
/// that cannot be written. An empty slice is one of those: a zero-length copy is a caller that
/// meant something else.
pub(crate) fn with_out_slice<R>(
    slice: tenta_device::plugin::repr::MutSliceRepr<u8>,
    body: impl FnOnce(&mut [u8]) -> R,
) -> Option<R> {
    if slice.ptr.is_null() || slice.len == 0 || slice.len > isize::MAX as usize {
        return None;
    }
    (slice.ptr as usize).checked_add(slice.len)?;
    // SAFETY: non-null, of a length that fits `isize` and does not wrap the address space, all
    // checked immediately above; `u8` has no alignment requirement. The ABI's contract for a
    // `MutSliceRepr<u8>` is that it points to `len` writable bytes valid for the duration of the
    // call, and this function is reachable only from inside such a call. The reference is confined
    // to `body` and does not escape it.
    let values = unsafe { std::slice::from_raw_parts_mut(slice.ptr, slice.len) };
    Some(body(values))
}

/// **A caller's token destination** (ABI 20 `draft`): nonempty, aligned for `u32` and of a byte length that does not
/// overflow `isize`, each checked rather than assumed.
pub(crate) fn with_out_tokens<R>(
    slice: tenta_device::plugin::repr::MutSliceRepr<u32>,
    body: impl FnOnce(&mut [u32]) -> R,
) -> Option<R> {
    if slice.ptr.is_null()
        || slice.len == 0
        || !(slice.ptr as usize).is_multiple_of(std::mem::align_of::<u32>())
        || slice.len.checked_mul(std::mem::size_of::<u32>())? > isize::MAX as usize
    {
        return None;
    }
    // SAFETY: non-null, aligned for `u32` and of a byte length that does not overflow `isize`, all checked
    // immediately above. The ABI's contract for a `MutSliceRepr<T>` is that it points at `len` writable `T` valid for
    // the duration of the call, and this function is reachable only from inside such a call. The reference is
    // confined to `body` and does not escape it.
    let values = unsafe { std::slice::from_raw_parts_mut(slice.ptr, slice.len) };
    Some(body(values))
}

/// **A caller's destination of `T` records** (ABI 23 `get_tensor_placement`, `get_tensor_links`): non-null, aligned
/// for `T` and of a byte length that does not overflow `isize`, each checked rather than assumed. An empty
/// destination is lent as an empty slice: an answer of no record fits it.
pub(crate) fn with_out_values<T: Copy, R>(
    slice: tenta_device::plugin::repr::MutSliceRepr<T>,
    body: impl FnOnce(&mut [T]) -> R,
) -> Option<R> {
    if slice.len == 0 {
        return Some(body(&mut []));
    }
    if slice.ptr.is_null()
        || !(slice.ptr as usize).is_multiple_of(std::mem::align_of::<T>())
        || slice.len.checked_mul(std::mem::size_of::<T>())? > isize::MAX as usize
    {
        return None;
    }
    // SAFETY: non-null, aligned for `T` and of a byte length that does not overflow `isize`, all checked
    // immediately above; `T` is a `Copy` record of the ABI with no invalid bit pattern the caller could have left.
    // The ABI's contract for a `MutSliceRepr<T>` is that it points at `len` writable `T` valid for the duration of
    // the call, and this function is reachable only from inside such a call. The reference is confined to `body`.
    let values = unsafe { std::slice::from_raw_parts_mut(slice.ptr, slice.len) };
    Some(body(values))
}

/// Lends disjoint, nonempty, aligned `f32` destinations, one per row, for the duration of one call.
pub(crate) fn with_out_rows<R>(
    rows: &[tenta_device::plugin::repr::MutSliceRepr<f32>],
    body: impl FnOnce(&mut [&mut [f32]]) -> R,
) -> Option<R> {
    if rows.is_empty() {
        return None;
    }
    for (index, row) in rows.iter().enumerate() {
        if row.ptr.is_null() || row.len == 0 {
            return None;
        }
        if !(row.ptr as usize).is_multiple_of(std::mem::align_of::<f32>()) {
            return None;
        }
        let bytes = row.len.checked_mul(std::mem::size_of::<f32>())?;
        if bytes > isize::MAX as usize {
            return None;
        }
        let start = row.ptr as usize;
        let end = start.checked_add(bytes)?;
        for earlier in rows.get(..index)? {
            let other = earlier.ptr as usize;
            let other_end =
                other.checked_add(earlier.len.checked_mul(std::mem::size_of::<f32>())?)?;
            if start < other_end && other < end {
                return None;
            }
        }
    }
    let mut borrowed: Vec<&mut [f32]> = Vec::with_capacity(rows.len());
    for row in rows {
        // SAFETY: non-null, aligned for `f32`, of a byte length that does not overflow `isize`, and
        // disjoint from every other destination - all four checked immediately above. The ABI's
        // contract for a `MutSliceRepr<T>` is that it points at `len` writable `T` valid for the
        // duration of the call, and this function is reachable only from inside such a call. The
        // references are confined to `body` and do not escape it.
        borrowed.push(unsafe { std::slice::from_raw_parts_mut(row.ptr, row.len) });
    }
    Some(body(&mut borrowed))
}

// ---- group 21: a run's borrowed requests (TF-P02-080 NV-2) ---------------------------------

/// One request of a `run_graph` call, lent for the call: its input bytes and output capacities as
/// slices, and where each output's answer fields go.
pub(crate) struct NvidiaLentGraphRequest<'a> {
    pub(crate) io: crate::plugin::graph::NvidiaRequestIo<'a>,
    answers: Vec<*mut tenta_device::plugin::repr::GraphOutputRepr>,
}

impl NvidiaLentGraphRequest<'_> {
    /// Writes each output's `rank`, `shape` and `written` into the caller's descriptor array.
    pub(crate) fn answer(&mut self, answers: &[crate::plugin::graph::NvidiaOutputAnswer]) -> bool {
        if answers.len() != self.answers.len() {
            return false;
        }
        for (slot, (rank, shape, written)) in self.answers.iter().zip(answers) {
            // SAFETY: each pointer is an element of the caller's `MutSliceRepr<GraphOutputRepr>`,
            // checked non-null, aligned and in range when the request was lent, valid for the
            // duration of this call; only the three answer fields are written.
            unsafe {
                (**slot).rank = *rank;
                (**slot).shape = *shape;
                (**slot).written = *written;
            }
        }
        true
    }
}

/// Whether `len` elements of `T` at `ptr` can be a slice: non-null, aligned, at most `max`
/// elements, and a byte length that neither overflows `isize` nor wraps the address space. An
/// empty descriptor is admitted and lent as an empty slice.
fn graph_slice_ok<T>(ptr: *const T, len: usize, max: usize) -> bool {
    if len == 0 {
        return true;
    }
    len <= max
        && !ptr.is_null()
        && (ptr as usize).is_multiple_of(std::mem::align_of::<T>())
        && len
            .checked_mul(std::mem::size_of::<T>())
            .is_some_and(|bytes| {
                bytes <= isize::MAX as usize && (ptr as usize).checked_add(bytes).is_some()
            })
}

/// **Lends a `run_graph` call's requests to `body`** (ADR-0045): every descriptor's size, every
/// array's pointer and length checked before anything is read, at most `max_requests` requests and
/// [`tenta_device::plugin::graph::GRAPH_MAX_PORTS`] tensors a side, and no output overlapping an
/// input or another output. `None` for anything that cannot be lent. The same argument, check for
/// check, as `runtime/backends/cpu/src/ffi.rs` makes for its run.
pub(crate) fn with_graph_requests<R>(
    requests: tenta_device::plugin::repr::SliceRepr<tenta_device::plugin::repr::GraphRequestRepr>,
    max_requests: usize,
    body: impl FnOnce(&mut [NvidiaLentGraphRequest<'_>]) -> R,
) -> Option<R> {
    use tenta_device::plugin::graph::GRAPH_MAX_PORTS;
    use tenta_device::plugin::repr::{GraphOutputRepr, GraphRequestRepr, GraphTensorRepr};
    if requests.len == 0 || !graph_slice_ok(requests.ptr, requests.len, max_requests) {
        return None;
    }
    // SAFETY: non-null, aligned and of a checked length; the ABI keeps the caller's request array
    // valid for the duration of the call, and nothing borrowed from it escapes `body`.
    let requests: &[GraphRequestRepr] =
        unsafe { std::slice::from_raw_parts(requests.ptr, requests.len) };
    if !no_graph_output_overlaps(requests) {
        return None;
    }
    let mut lent = Vec::with_capacity(requests.len());
    for request in requests {
        if request.struct_size != std::mem::size_of::<GraphRequestRepr>()
            || !graph_slice_ok(request.inputs.ptr, request.inputs.len, GRAPH_MAX_PORTS)
            || !graph_slice_ok(
                request.outputs.ptr.cast_const(),
                request.outputs.len,
                GRAPH_MAX_PORTS,
            )
        {
            return None;
        }
        let inputs: &[GraphTensorRepr] = if request.inputs.len == 0 {
            &[]
        } else {
            // SAFETY: checked by `graph_slice_ok` above; valid for the call.
            unsafe { std::slice::from_raw_parts(request.inputs.ptr, request.inputs.len) }
        };
        let mut io_inputs = Vec::with_capacity(inputs.len());
        for tensor in inputs {
            if tensor.struct_size != std::mem::size_of::<GraphTensorRepr>()
                || !graph_slice_ok(tensor.bytes.ptr, tensor.bytes.len, usize::MAX)
            {
                return None;
            }
            let bytes: &[u8] = if tensor.bytes.len == 0 {
                &[]
            } else {
                // SAFETY: checked by `graph_slice_ok`; the caller lends the input bytes for the
                // call.
                unsafe { std::slice::from_raw_parts(tensor.bytes.ptr, tensor.bytes.len) }
            };
            io_inputs.push((*tensor, bytes));
        }
        let mut io_outputs = Vec::with_capacity(request.outputs.len);
        let mut answers = Vec::with_capacity(request.outputs.len);
        for index in 0..request.outputs.len {
            // SAFETY: `index < len` of an array `graph_slice_ok` checked; pointer arithmetic in
            // range.
            let slot: *mut GraphOutputRepr = unsafe { request.outputs.ptr.add(index) };
            // SAFETY: the element is initialised by the caller and valid for the call.
            let descriptor: GraphOutputRepr = unsafe { *slot };
            if descriptor.struct_size != std::mem::size_of::<GraphOutputRepr>()
                || !graph_slice_ok(
                    descriptor.bytes.ptr.cast_const(),
                    descriptor.bytes.len,
                    usize::MAX,
                )
            {
                return None;
            }
            let bytes: &mut [u8] = if descriptor.bytes.len == 0 {
                &mut []
            } else {
                // SAFETY: checked by `graph_slice_ok`; the caller lends the capacity for the call,
                // and `no_graph_output_overlaps` refused any output that overlaps an input or
                // another output (ADR-0045 "No overlap"), so no two of these borrows alias.
                unsafe {
                    std::slice::from_raw_parts_mut(descriptor.bytes.ptr, descriptor.bytes.len)
                }
            };
            io_outputs.push((descriptor, bytes));
            answers.push(slot);
        }
        lent.push(NvidiaLentGraphRequest {
            io: crate::plugin::graph::NvidiaRequestIo {
                inputs: io_inputs,
                outputs: io_outputs,
            },
            answers,
        });
    }
    Some(body(&mut lent))
}

/// The second line of ADR-0045's "no overlap" rule: no output's bytes overlap an input's or
/// another output's, within or across the call's requests. The host refuses an overlap first; this
/// check makes the `&mut [u8]` borrows above sound for a direct caller too.
fn no_graph_output_overlaps(requests: &[tenta_device::plugin::repr::GraphRequestRepr]) -> bool {
    use tenta_device::plugin::graph::GRAPH_MAX_PORTS;
    // (start, end, is_output) of every non-empty buffer.
    let mut spans: Vec<(usize, usize, bool)> = Vec::new();
    for request in requests {
        if !graph_slice_ok(request.inputs.ptr, request.inputs.len, GRAPH_MAX_PORTS)
            || !graph_slice_ok(
                request.outputs.ptr.cast_const(),
                request.outputs.len,
                GRAPH_MAX_PORTS,
            )
        {
            return false;
        }
        for index in 0..request.inputs.len {
            // SAFETY: `index < len` of an array `graph_slice_ok` checked; the element is the
            // caller's, valid for the call, and only copied.
            let tensor = unsafe { *request.inputs.ptr.add(index) };
            if tensor.bytes.len > 0 {
                let start = tensor.bytes.ptr as usize;
                spans.push((start, start.saturating_add(tensor.bytes.len), false));
            }
        }
        for index in 0..request.outputs.len {
            // SAFETY: as above, for the output array.
            let output = unsafe { *request.outputs.ptr.add(index) };
            if output.bytes.len > 0 {
                let start = output.bytes.ptr as usize;
                spans.push((start, start.saturating_add(output.bytes.len), true));
            }
        }
    }
    spans.sort_unstable();
    let (mut end_any, mut end_output) = (0_usize, 0_usize);
    for (start, end, output) in spans {
        if start < end_output || (output && start < end_any) {
            return false;
        }
        end_any = end_any.max(end);
        if output {
            end_output = end_output.max(end);
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use tenta_device::plugin::repr::MutSliceRepr;

    #[test]
    fn a_null_pointer_is_neither_read_nor_written() {
        assert_eq!(read_in::<u64>(std::ptr::null()), None);
        assert!(!can_write::<u64>(std::ptr::null_mut()));
        assert!(!write_out::<u64>(std::ptr::null_mut(), 7));
    }

    #[test]
    fn a_misaligned_pointer_is_neither_read_nor_written() {
        let mut words = [0_u64; 2];
        let misaligned = words
            .as_mut_ptr()
            .cast::<u8>()
            .wrapping_add(1)
            .cast::<u64>();
        assert_eq!(read_in(misaligned.cast_const()), None);
        assert!(!can_write(misaligned));
        assert!(!write_out(misaligned, 7));
        assert_eq!(
            words,
            [0, 0],
            "nothing was written through the misaligned pointer"
        );
    }

    #[test]
    fn an_aligned_pointer_round_trips() {
        let mut slot = 0_u64;
        assert!(write_out(&raw mut slot, 41));
        assert_eq!(read_in(&raw const slot), Some(41));
    }

    #[test]
    fn an_empty_or_null_out_slice_is_refused_and_a_real_one_is_lent() {
        let null = MutSliceRepr::<u8> {
            ptr: std::ptr::null_mut(),
            len: 4,
        };
        assert_eq!(with_out_slice(null, |_| ()), None);
        let mut bytes = [0_u8; 4];
        let empty = MutSliceRepr::<u8> {
            ptr: bytes.as_mut_ptr(),
            len: 0,
        };
        assert_eq!(with_out_slice(empty, |_| ()), None);
        let real = MutSliceRepr::<u8> {
            ptr: bytes.as_mut_ptr(),
            len: bytes.len(),
        };
        assert_eq!(with_out_slice(real, |into| into.fill(9)), Some(()));
        assert_eq!(bytes, [9; 4]);
    }
}
