// =============================================================================
// File: ffi.rs
// Description: The callee half of the C boundary: reading an in-parameter and writing an
//              out-parameter. Every `unsafe` of this module says why it holds.
// Example: ffi::write_out(out, handle)
// =============================================================================

//! `tenta-device` owns the *caller* half of this boundary and keeps its `read_in`/`write_out`
//! `pub(crate)` there, so a plugin outside that crate writes its own. That is recorded as gap G5's
//! neighbour in `evidence/TF-P02-028/abi-gaps.md`: the soundness argument for the callee side of the
//! ABI is currently made once per backend rather than once by the boundary. This file is this
//! backend's copy of that argument, and it is deliberately identical in shape to the one
//! `runtime/backends/cpu/src/ffi.rs` makes, so a reviewer compares two arguments rather than two
//! designs.
//!
//! The contract it rests on is the ABI's own: every `*const T` a plugin receives points at one
//! initialised `T` valid for the duration of the call, and every `*mut T` points at space for one
//! `T` valid for the duration of the call. Both are checked for null and for alignment before
//! anything is dereferenced, because a caller is the least trusted thing in the process and a
//! contract is not a check.

use tenta_device::plugin::repr::{MutSliceRepr, SliceRepr};

/// Reads one value a caller passed in by pointer, or answers `None` for a pointer that cannot be
/// read.
pub(crate) fn read_in<T: Copy>(pointer: *const T) -> Option<T> {
    if pointer.is_null() {
        return None;
    }
    if !(pointer as usize).is_multiple_of(std::mem::align_of::<T>()) {
        return None;
    }
    // SAFETY: non-null and aligned for `T`, both checked immediately above. The ABI's contract for
    // every `*const T` is that it points to one initialised `T` valid for the duration of the call,
    // and this function is reachable only from inside such a call. The read copies, so no reference
    // to the caller's memory outlives it.
    Some(unsafe { *pointer })
}

/// Writes one value into an out-parameter a caller passed in.
pub(crate) fn write_out<T>(pointer: *mut T, value: T) -> bool {
    if !can_write(pointer) {
        return false;
    }
    // SAFETY: non-null and aligned for `T`, both checked by `can_write` immediately above. The
    // ABI's contract for every `*mut T` is that it points at space for one `T` the callee may
    // write, valid for the duration of the call. `write` neither reads nor drops what was there,
    // which is required because the caller may hand over an uninitialised slot.
    unsafe { pointer.write(value) };
    true
}

/// Whether an out-parameter can be written at all, asked before anything is done.
///
/// The order matters and it is the lesson `runtime/backends/cpu` paid for: an out-parameter that
/// cannot be written, discovered *after* the executor ran, leaves a published effect and a refusal
/// with nothing to unwind it. An allocation this backend made and could not report is device memory
/// nobody can free.
pub(crate) fn can_write<T>(pointer: *mut T) -> bool {
    !pointer.is_null() && (pointer as usize).is_multiple_of(std::mem::align_of::<T>())
}

/// Borrows the caller's in-slice for the duration of one call.
///
/// The slice is built inside this function and handed to a closure rather than returned, so nothing
/// borrowed from the caller can outlive the call. An empty descriptor is refused: a zero-length
/// host copy is a caller that meant something else.
pub(crate) fn with_in_slice<R>(slice: SliceRepr<u8>, body: impl FnOnce(&[u8]) -> R) -> Option<R> {
    if slice.ptr.is_null() || slice.len == 0 {
        return None;
    }
    // SAFETY: non-null and of the length the caller declared, both checked immediately above;
    // `u8` has alignment one, so every non-null pointer is aligned for it. The ABI's contract for a
    // `SliceRepr<T>` is that it points at `len` readable `T` valid for the duration of the call,
    // and this function is reachable only from inside such a call. The reference is confined to
    // `body` and does not escape it.
    let values = unsafe { std::slice::from_raw_parts(slice.ptr, slice.len) };
    Some(body(values))
}

/// Lends the caller's out-slice to `body` for the duration of one call.
pub(crate) fn with_out_slice<R>(
    slice: MutSliceRepr<u8>,
    body: impl FnOnce(&mut [u8]) -> R,
) -> Option<R> {
    if slice.ptr.is_null() || slice.len == 0 {
        return None;
    }
    // SAFETY: non-null and of the length the caller declared, both checked immediately above;
    // `u8` has alignment one, so every non-null pointer is aligned for it. The ABI's contract for a
    // `MutSliceRepr<T>` is that it points at `len` writable `T` valid for the duration of the call,
    // and this function is reachable only from inside such a call. The reference is confined to
    // `body` and does not escape it.
    let values = unsafe { std::slice::from_raw_parts_mut(slice.ptr, slice.len) };
    Some(body(values))
}

/// **[`with_out_slice`] for a caller's token destination** (ABI 20 `draft`): `u32` has alignment
/// four, which a caller's pointer may not meet, and a byte length that overflows `isize` is not a
/// slice; both are checked rather than assumed.
pub(crate) fn with_out_tokens<R>(
    slice: MutSliceRepr<u32>,
    body: impl FnOnce(&mut [u32]) -> R,
) -> Option<R> {
    with_out_values(slice, body)
}

/// **[`with_out_tokens`] for any plain value the ABI writes a list of** (ABI 22: a plan's answer,
/// capability rows): the alignment of `T` and a byte length within `isize` checked, as for tokens.
pub(crate) fn with_out_values<T: Copy, R>(
    slice: MutSliceRepr<T>,
    body: impl FnOnce(&mut [T]) -> R,
) -> Option<R> {
    if slice.ptr.is_null()
        || slice.len == 0
        || !(slice.ptr as usize).is_multiple_of(std::mem::align_of::<T>())
        || slice.len.checked_mul(std::mem::size_of::<T>())? > isize::MAX as usize
    {
        return None;
    }
    // SAFETY: non-null, aligned for `T` and of a byte length that does not overflow `isize`, all
    // checked immediately above. The ABI's contract for a `MutSliceRepr<T>` is that it points at
    // `len` writable `T` valid for the duration of the call, and this function is reachable only
    // from inside such a call. The reference is confined to `body` and does not escape it.
    let values = unsafe { std::slice::from_raw_parts_mut(slice.ptr, slice.len) };
    Some(body(values))
}

/// **[`with_out_slice`] for a caller's row destinations** (ADR-0038): one writable span of
/// single-precision words per step.
///
/// Three things are checked rather than assumed, and the first two are why this is not the byte
/// version with a different type: `u8` has alignment one so every non-null pointer is aligned for
/// it, `f32` has alignment four and a caller's pointer may not meet it; and a byte length that
/// overflows `isize` is not a slice. The third is that **no two destinations overlap** — the
/// backend is handed `&mut` references to all of them at once, and two that aliased would be two
/// live mutable references to one row.
pub(crate) fn with_out_rows<R>(
    rows: &[MutSliceRepr<f32>],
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
        // disjoint from every other destination — all four checked immediately above. The ABI's
        // contract for a `MutSliceRepr<T>` is that it points at `len` writable `T` valid for the
        // duration of the call, and this function is reachable only from inside such a call. The
        // references are confined to `body` and do not escape it.
        borrowed.push(unsafe { std::slice::from_raw_parts_mut(row.ptr, row.len) });
    }
    Some(body(&mut borrowed))
}

// ---- group 21: a run's borrowed requests (TF-P02-080 S6-AMD-2) ---------------------------------

/// One request of a `run_graph` call, lent for the call: its input bytes and output capacities as
/// slices, and where each output's answer fields go.
pub(crate) struct LentGraphRequest<'a> {
    pub(crate) io: crate::plugin::graph::CardRequestIo<'a>,
    answers: Vec<*mut tenta_device::plugin::repr::GraphOutputRepr>,
}

impl LentGraphRequest<'_> {
    /// Writes each output's `rank`, `shape` and `written` into the caller's descriptor array.
    pub(crate) fn answer(&mut self, answers: &[crate::plugin::graph::CardOutputAnswer]) -> bool {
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
    requests: SliceRepr<tenta_device::plugin::repr::GraphRequestRepr>,
    max_requests: usize,
    body: impl FnOnce(&mut [LentGraphRequest<'_>]) -> R,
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
        lent.push(LentGraphRequest {
            io: crate::plugin::graph::CardRequestIo {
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
    //! **The only `unsafe` ADR-0038 added, held to what its SAFETY comment claims.**
    //!
    //! [`with_out_rows`] turns a caller's raw descriptors into `&mut [f32]` references the backend
    //! holds all at once, so every property the comment names is a soundness property and not a
    //! nicety: a null or zero-length descriptor, a pointer `f32` cannot be read at, a length whose
    //! byte size is not a slice, and — the one a reviewer cannot see by reading the callee — two
    //! descriptors that overlap, which would be two live mutable references to one row.
    //!
    //! None of it needs a card: the descriptors are built here and the closure is never reached for
    //! a refused one.

    use super::with_out_rows;
    use tenta_device::plugin::repr::MutSliceRepr;

    /// A body that only counts, for the cases that must never reach it.
    fn count(rows: &mut [&mut [f32]]) -> usize {
        rows.len()
    }

    fn descriptor(storage: &mut [f32]) -> MutSliceRepr<f32> {
        MutSliceRepr::of(storage)
    }

    #[test]
    fn an_empty_set_of_destinations_is_refused() {
        assert!(with_out_rows(&[], count).is_none());
    }

    #[test]
    fn a_null_destination_is_refused() {
        let mut whole = [0.0_f32; 4];
        let rows = [
            descriptor(&mut whole),
            MutSliceRepr {
                ptr: std::ptr::null_mut(),
                len: 4,
            },
        ];
        assert!(
            with_out_rows(&rows, count).is_none(),
            "a null destination was turned into a reference"
        );
    }

    #[test]
    fn a_zero_length_destination_is_refused() {
        let mut whole = [0.0_f32; 4];
        let mut empty = [0.0_f32; 1];
        let rows = [
            descriptor(&mut whole),
            MutSliceRepr {
                ptr: empty.as_mut_ptr(),
                len: 0,
            },
        ];
        assert!(
            with_out_rows(&rows, count).is_none(),
            "a destination with no words was admitted"
        );
    }

    #[test]
    fn a_misaligned_destination_is_refused() {
        // One byte past a word boundary: a pointer `u8` could be read at and `f32` could not.
        let mut storage = [0.0_f32; 4];
        let misaligned = storage.as_mut_ptr().wrapping_byte_add(1);
        assert_ne!(misaligned as usize % std::mem::align_of::<f32>(), 0);
        let rows = [MutSliceRepr {
            ptr: misaligned,
            len: 2,
        }];
        assert!(
            with_out_rows(&rows, count).is_none(),
            "a destination `f32` cannot be read at was admitted"
        );
    }

    #[test]
    fn a_length_whose_byte_size_is_not_a_slice_is_refused() {
        let mut storage = [0.0_f32; 4];
        // Exactly one word past the largest byte size a slice may have.
        let past = (isize::MAX as usize) / std::mem::size_of::<f32>() + 1;
        assert!(past * std::mem::size_of::<f32>() > isize::MAX as usize);
        let rows = [MutSliceRepr {
            ptr: storage.as_mut_ptr(),
            len: past,
        }];
        assert!(
            with_out_rows(&rows, count).is_none(),
            "a byte size past `isize::MAX` was admitted"
        );

        // And the length whose byte size does not even fit a `usize`.
        let rows = [MutSliceRepr {
            ptr: storage.as_mut_ptr(),
            len: usize::MAX,
        }];
        assert!(
            with_out_rows(&rows, count).is_none(),
            "a byte size that overflows `usize` was admitted"
        );
    }

    #[test]
    fn two_identical_destinations_are_refused() {
        let mut storage = [0.0_f32; 4];
        let one = descriptor(&mut storage);
        let rows = [one, one];
        assert!(
            with_out_rows(&rows, count).is_none(),
            "one row was handed out twice as two live mutable references"
        );
    }

    #[test]
    fn destinations_that_partly_overlap_are_refused() {
        let mut storage = [0.0_f32; 8];
        let base = storage.as_mut_ptr();
        // The second starts inside the first, and then the first inside the second: the comparison
        // has to hold whichever order they arrive in.
        let later_inside_earlier = [
            MutSliceRepr { ptr: base, len: 4 },
            MutSliceRepr {
                ptr: base.wrapping_add(2),
                len: 4,
            },
        ];
        assert!(
            with_out_rows(&later_inside_earlier, count).is_none(),
            "a destination starting inside an earlier one was admitted"
        );
        let earlier_inside_later = [
            MutSliceRepr {
                ptr: base.wrapping_add(2),
                len: 4,
            },
            MutSliceRepr { ptr: base, len: 4 },
        ];
        assert!(
            with_out_rows(&earlier_inside_later, count).is_none(),
            "a destination an earlier one starts inside was admitted"
        );
        // And one wholly inside another, which shares neither end.
        let nested = [
            MutSliceRepr { ptr: base, len: 8 },
            MutSliceRepr {
                ptr: base.wrapping_add(3),
                len: 2,
            },
        ];
        assert!(
            with_out_rows(&nested, count).is_none(),
            "a destination wholly inside an earlier one was admitted"
        );
    }

    #[test]
    fn destinations_that_touch_but_do_not_overlap_are_admitted_and_written() {
        let mut storage = [0.0_f32; 4];
        let base = storage.as_mut_ptr();
        // Adjacent halves of one array: the end of the first is the start of the second, which is
        // disjoint and must not be refused.
        let rows = [
            MutSliceRepr { ptr: base, len: 2 },
            MutSliceRepr {
                ptr: base.wrapping_add(2),
                len: 2,
            },
        ];
        let written = with_out_rows(&rows, |words| {
            for (index, row) in words.iter_mut().enumerate() {
                for (word, value) in row.iter_mut().enumerate() {
                    #[allow(clippy::cast_precision_loss)]
                    let filled = (index * 10 + word) as f32;
                    *value = filled;
                }
            }
            words.len()
        });
        assert_eq!(written, Some(2));
        assert_eq!(storage, [0.0, 1.0, 10.0, 11.0]);
    }

    #[test]
    fn separate_destinations_are_admitted_and_written() {
        let mut first = [0.0_f32; 3];
        let mut second = [0.0_f32; 3];
        let rows = [descriptor(&mut first), descriptor(&mut second)];
        let answer = with_out_rows(&rows, |words| {
            assert_eq!(words.len(), 2);
            assert_eq!(words[0].len(), 3);
            words[0].fill(1.5);
            words[1].fill(2.5);
            words.len()
        });
        assert_eq!(answer, Some(2));
        assert_eq!(first, [1.5; 3]);
        assert_eq!(second, [2.5; 3]);
    }
}
