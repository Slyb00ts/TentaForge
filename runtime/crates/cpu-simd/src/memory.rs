// =============================================================================
// File: memory.rs
// Description: A zeroed byte buffer from the allocator's zeroed allocation, with a refusal instead of an abort: large buffers come back as untouched zero pages, so whoever writes them first (the participants of a parallel step) also faults them in, instead of one thread zeroing them all up front.
// Example: let rgb = tenta_cpu_simd::memory::try_zeroed_bytes(3 * width * height).ok_or(refused)?;
// =============================================================================

//! **Why it is here.** `Vec::try_reserve_exact` followed by `resize(len, 0)` writes every byte on
//! the calling thread: for a 41 MB image that is about 1.9 ms of page faults and stores before a
//! parallel decode can start (TF-P02-080 slice C). `vec![0; len]` asks the allocator for zeroed
//! memory (no stores; fresh pages are zero) but aborts when the allocator refuses, and a decode
//! must answer an allocation refusal. Taking ownership of a zeroed allocation as a `Vec<u8>` is
//! one `unsafe` call (`Vec::from_raw_parts`), which belongs in this crate's reviewed set rather
//! than in a `forbid(unsafe_code)` consumer.

use std::alloc::{Layout, alloc_zeroed};

/// A `Vec<u8>` of `len` zero bytes (length and capacity `len`) from the global allocator's zeroed
/// allocation, or `None` when the allocator refuses it.
#[must_use]
pub fn try_zeroed_bytes(len: usize) -> Option<Vec<u8>> {
    if len == 0 {
        return Some(Vec::new());
    }
    let layout = Layout::array::<u8>(len).ok()?;
    // SAFETY: `layout` has a non-zero size (`len > 0`), as `alloc_zeroed` requires.
    let pointer = unsafe { alloc_zeroed(layout) };
    if pointer.is_null() {
        return None;
    }
    // SAFETY: `pointer` is non-null and was allocated by the global allocator with `layout`, which
    // is exactly the layout a `Vec<u8>` of capacity `len` deallocates with (size `len`, alignment
    // 1); its `len` bytes are initialised (zeroed); and nothing else owns the allocation.
    Some(unsafe { Vec::from_raw_parts(pointer, len, len) })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_buffer_is_zero_and_exactly_its_length() {
        for len in [0_usize, 1, 7, 4096, 3 << 20] {
            let buffer = try_zeroed_bytes(len).expect("allocated");
            assert_eq!((buffer.len(), buffer.capacity()), (len, len));
            assert!(buffer.iter().all(|b| *b == 0));
            // It is an ordinary `Vec`: it grows and drops through the global allocator.
            let mut buffer = buffer;
            buffer.push(1);
            assert_eq!(buffer.len(), len + 1);
        }
    }

    #[test]
    fn an_impossible_size_is_refused() {
        assert_eq!(try_zeroed_bytes(usize::MAX), None);
    }
}
