// =============================================================================
// File: host_alloc.rs
// Description: The process allocator of a macOS server: large blocks are mapped pages the kernel
//              takes back at their free, everything else the system allocator's.
// Example: #[global_allocator] static HOST: HostAllocator = HostAllocator;
// =============================================================================

//! **Large host blocks are mapped pages, given back at their free** (the M4's Bielik 7B start of
//! 2026-11-13): macOS 27's `malloc` keeps a freed large block in the process as dirty pages
//! (`footprint`: "Malloc Large", nothing reclaimable) until the system is under memory pressure,
//! and `malloc_zone_pressure_relief` gives none of it back. The server reads a DFlash drafter's
//! 1.97 GB source and converts it into a 1.09 GB image before the key and value pool is cut; both
//! were freed at once, yet the process still held 3.2 GB of them through the target's load, so the
//! pool was cut as if they were the server's for good. A block of [`MAPPED_FROM`] bytes or more is
//! therefore an anonymous mapping of its own here, unmapped at its free; a smaller one, and one
//! aligned past a page, is the system allocator's, whose small blocks are its strength.

use std::alloc::Layout;

pub use crate::ffi::HostAllocator;

/// **The size from which a block is a mapping of its own**: far past every block a step or a
/// request allocates (a row of logits, a 32 MiB prefix transfer window), so only the load's and the
/// stores' large buffers take the system call.
pub const MAPPED_FROM: usize = 64 << 20;

/// The smallest page of an Apple Silicon process; a mapping is aligned to its page, at least this.
const PAGE: usize = 16 << 10;

/// Whether a block of `layout` is a mapping of its own: decided by the layout alone, so the free
/// takes the same road as the allocation.
#[must_use]
pub const fn mapped(layout: Layout) -> bool {
    layout.size() >= MAPPED_FROM && layout.align() <= PAGE
}

/// Whether a block of `layout` is a mapping on this platform (only macOS on Apple Silicon maps).
pub(crate) const fn mapped_here(layout: Layout) -> bool {
    cfg!(all(target_os = "macos", target_arch = "aarch64")) && mapped(layout)
}

#[cfg(test)]
mod tests {
    use super::{MAPPED_FROM, mapped};
    use std::alloc::Layout;

    /// **A block's road is its layout's**: from [`MAPPED_FROM`] bytes at up to a page's alignment a
    /// mapping, below it or aligned past a page the system allocator's.
    #[test]
    fn a_blocks_road_is_decided_by_its_layout() {
        let layout = |size, align| Layout::from_size_align(size, align).expect("layout");
        assert!(mapped(layout(MAPPED_FROM, 8)));
        assert!(mapped(layout(MAPPED_FROM, 16 << 10)));
        assert!(!mapped(layout(MAPPED_FROM - 1, 8)));
        assert!(!mapped(layout(MAPPED_FROM, 32 << 10)));
    }
}
