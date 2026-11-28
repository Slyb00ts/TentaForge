// =============================================================================
// File: bootstrap_observation_allocation.rs
// Description: The startup OS observation makes no Rust allocation across prepare and observe, on
//              Linux and on the Darwin profile (accepted ADR-0035 amendment of 2026-10-05). Its
//              own binary, because a counting global allocator is one per process.
// Example: cargo test -p tenta-device --test bootstrap_observation_allocation
// =============================================================================

//! **What is measured and what is not.** The counter is the Rust global allocator's: it sees every
//! allocation Rust code makes in this process while it is armed. On Darwin the observation calls
//! `libSystem` (`sysctlbyname`, `getrlimit`, `__error`), and whatever those do inside `libSystem`
//! does not pass through the Rust allocator and is not claimed here — the amendment's scoping.

#![cfg(any(
    all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ),
    all(target_os = "macos", target_arch = "aarch64")
))]

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicU64, Ordering};
use tenta_device::plugin::hosting::BootstrapObservation;

static ALLOCATIONS: AtomicU64 = AtomicU64::new(0);
static COUNTING: AtomicU64 = AtomicU64::new(0);

struct Counting;

// This forwards to the system allocator and only adds a counter.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNTING.load(Ordering::Relaxed) != 0 {
            ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: the layout came from the caller and is forwarded unchanged.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        // SAFETY: the pointer and layout came from this allocator's `alloc`.
        unsafe { System.dealloc(pointer, layout) }
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if COUNTING.load(Ordering::Relaxed) != 0 {
            ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: the pointer and layout came from this allocator's `alloc`.
        unsafe { System.realloc(pointer, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// **Prepare and observe allocate nothing in Rust**, with a control proving the counter counts.
///
/// **Mutation.** Format a `String` or box a cause inside `observe`: the count is nonzero.
#[test]
fn prepare_and_observe_allocate_nothing() {
    ALLOCATIONS.store(0, Ordering::Relaxed);
    COUNTING.store(1, Ordering::Relaxed);
    let control = std::hint::black_box(vec![1_u8; 3]);
    COUNTING.store(0, Ordering::Relaxed);
    assert_eq!(ALLOCATIONS.load(Ordering::Relaxed), 1, "the counter counts");
    drop(control);

    ALLOCATIONS.store(0, Ordering::Relaxed);
    COUNTING.store(1, Ordering::Relaxed);
    let mut frame = BootstrapObservation::prepare();
    let observed = frame.observe();
    COUNTING.store(0, Ordering::Relaxed);
    assert!(observed.is_ok(), "{:?}", frame.cause());
    assert_eq!(ALLOCATIONS.load(Ordering::Relaxed), 0);
}
