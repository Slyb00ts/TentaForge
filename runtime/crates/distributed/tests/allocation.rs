// =============================================================================
// File: allocation.rs
// Description: What a hostile count costs. Measured with a counting global allocator, and with a
//              control test proving the counter is not dead.
// =============================================================================

//! The decoder's claim is that a declared count is checked **before** anything is reserved. That is
//! a claim about allocation, so it is measured with an allocator rather than asserted in prose.
//!
//! The bound is written here, before the run, and is not widened afterwards.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, PoisonError};
use tenta_distributed::error::HandoffErrorKind;
use tenta_distributed::versions::MAX_STATE_SET_ENTRIES;
use tenta_distributed::wire::{MAX_WIRE_TEXT_BYTES, WireDecoder, decode_delta};

/// Every byte the **measuring thread** asks the system allocator for, while the counter is armed.
///
/// Armed per thread rather than per process, and that is not a detail. A global flag counted every
/// allocation any thread made during the measurement, and the test binary's own harness allocates
/// on other threads whenever a test finishes — a name, a result line. So the number a refusal was
/// charged depended on what libtest happened to be printing, and the measurement drifted by a
/// kilobyte between runs on an unchanged decoder. The mutex below serialises the *measurements*; it
/// cannot serialise the harness. Counting only where the work happens is what makes the answer
/// about the decoder.
static REQUESTED_BYTES: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// Whether this thread is the one being measured. `const` initialised, so reading it inside the
    /// allocator cannot itself allocate a lazy slot.
    static COUNTING_HERE: Cell<bool> = const { Cell::new(false) };
}

fn counting_here() -> bool {
    COUNTING_HERE.try_with(Cell::get).unwrap_or(false)
}

struct MeteredAllocator;

// SAFETY-free by construction: this forwards to the system allocator and only adds a counter.
unsafe impl GlobalAlloc for MeteredAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if counting_here() {
            REQUESTED_BYTES.fetch_add(layout.size() as u64, Ordering::Relaxed);
        }
        // SAFETY: the layout came from the caller and is forwarded unchanged.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        // SAFETY: the pointer and layout came from this allocator's `alloc`.
        unsafe { System.dealloc(pointer, layout) }
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if counting_here() {
            REQUESTED_BYTES.fetch_add(new_size as u64, Ordering::Relaxed);
        }
        // SAFETY: the pointer and layout came from this allocator's `alloc`.
        unsafe { System.realloc(pointer, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: MeteredAllocator = MeteredAllocator;

/// The counter is process-wide, so the tests in this binary must not measure at the same time.
///
/// Each test holds this for its whole body rather than only around the measurement: another test's
/// *setup* allocating while this one measures would make a refusal look expensive.
static MEASURING: Mutex<()> = Mutex::new(());

fn exclusive() -> std::sync::MutexGuard<'static, ()> {
    MEASURING.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Runs `action` with the counter armed and answers how many bytes it asked for.
fn measure<T>(action: impl FnOnce() -> T) -> (T, u64) {
    REQUESTED_BYTES.store(0, Ordering::Relaxed);
    COUNTING_HERE.with(|counting| counting.set(true));
    let value = action();
    COUNTING_HERE.with(|counting| counting.set(false));
    (value, REQUESTED_BYTES.load(Ordering::Relaxed))
}

/// The bound these tests assert, written before the run.
///
/// It is deliberately **not** the number `tenta-collectives`' allocation test uses. That crate's
/// refusals build a report; these build nothing at all — the decoder compares a declared count
/// against a limit and returns, so the only allocation on the path is the boxed cause chain of the
/// refusal itself. Copying a bound from another crate would be a number that means two things.
///
/// Chosen as one page, which is far more headroom than the path needs and still an order of
/// magnitude below any reservation the declared count could have caused.
const DECODER_REFUSAL_BUDGET_BYTES: u64 = 1_024;

/// What the control test allocates, so the counter has something unmistakable to see.
const CONTROL_ALLOCATION_BYTES: usize = 1 << 20;

#[test]
fn the_counter_is_not_dead() {
    let _guard = exclusive();
    let (length, bytes) = measure(|| {
        let buffer: Vec<u8> = Vec::with_capacity(CONTROL_ALLOCATION_BYTES);
        buffer.capacity()
    });
    assert_eq!(length, CONTROL_ALLOCATION_BYTES);
    assert!(
        bytes >= CONTROL_ALLOCATION_BYTES as u64,
        "the allocator counted {bytes} bytes for a {CONTROL_ALLOCATION_BYTES}-byte reservation; \
         a counter that answers zero here proves nothing about the measurements below"
    );
}

#[test]
fn a_hostile_list_count_is_refused_without_reserving_for_it() {
    let _guard = exclusive();
    let mut hostile = Vec::with_capacity(9);
    hostile.push(0x15_u8);
    hostile.extend_from_slice(&u64::MAX.to_be_bytes());

    let (outcome, bytes) = measure(|| {
        let mut reader = WireDecoder::over(&hostile);
        reader.list(MAX_STATE_SET_ENTRIES).err().map(|error| {
            matches!(
                error.kind(),
                HandoffErrorKind::WireCountTooLarge { count, limit }
                    if *count == u64::MAX && *limit == MAX_STATE_SET_ENTRIES
            )
        })
    });
    assert_eq!(outcome, Some(true), "the count was refused, naming it");
    assert!(
        bytes <= DECODER_REFUSAL_BUDGET_BYTES,
        "a hostile count cost {bytes} bytes; the bound is {DECODER_REFUSAL_BUDGET_BYTES}"
    );
}

#[test]
fn a_hostile_text_length_is_refused_without_reserving_for_it() {
    let _guard = exclusive();
    let mut hostile = Vec::with_capacity(9);
    hostile.push(0x13_u8);
    hostile.extend_from_slice(&u64::MAX.to_be_bytes());

    let (outcome, bytes) = measure(|| {
        let mut reader = WireDecoder::over(&hostile);
        reader.text().err().map(|error| {
            matches!(
                error.kind(),
                HandoffErrorKind::WireCountTooLarge { count, limit }
                    if *count == u64::MAX && *limit == MAX_WIRE_TEXT_BYTES
            )
        })
    });
    assert_eq!(outcome, Some(true), "the length was refused, naming it");
    assert!(
        bytes <= DECODER_REFUSAL_BUDGET_BYTES,
        "a hostile text length cost {bytes} bytes; the bound is {DECODER_REFUSAL_BUDGET_BYTES}"
    );
}

#[test]
fn a_truncated_delta_is_refused_without_reserving_for_it() {
    let _guard = exclusive();
    // A message that declares version one and then stops. Nothing after the version exists, so a
    // decoder that reserved first would reserve for fields that are not there.
    let mut truncated = Vec::with_capacity(5);
    truncated.push(0x11_u8);
    truncated.extend_from_slice(&1_u32.to_be_bytes());

    let (refused, bytes) = measure(|| decode_delta(&truncated).is_err());
    assert!(refused, "a truncated delta is refused");
    assert!(
        bytes <= DECODER_REFUSAL_BUDGET_BYTES,
        "a truncated delta cost {bytes} bytes; the bound is {DECODER_REFUSAL_BUDGET_BYTES}"
    );
}
