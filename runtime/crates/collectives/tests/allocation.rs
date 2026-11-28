// =============================================================================
// File: allocation.rs
// Description: What a hostile element count costs. Measured with a counting global allocator, and
//              with a control test proving the counter is not dead.
// =============================================================================

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, PoisonError};
use tenta_collectives::error::CollectiveErrorKind;
use tenta_collectives::ops::{CollectiveBuffer, ElementKind};
use tenta_collectives::rank::RankId;
use tenta_collectives::wire::{
    CONTRIBUTION_HEADER_BYTES, ContributionField, decode_contribution, decode_contribution_header,
    encode_contribution,
};

/// Every byte this process asks the system allocator for, while the counter is armed.
static ALLOCATED: AtomicU64 = AtomicU64::new(0);
static ARMED: AtomicU64 = AtomicU64::new(0);

struct CountingAllocator;

// SAFETY-free by construction: this forwards to the system allocator and only adds a counter.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if ARMED.load(Ordering::Relaxed) != 0 {
            ALLOCATED.fetch_add(layout.size() as u64, Ordering::Relaxed);
        }
        // SAFETY: the layout came from the caller and is forwarded unchanged.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        // SAFETY: the pointer and layout came from this allocator's `alloc`.
        unsafe { System.dealloc(pointer, layout) }
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if ARMED.load(Ordering::Relaxed) != 0 {
            ALLOCATED.fetch_add(new_size as u64, Ordering::Relaxed);
        }
        // SAFETY: the pointer and layout came from this allocator's `alloc`.
        unsafe { System.realloc(pointer, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

/// The counter is process-wide: it counts every allocation on every thread while it is armed.
///
/// That makes it useless unless the tests in this binary run one at a time — the other test's
/// *setup* allocating eight kilobytes while this one is measuring a refusal would make the refusal
/// look expensive. So each test holds this for its whole body, not only around the measurement, and
/// `measure` deliberately does **not** take it: a nested lock on a `std::sync::Mutex` deadlocks.
static MEASURING: Mutex<()> = Mutex::new(());

/// Takes the measuring lock for the caller's whole body.
fn exclusive() -> std::sync::MutexGuard<'static, ()> {
    MEASURING.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Runs `action` with the counter armed and returns how many bytes it asked for.
///
/// The caller must already hold [`exclusive`].
fn measure<T>(action: impl FnOnce() -> T) -> (T, u64) {
    ALLOCATED.store(0, Ordering::Relaxed);
    ARMED.store(1, Ordering::Relaxed);
    let value = action();
    ARMED.store(0, Ordering::Relaxed);
    (value, ALLOCATED.load(Ordering::Relaxed))
}

/// The bound this test asserts, written before the run.
///
/// The same bound `TF-P02-025` used for the frame header: a refusal that costs more than one small
/// buffer is a refusal that reserved something first.
const REFUSAL_BUDGET_BYTES: u64 = 4_096;

/// The declared count the hostile envelope carries. Sixteen exabytes of `f32`.
const HOSTILE_ELEMENTS: u64 = u64::MAX;

fn hostile_envelope() -> Vec<u8> {
    let mut bytes = encode_contribution(
        RankId::new(1),
        &CollectiveBuffer::F32(vec![1.0, 2.0, 3.0, 4.0]),
    )
    .expect("encodable");
    let offset = ContributionField::ElementCount.offset();
    bytes
        .get_mut(offset..offset + 8)
        .expect("in range")
        .copy_from_slice(&HOSTILE_ELEMENTS.to_be_bytes());
    bytes
}

#[test]
fn malformed_length_field_does_not_allocate() {
    let _exclusive = exclusive();
    let bytes = hostile_envelope();
    // The header is decoded first and on its own, because that is the function whose *order* is
    // the security property: the declared count is compared against the operation's before the
    // body decoder has a reason to reserve anything.
    let (outcome, spent) = measure(|| decode_contribution_header(&bytes, ElementKind::F32, 4));
    let refusal = outcome.expect_err("sixteen exabytes are not four elements");
    assert_eq!(
        refusal.kind(),
        CollectiveErrorKind::ContributionCountMismatch {
            declared: HOSTILE_ELEMENTS,
            expected: 4
        }
    );
    println!(
        "refusing a declared {HOSTILE_ELEMENTS} elements cost {spent} bytes, \
         budget {REFUSAL_BUDGET_BYTES}"
    );
    assert!(
        spent < REFUSAL_BUDGET_BYTES,
        "refusing a declared {HOSTILE_ELEMENTS} elements cost {spent} bytes"
    );

    // The whole decoder takes the same path and pays the same price.
    let (outcome, spent) = measure(|| decode_contribution(&bytes, ElementKind::F32, 4));
    assert!(outcome.is_err());
    assert!(
        spent < REFUSAL_BUDGET_BYTES,
        "the full decoder reserved {spent} bytes before refusing"
    );

    // And at the boundary: one element more than the operation declared.
    let honest = encode_contribution(RankId::new(1), &CollectiveBuffer::F32(vec![0.0; 5]))
        .expect("encodable");
    let (outcome, spent) = measure(|| decode_contribution(&honest, ElementKind::F32, 4));
    assert!(outcome.is_err());
    assert!(
        spent < REFUSAL_BUDGET_BYTES,
        "refusing one element too many cost {spent} bytes"
    );
}

#[test]
fn the_allocation_counter_is_not_dead() {
    let _exclusive = exclusive();
    // The control test. Without it, `malformed_length_field_does_not_allocate` would pass just as
    // happily against a counter that never moves — which is exactly the shape of a measurement
    // that is worth nothing.
    let elements = 2_048_usize;
    let honest = encode_contribution(
        RankId::new(1),
        &CollectiveBuffer::F32(vec![1.5_f32; elements]),
    )
    .expect("encodable");
    let (outcome, spent) =
        measure(|| decode_contribution(&honest, ElementKind::F32, elements as u64));
    let (rank, buffer) = outcome.expect("a well-formed envelope is delivered");
    assert_eq!(rank, RankId::new(1));
    assert_eq!(buffer.len(), elements);
    println!("delivering {elements} f32 elements cost {spent} bytes");
    assert!(
        spent >= (elements * 4) as u64,
        "delivering {elements} elements moved the counter by only {spent} bytes: the counter is \
         not measuring anything"
    );
    // And the delivery costs more than the refusal budget, so the two measurements are not both
    // reading zero.
    assert!(spent > REFUSAL_BUDGET_BYTES);
    assert!(honest.len() > CONTRIBUTION_HEADER_BYTES);
}
