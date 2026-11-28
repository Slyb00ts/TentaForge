// =============================================================================
// File: refusal_record_allocation.rs
// Description: Noting a refusal in a device's group 39 record allocates nothing (ABI 42: the
//              refusal path allocates nothing; ADR-0069 step 1's shared record). Its own binary,
//              because a counting global allocator is one per process.
// Example: cargo test -p tenta-device --test refusal_record_allocation
// =============================================================================

use std::alloc::{GlobalAlloc, Layout, System};
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use tenta_device::plugin::refusal::{
    BackendRefusal, DeviceRefusalRecord, ReasonRule, RefusalClass, record_of,
};
use tenta_device::plugin::repr::RefusalReasonRepr as Reason;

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

/// A refusal whose sentence is formatted from its fields, past the record's buffer.
struct Worded {
    seat: u32,
    blocks: u64,
}

impl BackendRefusal for Worded {
    fn class(&self) -> RefusalClass {
        RefusalClass::Busy
    }
    fn reason_rule(&self) -> ReasonRule {
        ReasonRule::Worded(Reason::OTHER)
    }
    fn write_detail(&self, out: &mut dyn fmt::Write) -> fmt::Result {
        for _ in 0..40 {
            write!(
                out,
                "seat {} needs {} blocks of memory é; ",
                self.seat, self.blocks
            )?;
        }
        Ok(())
    }
}

/// **Noting a refusal, a text and a code into a device's record allocates nothing**, with a
/// control proving the counter counts.
///
/// **Mutation.** Format the sentence into a `String` before cutting it, or lower its words with
/// `to_ascii_lowercase`: the count is nonzero.
#[test]
fn noting_a_refusal_allocates_nothing() {
    ALLOCATIONS.store(0, Ordering::Relaxed);
    COUNTING.store(1, Ordering::Relaxed);
    let control = std::hint::black_box(vec![1_u8; 3]);
    COUNTING.store(0, Ordering::Relaxed);
    assert_eq!(ALLOCATIONS.load(Ordering::Relaxed), 1, "the counter counts");
    drop(control);

    let refusal = Worded {
        seat: 3,
        blocks: 1_024,
    };
    let mut record = DeviceRefusalRecord::new();
    ALLOCATIONS.store(0, Ordering::Relaxed);
    COUNTING.store(1, Ordering::Relaxed);
    let noted = record.note(std::hint::black_box(&refusal));
    let direct = record_of(&refusal);
    record.note_text(Reason::OTHER, &format_args!("seat {} has no encoding", 4));
    let text = record.last();
    record.note_code(Reason::MEMORY, &format_args!("pool_shrunk={}", 7));
    COUNTING.store(0, Ordering::Relaxed);
    assert_eq!(ALLOCATIONS.load(Ordering::Relaxed), 0);
    assert!(noted);
    assert_eq!(direct.map(|record| record.code), Some(Reason::MEMORY));
    assert_eq!(text.code, Reason::UNSUPPORTED_ENCODING);
    assert_eq!(record.last().text(), Some("pool_shrunk=7"));
    assert!(record.last().admit().is_ok());
}
