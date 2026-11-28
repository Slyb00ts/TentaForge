// =============================================================================
// File: allocation.rs
// Description: The proof that a hostile length field costs a comparison and not memory. This test
//              binary installs a counting global allocator, so "does not allocate" is a number.
// =============================================================================
//
// The crate itself is `#![forbid(unsafe_code)]`. An integration test is a separate crate, and
// instrumenting the global allocator is the only way to turn "the reader refuses before it
// reserves" into a measurement rather than a claim about the source.

mod common;

use common::{SECRET, connected, identity, write_raw};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use tenta_transport::auth::LOCAL_PROTOCOL_VERSION;
use tenta_transport::frame::{BlockChecksum, FrameHeader, FrameKind, IdempotencyKey};
use tenta_transport::{MAX_FRAME_PAYLOAD_BYTES, TransportErrorKind};

static ALLOCATED_BYTES: AtomicU64 = AtomicU64::new(0);

/// The counter is one number for the whole process, and `cargo test` runs the two tests in this
/// binary on two threads. Without this lock each test's delta would include the other's
/// allocations — which is exactly how a measurement stops measuring what it says it does.
static MEASURING: Mutex<()> = Mutex::new(());

struct Counting;

// SAFETY: every method forwards to `System`, which is a correct allocator, and adds only a relaxed
// atomic add. No pointer is created, freed or reinterpreted here.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATED_BYTES.fetch_add(layout.size() as u64, Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        unsafe { System.dealloc(pointer, layout) }
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCATED_BYTES.fetch_add(new_size as u64, Ordering::Relaxed);
        unsafe { System.realloc(pointer, layout, new_size) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        ALLOCATED_BYTES.fetch_add(layout.size() as u64, Ordering::Relaxed);
        unsafe { System.alloc_zeroed(layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// The flags a data frame has to carry: this transfer's retry semantics, declared by the sender.
/// The wire refuses a data frame that declares none.
fn data_flags() -> tenta_transport::FrameFlags {
    tenta_transport::FrameFlags::for_semantics(
        tenta_transport::transfer::SendSemanticsKind::Idempotent,
    )
}

#[test]
fn malformed_length_field_does_not_allocate() {
    let _measuring = MEASURING
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let served = identity(7, 70);
    let mut pair = connected(served, served, SECRET, SECRET).expect("authenticated");

    // A header sealed correctly in every respect except that it declares a payload of `u32::MAX`.
    // The seal is unkeyed, so a peer really can produce this; the length is the only thing wrong.
    let mut header = FrameHeader {
        protocol_version: LOCAL_PROTOCOL_VERSION,
        kind: FrameKind::Data,
        flags: data_flags(),
        epoch: 2,
        identity: served,
        transfer: 1,
        sequence: 0,
        total_frames: 1,
        payload_length: u32::MAX,
        idempotency: IdempotencyKey::from_bytes([1; 32]),
        payload_checksum: BlockChecksum::of(&[]),
    };
    let bytes = header.encode().expect("the header itself seals");
    write_raw(pair.client.stream_mut(), &bytes);

    // Measure only the receive. Everything before it — the sockets, the handshake, the vectors —
    // has already happened.
    let before = ALLOCATED_BYTES.load(Ordering::Relaxed);
    let refusal = pair
        .server
        .receive_transfer()
        .expect_err("u32::MAX is not a payload length");
    let after = ALLOCATED_BYTES.load(Ordering::Relaxed);
    let spent = after - before;

    assert_eq!(
        refusal.kind(),
        TransportErrorKind::PayloadTooLarge {
            declared: u64::from(u32::MAX),
            limit: MAX_FRAME_PAYLOAD_BYTES,
        }
    );
    assert_eq!(pair.server.exposed_payload_bytes(), 0);

    // The declared length is 4_294_967_295 bytes. The refusal is allowed a few hundred for the
    // boxed error and its cause chain; it is emphatically not allowed the buffer.
    assert!(
        spent < 4_096,
        "refusing a {}-byte declaration allocated {spent} bytes; the length was believed before it \
         was checked",
        u32::MAX
    );

    // The same measurement for the largest length that is *one over* the real limit, which is the
    // boundary a length check written with `>=` instead of `>` would get wrong.
    header.payload_length = u32::try_from(MAX_FRAME_PAYLOAD_BYTES + 1).expect("fits in u32");
    write_raw(pair.client.stream_mut(), &header.encode().expect("seals"));
    let before = ALLOCATED_BYTES.load(Ordering::Relaxed);
    let refusal = pair
        .server
        .receive_transfer()
        .expect_err("one over the limit");
    let spent = ALLOCATED_BYTES.load(Ordering::Relaxed) - before;
    assert_eq!(
        refusal.kind(),
        TransportErrorKind::PayloadTooLarge {
            declared: MAX_FRAME_PAYLOAD_BYTES + 1,
            limit: MAX_FRAME_PAYLOAD_BYTES,
        }
    );
    assert!(
        spent < 4_096,
        "one byte over the limit allocated {spent} bytes"
    );

    // And the control-plane limit, which is 256 times smaller and is the one a data-plane-sized
    // buffer would sail past.
    header.kind = FrameKind::Control;
    // A control frame carries no send semantics, and since 2026-08-24 the decoder says so: the
    // flags a data frame must set are flags a control frame must not. Cleared here so the refusal
    // under test is the length one and not that one.
    header.flags = tenta_transport::FrameFlags::NONE;
    header.payload_length = u32::try_from(MAX_FRAME_PAYLOAD_BYTES).expect("fits");
    write_raw(pair.client.stream_mut(), &header.encode().expect("seals"));
    let before = ALLOCATED_BYTES.load(Ordering::Relaxed);
    let refusal = pair
        .server
        .receive_control()
        .expect_err("a megabyte on the control plane");
    let spent = ALLOCATED_BYTES.load(Ordering::Relaxed) - before;
    assert!(matches!(
        refusal.kind(),
        TransportErrorKind::ControlPayloadTooLarge { .. }
    ));
    assert!(
        spent < 4_096,
        "a megabyte declared on the control plane allocated {spent} bytes"
    );
}

#[test]
fn a_legitimate_payload_does_allocate_which_is_what_makes_the_other_test_mean_something() {
    let _measuring = MEASURING
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    // The control for the measurement above. If the counter did not move for a real payload
    // either, the assertions in `malformed_length_field_does_not_allocate` would be vacuous.
    let served = identity(7, 70);
    let mut pair = connected(served, served, SECRET, SECRET).expect("authenticated");

    let payload = vec![0x5a_u8; 4_096];
    let idempotency = IdempotencyKey::derive(served, 1, &payload);
    let mut wire = Vec::new();
    for (sequence, block) in payload.chunks(64).enumerate() {
        let header = FrameHeader {
            protocol_version: LOCAL_PROTOCOL_VERSION,
            kind: FrameKind::Data,
            flags: data_flags(),
            epoch: 2,
            identity: served,
            transfer: 1,
            sequence: sequence as u64,
            total_frames: 64,
            payload_length: 64,
            idempotency,
            payload_checksum: BlockChecksum::of(block),
        };
        wire.extend_from_slice(&header.encode().expect("seals"));
        wire.extend_from_slice(block);
    }
    write_raw(pair.client.stream_mut(), &wire);

    let before = ALLOCATED_BYTES.load(Ordering::Relaxed);
    let received = pair.server.receive_transfer().expect("a valid transfer");
    let spent = ALLOCATED_BYTES.load(Ordering::Relaxed) - before;
    assert_eq!(received.bytes().len(), 4_096);
    assert!(
        spent >= 4_096,
        "delivering 4096 bytes allocated only {spent}; the counter is not measuring anything"
    );
}
