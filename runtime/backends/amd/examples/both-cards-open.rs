// =============================================================================
// File: both-cards-open.rs
// Description: Opens both frozen cards in one process and checks that they are two devices with two ledgers over one KFD, not one device seen twice.
// Example: cargo run --release -p tenta-backend-amd --features amd --example both-cards-open
// =============================================================================
//
// A development example. It is not in the measured binary's dependency closure and no production
// path reaches it.
//
// **Why this exists.** Until now `NativeContext` was opened once for the whole process: the first
// card to be asked for was the only card the process could ever address. Nothing said so — the
// second card's address space was already acquired at start-up and its render node already open —
// so the limit read as an architectural fact about the engine rather than as one cached value. It
// was one cached value.
//
// This is the check that it no longer is, and every sentence it prints is one it established:
//
// 1. the two cards differ in the four properties the two frozen cards differ in, and agree on the
//    silicon;
// 2. this process holds **one** `/dev/kfd` and **two** render nodes, which is the split the change
//    rests on — the KFD, the runtime enable and the two address-space acquires are the process's,
//    and everything else belongs to a card;
// 3. the resident ledgers are separate: an allocation charged to one card does not appear on the
//    other;
// 4. asking for a card again gives that same card back.
//
// It exits nonzero if any of them is false.

use std::io;
use tenta_backend_amd::discovery::Device;
use tenta_backend_amd::memory::{MemoryBuffer, MemoryKind};
use tenta_backend_amd::submit::NativeContext;

/// Small, and on the card: enough to move one ledger and no more.
const PROBE_BYTES: u64 = 16 << 20;

/// How many of this process's open file descriptors resolve to `prefix`.
///
/// Read off `/proc/self/fd` rather than asked of the context, because what is being checked is
/// exactly the thing the context does not expose: that opening the second card did not open a
/// second KFD.
///
/// A descriptor whose target has been deleted reads back as `"<path> (deleted)"`, which still
/// begins with the prefix and is still counted — deliberately: a held descriptor is held whatever
/// became of the node behind it, and held descriptors are what this counts.
fn open_descriptors(prefix: &str) -> io::Result<usize> {
    let mut held = 0;
    for entry in std::fs::read_dir("/proc/self/fd")? {
        let Ok(target) = std::fs::read_link(entry?.path()) else {
            continue;
        };
        if target.to_string_lossy().starts_with(prefix) {
            held += 1;
        }
    }
    Ok(held)
}

fn main() -> io::Result<()> {
    let first = NativeContext::open(Device::First)?;
    let second = NativeContext::open(Device::Second)?;

    for (device, context) in [(Device::First, &first), (Device::Second, &second)] {
        println!(
            "{:<6} bdf {}  gpu_id {:<6} location_id {:<5} render /dev/dri/renderD{:<4} opened_with {} bytes",
            format!("{device:?}"),
            context.profile().bdf,
            context.gpu_id(),
            context.profile().location_id,
            context.profile().drm_render_minor,
            context.opened_with()
        );
    }

    // The four properties the two frozen cards differ in, each one checked rather than printed.
    assert_ne!(first.profile().bdf, second.profile().bdf, "one BDF");
    assert_ne!(first.gpu_id(), second.gpu_id(), "one gpu_id");
    assert_ne!(
        first.profile().location_id,
        second.profile().location_id,
        "one location_id"
    );
    assert_ne!(
        first.profile().drm_render_minor,
        second.profile().drm_render_minor,
        "one render node"
    );
    // And the silicon they agree on, which is why they are interchangeable at all.
    assert_eq!(
        first.profile().gfx_target_version,
        second.profile().gfx_target_version,
        "the two frozen cards are not the same silicon"
    );

    // One KFD for the process, one render node per card.
    let kfd = open_descriptors("/dev/kfd")?;
    let render = open_descriptors("/dev/dri/renderD")?;
    println!("descriptors held: /dev/kfd {kfd}, render nodes {render}");
    assert_eq!(
        kfd, 1,
        "this process holds {kfd} descriptors on /dev/kfd, and both cards' opens should hold one"
    );
    assert_eq!(
        render, 2,
        "this process holds {render} render nodes, and two cards should hold two"
    );

    // One allocation, on the first card. The ledgers are per card, so the second must not move.
    let before = (
        first.resident().on_the_card(),
        second.resident().on_the_card(),
    );
    let buffer = MemoryBuffer::allocate(&first, PROBE_BYTES, MemoryKind::DeviceData)?;
    let after = (
        first.resident().on_the_card(),
        second.resident().on_the_card(),
    );
    println!(
        "ledger on the card: first {} -> {}, second {} -> {}",
        before.0, after.0, before.1, after.1
    );
    assert!(
        after.0 >= before.0 + PROBE_BYTES,
        "the first card's ledger did not count the allocation"
    );
    assert_eq!(
        after.1, before.1,
        "the second card's ledger counted the first card's allocation"
    );
    drop(buffer);

    // And the cache is per card, not per process: asking again gives the same card back.
    assert_eq!(
        NativeContext::open(Device::Second)?.gpu_id(),
        second.gpu_id()
    );
    assert_eq!(NativeContext::open(Device::First)?.gpu_id(), first.gpu_id());

    println!("both cards open in one process: four properties apart, one KFD, two ledgers");
    Ok(())
}
