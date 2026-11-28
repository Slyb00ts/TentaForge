// =============================================================================
// File: state-movement-cost.rs
// Description: What it costs the host to move a key/value prefix off the card and back, on every path this build has, so a tiering plan is made against a measured number rather than an assumed one.
// Example: cargo run --release -p tenta-backend-amd --features amd --example state-movement-cost
// =============================================================================
//
// A development example. It is not in the measured binary's dependency closure and no production
// path reaches it.
//
// **The question it answers.** A host tier for the prefix cache — RAM, then NVMe, then a shared
// store between engines — needs one primitive: getting a prefix's key and value bytes off the card
// and back. Every tier above it is a place to put the bytes, and none of them is worth building if
// the primitive costs more than recomputing the prefill it saves.
//
// `evidence/TF-P02-038/summary.md` already records `19`–`95 MB/s` for a host read across the PCIe
// aperture, measured on a 128 KiB logit row. A prefix is three orders of magnitude larger and is
// read once rather than per step, so the question is whether a large sequential read does better.
// This measures it, on both memory kinds, in both directions, at the size a real prefix is.
//
// What it deliberately does **not** measure: a copy engine. This build creates one queue type —
// `KFD_QUEUE_TYPE_COMPUTE_AQL` — and has no SDMA ring, so there is no device-side copy to time.
// Whether one is needed is exactly what these numbers decide.

use std::hint::black_box;
use std::io;
use std::time::Instant;
use tenta_backend_amd::memory::{MemoryBuffer, MemoryKind};
use tenta_backend_amd::submit::NativeContext;

/// The bytes one layer of one seat's key or value cache spans, for `bielik-7b` at 512 positions.
///
/// `512 positions * KV_ELEMENTS * 2 bytes`, and `KV_ELEMENTS` is the engine's own constant. Named
/// here rather than imported because this example is about the *medium*, not about the engine: it
/// times a block of this size whatever produced it.
const LAYER_BYTES: usize = 512 * 1024 * 2;

/// How many such blocks a whole prefix of one seat is: forty layers, key and value.
const BLOCKS_PER_PREFIX: usize = 40 * 2;

/// Rounds a duration into the unit a tiering decision is made in.
fn rate(bytes: usize, nanos: u128) -> f64 {
    if nanos == 0 {
        return f64::INFINITY;
    }
    (bytes as f64) / (nanos as f64) * 1_000.0
}

fn main() -> io::Result<()> {
    let context = NativeContext::open_primary()?;
    println!(
        "state-movement-cost block_bytes={LAYER_BYTES} blocks_per_prefix={BLOCKS_PER_PREFIX} \
         prefix_bytes={}",
        LAYER_BYTES * BLOCKS_PER_PREFIX
    );

    // **What it costs to get a buffer at all.** A tier that allocates one per prefix pays this on
    // every park and every recall, and it is not obviously small: a KFD allocation is a map through
    // the driver, not a `malloc`.
    for bytes in [LAYER_BYTES, LAYER_BYTES * 80] {
        let mut allocate = u128::MAX;
        for _ in 0..3 {
            let started = Instant::now();
            let buffer = MemoryBuffer::allocate(&context, bytes as u64, MemoryKind::HostData)?;
            allocate = allocate.min(started.elapsed().as_nanos());
            black_box(&buffer);
        }
        println!(
            "state-movement-cost allocate_host bytes={bytes} ms={:.2}",
            allocate as f64 / 1_000_000.0
        );
    }

    for kind in [MemoryKind::DeviceData, MemoryKind::HostData] {
        let mut buffer = MemoryBuffer::allocate(&context, LAYER_BYTES as u64, kind)?;
        let source: Vec<u8> = (0..LAYER_BYTES).map(|index| (index % 251) as u8).collect();
        buffer.write(0, &source)?;
        let mut into = vec![0u8; LAYER_BYTES];

        // One warm pass that is not counted, so a first-touch page fault is not read as bandwidth.
        buffer.read(0, &mut into)?;

        let mut read_nanos = u128::MAX;
        let mut write_nanos = u128::MAX;
        for _ in 0..5 {
            let started = Instant::now();
            buffer.read(0, &mut into)?;
            read_nanos = read_nanos.min(started.elapsed().as_nanos());
            black_box(&into);

            let started = Instant::now();
            buffer.write(0, &source)?;
            write_nanos = write_nanos.min(started.elapsed().as_nanos());
        }
        assert_eq!(into, source, "the medium did not answer what was written");

        let read_rate = rate(LAYER_BYTES, read_nanos);
        let write_rate = rate(LAYER_BYTES, write_nanos);
        let prefix_read_ms = (read_nanos * BLOCKS_PER_PREFIX as u128) as f64 / 1_000_000.0;
        let prefix_write_ms = (write_nanos * BLOCKS_PER_PREFIX as u128) as f64 / 1_000_000.0;
        println!(
            "state-movement-cost kind={kind:?} host_read={read_rate:.1}MB/s \
             host_write={write_rate:.1}MB/s whole_prefix_out={prefix_read_ms:.1}ms \
             whole_prefix_in={prefix_write_ms:.1}ms"
        );
    }
    Ok(())
}
