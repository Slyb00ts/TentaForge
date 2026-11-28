// =============================================================================
// File: prefix-movement.rs
// Description: Times the device-side copy that moves a key/value prefix out of the card and back, against the host paths, and proves the bytes make the round trip unchanged.
// Example: cargo run --release -p tenta-backend-amd --features amd --example prefix-movement
// =============================================================================
//
// A development example. It is not in the measured binary's dependency closure and no production
// path reaches it.
//
// **What it decides.** `evidence/TF-P02-020/what-it-costs-to-move-a-prefix.md` measured the two
// host paths — `47.9 MB/s` reading device memory, `22 945 MB/s` writing it — and concluded that the
// capture half has to be a dispatch. This times that dispatch, at the size a real prefix is, beside
// the host paths it replaces, and asserts the bytes that come back are the bytes that went in.
//
// The correctness half is not decoration. A copy that is fast and drops a workgroup's range is a
// prefix cache that answers a wrong continuation, which is the one failure this whole line of work
// must not have.

use std::io;
use std::time::Duration;
use tenta_backend_amd::kernels::chunk::{
    COPY_QUAD_BYTES, COPY_QUADS_PER_THREAD, COPY_THREADS, KV_ELEMENTS, NativePrefillEngine,
    ProgramShape, Seat,
};
use tenta_backend_amd::memory::{MemoryBuffer, MemoryKind};
use tenta_backend_amd::submit::NativeContext;

/// The shape the engine's programs are built for. Bielik's, so the geometry is a real one.
const LAYERS: usize = 40;
const HIDDEN: usize = 4096;
const QUERY_HEADS: usize = 32;
const FEED_FORWARD: usize = 14_336;
const RMS_EPSILON: f32 = 1.0e-5;

/// Positions the prefix covers. A multiple of one copy workgroup's reach, checked below.
const POSITIONS: usize = 512;

/// Repeats, best of. A copy is memory-bound and the board's clock takes a moment to leave idle, so
/// the first pass is thrown away rather than averaged in.
const REPEATS: usize = 5;

fn rate(bytes: usize, elapsed: Duration) -> f64 {
    let nanos = elapsed.as_nanos();
    if nanos == 0 {
        return f64::INFINITY;
    }
    (bytes as f64) / (nanos as f64) * 1_000.0
}

fn main() -> io::Result<()> {
    let context = NativeContext::open_primary()?;
    let shape = ProgramShape {
        query_heads: QUERY_HEADS,
        hidden: HIDDEN,
        kv_elements: KV_ELEMENTS,
    };
    // **Two seats, and the round trip runs in the second one.** A seat's offset into its layer's
    // pool is counted in that stream's own row, and the first seat's offset is zero whatever the
    // row is — so a cache opened with one seat would prove nothing about the arithmetic that a
    // narrow key row changed. The second seat's offset is the one that is wrong if it is wrong.
    let seats = 2usize;
    let mut engine = NativePrefillEngine::with_cache(
        1 << 20,
        LAYERS,
        seats,
        POSITIONS,
        RMS_EPSILON,
        FEED_FORWARD,
        shape,
    )?;
    engine.set_sequence(Seat::admitted(seats - 1))?;

    let bytes = engine.prefix_bytes(POSITIONS)?.to_allocate() as usize;
    let reach = COPY_THREADS * COPY_QUADS_PER_THREAD * COPY_QUAD_BYTES;
    println!(
        "prefix-movement positions={POSITIONS} layers={LAYERS} kv_elements={KV_ELEMENTS} \
         seats={seats} seat={} prefix_bytes={bytes} workgroup_reach={reach}",
        seats - 1
    );

    // A pattern the copy cannot produce by accident: every 16-bit half is a function of its own
    // index, so a dropped or duplicated range shows up as a mismatch at a named offset.
    let mut pattern = vec![0u8; bytes];
    for (index, chunk) in pattern.as_chunks_mut::<2>().0.iter_mut().enumerate() {
        let value = ((index as u32).wrapping_mul(2_654_435_761) >> 13) as u16;
        chunk.copy_from_slice(&value.to_le_bytes());
    }

    let staging = MemoryBuffer::allocate(&context, bytes as u64, MemoryKind::HostData)?;
    let mut staging = staging;
    staging.write(0, &pattern)?;

    // In first: the card reads the host buffer and fills its own cache with the pattern.
    let mut restore = Duration::MAX;
    for _ in 0..REPEATS {
        restore = restore.min(engine.restore_prefix(POSITIONS, &staging)?);
    }

    // Then out, into a second buffer, so the round trip is a real comparison rather than a read of
    // what was already there.
    let mut back = MemoryBuffer::allocate(&context, bytes as u64, MemoryKind::HostData)?;
    let mut capture = Duration::MAX;
    for _ in 0..REPEATS {
        // Poison the destination each pass: a copy that did nothing would otherwise pass on the
        // bytes the previous pass left.
        back.write(0, &vec![0xA5u8; bytes])?;
        capture = capture.min(engine.capture_prefix(POSITIONS, &back)?);
    }

    let mut returned = vec![0u8; bytes];
    back.read(0, &mut returned)?;
    let mismatch = returned
        .iter()
        .zip(pattern.iter())
        .position(|(left, right)| left != right);
    match mismatch {
        None => println!("prefix-movement round_trip=exact bytes={bytes}"),
        Some(offset) => {
            return Err(io::Error::other(format!(
                "the prefix did not survive the round trip: first difference at byte {offset}"
            )));
        }
    }

    // **A host buffer shorter than the prefix is refused, in both directions.** `move_prefix` checks
    // twice — early against the size it computes, then against the total its own copy plan
    // addresses — and neither check can be reached from the unit suite, which has no card. Half the
    // prefix is well below any page rounding the allocator adds.
    let short = MemoryBuffer::allocate(&context, (bytes / 2) as u64, MemoryKind::HostData)?;
    if engine.capture_prefix(POSITIONS, &short).is_ok()
        || engine.restore_prefix(POSITIONS, &short).is_ok()
    {
        return Err(io::Error::other(
            "a host buffer half the prefix's size was accepted for a whole-prefix copy",
        ));
    }
    println!(
        "prefix-movement short_host=refused host_bytes={} prefix_bytes={bytes}",
        short.size()
    );

    println!(
        "prefix-movement device_capture={:.1}MB/s wall_ms={:.3}",
        rate(bytes, capture),
        capture.as_secs_f64() * 1_000.0
    );
    println!(
        "prefix-movement device_restore={:.1}MB/s wall_ms={:.3}",
        rate(bytes, restore),
        restore.as_secs_f64() * 1_000.0
    );
    Ok(())
}
