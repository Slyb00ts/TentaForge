// =============================================================================
// File: vram-bandwidth.rs
// Description: Measures what the board's own memory can actually do, device to device, so a kernel's achieved rate can be compared with a measured ceiling instead of a number off a specification sheet.
// Example: cargo run --release -p tenta-backend-amd --features amd --example vram-bandwidth
// =============================================================================
//
// A development example. It is not in the measured binary's dependency closure and no production
// path reaches it.
//
// **Why this exists.** A decode step of a seven-billion-parameter model reads every weight once, so
// its floor is the memory system and nothing else. Saying it runs at "76% of peak" needs a peak, and
// the peak on a specification sheet is a number nobody on this machine measured — clock states, the
// board's own power limit and the access pattern all move it. This measures the ceiling with the
// same `Stage::Copy` kernel the state tier already uses, on the same board, in the same run.
//
// A copy reads and writes, so the traffic is twice the bytes moved. Both numbers are printed: the
// copy rate is what a state move gets, and the traffic rate is what the memory system is doing.

use std::io;
use std::time::Duration;
use tenta_backend_amd::kernels::chunk::{KV_ELEMENTS, NativePrefillEngine, ProgramShape};
use tenta_backend_amd::memory::{MemoryBuffer, MemoryKind};
use tenta_backend_amd::submit::NativeContext;

const LAYERS: usize = 1;
const HIDDEN: usize = 4096;
const QUERY_HEADS: usize = 32;
const FEED_FORWARD: usize = 14_336;
const RMS_EPSILON: f32 = 1.0e-5;
const POSITIONS: usize = 256;

/// Sizes swept, in mebibytes. Small ones sit in cache and say nothing about memory; the large ones
/// are the answer.
const SIZES: [usize; 4] = [64, 256, 512, 1024];

/// Repeats, best of. The board's clock leaves idle over the first pass, so it is thrown away.
const REPEATS: usize = 6;

fn rate(bytes: usize, elapsed: Duration) -> f64 {
    let nanos = elapsed.as_nanos();
    if nanos == 0 {
        return f64::INFINITY;
    }
    (bytes as f64) / (nanos as f64)
}

fn main() -> io::Result<()> {
    let context = NativeContext::open_primary()?;
    let shape = ProgramShape {
        query_heads: QUERY_HEADS,
        hidden: HIDDEN,
        kv_elements: KV_ELEMENTS,
    };
    // The engine is opened only for its code objects and its queue; this example dispatches the flat
    // copy and nothing else, so the cache and the weight arena are nominal.
    let mut engine = NativePrefillEngine::with_cache(
        1 << 20,
        LAYERS,
        1,
        POSITIONS,
        RMS_EPSILON,
        FEED_FORWARD,
        shape,
    )?;
    println!("vram-bandwidth board=device-local repeats={REPEATS} best-of");
    for mib in SIZES {
        let bytes = mib * 1024 * 1024;
        let source = MemoryBuffer::allocate(&context, bytes as u64, MemoryKind::DeviceData)?;
        let destination = MemoryBuffer::allocate(&context, bytes as u64, MemoryKind::DeviceData)?;
        let mut best = Duration::MAX;
        for _ in 0..REPEATS {
            let elapsed = engine.copy_flat(destination.va(), source.va(), bytes)?;
            best = best.min(elapsed);
        }
        println!(
            "vram-bandwidth size_mib={mib} micros={} copy_gb_s={:.1} traffic_gb_s={:.1}",
            best.as_micros(),
            rate(bytes, best),
            rate(bytes * 2, best),
        );
    }
    Ok(())
}
