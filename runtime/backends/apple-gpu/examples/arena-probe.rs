// =============================================================================
// File: arena-probe.rs
// Description: Diagnostic: whether a pool arena could be cut once at its whole address range on this device: what
//              Metal and the system count for shared buffers nobody has touched, whether a pass that binds a buffer
//              commits all of it, and whether pages of a live shared buffer can be given back in place.
// Example: cargo run --release -p tenta-backend-apple-gpu --features apple-gpu --example arena-probe
// =============================================================================
//! **Diagnostic, not a gate result, and no engine reads it** (ADR-0069 on the Apple GPU, the open probe of
//! `evidence/TF-P02-104/adr0069-apple-adoption-plan-20261120.md` section 2.3). Three questions:
//!
//! 1. Does the device take shared buffers whose lengths together pass what the pool could ever hold, and what do
//!    `currentAllocatedSize` and the process's physical footprint count for a buffer nobody touched?
//! 2. Does a pass that binds such a buffer and reads a few words of it commit the whole buffer?
//! 3. Can pages of a live shared buffer be given back in place (`madvise` on its contents), and what does the
//!    host and a kernel read there afterwards?
//!
//! Every buffer is made through the device's own road, so its ledger holds each request to the device's room: the
//! probe stops where that refuses and says so.

use std::process::ExitCode;

use tenta_backend_apple_gpu::capability::process_footprint_bytes;
use tenta_backend_apple_gpu::device::{MetalBinding, MetalBuffer, MetalDevice, MetalDispatch};

const SOURCE: &str = r"
#include <metal_stdlib>
using namespace metal;
kernel void sum_words(device const uint *data [[buffer(0)]],
                      device atomic_uint *sink [[buffer(1)]],
                      constant ulong &first [[buffer(2)]],
                      uint index [[thread_position_in_grid]]) {
    atomic_fetch_add_explicit(&sink[0], data[first + index], memory_order_relaxed);
}
";

const GIB: usize = 1 << 30;
const MIB: f64 = (1_u64 << 20) as f64;
/// One arena of the 27B's whole table: 2^17 blocks of 32 KiB.
const ARENA: usize = 4 * GIB;
/// The words a pass reads.
const WORDS: usize = 1024;

unsafe extern "C" {
    fn madvise(address: *mut std::ffi::c_void, length: usize, advice: i32) -> i32;
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("arena-probe: {error}");
            ExitCode::FAILURE
        }
    }
}

fn figures(device: &MetalDevice, label: &str) {
    println!(
        "{label}: device_allocated_mib={:.1} device_free_mib={:.1} footprint_mib={:.1}",
        device.device_allocated_bytes() as f64 / MIB,
        device.free_bytes() as f64 / MIB,
        process_footprint_bytes().unwrap_or(0) as f64 / MIB
    );
}

/// The sum a pass reads of `WORDS` words of `data` from word `first`.
fn sum_on_device(
    device: &MetalDevice,
    pipeline: &tenta_backend_apple_gpu::device::MetalPipeline,
    data: &MetalBuffer,
    first: u64,
) -> Result<u32, String> {
    let mut sink = device.allocate(16).map_err(|e| e.to_string())?;
    sink.as_bytes_mut().fill(0);
    // SAFETY: the grid reads `WORDS` words from `first`, which every caller keeps inside `data`; the sink is one
    // word.
    #[allow(unsafe_code)]
    let dispatch = unsafe {
        MetalDispatch::unchecked(
            pipeline,
            vec![
                MetalBinding::Read(data),
                MetalBinding::Write(&mut sink),
                MetalBinding::Inline(first.to_le_bytes().to_vec()),
            ],
            [WORDS / 256, 1, 1],
            [256, 1, 1],
        )
    };
    device.run(&[dispatch]).map_err(|e| e.to_string())?;
    let bytes = sink.as_bytes();
    Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

fn run() -> Result<(), String> {
    let device = MetalDevice::open_default().map_err(|e| e.to_string())?;
    let library = device.compile(SOURCE).map_err(|e| e.to_string())?;
    let pipeline = device
        .pipeline(&library, "sum_words")
        .map_err(|e| e.to_string())?;
    figures(&device, "start");

    // 1. buffers nobody touches
    let mut arenas = Vec::new();
    let mut refused = None;
    for count in 1..=48_usize {
        match device.allocate(ARENA) {
            Ok(buffer) => arenas.push(buffer),
            Err(error) => {
                refused = Some(error.to_string());
                break;
            }
        }
        if count % 8 == 0 {
            figures(
                &device,
                &format!("untouched arenas={count} lengths_gib={}", count * 4),
            );
        }
    }
    figures(
        &device,
        &format!(
            "untouched arenas={} lengths_gib={} refused={}",
            arenas.len(),
            arenas.len() * 4,
            refused.as_deref().unwrap_or("none")
        ),
    );
    // 3a. an arena no pass has bound: touch one GiB from the host, then give it back in place
    let page = 16_384;
    if let Some(unbound) = arenas.get_mut(1) {
        for (name, advice) in [
            ("MADV_FREE_REUSABLE", 7),
            ("MADV_DONTNEED", 4),
            ("MADV_FREE", 5),
        ] {
            for byte in unbound.as_bytes_mut()[..GIB].iter_mut().step_by(page) {
                *byte = 0x5a;
            }
            figures(&device, &format!("never bound, {name}: one GiB touched"));
            let address = unbound
                .as_bytes_mut()
                .as_mut_ptr()
                .cast::<std::ffi::c_void>();
            // SAFETY: the first GiB of a live buffer of four, page-aligned; the bytes are read again only to see
            // what they hold.
            #[allow(unsafe_code)]
            let answered = unsafe { madvise(address, GIB, advice) };
            let on_host = unbound.as_bytes()[0];
            figures(
                &device,
                &format!(
                    "never bound, {name}: advised rc={answered} host_byte_after={on_host:#04x}"
                ),
            );
        }
    }
    let Some(arena) = arenas.first_mut() else {
        return Err("no arena was made".to_owned());
    };

    // 2. a pass that binds an untouched arena and reads a few words of it, far in
    let far = (2 * GIB / 4) as u64;
    let sum = sum_on_device(&device, &pipeline, arena, far)?;
    figures(
        &device,
        &format!("after a pass read {WORDS} words at 2 GiB of an untouched arena (sum={sum})"),
    );

    // 3b. the arena a pass bound: touch one GiB, then give it back in place
    let touch = |arena: &mut MetalBuffer, value: u8| {
        for byte in arena.as_bytes_mut()[..GIB].iter_mut().step_by(page) {
            *byte = value;
        }
    };
    for (name, advice) in [
        ("MADV_DONTNEED", 4),
        ("MADV_FREE", 5),
        ("MADV_FREE_REUSABLE", 7),
        ("MADV_PAGEOUT", 10),
    ] {
        touch(arena, 0x5a);
        figures(&device, &format!("{name}: one GiB touched"));
        let address = arena.as_bytes_mut().as_mut_ptr().cast::<std::ffi::c_void>();
        // SAFETY: the range is the first GiB of a live buffer of four, page-aligned (a shared buffer's contents
        // start on a page), and the advice asks the system to drop its pages; the bytes are read again below only
        // to see what they hold.
        #[allow(unsafe_code)]
        let answered = unsafe { madvise(address, GIB, advice) };
        let errno = std::io::Error::last_os_error();
        figures(
            &device,
            &format!(
                "{name}: advised rc={answered}{}",
                if answered == 0 {
                    String::new()
                } else {
                    format!(" ({errno})")
                }
            ),
        );
        let on_device = sum_on_device(&device, &pipeline, arena, 0)?;
        let on_host = arena.as_bytes()[0];
        figures(
            &device,
            &format!(
                "{name}: read back host_byte={on_host:#04x} device_sum_of_{WORDS}_words={on_device:#x}"
            ),
        );
    }
    drop(arenas);
    figures(&device, "arenas dropped");
    std::thread::sleep(std::time::Duration::from_secs(3));
    figures(&device, "three seconds later");
    Ok(())
}
