// =============================================================================
// File: bandwidth.rs
// Description: Diagnostic: how fast this device streams a large buffer through plain wide loads, per threadgroup shape and bytes in flight, to bound what a weight GEMV can reach.
// Example: cargo run --release -p tenta-backend-apple-gpu --features apple-gpu --example bandwidth
// =============================================================================
//! **Diagnostic, not a gate result.**

use std::process::ExitCode;

use tenta_backend_apple_gpu::device::{MetalBinding, MetalDevice, MetalDispatch};

const SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;
// Each thread reads LOADS uint4 (16 B) per iteration, coalesced across the SIMD group.
template <uint LOADS>
kernel void stream(device const uint4 *data [[buffer(0)]],
                   device uint *sink [[buffer(1)]],
                   constant uint &iterations [[buffer(2)]],
                   uint index [[thread_position_in_grid]],
                   uint threads [[threads_per_grid]]) {
    uint4 acc = uint4(0);
    for (uint i = 0; i < iterations; ++i) {
        #pragma unroll
        for (uint l = 0; l < LOADS; ++l) {
            ulong at = (ulong(i) * LOADS + l) * threads + index;
            acc ^= data[at];
        }
    }
    if ((acc.x ^ acc.y ^ acc.z ^ acc.w) == 0x12345678u) sink[0] = 1;
}
template [[host_name("stream1")]] kernel void stream<1>(device const uint4*, device uint*, constant uint&, uint, uint);
template [[host_name("stream2")]] kernel void stream<2>(device const uint4*, device uint*, constant uint&, uint, uint);
template [[host_name("stream4")]] kernel void stream<4>(device const uint4*, device uint*, constant uint&, uint, uint);
template [[host_name("stream8")]] kernel void stream<8>(device const uint4*, device uint*, constant uint&, uint, uint);
"#;

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("bandwidth: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), String> {
    let device = MetalDevice::open_default().map_err(|e| e.to_string())?;
    let library = device.compile(SOURCE).map_err(|e| e.to_string())?;
    let bytes: usize = 4 << 30;
    let mut data = device.allocate(bytes).map_err(|e| e.to_string())?;
    for (i, b) in data.as_bytes_mut().iter_mut().enumerate().step_by(4096) {
        *b = i as u8;
    }
    let mut sink = device.allocate(16).map_err(|e| e.to_string())?;
    for loads in [1_usize, 2, 4, 8] {
        let pipeline = device
            .pipeline(&library, &format!("stream{loads}"))
            .map_err(|e| e.to_string())?;
        for threads_per_group in [128_usize, 256, 512, 1024] {
            for grid_threads in [1_usize << 16, 1 << 18, 1 << 20] {
                let per_iteration = grid_threads * 16 * loads;
                let iterations = (bytes / per_iteration) as u32;
                if iterations == 0 {
                    continue;
                }
                let moved = iterations as usize * per_iteration;
                let mut best = f64::MAX;
                for _ in 0..4 {
                    // SAFETY: the grid reads `iterations * loads * grid_threads` 16-byte words,
                    // which `iterations` keeps inside the 4 GiB buffer; the sink is written at
                    // word zero.
                    #[allow(unsafe_code)]
                    let dispatch = unsafe {
                        MetalDispatch::unchecked(
                            &pipeline,
                            vec![
                                MetalBinding::Read(&data),
                                MetalBinding::Write(&mut sink),
                                MetalBinding::Inline(iterations.to_le_bytes().to_vec()),
                            ],
                            [grid_threads / threads_per_group, 1, 1],
                            [threads_per_group, 1, 1],
                        )
                    };
                    let report = device.run(&[dispatch]).map_err(|e| e.to_string())?;
                    best = best.min(report.gpu_seconds);
                }
                println!(
                    "loads={loads} tg={threads_per_group} grid={grid_threads}: {:.0} GB/s",
                    moved as f64 / best / 1e9
                );
            }
        }
    }
    Ok(())
}
