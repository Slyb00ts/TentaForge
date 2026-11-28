// =============================================================================
// File: wmma-throughput.rs
// Description: Measures the sustained gfx1201 INT8 WMMA issue rate so prefill design targets rest on a measured peak rather than a vendor figure.
// Example: cargo run -p tenta-backend-amd --features amd --example wmma-throughput
// =============================================================================

use std::io;
use tenta_backend_amd::kernels::wmma::NativeWmmaThroughputRunner;

/// One `v_wmma_i32_16x16x16_iu8` performs 16*16*16 multiply-accumulates.
const OPERATIONS_PER_INSTRUCTION: f64 = 32.0 * 2.0;
const WAVES_PER_WORKGROUP: f64 = 8.0;
const INSTRUCTIONS_PER_ITERATION: f64 = 8.0;

fn main() -> io::Result<()> {
    let mut runner = NativeWmmaThroughputRunner::new()?;
    for (workgroups, iterations, dispatches) in [
        (512u32, 1024u32, 4u32),
        (1024, 1024, 4),
        (2048, 1024, 4),
        (2048, 4096, 4),
        (4096, 4096, 4),
        (4096, 8192, 2),
    ] {
        let elapsed = runner.run(workgroups, iterations, dispatches)?;
        let instructions = f64::from(workgroups)
            * WAVES_PER_WORKGROUP
            * f64::from(iterations)
            * INSTRUCTIONS_PER_ITERATION
            * f64::from(dispatches);
        let operations = instructions * OPERATIONS_PER_INSTRUCTION;
        let seconds = elapsed.as_secs_f64();
        println!(
            "valu_workgroups={workgroups} iterations={iterations} dispatches={dispatches} wall_ms={:.3} tops={:.2} cycles_per_instruction_per_simd={:.2}",
            seconds * 1.0e3,
            operations / seconds / 1.0e12,
            // 128 SIMDs at 2.35 GHz is the nominal issue capacity of this board.
            seconds * 2.35e9 * 128.0 / instructions,
        );
    }
    Ok(())
}
