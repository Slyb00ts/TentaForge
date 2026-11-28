// =============================================================================
// File: wmma-rate.rs
// Description: Measures the sustained gfx1201 issue rate of the FP16, FP8 (e4m3 x e4m3) and INT8 16x16x16 WMMA instructions with the same grid and four independent accumulator chains, the instruction-level half of TF-P02-095 S4's FP8-versus-FP16 prefill decision.
// Example: cargo run --release -p tenta-backend-amd --features amd --example wmma-rate
// =============================================================================

//! **A probe, not a gate.** Every instruction is a 16 x 16 x 16 matrix product, 4096
//! multiply-accumulates; the figure printed is multiply-accumulates times two a second.

use std::io;
use tenta_backend_amd::emitter::Emitter;
use tenta_backend_amd::kernels::wmma::NativeWmmaThroughputRunner;

const FLOPS_PER_INSTRUCTION: f64 = 16.0 * 16.0 * 16.0 * 2.0;
const WAVES_PER_WORKGROUP: f64 = 8.0;
const INSTRUCTIONS_PER_ITERATION: f64 = 4.0;

fn main() -> io::Result<()> {
    let emitter = Emitter::gfx1201();
    let probes = [
        ("f16", emitter.emit_wmma_rate_f16()),
        ("fp8", emitter.emit_wmma_rate_fp8()),
        ("iu8", emitter.emit_wmma_throughput()),
    ];
    for (name, module) in probes {
        let module = module.map_err(|error| io::Error::other(format!("{error:?}")))?;
        let mut runner = NativeWmmaThroughputRunner::with_module(module)?;
        runner.run(1024, 1024, 2)?;
        let mut best = f64::MAX;
        let (workgroups, iterations, dispatches) = (4096u32, 4096u32, 4u32);
        for _ in 0..3 {
            best = best.min(
                runner
                    .run(workgroups, iterations, dispatches)?
                    .as_secs_f64(),
            );
        }
        let instructions = f64::from(workgroups)
            * WAVES_PER_WORKGROUP
            * f64::from(iterations)
            * INSTRUCTIONS_PER_ITERATION
            * f64::from(dispatches);
        println!(
            "wmma-rate instruction={name} instructions={instructions:.3e} ms={:.2} tflops={:.1} cycles_per_instruction_per_simd={:.2}",
            best * 1e3,
            instructions * FLOPS_PER_INSTRUCTION / best / 1e12,
            best * 2.35e9 * 128.0 / instructions
        );
    }
    Ok(())
}
