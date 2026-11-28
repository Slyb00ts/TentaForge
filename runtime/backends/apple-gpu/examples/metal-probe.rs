// =============================================================================
// File: metal-probe.rs
// Description: Diagnostic probe: device identity, ledger against the device counter, Q4_K
//              matrix-vector and matrix-matrix timing.
// Example: cargo run --release -p tenta-backend-apple-gpu --features apple-gpu --example metal-probe
// =============================================================================
//! **Diagnostic, not a gate result.** The timings run one kernel outside the serving path, so they
//! say what a kernel streams or computes, not what the engine serves.

use std::process::ExitCode;

use tenta_backend_apple_gpu::device::MetalDevice;
use tenta_backend_apple_gpu::error::MetalError;
use tenta_backend_apple_gpu::kernels::KernelSet;
use tenta_backend_apple_gpu::shape::{BlockFormat, GemmShape, GemvShape};

/// The Qwen 3.8 27B projections a decode step streams, rows by columns.
const SHAPES: [(&str, u32, u32); 3] = [
    ("attention-output", 5_120, 6_144),
    ("ffn-gate", 17_408, 5_120),
    ("ffn-down", 5_120, 17_408),
];
const SAMPLES: usize = 31;
/// Prompt tokens of the matrix-matrix timing: one prefill chunk.
const PREFILL_TOKENS: u32 = 512;
const WARMUP: usize = 5;

fn main() -> ExitCode {
    match probe() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("metal-probe: {error}");
            ExitCode::FAILURE
        }
    }
}

fn probe() -> Result<(), MetalError> {
    let device = MetalDevice::open_default()?;
    let identity = device.identity();
    println!(
        "device name=\"{}\" registry_id={:#x} apple_family={} unified_memory={} \
         recommended_working_set_bytes={} max_buffer_bytes={} max_threadgroup_memory_bytes={}",
        identity.name,
        identity.registry_id,
        identity
            .apple_family
            .map_or_else(|| "none".to_owned(), |family| family.to_string()),
        identity.unified_memory,
        identity.recommended_working_set_bytes,
        identity.max_buffer_bytes,
        identity.max_threadgroup_memory_bytes,
    );
    let kernels = KernelSet::compile(&device)?;

    for (name, rows, columns) in SHAPES {
        let shape = GemvShape::new(BlockFormat::Q4K, rows, columns)?;
        let device_before = device.device_allocated_bytes();
        let ledger_before = device.ledger();
        let mut weights = device.allocate(shape.weight_bytes())?;
        // Deterministic, nonzero, finite: every block's two fp16 scales are 2^-6.
        for (index, byte) in weights.as_bytes_mut().iter_mut().enumerate() {
            *byte = match index % 144 {
                0 | 2 => 0x00,
                1 | 3 => 0x24,
                other => (other as u8).wrapping_mul(37),
            };
        }
        let mut input = device.allocate(shape.input_bytes())?;
        for (index, word) in input
            .as_bytes_mut()
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .enumerate()
        {
            word.copy_from_slice(&((index % 17) as f32 / 17.0 - 0.5).to_le_bytes());
        }
        let mut output = device.allocate(shape.output_bytes())?;
        let ledger = device.ledger();
        let consistent = device.device_allocated_bytes() - device_before
            == ledger.allocated_bytes - ledger_before.allocated_bytes;

        // The engines' products read a half copy of the input, made once.
        let mut input_half = device.allocate(shape.input_bytes() / 2)?;
        device.run(&[kernels.convert_f16(columns, &input, &mut input_half)?])?;
        let mut seconds = Vec::with_capacity(SAMPLES);
        for sample in 0..WARMUP + SAMPLES {
            let report = device.run(&[kernels.gemv_nax_decode(
                shape,
                1,
                &weights,
                &input_half,
                &mut output,
            )?])?;
            if sample >= WARMUP {
                seconds.push(report.gpu_seconds);
            }
        }
        seconds.sort_by(f64::total_cmp);
        let median = seconds[SAMPLES / 2];
        let streamed = shape.weight_bytes() + shape.input_bytes() + shape.output_bytes();
        println!(
            "q4_k_gemv shape={name} rows={rows} columns={columns} weight_bytes={} \
             ledger_allocated_bytes={} consistent={consistent} samples={SAMPLES} \
             median_gpu_us={:.1} min_gpu_us={:.1} max_gpu_us={:.1} median_gb_per_s={:.1} label=diagnostic",
            shape.weight_bytes(),
            ledger.allocated_bytes,
            median * 1e6,
            seconds[0] * 1e6,
            seconds[SAMPLES - 1] * 1e6,
            streamed as f64 / median / 1e9,
        );

        let prefill = GemmShape::new(BlockFormat::Q4K, PREFILL_TOKENS, rows, columns)?;
        let mut prompt = device.allocate(prefill.input_bytes())?;
        for (index, word) in prompt
            .as_bytes_mut()
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .enumerate()
        {
            word.copy_from_slice(&((index % 23) as f32 / 23.0 - 0.5).to_le_bytes());
        }
        let mut prompt_half = device.allocate(prefill.input_bytes() / 2)?;
        device.run(&[kernels.convert_f16(
            PREFILL_TOKENS * columns,
            &prompt,
            &mut prompt_half,
        )?])?;
        let mut projected = device.allocate(prefill.output_bytes())?;
        let mut seconds = Vec::with_capacity(SAMPLES);
        for sample in 0..WARMUP + SAMPLES {
            let report = device.run(&[kernels.gemm_mpp_f16(
                prefill,
                &weights,
                &prompt_half,
                &mut projected,
            )?])?;
            if sample >= WARMUP {
                seconds.push(report.gpu_seconds);
            }
        }
        seconds.sort_by(f64::total_cmp);
        let median = seconds[SAMPLES / 2];
        let operations = 2.0 * f64::from(PREFILL_TOKENS) * f64::from(rows) * f64::from(columns);
        println!(
            "q4_k_gemm shape={name} tokens={PREFILL_TOKENS} rows={rows} columns={columns} \
             samples={SAMPLES} median_gpu_us={:.1} min_gpu_us={:.1} median_gflops={:.1} \
             median_tokens_per_s={:.0} label=diagnostic",
            median * 1e6,
            seconds[0] * 1e6,
            operations / median / 1e9,
            f64::from(PREFILL_TOKENS) / median,
        );
    }
    Ok(())
}
