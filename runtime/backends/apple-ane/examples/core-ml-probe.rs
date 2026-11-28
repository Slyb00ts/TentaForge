// =============================================================================
// File: core-ml-probe.rs
// Description: Diagnostic timing of one Rust-written Core ML linear under each compute unit; not a gate.
// Example: cargo run --release -p tenta-backend-apple-ane --features apple-ane --example core-ml-probe
// =============================================================================
//! Writes a 5120→5120 fp16 linear (the Qwen 3.8 27B attention projection's shape) at sequence
//! lengths 1 and 128, compiles it, and times load and prediction through this crate's path under
//! each compute unit. Diagnostic only: one operation outside any serving path, on a shared machine,
//! and each timed prediction includes the host side: allocating the input array, converting f32 to
//! f16, the strided copies in and out, and widening the output.

use std::time::Instant;

use tenta_backend_apple_ane::model::{CoreMlCompiledModel, CoreMlModel};
use tenta_backend_apple_ane::program::{CoreMlArrayType, CoreMlComputeUnits, CoreMlLinearProgram};

const FEATURES: usize = 5120;
const WARMUP: usize = 3;
const SAMPLES: usize = 30;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut state = 75u64;
    let mut draw = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        // A value in [-1, 1), scaled below.
        f32::from(u16::try_from(state >> 48).expect("16 bits")) / 32_768.0 - 1.0
    };
    let scale = 1.0 / (FEATURES as f32).sqrt();
    let weights: Vec<f32> = (0..FEATURES * FEATURES).map(|_| draw() * scale).collect();
    let directory =
        std::env::temp_dir().join(format!("tenta-core-ml-probe-{}", std::process::id()));
    std::fs::create_dir_all(&directory)?;
    // Rust-written models with inline weights, then any `PATH:SEQUENCE` arguments: models with the
    // same input `x` [SEQUENCE, 5120] and output `y`, e.g. the spike's blob-weight `.mlpackage`s.
    let mut models: Vec<(String, usize, std::path::PathBuf)> = Vec::new();
    for sequence in [1usize, 128] {
        let program = CoreMlLinearProgram::from_f32(sequence, FEATURES, FEATURES, &weights)?;
        let file = directory.join(format!("linear-s{sequence}.mlmodel"));
        std::fs::write(&file, program.encode()?)?;
        models.push(("rust-inline".to_owned(), sequence, file));
    }
    for argument in std::env::args().skip(1) {
        let (path, sequence) = argument
            .rsplit_once(':')
            .ok_or("arguments are PATH:SEQUENCE")?;
        models.push(("given".to_owned(), sequence.parse()?, path.into()));
    }
    for (artifact, sequence, file) in models {
        let input_shape = [sequence, FEATURES];
        let started = Instant::now();
        let compiled = CoreMlCompiledModel::compile(&file)?;
        let compile_seconds = started.elapsed().as_secs_f64();
        let input: Vec<f32> = (0..sequence * FEATURES).map(|_| draw()).collect();
        for units in CoreMlComputeUnits::EVERY {
            let started = Instant::now();
            let model = CoreMlModel::load(&compiled, units)?;
            let load_seconds = started.elapsed().as_secs_f64();
            let predict = || {
                model.predict(
                    CoreMlLinearProgram::INPUT,
                    CoreMlArrayType::Float16,
                    &input_shape,
                    &input,
                    CoreMlLinearProgram::OUTPUT,
                )
            };
            let started = Instant::now();
            let output = predict()?;
            let first_seconds = started.elapsed().as_secs_f64();
            for _ in 0..WARMUP {
                predict()?;
            }
            let mut samples: Vec<f64> = (0..SAMPLES)
                .map(|_| {
                    let started = Instant::now();
                    predict().map(|_| started.elapsed().as_secs_f64())
                })
                .collect::<Result<_, _>>()?;
            samples.sort_by(f64::total_cmp);
            let median = (samples[SAMPLES / 2 - 1] + samples[SAMPLES / 2]) / 2.0;
            let weight_bytes = (FEATURES * FEATURES * 2) as f64;
            let flops = 2.0 * (sequence * FEATURES * FEATURES) as f64;
            println!(
                "diagnostic end-to-end (host conversion and copies included) artifact={artifact} sequence={sequence} units={units:?} compile_s={compile_seconds:.3} \
                 load_s={load_seconds:.3} first_ms={:.3} median_ms={:.3} min_ms={:.3} \
                 weight_gbps={:.1} tflops={:.3} output_strides={:?}",
                first_seconds * 1e3,
                median * 1e3,
                samples[0] * 1e3,
                weight_bytes / median / 1e9,
                flops / median / 1e12,
                output.strides()
            );
        }
    }
    std::fs::remove_dir_all(&directory)?;
    Ok(())
}
