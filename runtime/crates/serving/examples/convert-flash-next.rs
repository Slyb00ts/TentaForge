// =============================================================================
// File: convert-flash-next.rs
// Description: Converts the pinned Quark MXFP4 export of Qwen3.8-Flash-Next into the `qwen4-exp` artifact directory (ADR-0068 §1) and prints what it wrote: each file's length and SHA-256, the tensor and unit counts, the Q4_0 search's census and each stage's time.
// Example: cargo run --release -p tenta-serving --example convert-flash-next -- --source <test models>/qwen38-flash-next-quark-mxfp4 --output <test models>/qwen38-flash-next-tenta --threads 16
// =============================================================================

use std::path::PathBuf;
use std::time::Instant;

use tenta_serving::convert_flash_next::{WrittenFile, convert_quark_flash_next};

fn value(arguments: &[String], flag: &str) -> Option<String> {
    arguments
        .iter()
        .position(|argument| argument == flag)
        .and_then(|at| arguments.get(at + 1))
        .cloned()
}

fn line(name: &str, file: &WrittenFile) {
    let sha: String = file
        .sha256
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    println!(
        "convert_flash_next {name}={} bytes={} sha256={sha}",
        file.path.display(),
        file.bytes
    );
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let source = PathBuf::from(value(&arguments, "--source").ok_or("`--source` is required")?);
    let output = PathBuf::from(value(&arguments, "--output").ok_or("`--output` is required")?);
    let threads = match value(&arguments, "--threads") {
        Some(threads) => threads.parse()?,
        None => std::thread::available_parallelism().map_or(8, usize::from),
    };
    let started = Instant::now();
    let report = convert_quark_flash_next(&source, &output, threads)?;
    line("frozen", &report.frozen);
    line("table_q4_0", &report.table);
    line("manifest", &report.manifest);
    println!(
        "convert_flash_next tensors={} units={} q4_0_zero_blocks={} q4_0_underflowing_blocks={} \
         q4_0_chosen={:?}",
        report.tensors,
        report.units,
        report.census.zero_blocks,
        report.census.underflowing_blocks,
        report.census.chosen
    );
    for (stage, seconds) in &report.timings {
        println!("convert_flash_next stage={stage} seconds={seconds:.1}");
    }
    println!(
        "convert_flash_next seconds={:.1}",
        started.elapsed().as_secs_f64()
    );
    Ok(())
}
