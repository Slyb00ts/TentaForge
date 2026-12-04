// =============================================================================
// File: convert-qwen3-asr.rs
// Description: Converts the pinned Qwen3-ASR 1.7B release into the GGUF the `qwen3-asr` profile loads, and says whether the result is the converter's golden (`convert_asr::QWEN3_ASR_SHA256`; admission reads no pin).
// Example: cargo run --release -p tenta-serving --example convert-qwen3-asr -- --source <test models>/asr/Qwen__Qwen3-ASR-1.7B --output <test models>/qwen3-asr-tenta/Qwen3-ASR-1.7B-Q8_0-BF16.gguf
// =============================================================================

use std::path::PathBuf;
use std::time::Instant;

use tenta_serving::convert_asr::convert_qwen3_asr;

fn value(arguments: &[String], flag: &str) -> Option<String> {
    arguments
        .iter()
        .position(|argument| argument == flag)
        .and_then(|at| arguments.get(at + 1))
        .cloned()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let source = PathBuf::from(value(&arguments, "--source").ok_or("`--source` is required")?);
    let output = PathBuf::from(value(&arguments, "--output").ok_or("`--output` is required")?);
    let started = Instant::now();
    let report = convert_qwen3_asr(&source, &output)?;
    let sha: String = report
        .sha256
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    println!(
        "convert output={} bytes={} sha256={sha} tensors={} matches_pinned={} seconds={:.1}",
        report.output.display(),
        report.bytes,
        report.tensors,
        report.matches_profile,
        started.elapsed().as_secs_f64()
    );
    Ok(())
}
