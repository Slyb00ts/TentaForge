// =============================================================================
// File: convert-safetensors.rs
// Description: Converts a pinned safetensors or GGUF release into the canonical GGUF its frozen profile names, and says whether the result is that exact identity.
// Example: cargo run --release -p tenta-serving --example convert-safetensors -- --profile qwen3-reranker-06b-q8 --source <test models>/hf-embed/Qwen__Qwen3-Reranker-0.6B --output <test models>/bench/Qwen3-Reranker-0.6B-Q8_0.gguf
// =============================================================================

//! The operator's one step between a downloaded release and `tenta serve --model <output>`.
//! Every source file is checked against the profile's pinned lineage first; the written file is
//! admitted only if its length and SHA-256 are the profile's.

use std::path::PathBuf;
use std::time::Instant;

use tenta_serving::FrozenModelProfile;
use tenta_serving::convert::convert_pinned_release;

fn value(arguments: &[String], flag: &str) -> Option<String> {
    arguments
        .iter()
        .position(|argument| argument == flag)
        .and_then(|at| arguments.get(at + 1))
        .cloned()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let label = value(&arguments, "--profile").ok_or("`--profile` is required")?;
    let profile = match label.as_str() {
        "jina-v5-small-q8" => FrozenModelProfile::JinaV5SmallRetrievalQ8,
        "jina-v5-small-mlx-4bit" => FrozenModelProfile::JinaV5SmallRetrievalMlx4Bit,
        "jina-v5-small-mlx-8bit" => FrozenModelProfile::JinaV5SmallRetrievalMlx8Bit,
        "qwen3-reranker-06b-q8" => FrozenModelProfile::Qwen3Reranker06BQ8,
        "jina-v5-small-text-matching-q8" => FrozenModelProfile::JinaV5SmallTextMatchingQ8,
        "jina-reranker-v3-q8" => FrozenModelProfile::JinaRerankerV3Q8,
        "jina-reranker-v3-mlx-q8" => FrozenModelProfile::JinaRerankerV3MlxQ8,
        "qwen3-reranker-4b-q8" => FrozenModelProfile::Qwen3Reranker4BQ8,
        "qwen3-reranker-4b-bf16" => FrozenModelProfile::Qwen3Reranker4BBf16,
        "nemotron-embed-1b-q8" => FrozenModelProfile::NemotronEmbed1bQ8,
        "nemotron-rerank-1b-q8" => FrozenModelProfile::NemotronRerank1bQ8,
        "embeddinggemma-2-q8" => FrozenModelProfile::EmbeddingGemma2Q8,
        "embeddinggemma-2-ud-q6-k-xl-q8-ple" => FrozenModelProfile::EmbeddingGemma2UdQ6KXlQ8Ple,
        "embeddinggemma-2-bf16-q8" => FrozenModelProfile::EmbeddingGemma2Bf16Q8,
        "embeddinggemma-2-safetensors-q8" => FrozenModelProfile::EmbeddingGemma2SafetensorsQ8,
        "embeddinggemma-2-mlx-4bit" => FrozenModelProfile::EmbeddingGemma2Mlx4Bit,
        "embeddinggemma-2-mlx-5bit" => FrozenModelProfile::EmbeddingGemma2Mlx5Bit,
        "embeddinggemma-2-mlx-6bit" => FrozenModelProfile::EmbeddingGemma2Mlx6Bit,
        "embeddinggemma-2-mlx-8bit" => FrozenModelProfile::EmbeddingGemma2Mlx8Bit,
        "qwen38-27b-mxfp4" => FrozenModelProfile::Qwen3827BMxfp4,
        "qwen38-27b-nvfp4" => FrozenModelProfile::Qwen3827BNvfp4,
        "polish-reranker-roberta-v3" => FrozenModelProfile::PolishRerankerRobertaV3F32,
        other => return Err(format!("no converted profile is called `{other}`").into()),
    };
    let source = PathBuf::from(value(&arguments, "--source").ok_or("`--source` is required")?);
    let output = PathBuf::from(value(&arguments, "--output").ok_or("`--output` is required")?);
    let started = Instant::now();
    let report = convert_pinned_release(profile, &source, &output)?;
    let sha: String = report
        .sha256
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    println!(
        "convert profile={label} output={} bytes={} sha256={sha} tensors={} matches_profile={} seconds={:.1}",
        report.output.display(),
        report.bytes,
        report.tensors,
        report.matches_profile,
        started.elapsed().as_secs_f64()
    );
    if !report.matches_profile {
        return Err("the written file is not the profile's pinned identity".into());
    }
    Ok(())
}
