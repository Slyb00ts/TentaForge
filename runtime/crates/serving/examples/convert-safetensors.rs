// =============================================================================
// File: convert-safetensors.rs
// Description: Converts a pinned safetensors or GGUF release into the canonical GGUF its release pin names, and says whether the result is that exact identity.
// Example: cargo run --release -p tenta-serving --example convert-safetensors -- --profile qwen3-reranker-06b-q8 --source <test models>/hf-embed/Qwen__Qwen3-Reranker-0.6B --output <test models>/bench/Qwen3-Reranker-0.6B-Q8_0.gguf
// =============================================================================

//! The operator's one step between a downloaded release and `tenta serve --model <output>`.
//! Every source file is checked against the profile's pinned lineage first; the written file is
//! admitted only if its length and SHA-256 are the profile's.

use std::path::PathBuf;
use std::time::Instant;

use tenta_serving::convert::convert_pinned_release;
use tenta_serving::releases;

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
        "jina-v5-small-q8" => &releases::JINA_V5_SMALL_RETRIEVAL_Q8_0,
        "jina-v5-small-mlx-4bit" => &releases::JINA_V5_SMALL_RETRIEVAL_MLX_4BIT,
        "jina-v5-small-mlx-8bit" => &releases::JINA_V5_SMALL_RETRIEVAL_MLX_8BIT,
        "qwen3-reranker-06b-q8" => &releases::QWEN3_RERANKER_06B_Q8_0,
        "jina-v5-small-text-matching-q8" => &releases::JINA_V5_SMALL_TEXT_MATCHING_Q8_0,
        "jina-reranker-v3-q8" => &releases::JINA_RERANKER_V3_Q8_0,
        "jina-reranker-v3-mlx-q8" => &releases::JINA_RERANKER_V3_MLX_Q8_0,
        "qwen3-reranker-4b-q8" => &releases::QWEN3_RERANKER_4B_Q8_0,
        "qwen3-reranker-4b-bf16" => &releases::QWEN3_RERANKER_4B_BF16,
        "nemotron-embed-1b-q8" => &releases::NEMOTRON_EMBED_1B_Q8_0,
        "nemotron-rerank-1b-q8" => &releases::NEMOTRON_RERANK_1B_Q8_0,
        "embeddinggemma-2-q8" => &releases::EMBEDDINGGEMMA2_Q8_0,
        "embeddinggemma-2-ud-q6-k-xl-q8-ple" => &releases::EMBEDDINGGEMMA2_UD_Q6_K_XL_Q8_PLE,
        "embeddinggemma-2-bf16-q8" => &releases::EMBEDDINGGEMMA2_BF16_Q8_0,
        "embeddinggemma-2-safetensors-q8" => &releases::EMBEDDINGGEMMA2_SAFETENSORS_Q8_0,
        "embeddinggemma-2-mlx-4bit" => &releases::EMBEDDINGGEMMA2_MLX_4BIT,
        "embeddinggemma-2-mlx-5bit" => &releases::EMBEDDINGGEMMA2_MLX_5BIT,
        "embeddinggemma-2-mlx-6bit" => &releases::EMBEDDINGGEMMA2_MLX_6BIT,
        "embeddinggemma-2-mlx-8bit" => &releases::EMBEDDINGGEMMA2_MLX_8BIT,
        "qwen38-27b-mxfp4" => &releases::QWEN38_27B_MXFP4,
        "qwen38-27b-nvfp4" => &releases::QWEN38_27B_NVFP4,
        "polish-reranker-roberta-v3" => &releases::POLISH_RERANKER_ROBERTA_V3_F32,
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
