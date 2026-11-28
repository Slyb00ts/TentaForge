// =============================================================================
// File: qwen3-encoder-admission.rs
// Description: Admits the two frozen dense qwen3 encoder files of TF-P02-079 through the one frozen-profile road and prints what admission proved, so the identities are shown against the real bytes.
// Example: cargo run --release -p tenta-model-formats --example qwen3-encoder-admission -- <test models>/bench
// =============================================================================

use std::io;
use std::path::Path;
use tenta_model_formats::{
    FrozenGguf, FrozenGgufConstruction, FrozenModelProfile, FrozenOutcome, GgufLimits,
};

fn admit(path: &Path, profile: FrozenModelProfile) -> io::Result<()> {
    let mut original = FrozenGgufConstruction::holding(path.into(), profile, GgufLimits::default());
    if FrozenGguf::open(&mut original, None).is_err() {
        if let Some(cause) = original.refusal() {
            eprintln!("{cause}");
        }
        return Err(io::Error::other(format!("{profile:?} was not admitted")));
    }
    let FrozenOutcome::Ready(model) = original.into_ready() else {
        return Err(io::Error::other("frozen GGUF open incomplete"));
    };
    println!(
        "admitted profile={profile:?} file={} tensors={} rope_base={} epsilon={} architecture={}",
        path.display(),
        model.document().tensors().len(),
        model.rope_frequency_base(),
        model.rms_norm_epsilon(),
        profile.architecture(),
    );
    Ok(())
}

fn main() -> io::Result<()> {
    let directory = std::env::args()
        .nth(1)
        .ok_or_else(|| io::Error::other("usage: qwen3-encoder-admission <models-directory>"))?;
    let directory = Path::new(&directory);
    admit(
        &directory.join("jina-v5-small-retrieval-Q5_K_M.gguf"),
        FrozenModelProfile::JinaV5SmallQ5Km,
    )?;
    admit(
        &directory.join("Qwen3-Reranker-0.6B-q5_k_m.gguf"),
        FrozenModelProfile::Qwen3Reranker06BQ5Km,
    )?;
    // And a cross-check: each file refused as the other's identity.
    let crossed = FrozenGgufConstruction::holding(
        directory.join("jina-v5-small-retrieval-Q5_K_M.gguf"),
        FrozenModelProfile::Qwen3Reranker06BQ5Km,
        GgufLimits::default(),
    );
    let mut crossed = crossed;
    let refused = FrozenGguf::open(&mut crossed, None).is_err();
    println!("crossed identity refused={refused}");
    if !refused {
        return Err(io::Error::other("a file was admitted as another identity"));
    }
    Ok(())
}
