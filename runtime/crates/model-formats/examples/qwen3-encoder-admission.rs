// =============================================================================
// File: qwen3-encoder-admission.rs
// Description: Admits the two dense qwen3 encoder files of TF-P02-079 by their own metadata (ADR-0070) and prints what admission recognised, shown against the real bytes.
// Example: cargo run --release -p tenta-model-formats --example qwen3-encoder-admission -- <test models>/bench
// =============================================================================

use std::io;
use std::path::Path;
use tenta_model_formats::{FrozenGguf, FrozenGgufConstruction, FrozenOutcome, GgufLimits};

fn admit(path: &Path) -> io::Result<()> {
    let mut original = FrozenGgufConstruction::holding(path.into(), GgufLimits::default());
    if FrozenGguf::open(&mut original, None).is_err() {
        if let Some(cause) = original.refusal() {
            eprintln!("{cause}");
        }
        return Err(io::Error::other(format!(
            "{} was not admitted",
            path.display()
        )));
    }
    let FrozenOutcome::Ready(model) = original.into_ready() else {
        return Err(io::Error::other("frozen GGUF open incomplete"));
    };
    let recognised = model.payload_source().recognised();
    println!(
        "admitted file={} family={:?} layers={} hidden={} tensors={} rope_base={} epsilon={}",
        path.display(),
        recognised.family,
        recognised.decoder_layers,
        recognised.hidden,
        model.document().tensors().len(),
        model.rope_frequency_base(),
        model.rms_norm_epsilon(),
    );
    Ok(())
}

fn main() -> io::Result<()> {
    let directory = std::env::args()
        .nth(1)
        .ok_or_else(|| io::Error::other("usage: qwen3-encoder-admission <models-directory>"))?;
    let directory = Path::new(&directory);
    admit(&directory.join("jina-v5-small-retrieval-Q5_K_M.gguf"))?;
    admit(&directory.join("Qwen3-Reranker-0.6B-q5_k_m.gguf"))
}
