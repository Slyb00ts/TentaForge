// =============================================================================
// File: listwise-projector-check.rs
// Description: Holds the encoder port's listwise projector, read from a real jina-reranker-v3 safetensors file, to the independent CPU reference: the same marker hidden states must give the same scores.
// Example: cargo run --release -p tenta-serving --example listwise-projector-check -- --projector <test models>/hf-embed/jinaai__jina-reranker-v3/model.safetensors --reference evidence/TF-P02-079/reference-v2/jina-reranker-v3.txt
// =============================================================================

//! The reference (`tenta-reference`'s `hf-encoder-reference --kind listwise`) prints, per case, the
//! hidden state after the output normalization at every marker, as `f32` bits, and the scores its
//! own projector and cosine make of them. This program reads the projector through the serving
//! crate's reader (`tenta-model-formats`), not the reference's, runs the port's
//! [`ListwiseProjector::scores`] over the same states, and prints the largest difference. It exits
//! non-zero above `--tolerance` (default `1e-6`).

use std::path::PathBuf;

use tenta_serving::encoder_model::ListwiseProjector;

fn value(arguments: &[String], flag: &str) -> Option<String> {
    arguments
        .iter()
        .position(|argument| argument == flag)
        .and_then(|at| arguments.get(at + 1))
        .cloned()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let projector_path = PathBuf::from(value(&arguments, "--projector").ok_or("`--projector`")?);
    let reference = value(&arguments, "--reference").ok_or("`--reference`")?;
    let tolerance: f64 = value(&arguments, "--tolerance")
        .map(|text| text.parse())
        .transpose()?
        .unwrap_or(1e-6);
    let projector = ListwiseProjector::from_safetensors(&projector_path)?;
    let mut hidden: Vec<Vec<f32>> = Vec::new();
    let mut worst = 0.0_f64;
    let mut compared = 0_usize;
    for line in std::fs::read_to_string(&reference)?.lines() {
        let fields: Vec<&str> = line.split(' ').collect();
        match fields.as_slice() {
            ["listwise", _, "marker", _, state] => {
                let bits = state.strip_prefix("hidden=").ok_or("a marker line")?;
                hidden.push(
                    bits.split(',')
                        .map(|word| u32::from_str_radix(word, 16).map(f32::from_bits))
                        .collect::<Result<_, _>>()?,
                );
            }
            ["listwise", case, _, scores] => {
                let expected: Vec<f64> = scores
                    .strip_prefix("scores=")
                    .ok_or("a scores line")?
                    .split(',')
                    .map(str::parse)
                    .collect::<Result<_, _>>()?;
                let answered = projector.scores(&hidden)?;
                if answered.len() != expected.len() {
                    return Err(format!(
                        "case {case}: {} scores, expected {}",
                        answered.len(),
                        expected.len()
                    )
                    .into());
                }
                let difference = answered
                    .iter()
                    .zip(&expected)
                    .map(|(answered, expected)| (f64::from(*answered) - expected).abs())
                    .fold(0.0, f64::max);
                println!(
                    "case {case} documents={} port={:?} max_abs_difference={difference:.3e}",
                    answered.len(),
                    answered
                );
                worst = worst.max(difference);
                compared += answered.len();
                hidden.clear();
            }
            _ => {}
        }
    }
    println!(
        "listwise_projector_check projector={} scores={compared} max_abs_difference={worst:.3e} tolerance={tolerance:e}",
        projector_path.display()
    );
    if compared == 0 || worst > tolerance {
        return Err("the port's projector does not reproduce the reference".into());
    }
    Ok(())
}
