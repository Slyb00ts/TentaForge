// =============================================================================
// File: mlx-forward-check.rs
// Description: Runs the CPU reference over an MLX quantized checkpoint, its weights dequantized by the reference's own reader, on the token ids MLX's forward pass was recorded on, and compares the last position's final hidden state and logits with MLX's (`mlx_reference.py forward`).
// Example: cargo run --release -p tenta-reference --example mlx-forward-check -- qwen3 <test models>/mlx/mlx-community__Qwen3-0.6B-4bit evidence/TF-P02-079/mlx-reference/qwen3-0.6b-4bit-forward.txt
// =============================================================================

//! MLX computes in the checkpoint's activation dtype (BF16 or F16); the reference computes in `f32`
//! with `f64` accumulation. So the hidden state is compared by cosine and the logits by their
//! largest difference over MLX's ten highest, and the first token must be the same. What this
//! shows is that the whole path — the MLX reader, the dequantization and the model — is the model
//! MLX runs; the dequantization itself is held bit for bit by `mlx-dequantize-check`.
use std::path::Path;
use tenta_reference::llama::LlamaEncoder;
use tenta_reference::qwen3::{Qwen3Model, cosine};
use tenta_reference::safetensors::ReferenceSafetensors;

fn floats(hex: &str) -> Vec<f32> {
    hex.split(',')
        .map(|word| f32::from_bits(u32::from_str_radix(word, 16).unwrap_or(0)))
        .collect()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let [family, directory, recorded] = arguments.as_slice() else {
        return Err("usage: mlx-forward-check qwen3|llama <model-dir> <mlx-forward.txt>".into());
    };
    let text = std::fs::read_to_string(recorded)?;
    let header = text.lines().next().ok_or("an empty record")?;
    let tokens: Vec<u32> = header
        .split_whitespace()
        .skip_while(|word| *word != "tokens")
        .nth(1)
        .ok_or("a record without tokens")?
        .split(',')
        .map(str::parse)
        .collect::<Result<_, _>>()?;
    let field = |key: &str| -> Option<&str> {
        text.lines()
            .find(|line| line.starts_with(&format!("{key} ")))
            .map(|line| line[key.len() + 1..].trim())
    };
    let mlx_hidden = floats(
        field("hidden")
            .ok_or("no hidden")?
            .split_whitespace()
            .nth(1)
            .ok_or("no hidden")?,
    );
    let mlx_logits = floats(field("logits_all").ok_or("no logits")?);
    let top: Vec<(u32, f32)> = field("top10")
        .ok_or("no top10")?
        .split_whitespace()
        .map(|pair| {
            let (id, value) = pair.split_once(':').unwrap_or(("0", "0"));
            (id.parse().unwrap_or(0), floats(value)[0])
        })
        .collect();
    let model = ReferenceSafetensors::open(Path::new(directory))?;
    let (hidden, logits): (Vec<f32>, Vec<f32>) = match family.as_str() {
        "qwen3" => {
            let reference = Qwen3Model::from_safetensors(&model)?;
            let hidden = reference.final_hidden(&tokens)?;
            let all: Vec<u32> = (0..mlx_logits.len() as u32).collect();
            let logits = reference.logits_at(&hidden, &all)?;
            (hidden, logits)
        }
        "llama" => {
            let reference = LlamaEncoder::from_safetensors(&model)?;
            let hidden = reference
                .hidden_states(&tokens)?
                .pop()
                .ok_or("no hidden state")?;
            let shape = reference.shape();
            // The head is tied: the embedding, dequantized by the same reader.
            let embedding = model.read(
                "model.embed_tokens.weight",
                &[shape.vocabulary, shape.hidden],
            )?;
            let logits = embedding
                .chunks_exact(shape.hidden)
                .map(|row| {
                    row.iter()
                        .zip(&hidden)
                        .map(|(a, b)| f64::from(*a) * f64::from(*b))
                        .sum::<f64>() as f32
                })
                .collect();
            (hidden, logits)
        }
        other => return Err(format!("unknown family {other}").into()),
    };
    let best = |values: &[f32]| {
        values
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0, |(index, _)| index)
    };
    let hidden_cosine = cosine(&hidden, &mlx_hidden);
    let logits_cosine = cosine(&logits, &mlx_logits);
    let largest = top
        .iter()
        .map(|(id, value)| (logits[*id as usize] - value).abs())
        .fold(0.0_f32, f32::max);
    let mut ours: Vec<usize> = (0..logits.len()).collect();
    ours.sort_by(|a, b| logits[*b].total_cmp(&logits[*a]));
    let overlap = top
        .iter()
        .filter(|(id, _)| ours[..10].contains(&(*id as usize)))
        .count();
    println!(
        "mlx_forward_check family={family} tokens={} hidden_cosine={hidden_cosine:.6} logits_cosine={logits_cosine:.6} top1_mlx={} top1_reference={} top10_overlap={overlap}/10 largest_top10_logit_difference={largest:.4}",
        tokens.len(),
        top[0].0,
        best(&logits),
    );
    if best(&logits) != top[0].0 as usize {
        return Err("the reference's first token is not MLX's".into());
    }
    Ok(())
}
