// =============================================================================
// File: mlx-read-check.rs
// Description: Holds the engine's MLX quantized-tensor reader to MLX itself: lists every quantized weight of a model's safetensors file with the engine reader and compares rows, columns, bits, group and scale dtype with what MLX recorded for the same file (`mlx_reference.py dequantize`).
// Example: cargo run --release -p tenta-model-formats --example mlx-read-check -- <test models>/mlx/mlx-community__Qwen3-0.6B-4bit evidence/TF-P02-079/mlx-reference/mlx-community__Qwen3-0.6B-4bit-dequantize.tsv
// =============================================================================

//! The directory holds `model.safetensors` and `config.json`. A file whose configuration declares
//! no quantization (jina v5's MLX export) is read with the model's declared widths, from the
//! configuration: the attention output takes `num_attention_heads · head_dim`, the feed-forward
//! down projection `intermediate_size`, and everything else `hidden_size`.
use std::collections::BTreeMap;
use std::path::Path;
use tenta_model_formats::npy::MlxNumericDtype;
use tenta_model_formats::{
    SafetensorsDocument, SafetensorsLimits, mlx_quantized_tensors, read_mlx_quantization,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let [directory, recorded] = arguments.as_slice() else {
        return Err("usage: mlx-read-check <model-dir> <mlx-dequantize.tsv>".into());
    };
    let directory = Path::new(directory);
    let config = std::fs::read(directory.join("config.json"))?;
    let declared = read_mlx_quantization(&config)?;
    let text = String::from_utf8(config)?;
    let number = |key: &str| -> Option<u64> {
        let at = text.find(&format!("\"{key}\""))?;
        let rest = text[at + key.len() + 2..]
            .trim_start()
            .strip_prefix(':')?
            .trim_start();
        rest.split(|c: char| !c.is_ascii_digit())
            .next()?
            .parse()
            .ok()
    };
    let widths = (
        number("hidden_size"),
        number("intermediate_size"),
        number("num_attention_heads")
            .zip(number("head_dim"))
            .map(|(h, d)| h * d),
    );
    let columns_of = |module: &str| -> Option<u64> {
        if declared.is_some() {
            return None;
        }
        if module.ends_with("down_proj") {
            widths.1
        } else if module.ends_with("o_proj") {
            widths.2
        } else {
            widths.0
        }
    };
    let document = SafetensorsDocument::read_file(
        directory.join("model.safetensors"),
        SafetensorsLimits::default(),
    )?;
    let found = mlx_quantized_tensors(&document, declared.as_ref(), &columns_of)?;
    let mut mlx: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for line in std::fs::read_to_string(recorded)?.lines() {
        if line.starts_with('#') || line.starts_with("tensor\t") {
            continue;
        }
        let fields: Vec<String> = line.split('\t').map(str::to_owned).collect();
        mlx.insert(fields[0].clone(), fields);
    }
    let mut disagreeing = Vec::new();
    for tensor in &found {
        let dtype = match tensor.scale_dtype {
            MlxNumericDtype::Float16 => "mlx.core.float16",
            MlxNumericDtype::Bfloat16 => "mlx.core.bfloat16",
            MlxNumericDtype::Float32 => "mlx.core.float32",
            MlxNumericDtype::Uint8 => "mlx.core.uint8",
            _ => "other",
        };
        let ours = [
            tensor.rows.to_string(),
            tensor.columns.to_string(),
            tensor.setting.bits.to_string(),
            tensor.setting.group.to_string(),
            dtype.to_owned(),
        ];
        let agrees = mlx.get(&tensor.module).is_some_and(|fields| {
            // An MX row MLX skipped records only bits, group and dtype.
            if fields[1] == "-" {
                fields[3..6] == ours[2..5]
            } else {
                fields[1..6] == ours
            }
        });
        if !agrees {
            disagreeing.push((tensor.module.clone(), ours));
        }
    }
    let missing = mlx.len().saturating_sub(found.len());
    println!(
        "mlx_read_check quantized={} mlx_rows={} disagreeing={} missing={missing} modes={:?}",
        found.len(),
        mlx.len(),
        disagreeing.len(),
        found
            .iter()
            .map(|t| format!(
                "{:?}/{}b/g{}",
                t.setting.mode, t.setting.bits, t.setting.group
            ))
            .collect::<std::collections::BTreeSet<_>>()
    );
    for (module, ours) in disagreeing.iter().take(5) {
        println!("  {module}: engine {ours:?} mlx {:?}", mlx.get(module));
    }
    if !disagreeing.is_empty() || missing != 0 {
        return Err("the engine reader disagrees with MLX".into());
    }
    Ok(())
}
