// =============================================================================
// File: mlx-dequantize-check.rs
// Description: Holds the reference's MLX dequantization to MLX's own, tensor by tensor: reads the digests `mlx_reference.py dequantize` recorded on the Apple machine and computes the same digests from the reference's values, in f32 and in the file's own dtype, naming which arithmetic order MLX's answer is.
// Example: cargo run --release -p tenta-reference --example mlx-dequantize-check -- <test models>/mlx/mlx-community__Qwen3-0.6B-4bit evidence/TF-P02-079/mlx-reference/qwen3-0.6b-4bit-dequantize.tsv
// =============================================================================

//! For every quantized tensor MLX answered, four digests of MLX's (its own dtype and `f32`, each
//! on the GPU and the CPU stream) against the reference's candidates:
//!
//! - `f32`: `tenta_reference::mlx::dequantize`'s own answer, the correctly rounded `scale · q +
//!   bias` (`exact`, what a fused multiply-add answers), and the product rounded to `f32` before
//!   the sum (`two-step`);
//! - native: the correctly rounded value rounded into the dtype (`exact`), the product and the
//!   sum each rounded into the dtype (`two-step`), and the `f32` two-step rounded into it.
//!
//! A tensor agrees when one candidate equals MLX's bytes; the line names it, or names the largest
//! difference when none does.
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::Path;
use tenta_reference::mlx::{
    ScaleType, dequantize, f32_to_half, round_native, two_step_native, unpack_row,
};
use tenta_reference::safetensors::{ReferenceSafetensors, StoredType, widen};

fn digest(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>()
}

fn native_bytes(values: &[f32], dtype: ScaleType) -> Vec<u8> {
    match dtype {
        ScaleType::F32 => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ScaleType::Bf16 => values
            .iter()
            .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect(),
        ScaleType::F16 => values
            .iter()
            .flat_map(|v| f32_to_half(*v).to_le_bytes())
            .collect(),
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let [directory, recorded] = arguments.as_slice() else {
        return Err("usage: mlx-dequantize-check <model-dir> <mlx-dequantize.tsv>".into());
    };
    let mut model = ReferenceSafetensors::open(Path::new(directory))?;
    for entry in std::fs::read_dir(directory)? {
        let path = entry?.path();
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if name.ends_with(".safetensors") && name != "model.safetensors" {
            model = model.with_file(&path)?;
        }
    }
    let text = std::fs::read_to_string(recorded)?;
    let mut tally: BTreeMap<String, usize> = BTreeMap::new();
    let (mut tensors, mut disagreeing) = (0usize, 0usize);
    for line in text
        .lines()
        .filter(|l| !l.starts_with('#') && !l.starts_with("tensor\t"))
    {
        let fields: Vec<&str> = line.split('\t').collect();
        if fields.len() < 11 {
            println!("skipped {line}");
            *tally.entry("skipped (not affine)".to_owned()).or_default() += 1;
            continue;
        }
        let (base, rows, columns) = (
            fields[0],
            fields[1].parse::<usize>()?,
            fields[2].parse::<usize>()?,
        );
        let name = format!("{base}.weight");
        let affine = model.mlx_affine(&name, rows, columns)?;
        assert_eq!(
            (
                affine.bits().to_string().as_str(),
                affine.group().to_string().as_str()
            ),
            (fields[3], fields[4]),
            "{base}: the reference's bits and group are not MLX's"
        );
        let dtype = match model.tensor(&format!("{base}.scales"))?.stored {
            StoredType::F16 => ScaleType::F16,
            StoredType::Bf16 => ScaleType::Bf16,
            StoredType::F32 => ScaleType::F32,
            other => return Err(format!("{base}: scales stored as {other:?}").into()),
        };
        let words: Vec<u32> = model
            .bytes(&name)?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
            .collect();
        let stored = |suffix: &str| -> Result<Vec<f32>, Box<dyn std::error::Error>> {
            let tensor = model.tensor(&format!("{base}.{suffix}"))?;
            Ok(widen(
                tensor.stored,
                &model.bytes(&format!("{base}.{suffix}"))?,
            ))
        };
        let (scales, biases) = (stored("scales")?, stored("biases")?);
        let per_row = affine.words_per_row(columns);
        let groups = columns / affine.group();
        // **The function of record** (review L-3): the reference's own dequantization, the one its
        // models read every MLX weight through, not the formula restated here.
        let exact = dequantize(&words, &scales, &biases, affine, rows, columns)?;
        let mut two_step_f32 = Vec::with_capacity(rows * columns);
        let mut two_step = Vec::with_capacity(rows * columns);
        for row in 0..rows {
            let codes = unpack_row(
                &words[row * per_row..(row + 1) * per_row],
                affine.bits(),
                columns,
            );
            for (index, code) in codes.into_iter().enumerate() {
                let group = row * groups + index / affine.group();
                let (scale, bias) = (scales[group], biases[group]);
                two_step_f32.push(two_step_native(code, scale, bias, ScaleType::F32));
                two_step.push(two_step_native(code, scale, bias, dtype));
            }
        }
        let f32_candidates = [
            ("exact", digest(&native_bytes(&exact, ScaleType::F32))),
            (
                "two-step",
                digest(&native_bytes(&two_step_f32, ScaleType::F32)),
            ),
        ];
        let rounded = |values: &[f32]| -> Vec<f32> {
            values.iter().map(|v| round_native(*v, dtype)).collect()
        };
        let native_candidates = [
            ("exact", digest(&native_bytes(&rounded(&exact), dtype))),
            ("two-step", digest(&native_bytes(&two_step, dtype))),
            (
                "f32-two-step",
                digest(&native_bytes(&rounded(&two_step_f32), dtype)),
            ),
        ];
        let name_of = |recorded: &str, candidates: &[(&str, String)]| -> String {
            candidates
                .iter()
                .find(|(_, d)| d == recorded)
                .map_or("NONE".to_owned(), |(name, _)| (*name).to_owned())
        };
        let verdicts = [
            ("native_gpu", name_of(fields[6], &native_candidates)),
            ("native_cpu", name_of(fields[7], &native_candidates)),
            ("f32_gpu", name_of(fields[8], &f32_candidates)),
            ("f32_cpu", name_of(fields[9], &f32_candidates)),
        ];
        tensors += 1;
        if verdicts.iter().any(|(_, v)| v == "NONE") {
            disagreeing += 1;
            // The largest difference against MLX's recorded first row, so a disagreement is sized.
            let recorded_row: Vec<f32> = fields[10]
                .split(',')
                .map(|h| f32::from_bits(u32::from_str_radix(h, 16).unwrap_or(0)))
                .collect();
            let worst = recorded_row
                .iter()
                .zip(&exact)
                .map(|(m, r)| (m - r).abs())
                .fold(0.0_f32, f32::max);
            println!("{base} {dtype:?} {verdicts:?} row0_largest_difference={worst:e}");
        }
        for (path, verdict) in verdicts {
            *tally.entry(format!("{path}={verdict}")).or_default() += 1;
        }
    }
    println!("mlx_dequantize_check tensors={tensors} disagreeing={disagreeing} tally={tally:?}");
    if disagreeing != 0 {
        return Err(format!("{disagreeing} tensors disagree with MLX").into());
    }
    Ok(())
}
