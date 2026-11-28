// =============================================================================
// File: mlx-registry-check.rs
// Description: Holds the registry's MLX entries to the reference and to MLX on a real model: every affine weight decoded through `mlx-affine` against the reference's dequantization value for value and against MLX's recorded f32 digests, and every `mxfp8` weight decoded through `mlx-mxfp8` against an independent E4M3 · 2^(e - 127).
// Example: cargo run --release -p tenta-reference --example mlx-registry-check -- <test models>/mlx/views/jina-4bit evidence/TF-P02-079/mlx-reference/jina-4bit-dequantize.tsv
// =============================================================================

//! The tensor list and the affine weights' logical shapes come from the digests
//! `mlx_reference.py dequantize` recorded with MLX on the Apple machine, as in
//! `mlx-dequantize-check`. An MX row records no shapes; its rows and groups are the stored ones.
use sha2::{Digest, Sha256};
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use tenta_quant::{
    AffineGroups, AffineInstance, BlockDecodeBudget, BlockDecodeLimits, NumericRegistry,
    RegisteredSemanticRef, decode_affine_groups, decode_separated_block, standard_alias,
};
use tenta_reference::mlx::dequantize;
use tenta_reference::safetensors::{ReferenceSafetensors, StoredType, widen};

/// An OCP E4M3 code's value, `None` for its NaN: written here, not taken from the registry.
fn e4m3(code: u8) -> Option<f64> {
    let sign = if code & 0x80 != 0 { -1.0 } else { 1.0 };
    let exponent = i32::from((code >> 3) & 15);
    let mantissa = f64::from(code & 7);
    if exponent == 15 && code & 7 == 7 {
        return None;
    }
    Some(
        sign * if exponent == 0 {
            mantissa * 2.0_f64.powi(-9)
        } else {
            (1.0 + mantissa / 8.0) * 2.0_f64.powi(exponent - 7)
        },
    )
}

fn unbounded() -> BlockDecodeBudget {
    BlockDecodeBudget::new(BlockDecodeLimits {
        blocks: u64::MAX,
        input_bytes: u64::MAX,
        output_elements: u64::MAX,
    })
}

#[derive(Default)]
struct Tally {
    affine_tensors: usize,
    mx_tensors: usize,
    skipped: Vec<String>,
    values: u64,
    differing_values: u64,
    differing_tensors: Vec<String>,
    mlx_gpu_digest: usize,
    mlx_cpu_digest: usize,
}

type Failure = Box<dyn std::error::Error + Send + Sync>;

fn main() -> Result<(), Failure> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let [directory, recorded] = arguments.as_slice() else {
        return Err("usage: mlx-registry-check <model-dir> <mlx-dequantize.tsv>".into());
    };
    let started = std::time::Instant::now();
    let mut model = ReferenceSafetensors::open(Path::new(directory))?;
    for entry in std::fs::read_dir(directory)? {
        let path = entry?.path();
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if name.ends_with(".safetensors") && name != "model.safetensors" {
            model = model.with_file(&path)?;
        }
    }
    let registry = NumericRegistry::with_standard_formats()?;
    let reference = |name: &str| -> Result<RegisteredSemanticRef, Failure> {
        Ok(RegisteredSemanticRef::of(
            registry.resolve(&standard_alias(&registry, name)?)?,
        )?)
    };
    let family = reference("mlx-affine")?;
    let mxfp8 = reference("mlx-mxfp8")?;
    let parameters = [
        (StoredType::F32, reference("fp32")?),
        (StoredType::F16, reference("fp16")?),
        (StoredType::Bf16, reference("bf16")?),
    ];
    let text = std::fs::read_to_string(recorded)?;
    let rows: Vec<Vec<String>> = text
        .lines()
        .filter(|line| !line.starts_with('#') && !line.starts_with("tensor\t"))
        .map(|line| line.split('\t').map(str::to_owned).collect())
        .collect();
    let next = AtomicUsize::new(0);
    let tally = Mutex::new(Tally::default());
    let check = |fields: &[String]| -> Result<(), Failure> {
        let base = fields[0].as_str();
        let name = format!("{base}.weight");
        if fields.len() >= 11 {
            let (rows, columns) = (fields[1].parse::<usize>()?, fields[2].parse::<usize>()?);
            let affine = model.mlx_affine(&name, rows, columns)?;
            let stored = model.tensor(&format!("{base}.scales"))?.stored;
            let parameter = &parameters
                .iter()
                .find(|(dtype, _)| *dtype == stored)
                .ok_or_else(|| format!("{base}: scales stored as {stored:?}"))?
                .1;
            let words: Vec<u32> = model
                .bytes(&name)?
                .as_chunks::<4>()
                .0
                .iter()
                .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
                .collect();
            let (scale_bytes, bias_bytes) = (
                model.bytes(&format!("{base}.scales"))?,
                model.bytes(&format!("{base}.biases"))?,
            );
            let (scales, biases) = (widen(stored, &scale_bytes), widen(stored, &bias_bytes));
            let (per_row, groups) = (affine.words_per_row(columns), columns / affine.group());
            let width = scale_bytes.len() / (rows * groups);
            let mut digest = Sha256::new();
            let mut differing = 0_u64;
            let chunk = (1 << 20) / columns.max(1) + 1;
            for first in (0..rows).step_by(chunk) {
                let count = chunk.min(rows - first);
                let words = &words[first * per_row..(first + count) * per_row];
                let (scales, biases) = (
                    &scales[first * groups..(first + count) * groups],
                    &biases[first * groups..(first + count) * groups],
                );
                let expected = dequantize(words, scales, biases, affine, count, columns)?;
                let codes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
                let span = first * groups * width..(first + count) * groups * width;
                let mut decoded = vec![0_u32; count * columns];
                decode_affine_groups(
                    &registry,
                    &family,
                    AffineInstance {
                        bits: affine.bits() as u8,
                        group: affine.group() as u64,
                        parameter,
                    },
                    AffineGroups {
                        codes: &codes,
                        scales: &scale_bytes[span.clone()],
                        biases: &bias_bytes[span],
                    },
                    &mut decoded,
                    &mut unbounded(),
                )?;
                for (ours, theirs) in decoded.iter().zip(&expected) {
                    let agrees = if theirs.is_nan() {
                        *ours == 0x7fc0_0000
                    } else {
                        *ours == theirs.to_bits()
                    };
                    differing += u64::from(!agrees);
                    digest.update(ours.to_le_bytes());
                }
            }
            let digest = digest
                .finalize()
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect::<String>();
            let mut tally = tally.lock().map_err(|_| "a poisoned tally")?;
            tally.affine_tensors += 1;
            tally.values += (rows * columns) as u64;
            tally.differing_values += differing;
            if differing != 0 {
                tally.differing_tensors.push(base.to_owned());
            }
            tally.mlx_gpu_digest += usize::from(digest == fields[8]);
            tally.mlx_cpu_digest += usize::from(digest == fields[9]);
            return Ok(());
        }
        if !fields.iter().any(|field| field == "mode=mxfp8") {
            let mut tally = tally.lock().map_err(|_| "a poisoned tally")?;
            tally
                .skipped
                .push(format!("{base} ({})", fields[5..].join(" ")));
            return Ok(());
        }
        let codes = model.bytes(&name)?;
        let scales = model.bytes(&format!("{base}.scales"))?;
        if codes.len() != scales.len() * 32 {
            return Err(format!(
                "{base}: {} code bytes for {} scales",
                codes.len(),
                scales.len()
            )
            .into());
        }
        let mut differing = 0_u64;
        let mut decoded = [0_u32; 32];
        let mut budget = unbounded();
        for (group, scale) in codes.as_chunks::<32>().0.iter().zip(&scales) {
            decode_separated_block(
                &registry,
                &mxfp8,
                group,
                std::slice::from_ref(scale),
                &mut decoded,
                &mut budget,
            )?;
            for (code, ours) in group.iter().zip(&decoded) {
                let expected = e4m3(*code).map_or(0x7fc0_0000, |element| {
                    ((element * 2.0_f64.powi(i32::from(*scale) - 127)) as f32).to_bits()
                });
                differing += u64::from(*ours != expected);
            }
        }
        let mut tally = tally.lock().map_err(|_| "a poisoned tally")?;
        tally.mx_tensors += 1;
        tally.values += codes.len() as u64;
        tally.differing_values += differing;
        if differing != 0 {
            tally.differing_tensors.push(base.to_owned());
        }
        Ok(())
    };
    let failures: Mutex<Vec<String>> = Mutex::new(Vec::new());
    let workers = std::thread::available_parallelism().map_or(4, |n| n.get().min(16));
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                loop {
                    let index = next.fetch_add(1, Ordering::Relaxed);
                    let Some(fields) = rows.get(index) else {
                        break;
                    };
                    if let Err(error) = check(fields)
                        && let Ok(mut failures) = failures.lock()
                    {
                        failures.push(format!("{}: {error}", fields[0]));
                    }
                }
            });
        }
    });
    let tally = tally.into_inner().map_err(|_| "a poisoned tally")?;
    let failures = failures.into_inner().map_err(|_| "poisoned failures")?;
    println!(
        "mlx_registry_check affine_tensors={} mx_tensors={} values={} differing_values={} \
         differing_tensors={} mlx_f32_gpu_digest_equal={} mlx_f32_cpu_digest_equal={} \
         skipped={} failures={} seconds={:.1}",
        tally.affine_tensors,
        tally.mx_tensors,
        tally.values,
        tally.differing_values,
        tally.differing_tensors.len(),
        tally.mlx_gpu_digest,
        tally.mlx_cpu_digest,
        tally.skipped.len(),
        failures.len(),
        started.elapsed().as_secs_f64()
    );
    for line in tally.skipped.iter().take(3).chain(failures.iter().take(5)) {
        println!("  {line}");
    }
    if tally.differing_values != 0 || !failures.is_empty() || tally.values == 0 {
        return Err("the registry disagrees".into());
    }
    Ok(())
}
