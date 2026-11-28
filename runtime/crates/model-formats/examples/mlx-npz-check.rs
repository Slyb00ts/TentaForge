// =============================================================================
// File: mlx-npz-check.rs
// Description: Holds the engine's MLX quantized reading over an NPZ archive to the same reading over a safetensors file of the same weights: the two lists of quantized weights must be equal, and every weight's packed codes, scales and biases byte-identical.
// Example: cargo run --release -p tenta-model-formats --example mlx-npz-check -- <test models>/mlx/mlx-community__whisper-tiny-mlx-4bit <test models>/mlx/mlx-community__whisper-tiny-mlx-4bit/weights.npz
// =============================================================================

//! The directory holds `config.json` and `model.safetensors`; the archive holds the same tensors as
//! `<name>.npy` members, stored or deflated. A configuration that declares no quantization is read
//! with the model's declared widths, as `mlx-read-check` reads it.
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::path::Path;
use tenta_model_formats::npy::NpyLimits;
use tenta_model_formats::npz::{NpzBudget, NpzDocument, NpzLimits, read_npz};
use tenta_model_formats::{
    SafetensorsDocument, SafetensorsLimits, mlx_quantized_tensors, read_mlx_quantization,
};

/// The bytes of one NPZ member's array payload.
fn npz_payload<'a>(archive: &'a NpzDocument<'_>, name: &str) -> Option<&'a [u8]> {
    let member = archive
        .members()
        .iter()
        .find(|member| member.entry().key() == name)?;
    member
        .source_bytes()
        .get(member.array()?.payload_offset()..)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let [directory, npz] = arguments.as_slice() else {
        return Err("usage: mlx-npz-check <model-dir> <weights.npz>".into());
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

    let safetensors_path = directory.join("model.safetensors");
    let safetensors_bytes = std::fs::read(&safetensors_path)?;
    let document = SafetensorsDocument::read_file(&safetensors_path, SafetensorsLimits::default())?;
    let archive_bytes = std::fs::read(npz)?;
    let archive = read_npz(
        &archive_bytes,
        &mut NpzBudget::new(NpzLimits::default())?,
        NpyLimits::default(),
        None,
    )?;

    // Each list is in its own container's tensor order; the two orders need not agree.
    let mut from_safetensors = mlx_quantized_tensors(&document, declared.as_ref(), &columns_of)?;
    let mut from_npz = mlx_quantized_tensors(&archive, declared.as_ref(), &columns_of)?;
    from_safetensors.sort_by(|a, b| a.module.cmp(&b.module));
    from_npz.sort_by(|a, b| a.module.cmp(&b.module));
    let same_list = from_safetensors == from_npz;

    let mut compared_tensors = 0_usize;
    let mut compared_bytes = 0_u64;
    let mut differing = Vec::new();
    let (mut safetensors_digest, mut npz_digest) = (Sha256::new(), Sha256::new());
    for tensor in &from_safetensors {
        for role in ["weight", "scales", "biases"] {
            let name = format!("{}.{role}", tensor.module);
            let Some(stored) = document.tensor(&name) else {
                continue;
            };
            let start = usize::try_from(document.data_offset() + stored.relative_offset)?;
            let end = start + usize::try_from(stored.byte_len)?;
            let ours = &safetensors_bytes[start..end];
            let theirs = npz_payload(&archive, &name).unwrap_or_default();
            safetensors_digest.update(ours);
            npz_digest.update(theirs);
            compared_tensors += 1;
            compared_bytes += ours.len() as u64;
            if ours != theirs {
                differing.push(name);
            }
        }
    }
    let members = archive.members();
    let deflated = members
        .iter()
        .filter(|member| !member.is_borrowed())
        .count();
    let spellings: BTreeSet<&str> = members
        .iter()
        .filter_map(|member| member.array())
        .map(|array| array.dtype().spelling.as_str())
        .collect();
    let settings: BTreeSet<String> = from_npz
        .iter()
        .map(|t| {
            format!(
                "{:?}/{}b/g{}/{:?}",
                t.setting.mode, t.setting.bits, t.setting.group, t.scale_dtype
            )
        })
        .collect();
    println!(
        "mlx_npz_check npz_members={} deflated={deflated} npy_dtypes={spellings:?}",
        members.len()
    );
    println!(
        "mlx_npz_check quantized_safetensors={} quantized_npz={} same_list={same_list} \
         settings={settings:?}",
        from_safetensors.len(),
        from_npz.len()
    );
    println!(
        "mlx_npz_check compared_tensors={compared_tensors} compared_bytes={compared_bytes} \
         differing={} safetensors_sha256={} npz_sha256={}",
        differing.len(),
        safetensors_digest
            .finalize()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>(),
        npz_digest
            .finalize()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>()
    );
    for name in differing.iter().take(5) {
        println!("  differs: {name}");
    }
    if !same_list || !differing.is_empty() || from_npz.is_empty() {
        return Err("the NPZ reading disagrees with the safetensors reading".into());
    }
    Ok(())
}
