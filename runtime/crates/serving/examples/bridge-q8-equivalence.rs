// =============================================================================
// File: bridge-q8-equivalence.rs
// Description: Checks that a backend crossing the temporary Q8_0 bridges with the Qwen 3.8 27B NVFP4 file that keeps its release's FP8 and BF16 matrices gets the very bytes the file that stored them as Q8_0 held: every FP8 or BF16 matrix converted by the bridge equals the earlier file's Q8_0 tensor, and every other tensor of the two files is equal.
// Example: cargo run --release -p tenta-serving --example bridge-q8-equivalence -- <q8_0-era.gguf> <as-released.gguf>
// =============================================================================

//! The load-time bridges of a backend without the FP8 or BF16 product
//! (`tenta_serving::producer::fp8_channel_q8_0_row`, `bf16_q8_0_row`) against the file the release's
//! own encodings replaced, over the whole file: an `I8` codes tensor beside its `BF16`
//! `.weight_scale`, and a `BF16` matrix the earlier file held as `Q8_0`, must convert, row by row, to
//! the earlier file's `Q8_0` tensor of the same name, and every tensor both files hold under one
//! encoding must be byte for byte the same. Tensors only the new file holds (`.weight_scale`,
//! `.input_scale`) are counted.

use std::fs::File;
use std::path::Path;

use tenta_model_formats::{
    GgufDocument, GgufLimits, GgufReadConstruction, GgufReadInput, GgufReadOutcome,
    QuantizationType, TensorDescriptor,
};

fn directory(path: &Path) -> Result<(Vec<TensorDescriptor>, u64), String> {
    let mut original = GgufReadConstruction::<std::io::Empty>::holding(
        GgufReadInput::Path {
            path: path.to_path_buf(),
        },
        GgufLimits::default(),
    );
    GgufDocument::read(&mut original, None)
        .map_err(|_| format!("{}: unreadable", path.display()))?;
    let GgufReadOutcome::Ready(ready) = original.into_ready() else {
        return Err(format!("{}: no completed read", path.display()));
    };
    let document = ready.document();
    Ok((document.tensors().to_vec(), document.data_offset()))
}

#[cfg(unix)]
fn read_exact_at(file: &File, out: &mut [u8], offset: u64) -> std::io::Result<()> {
    std::os::unix::fs::FileExt::read_exact_at(file, out, offset)
}

#[cfg(windows)]
fn read_exact_at(file: &File, mut out: &mut [u8], mut offset: u64) -> std::io::Result<()> {
    while !out.is_empty() {
        let read = std::os::windows::fs::FileExt::seek_read(file, out, offset)?;
        if read == 0 {
            return Err(std::io::ErrorKind::UnexpectedEof.into());
        }
        out = &mut out[read..];
        offset += read as u64;
    }
    Ok(())
}

fn bytes(file: &File, base: u64, tensor: &TensorDescriptor) -> Result<Vec<u8>, String> {
    let mut out = vec![0_u8; usize::try_from(tensor.byte_len).map_err(|e| e.to_string())?];
    read_exact_at(file, &mut out, base + tensor.relative_offset)
        .map_err(|error| format!("{}: {error}", tensor.name))?;
    Ok(out)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let [old, new] = arguments.as_slice() else {
        return Err("usage: bridge-q8-equivalence <q8_0-era.gguf> <as-released.gguf>".into());
    };
    let (old_tensors, old_base) = directory(Path::new(old))?;
    let (new_tensors, new_base) = directory(Path::new(new))?;
    let (old_file, new_file) = (File::open(old)?, File::open(new)?);
    let find = |tensors: &[TensorDescriptor], name: &str| {
        tensors.iter().find(|tensor| tensor.name == name).cloned()
    };
    let (mut converted, mut equal, mut only_new, mut converted_bytes) = (0, 0, 0, 0_u64);
    let (mut bf16_converted, mut bf16_bytes) = (0, 0_u64);
    for tensor in &new_tensors {
        let Some(earlier) = find(&old_tensors, &tensor.name) else {
            only_new += 1;
            continue;
        };
        if tensor.quantization == QuantizationType::I8 {
            if earlier.quantization != QuantizationType::Q8_0
                || earlier.dimensions != tensor.dimensions
            {
                return Err(format!(
                    "{}: the earlier tensor is not Q8_0 of its shape",
                    tensor.name
                )
                .into());
            }
            let stem = tensor
                .name
                .strip_suffix(".weight")
                .ok_or("an I8 tensor not .weight")?;
            let scale = find(&new_tensors, &format!("{stem}.weight_scale"))
                .ok_or_else(|| format!("{}: no channel scale", tensor.name))?;
            let codes = bytes(&new_file, new_base, tensor)?;
            let scales = bytes(&new_file, new_base, &scale)?;
            let expected = bytes(&old_file, old_base, &earlier)?;
            let columns = usize::try_from(tensor.dimensions[0])?;
            let q8_row = columns / 32 * 34;
            let mut row_bytes = vec![0_u8; q8_row];
            for (row, codes) in codes.chunks_exact(columns).enumerate() {
                tenta_serving::producer::fp8_channel_q8_0_row(
                    codes,
                    [scales[2 * row], scales[2 * row + 1]],
                    &mut row_bytes,
                )
                .map_err(|refusal| format!("{} row {row}: {refusal}", tensor.name))?;
                if row_bytes != expected[row * q8_row..(row + 1) * q8_row] {
                    return Err(
                        format!("{} row {row}: differs from the Q8_0 file", tensor.name).into(),
                    );
                }
            }
            converted += 1;
            converted_bytes += expected.len() as u64;
        } else if tensor.quantization == QuantizationType::Bf16
            && earlier.quantization == QuantizationType::Q8_0
        {
            if earlier.dimensions != tensor.dimensions {
                return Err(
                    format!("{}: the earlier tensor is not of its shape", tensor.name).into(),
                );
            }
            let values = bytes(&new_file, new_base, tensor)?;
            let expected = bytes(&old_file, old_base, &earlier)?;
            let columns = usize::try_from(tensor.dimensions[0])?;
            let q8_row = columns / 32 * 34;
            let mut row_bytes = vec![0_u8; q8_row];
            for (row, values) in values.chunks_exact(2 * columns).enumerate() {
                tenta_serving::producer::bf16_q8_0_row(values, &mut row_bytes)
                    .map_err(|refusal| format!("{} row {row}: {refusal}", tensor.name))?;
                if row_bytes != expected[row * q8_row..(row + 1) * q8_row] {
                    return Err(
                        format!("{} row {row}: differs from the Q8_0 file", tensor.name).into(),
                    );
                }
            }
            bf16_converted += 1;
            bf16_bytes += expected.len() as u64;
        } else {
            if earlier.quantization != tensor.quantization
                || earlier.dimensions != tensor.dimensions
                || bytes(&old_file, old_base, &earlier)? != bytes(&new_file, new_base, tensor)?
            {
                return Err(format!("{}: differs between the two files", tensor.name).into());
            }
            equal += 1;
        }
    }
    let missing = old_tensors
        .iter()
        .filter(|tensor| find(&new_tensors, &tensor.name).is_none())
        .count();
    println!(
        "bridge-q8-equivalence fp8_converted={converted} fp8_q8_bytes={converted_bytes} \
         bf16_converted={bf16_converted} bf16_q8_bytes={bf16_bytes} equal={equal} \
         only_new={only_new} only_old={missing} verdict={}",
        if missing == 0 { "equal" } else { "missing" }
    );
    if missing != 0 {
        return Err("a tensor of the earlier file is not in the new one".into());
    }
    Ok(())
}
