// =============================================================================
// File: mlx_npz_fixtures.rs
// Description: Holds the MLX quantized reading of archives MLX 0.29.3 itself wrote on the Apple machine (mx.savez, mx.savez_compressed, and numpy's np.savez on the same Python 3.9.6) to its reading of the safetensors twin mx.save_safetensors wrote in the same run.
// Example: cargo test -p tenta-model-formats --test mlx_npz_fixtures
// =============================================================================

//! The fixtures are written by `evidence/TF-P02-079/scripts/mlx_npz_fixtures.py` (TF-P02-079 MLX
//! review, M-1). Python 3.9's `zipfile`, under the `force_zip64=True` that `mx.savez` and
//! `np.savez` pass, gives every local header the real 32-bit sizes and a ZIP64 field repeating
//! them; the reader refused that framing before the review.
use tenta_model_formats::npy::{MlxNumericDtype, NpyLimits};
use tenta_model_formats::npz::{NpzBudget, NpzDocument, NpzLimits, read_npz};
use tenta_model_formats::{
    MlxMode, MlxQuantizedTensor, SafetensorsBudget, SafetensorsDocument, SafetensorsLimits,
    mlx_quantized_tensors, read_mlx_quantization,
};

const CONFIG: &[u8] = include_bytes!("fixtures/mlx-npz/config.json");
const TWIN: &[u8] = include_bytes!("fixtures/mlx-npz/model.safetensors");
const STORED: &[u8] = include_bytes!("fixtures/mlx-npz/mlx-stored.npz");
const DEFLATED: &[u8] = include_bytes!("fixtures/mlx-npz/mlx-deflated.npz");
const NUMPY: &[u8] = include_bytes!("fixtures/mlx-npz/numpy-stored.npz");

fn twin() -> SafetensorsDocument {
    let mut budget = SafetensorsBudget::single_file(SafetensorsLimits::default()).expect("budget");
    SafetensorsDocument::read(TWIN, TWIN.len() as u64, &mut budget).expect("the twin")
}

fn archive(bytes: &[u8]) -> NpzDocument<'_> {
    read_npz(
        bytes,
        &mut NpzBudget::new(NpzLimits::default()).expect("budget"),
        NpyLimits::default(),
        None,
    )
    .expect("an archive MLX wrote")
}

fn sorted(mut tensors: Vec<MlxQuantizedTensor>) -> Vec<MlxQuantizedTensor> {
    tensors.sort_by(|a, b| a.module.cmp(&b.module));
    tensors
}

/// The bytes of a tensor of the twin.
fn twin_bytes<'a>(document: &SafetensorsDocument, name: &str) -> &'a [u8] {
    let tensor = document.tensor(name).expect("a twin tensor");
    let start = (document.data_offset() + tensor.relative_offset) as usize;
    &TWIN[start..start + tensor.byte_len as usize]
}

/// The payload of an archive member.
fn member_bytes<'a>(archive: &'a NpzDocument<'_>, name: &str) -> &'a [u8] {
    let member = archive
        .members()
        .iter()
        .find(|member| member.entry().key() == name)
        .expect("an archive member");
    &member.source_bytes()[member.array().expect("an array").payload_offset()..]
}

/// **Archives MLX wrote read exactly as the safetensors file MLX wrote beside them**: stored and
/// deflated, every quantized weight with the same setting, and its codes, scales and biases
/// byte-identical — BF16 (`<V2`) at 2, 3, 6 and 4 bits (`mxfp4`, `|u1` scales), F16 at 4 and 5
/// bits, F32 at 8 and 3 bits, groups 32, 64 and 128.
///
/// Mutation caught: refusing Python 3.9's redundant local ZIP64 field again, or reading `<V2`
/// as anything but MLX's bfloat16.
#[test]
fn archives_mlx_wrote_read_as_its_safetensors_twin() {
    let declared = read_mlx_quantization(CONFIG)
        .expect("a declaration")
        .expect("one");
    let twin = twin();
    let expected = sorted(mlx_quantized_tensors(&twin, Some(&declared), &|_| None).expect("read"));
    assert_eq!(
        expected
            .iter()
            .map(|t| (
                t.module.as_str(),
                t.rows,
                t.columns,
                t.setting.bits,
                t.setting.group,
                t.setting.mode,
                t.scale_dtype
            ))
            .collect::<Vec<_>>(),
        vec![
            (
                "layers.0.bf16_b2",
                8,
                128,
                2,
                32,
                MlxMode::Affine,
                MlxNumericDtype::Bfloat16
            ),
            (
                "layers.0.bf16_b3",
                8,
                128,
                3,
                64,
                MlxMode::Affine,
                MlxNumericDtype::Bfloat16
            ),
            (
                "layers.0.bf16_b6",
                4,
                256,
                6,
                128,
                MlxMode::Affine,
                MlxNumericDtype::Bfloat16
            ),
            (
                "layers.1.f16_b4",
                8,
                128,
                4,
                64,
                MlxMode::Affine,
                MlxNumericDtype::Float16
            ),
            (
                "layers.1.f16_b5",
                8,
                128,
                5,
                32,
                MlxMode::Affine,
                MlxNumericDtype::Float16
            ),
            (
                "layers.2.f32_b3",
                4,
                256,
                3,
                128,
                MlxMode::Affine,
                MlxNumericDtype::Float32
            ),
            (
                "layers.2.f32_b8",
                8,
                128,
                8,
                64,
                MlxMode::Affine,
                MlxNumericDtype::Float32
            ),
            (
                "layers.3.mx_fp4",
                8,
                128,
                4,
                32,
                MlxMode::Mxfp4,
                MlxNumericDtype::Uint8
            ),
        ]
    );
    for bytes in [STORED, DEFLATED] {
        let archive = archive(bytes);
        assert_eq!(
            sorted(mlx_quantized_tensors(&archive, Some(&declared), &|_| None).expect("read")),
            expected
        );
        for tensor in &expected {
            for role in ["weight", "scales", "biases"] {
                let name = format!("{}.{role}", tensor.module);
                if twin.tensor(&name).is_some() {
                    assert_eq!(
                        member_bytes(&archive, &name),
                        twin_bytes(&twin, &name),
                        "{name}"
                    );
                }
            }
        }
    }
}

/// **numpy's own `np.savez` on the same Python** frames its members the same way and reads as
/// the twin's F16- and F32-scaled weights.
#[test]
fn numpy_on_the_same_python_reads_as_the_twin() {
    let declared = read_mlx_quantization(CONFIG)
        .expect("a declaration")
        .expect("one");
    let twin = twin();
    let archive = archive(NUMPY);
    let found = sorted(mlx_quantized_tensors(&archive, Some(&declared), &|_| None).expect("read"));
    let expected: Vec<MlxQuantizedTensor> =
        sorted(mlx_quantized_tensors(&twin, Some(&declared), &|_| None).expect("read"))
            .into_iter()
            .filter(|t| t.module.starts_with("layers.1.") || t.module.starts_with("layers.2."))
            .collect();
    assert_eq!(found, expected);
    for tensor in &found {
        for role in ["weight", "scales", "biases"] {
            let name = format!("{}.{role}", tensor.module);
            assert_eq!(
                member_bytes(&archive, &name),
                twin_bytes(&twin, &name),
                "{name}"
            );
        }
    }
}
