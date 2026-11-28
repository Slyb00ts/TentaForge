// =============================================================================
// File: tests.rs
// Description: The vision tower artifact's tests: a tiny `qwen3vl_merger` mmproj written by the workspace's GGUF writer becomes an artifact whose chunks carry the file's own bytes; a quantized matrix, a DeepStack layer and another projector are refused by name; the real Qwen 3.8 mmproj (ignored) names its 334 tensors.
// Example: cargo test -p tenta-serving vision_artifact
// =============================================================================

use super::*;
use std::path::PathBuf;
use tenta_execution_artifact::{COMPONENT_CONSTANTS, COMPONENT_METADATA, COMPONENT_WEIGHTS};
use tenta_model_formats::{PlannedTensor, QuantizationType as Q, WrittenValue, write_gguf};

/// What the tiny file varies by.
#[derive(Clone, Copy)]
struct Variant {
    /// The storage of `mm.0.weight`.
    merger: Q,
    projector: &'static str,
    deepstack: bool,
}

const PLAIN: Variant = Variant {
    merger: Q::Bf16,
    projector: "qwen3vl_merger",
    deepstack: false,
};

/// A value the file holds at `index` of tensor `seed`: distinct, exact in BF16.
fn value(seed: usize, index: usize) -> f32 {
    ((seed * 31 + index * 7) % 61) as f32 / 8.0 - 3.0
}

/// Writes a one-block tower of hidden 8 over two heads, patch 2, a 2 x 2 position table and rows of
/// four, to `path`.
fn write_tiny_mmproj(path: &std::path::Path, variant: Variant) {
    let (h, f, p, m, out) = (8_u64, 16_u64, 2_u64, 32_u64, 4_u64);
    let mut tensors: Vec<(PlannedTensor, Vec<u8>)> = Vec::new();
    let mut add = |name: &str, dims: Vec<u64>, q: Q| {
        let seed = tensors.len();
        let count: u64 = dims.iter().product();
        let values = (0..count as usize).map(|i| value(seed, i));
        let bytes: Vec<u8> = match q {
            Q::F32 => values.flat_map(f32::to_le_bytes).collect(),
            Q::Bf16 => values
                .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
                .collect(),
            // one Q8_0 block a 32-value row: scale 1/8 in F16 (0x3000), codes zero
            _ => (0..count / 32)
                .flat_map(|_| {
                    let mut block = vec![0_u8; 34];
                    block[..2].copy_from_slice(&0x3000_u16.to_le_bytes());
                    block
                })
                .collect(),
        };
        tensors.push((
            PlannedTensor {
                name: name.to_owned(),
                dimensions: dims,
                quantization: q,
            },
            bytes,
        ));
    };
    add("v.patch_embd.weight", vec![p, p, 3, h], Q::F32);
    add("v.patch_embd.weight.1", vec![p, p, 3, h], Q::F32);
    add("v.patch_embd.bias", vec![h], Q::F32);
    add("v.position_embd.weight", vec![h, 4], Q::F32);
    for (suffix, dims, q) in [
        ("ln1.weight", vec![h], Q::F32),
        ("ln1.bias", vec![h], Q::F32),
        ("attn_qkv.weight", vec![h, 3 * h], Q::Bf16),
        ("attn_qkv.bias", vec![3 * h], Q::F32),
        ("attn_out.weight", vec![h, h], Q::Bf16),
        ("attn_out.bias", vec![h], Q::F32),
        ("ln2.weight", vec![h], Q::F32),
        ("ln2.bias", vec![h], Q::F32),
        ("ffn_up.weight", vec![h, f], Q::Bf16),
        ("ffn_up.bias", vec![f], Q::F32),
        ("ffn_down.weight", vec![f, h], Q::Bf16),
        ("ffn_down.bias", vec![h], Q::F32),
    ] {
        add(&format!("v.blk.0.{suffix}"), dims, q);
    }
    add("v.post_ln.weight", vec![h], Q::F32);
    add("v.post_ln.bias", vec![h], Q::F32);
    add("mm.0.weight", vec![m, m], variant.merger);
    add("mm.0.bias", vec![m], Q::F32);
    add("mm.2.weight", vec![m, out], Q::Bf16);
    add("mm.2.bias", vec![out], Q::F32);
    let metadata = vec![
        (
            "general.architecture".to_owned(),
            WrittenValue::String("clip".into()),
        ),
        (
            "clip.projector_type".to_owned(),
            WrittenValue::String(variant.projector.into()),
        ),
        (
            "clip.vision.projection_dim".to_owned(),
            WrittenValue::Uint32(4),
        ),
        ("clip.vision.patch_size".to_owned(), WrittenValue::Uint32(2)),
        (
            "clip.vision.embedding_length".to_owned(),
            WrittenValue::Uint32(8),
        ),
        (
            "clip.vision.feed_forward_length".to_owned(),
            WrittenValue::Uint32(16),
        ),
        (
            "clip.vision.block_count".to_owned(),
            WrittenValue::Uint32(1),
        ),
        (
            "clip.vision.attention.head_count".to_owned(),
            WrittenValue::Uint32(2),
        ),
        (
            "clip.vision.spatial_merge_size".to_owned(),
            WrittenValue::Uint32(2),
        ),
        (
            "clip.vision.attention.layer_norm_epsilon".to_owned(),
            WrittenValue::Float32(1e-6),
        ),
        (
            "clip.vision.image_mean".to_owned(),
            WrittenValue::Float32Array(vec![0.5, 0.5, 0.5]),
        ),
        (
            "clip.vision.image_std".to_owned(),
            WrittenValue::Float32Array(vec![0.5, 0.5, 0.5]),
        ),
        (
            "clip.vision.is_deepstack_layers".to_owned(),
            WrittenValue::BoolArray(vec![variant.deepstack]),
        ),
    ];
    let planned: Vec<PlannedTensor> = tensors.iter().map(|(t, _)| t.clone()).collect();
    let file = std::fs::File::create(path).expect("create");
    write_gguf(
        std::io::BufWriter::new(file),
        &metadata,
        &planned,
        |index, buffer| {
            buffer.extend_from_slice(&tensors[index].1);
            Ok(())
        },
    )
    .expect("write");
}

/// The tiny file of `variant` made an artifact (or refused), the file removed after.
fn artifact_of(variant: Variant, tag: &str) -> ServingResult<(VisionArtifact, Vec<u8>)> {
    let path = std::env::temp_dir().join(format!(
        "tenta-vision-artifact-{}-{tag}.gguf",
        std::process::id()
    ));
    write_tiny_mmproj(&path, variant);
    let result = vision_artifact_from_path(&path);
    let _ = std::fs::remove_file(&path);
    result
}

/// **A tiny mmproj becomes the tower's artifact, and its chunks are the file's bytes**: the vision
/// block read from the keys, every tensor a source, the `BF16` planes in the weights span, the load
/// snapshot under the registered profile, and every weights chunk the plane's own payload.
#[test]
fn a_tiny_mmproj_becomes_an_artifact_whose_chunks_are_the_files_bytes() {
    let (artifact, file) = artifact_of(PLAIN, "plain").expect("the artifact");
    let vision = artifact.vision().expect("the block").clone();
    assert_eq!(
        (
            vision.hidden,
            vision.heads,
            vision.position_side,
            vision.projection
        ),
        (8, 2, 2, 4)
    );
    assert_eq!((vision.min_rows, vision.max_rows), (8, 4096));
    assert_eq!(artifact.metadata.sources.len(), 22);
    assert_eq!(artifact.manifest.schedule_class, 2);
    let snapshot = artifact.load_snapshot().expect("the snapshot");
    assert_eq!(snapshot.profile.name().expect("a name"), VISION_PROFILE);
    assert_eq!(snapshot.shape.context, 4096 * 4);
    let (mut metadata, mut weights) = (Vec::new(), Vec::new());
    let mut constants_bytes = 0_usize;
    artifact
        .for_each_chunk(&file, |component, offset, bytes, _| {
            match component {
                COMPONENT_METADATA => metadata.extend_from_slice(bytes),
                COMPONENT_CONSTANTS => constants_bytes += bytes.len(),
                COMPONENT_WEIGHTS => weights.push((offset, bytes.to_vec())),
                _ => panic!("an unknown component"),
            }
            Ok(())
        })
        .expect("the chunks");
    assert_eq!(metadata, artifact.metadata_bytes);
    assert!(constants_bytes > 0);
    let planes: Vec<_> = artifact
        .metadata
        .sources
        .iter()
        .filter(|source| source.destination_span == 0)
        .collect();
    assert_eq!(planes.len(), 6);
    for plane in planes {
        let (_, bytes) = weights
            .iter()
            .find(|(offset, _)| *offset == plane.destination_offset)
            .expect("a chunk at the plane's offset");
        let at = plane.source_byte_offset as usize;
        assert_eq!(
            bytes.as_slice(),
            &file[at..at + plane.source_byte_length as usize],
            "{}",
            plane.name
        );
    }
}

/// **What the profile does not keep is refused by name**: a DeepStack layer and another projector. A
/// `Q8_0` matrix is admitted since version 2 (the host widens it to F16 when it hashes it; ec7d291b).
#[test]
fn a_deepstack_layer_and_another_projector_are_refused_and_a_quantized_matrix_is_admitted() {
    let reason = |variant: Variant, tag: &str| match artifact_of(variant, tag) {
        Err(refusal) => refusal.to_string(),
        Ok(_) => panic!("{tag} was admitted"),
    };
    assert!(
        artifact_of(
            Variant {
                merger: Q::Q8_0,
                ..PLAIN
            },
            "q8"
        )
        .is_ok()
    );
    assert!(
        reason(
            Variant {
                deepstack: true,
                ..PLAIN
            },
            "deepstack"
        )
        .contains("DeepStack")
    );
    assert!(
        reason(
            Variant {
                projector: "qwen25vl_merger",
                ..PLAIN
            },
            "projector"
        )
        .contains("qwen3vl_merger")
    );
}

/// **The pinned Qwen 3.8 mmproj (BF16) is an artifact of 334 sources** (run by hand).
#[test]
#[ignore = "reads the 931 MB Qwen 3.8 mmproj"]
fn the_qwen38_mmproj_becomes_a_vision_artifact() {
    let path = std::env::var_os("TENTA_MMPROJ_BF16").map_or_else(
        || {
            PathBuf::from(tenta_test_models::path(
                "mmproj-qwen38/mmproj-Qwen3.8-27B-BF16.gguf",
            ))
        },
        PathBuf::from,
    );
    let (artifact, _) = vision_artifact_from_path(&path).expect("the artifact");
    assert_eq!(artifact.metadata.sources.len(), 334);
    let vision = artifact.vision().expect("the block");
    assert_eq!(
        (
            vision.hidden,
            vision.blocks,
            vision.projection,
            vision.position_side
        ),
        (1152, 27, 5120, 48)
    );
    println!(
        "vision-s3 artifact weights={} constants={} metadata={}",
        artifact.manifest.spans[0].length,
        artifact.manifest.spans[1].length,
        artifact.metadata_bytes.len()
    );
}
