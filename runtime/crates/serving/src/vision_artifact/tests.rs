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

/// Writes a two-block Nano tower of hidden 64 over two heads, patch 2, four patches a side and rows of 32, its matrices
/// `Q8_0`, to `path`; `change` edits the metadata first.
fn write_tiny_nano(
    path: &std::path::Path,
    change: impl FnOnce(&mut Vec<(String, WrittenValue)>),
) -> VisionMetadata {
    let triple = [0.5_f32, 0.25, 0.75].map(f32::to_bits);
    let block = VisionMetadata {
        hidden: 64,
        heads: 2,
        feed_forward: 96,
        blocks: 2,
        channels: 3,
        patch_size: 2,
        position_side: 4,
        spatial_merge: 2,
        projection: 32,
        min_rows: 1,
        max_rows: 5,
        epsilon_bits: 1e-5_f32.to_bits(),
        rope_theta_bits: 10_000.0_f32.to_bits(),
        image_mean_bits: triple,
        image_std_bits: triple,
    };
    let (planned, payloads): (Vec<_>, Vec<_>) =
        tenta_execution_artifact::nemochonk_vision_sources(&block)
            .into_iter()
            .enumerate()
            .map(|(seed, (name, dimensions))| {
                let count = dimensions.iter().product::<u64>() as usize;
                let plain = dimensions.len() != 2 || name == "mm.patch_merger.weight";
                let bytes: Vec<u8> = if plain {
                    (0..count)
                        .flat_map(|index| value(seed, index).to_le_bytes())
                        .collect()
                } else {
                    (0..count / 32)
                        .flat_map(|index| {
                            // codes of either sign, under a scale that keeps a row's sums near one
                            let mut block: [u8; 34] =
                                std::array::from_fn(|at| (seed * 31 + index * 7 + at * 53) as u8);
                            block[..2].copy_from_slice(&0x1800_u16.to_le_bytes());
                            block
                        })
                        .collect()
                };
                let tensor = PlannedTensor {
                    name,
                    dimensions,
                    quantization: if plain { Q::F32 } else { Q::Q8_0 },
                };
                (tensor, bytes)
            })
            .unzip();
    let vision = |key: &str, value| (format!("clip.vision.{key}"), value);
    let text = |value: &str| WrittenValue::String(value.to_owned());
    let floats = || WrittenValue::Float32Array(triple.map(f32::from_bits).to_vec());
    let mut metadata = vec![
        ("general.architecture".to_owned(), text("clip")),
        ("clip.projector_type".to_owned(), text("pixtral")),
        ("clip.use_silu".to_owned(), WrittenValue::Bool(true)),
        (
            "clip.rope.freq_base".to_owned(),
            WrittenValue::Float32(10_000.0),
        ),
        vision("image_resize_algo", text("bicubic_opencv")),
        vision("attention.layer_norm_epsilon", WrittenValue::Float32(1e-5)),
        vision("image_mean", floats()),
        vision("image_std", floats()),
    ];
    metadata.extend(
        [
            ("projection_dim", 32),
            ("image_size", 8),
            ("preproc_image_size", 8),
            ("patch_size", 2),
            ("embedding_length", 64),
            ("feed_forward_length", 96),
            ("block_count", 2),
            ("attention.head_count", 2),
            ("spatial_merge_size", 2),
        ]
        .map(|(key, value)| vision(key, WrittenValue::Uint32(value))),
    );
    change(&mut metadata);
    let file = std::fs::File::create(path).expect("create");
    write_gguf(
        std::io::BufWriter::new(file),
        &metadata,
        &planned,
        |index, buffer| {
            buffer.extend_from_slice(&payloads[index]);
            Ok(())
        },
    )
    .expect("write");
    block
}

/// Where the test `tag` writes its tiny Nano tower.
fn nano_path(tag: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "tenta-nano-vision-artifact-{}-{tag}.gguf",
        std::process::id()
    ))
}

/// The tiny Nano tower whose metadata `change` edited, made an artifact (or refused).
fn nano_of(
    tag: &str,
    change: impl FnOnce(&mut Vec<(String, WrittenValue)>),
) -> (VisionMetadata, ServingResult<(VisionArtifact, Vec<u8>)>) {
    let path = nano_path(tag);
    let block = write_tiny_nano(&path, change);
    let result = vision_artifact_from_path(&path);
    let _ = std::fs::remove_file(&path);
    (block, result)
}

/// **A Nano mmproj is known by its projector and becomes its own profile's artifact**: the block its keys say, every
/// `Q8_0` matrix's own blocks in the weights span with none widened, and a reader of a client's images that spells
/// them its way.
#[test]
fn a_tiny_nano_mmproj_keeps_its_files_blocks_and_names_its_reader() {
    use crate::image_input::ImageReader;
    let (block, made) = nano_of("plain", |_| {});
    let (artifact, file) = made.expect("the artifact");
    assert_eq!(*artifact.vision().expect("the block"), block);
    assert_eq!(artifact.profile(), "nemochonk-vision-tower");
    assert!(is_tower(artifact.profile()) && is_tower(VISION_PROFILE) && !is_tower("whisper"));
    let snapshot = artifact.load_snapshot().expect("the snapshot");
    assert_eq!(snapshot.profile.name().expect("a name"), artifact.profile());
    assert_eq!(snapshot.shape.context, 16, "the most patches of an image");
    let mut weights = Vec::new();
    artifact
        .for_each_chunk(&file, |component, offset, bytes, _| {
            if component == COMPONENT_WEIGHTS {
                weights.push((offset, bytes.to_vec()));
            }
            Ok(())
        })
        .expect("the chunks");
    let matrices: Vec<_> = artifact
        .metadata
        .sources
        .iter()
        .filter(|source| source.destination_span == 0)
        .collect();
    // seven a block, the patch embedding and the merger's three
    assert_eq!(matrices.len(), 2 * 7 + 4);
    for matrix in matrices {
        let (_, bytes) = weights
            .iter()
            .find(|(offset, _)| *offset == matrix.destination_offset)
            .expect("a chunk at the matrix's offset");
        let at = matrix.source_byte_offset as usize;
        assert_eq!(matrix.source_encoding, matrix.destination_encoding);
        assert_eq!(
            bytes.as_slice(),
            &file[at..at + matrix.source_byte_length as usize],
            "{}",
            matrix.name
        );
    }
    let reader = ImageReader::of_tower(&artifact).expect("a reader");
    assert_eq!(
        (reader.pad(), reader.closing()),
        ("[IMG]", Some("[IMG_END]"))
    );
    let ImageReader::LongestEdge(spec) = reader else {
        panic!("a Nano tower reads by its longest edge")
    };
    assert_eq!((spec.patch, spec.merge, spec.longest_edge), (2, 2, 8));
    assert_eq!(spec.std, [0.5, 0.25, 0.75]);
    let (qwen, _) = artifact_of(PLAIN, "reader").expect("the other tower");
    assert_eq!(
        ImageReader::of_tower(&qwen).expect("a reader"),
        ImageReader::QwenVl
    );
}

/// **The CPU oracle, which reads the same file by itself, answers the rows the artifact declares**: as many for the
/// largest image as its block says, the file's own break row between the two merged ones, and other rows for another
/// image.
#[test]
fn the_oracle_answers_the_rows_a_nano_artifact_declares() {
    let path = nano_path("oracle");
    let block = write_tiny_nano(&path, |_| {});
    let side = block.position_side as usize;
    let width = block.projection as usize;
    let image = |seed| -> Vec<f32> {
        (0..side * side * 12)
            .map(|index| value(seed, index))
            .collect()
    };
    let (one, other) = (image(1), image(2));
    let rows =
        tenta_vision_tower::nemochonk_rows(&path, &[(side, side, &one), (side, side, &other)]);
    let _ = std::fs::remove_file(&path);
    let rows = rows.expect("two windows");
    let break_row = tenta_execution_artifact::nemochonk_vision_sources(&block)
        .iter()
        .position(|source| source.0 == "v.token_embd.img_break")
        .expect("the break row");
    for rows in &rows {
        assert_eq!(rows.len(), block.max_rows as usize * width);
        assert!(rows.iter().all(|value| value.is_finite()));
        let expected: Vec<f32> = (0..width).map(|index| value(break_row, index)).collect();
        assert_eq!(rows[2 * width..3 * width], expected);
    }
    assert_ne!(rows[0][..width], rows[1][..width]);
}

/// **A `pixtral` file of another graph or another image processing is refused by the key that says so**: a Mistral or a
/// Pixtral release shares the projector's name and the tensors' names.
#[test]
fn a_pixtral_mmproj_that_is_no_nano_tower_is_refused_by_its_key() {
    let without = |key: &'static str| {
        move |metadata: &mut Vec<(String, WrittenValue)>| metadata.retain(|entry| entry.0 != key)
    };
    let set = |key: &'static str, value: WrittenValue| {
        move |metadata: &mut Vec<(String, WrittenValue)>| {
            for entry in metadata.iter_mut().filter(|entry| entry.0 == key) {
                entry.1 = value.clone();
            }
        }
    };
    let reason = |tag: &str, made: ServingResult<_>| match made {
        Err(refusal) => refusal.to_string(),
        Ok(_) => panic!("{tag} was admitted"),
    };
    for key in [
        "clip.use_silu",
        "clip.vision.image_resize_algo",
        "clip.rope.freq_base",
    ] {
        let said = reason(key, nano_of("without", without(key)).1);
        assert!(said.contains(key), "{key}: {said}");
    }
    for (key, value) in [
        ("clip.vision.preproc_image_size", 12),
        ("clip.vision.image_size", 12),
        ("clip.vision.patch_size", 3),
    ] {
        let said = reason(key, nano_of("set", set(key, WrittenValue::Uint32(value))).1);
        assert!(said.contains("clip.vision."), "{key}: {said}");
    }
    let said = reason(
        "hidden",
        nano_of(
            "hidden",
            set("clip.vision.embedding_length", WrittenValue::Uint32(32)),
        )
        .1,
    );
    assert!(said.contains("mm."), "the first tensor it is not: {said}");
}

/// **The Nano Preview's mmproj is an artifact of 277 sources** (run by hand).
#[test]
#[ignore = "reads the 1.8 GB Nano mmproj"]
fn the_nano_mmproj_becomes_a_vision_artifact() {
    let (artifact, _) = vision_artifact_from_path(std::path::Path::new(tenta_test_models::path(
        "whole/mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf",
    )))
    .expect("the artifact");
    assert_eq!(artifact.metadata.sources.len(), 277);
    let vision = artifact.vision().expect("the block");
    assert_eq!(
        (
            vision.hidden,
            vision.blocks,
            vision.position_side,
            vision.max_rows
        ),
        (2048, 30, 110, 3079)
    );
    println!(
        "nano tower artifact weights={} constants={} metadata={}",
        artifact.manifest.spans[0].length,
        artifact.manifest.spans[1].length,
        artifact.metadata_bytes.len()
    );
}
