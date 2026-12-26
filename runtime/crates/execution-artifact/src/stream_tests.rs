// =============================================================================
// File: stream_tests.rs
// Description: The routed-stream profile's codec tests: the profile body and the stream block's fixed part against their independent goldens, Qwen3.8-Flash-Next's 1,047 sources rebuilt from the converted file's facts with their byte totals recomputed independently, the placement of each family, the metadata encoded, finalized into a manifest and decoded back, and the refusals the amendment adds.
// Example: cargo test -p tenta-execution-artifact stream
// =============================================================================

use super::*;
use crate::{
    AdmittedSourceDescriptor, BindingSchemaExpectation, ExecutionManifest, ResidentProfile,
    ResidentProfileKind, chunk_count, decode_resident_profile_body, resident_profiles,
};
use crate::{MOE_BINDING_SCHEMA_DIGEST, MOE_BINDING_SCHEMA_ID, MOE_BINDING_SCHEMA_VERSION};
use tenta_core_types::SchemaId;

const PROFILE_GOLDEN: &[u8] = include_bytes!("../goldens/qwen4-exp-v1.bin");
const BLOCK_GOLDEN: &[u8] = include_bytes!("../goldens/qwen4-exp-stream-v8.bin");

fn hash(name: &str, value: u8) -> ContentHash {
    ContentHash::new(SchemaId::of_source(name).expect("schema"), [value; 32])
}

fn profile() -> &'static ResidentProfile {
    resident_profiles()
        .expect("profiles")
        .iter()
        .find(|profile| profile.name == "qwen4-exp" && profile.version == 1)
        .expect("the qwen4-exp profile is registered")
}

fn stream_binding() -> BindingSchemaExpectation {
    BindingSchemaExpectation {
        id: STREAM_BINDING_SCHEMA_ID.to_owned(),
        version: STREAM_BINDING_SCHEMA_VERSION,
        hash: ContentHash::new(
            SchemaId::new("binding-schema", 1).expect("schema"),
            STREAM_BINDING_SCHEMA_DIGEST,
        ),
    }
}

/// The test's own source encodings: BF16 (fixed code 1), the expert unit (`mxfp4` row-major, 94),
/// ggml `MXFP4` (180).
const SOURCE_BF16: u32 = 1;
const SOURCE_UNIT: u32 = 94;
const SOURCE_GGML_MXFP4: u32 = 180;

/// **Bytes of a tensor, from the storage table** written out here, not read from the code under
/// test: BF16 two bytes a value; ggml `MXFP4` 17 bytes a block of 32; an expert unit tensor its
/// unit bytes times its units (the file's `I8` container).
fn file_bytes(dimensions: &[u64], encoding: u32) -> u64 {
    let values: u64 = dimensions.iter().product();
    match encoding {
        SOURCE_BF16 => values * 2,
        SOURCE_GGML_MXFP4 => values / 32 * 17,
        SOURCE_UNIT => values,
        _ => unreachable!("the test's table"),
    }
}

/// **Qwen3.8-Flash-Next's converted tensors, from the converter's evidence** (the frozen file's
/// 1,050 tensors less the three `I64` buffers; `evidence/TF-P02-138/converter-20261112.md` §3):
/// 48 layers, every fourth (3, 7, …) sparse attention, the rest Gated DeltaNet; each with both gated
/// residuals and the routed feed-forward; layer 1 with the n-gram layer; the MTP layer; the
/// embedding, the head and the two final mixers. Spans are laid back to back from 4,096.
fn flash_next_spans() -> Vec<StreamSourceSpan> {
    let mut tensors: Vec<(String, Vec<u64>, u32)> = Vec::new();
    let unit = 2_613_248_u64;
    let mut layer = |prefix: String, sparse: bool, ngram: bool| {
        for residual in ["attn_hyper_connection", "mlp_hyper_connection"] {
            let name = |suffix: &str| format!("{prefix}{residual}.{suffix}");
            tensors.push((
                name("block_inject_weight.weight"),
                vec![10_240, 4],
                SOURCE_BF16,
            ));
            tensors.push((name("hc_norm.weight"), vec![10_240], SOURCE_BF16));
            tensors.push((
                name("input_mix_weight_down.weight"),
                vec![10_240, 320],
                SOURCE_BF16,
            ));
            tensors.push((
                name("input_mix_weight_up.weight"),
                vec![320, 10_240],
                SOURCE_BF16,
            ));
        }
        let name = |suffix: &str| format!("{prefix}{suffix}");
        tensors.push((name("mlp.expert_units"), vec![unit, 512], SOURCE_UNIT));
        tensors.push((name("mlp.shared_expert_unit"), vec![unit, 1], SOURCE_UNIT));
        tensors.push((name("mlp.gate.weight"), vec![2_560, 512], SOURCE_BF16));
        tensors.push((
            name("mlp.shared_expert_gate.weight"),
            vec![2_560, 1],
            SOURCE_BF16,
        ));
        if sparse {
            tensors.push((
                name("self_attn.q_proj.weight"),
                vec![2_560, 12_288],
                SOURCE_GGML_MXFP4,
            ));
            tensors.push((
                name("self_attn.k_proj.weight"),
                vec![2_560, 512],
                SOURCE_GGML_MXFP4,
            ));
            tensors.push((
                name("self_attn.v_proj.weight"),
                vec![2_560, 512],
                SOURCE_GGML_MXFP4,
            ));
            tensors.push((
                name("self_attn.o_proj.weight"),
                vec![6_144, 2_560],
                SOURCE_GGML_MXFP4,
            ));
            tensors.push((name("self_attn.q_norm.weight"), vec![256], SOURCE_BF16));
            tensors.push((name("self_attn.k_norm.weight"), vec![256], SOURCE_BF16));
            tensors.push((
                name("self_attn.indexer.index_qk_proj.weight"),
                vec![2_560, 640],
                SOURCE_BF16,
            ));
            tensors.push((
                name("self_attn.indexer.q_layernorm.weight"),
                vec![128],
                SOURCE_BF16,
            ));
            tensors.push((
                name("self_attn.indexer.k_layernorm.weight"),
                vec![128],
                SOURCE_BF16,
            ));
        } else {
            tensors.push((
                name("linear_attn.in_proj_qkv.weight"),
                vec![2_560, 10_240],
                SOURCE_GGML_MXFP4,
            ));
            tensors.push((
                name("linear_attn.in_proj_z.weight"),
                vec![2_560, 6_144],
                SOURCE_GGML_MXFP4,
            ));
            tensors.push((
                name("linear_attn.out_proj.weight"),
                vec![6_144, 2_560],
                SOURCE_GGML_MXFP4,
            ));
            tensors.push((
                name("linear_attn.in_proj_a.weight"),
                vec![2_560, 48],
                SOURCE_BF16,
            ));
            tensors.push((
                name("linear_attn.in_proj_b.weight"),
                vec![2_560, 48],
                SOURCE_BF16,
            ));
            tensors.push((
                name("linear_attn.conv1d.weight"),
                vec![4, 1, 10_240],
                SOURCE_BF16,
            ));
            tensors.push((name("linear_attn.A_log"), vec![48], SOURCE_BF16));
            tensors.push((name("linear_attn.dt_bias"), vec![48], SOURCE_BF16));
            tensors.push((name("linear_attn.norm.weight"), vec![128], SOURCE_BF16));
        }
        if ngram {
            tensors.push((
                name("ple.key_proj.weight"),
                vec![2_560, 10_240],
                SOURCE_BF16,
            ));
            tensors.push((
                name("ple.value_proj.weight"),
                vec![2_560, 2_560],
                SOURCE_BF16,
            ));
            tensors.push((name("ple.conv1d.weight"), vec![4, 1, 10_240], SOURCE_BF16));
            for norm in ["norm_conv", "norm_key", "norm_query"] {
                tensors.push((
                    name(&format!("ple.{norm}.weight")),
                    vec![10_240],
                    SOURCE_BF16,
                ));
            }
        }
    };
    for ordinal in 0..48 {
        layer(format!("layers.{ordinal}."), ordinal % 4 == 3, ordinal == 1);
    }
    layer("mtp.layers.0.".to_owned(), true, false);
    for prefix in ["", "mtp."] {
        let name = |suffix: &str| format!("{prefix}hyper_connection_mixer.{suffix}");
        tensors.push((name("hc_norm.weight"), vec![10_240], SOURCE_BF16));
        tensors.push((
            name("input_mix_weight_down.weight"),
            vec![10_240, 320],
            SOURCE_BF16,
        ));
        tensors.push((
            name("input_mix_weight_up.weight"),
            vec![320, 10_240],
            SOURCE_BF16,
        ));
    }
    tensors.push((
        "embed_tokens.weight".to_owned(),
        vec![2_560, 248_320],
        SOURCE_BF16,
    ));
    tensors.push((
        "lm_head.weight".to_owned(),
        vec![2_560, 248_320],
        SOURCE_BF16,
    ));
    tensors.push((
        "mtp.fc_embedding.weight".to_owned(),
        vec![2_560, 2_560],
        SOURCE_BF16,
    ));
    tensors.push((
        "mtp.fc_hidden.weight".to_owned(),
        vec![2_560, 2_560],
        SOURCE_BF16,
    ));
    tensors.push((
        "mtp.pre_fc_norm_embedding.weight".to_owned(),
        vec![2_560],
        SOURCE_BF16,
    ));
    tensors.push((
        "mtp.pre_fc_norm_hidden.weight".to_owned(),
        vec![10_240],
        SOURCE_BF16,
    ));
    let mut offset = 4_096_u64;
    tensors
        .into_iter()
        .enumerate()
        .map(|(index, (name, dimensions, encoding))| {
            let length = file_bytes(&dimensions, encoding);
            let span = StreamSourceSpan {
                name,
                offset,
                length,
                dimensions,
                encoding,
                content_hash: hash("tentaforge-model-source", (index % 250 + 1) as u8),
            };
            offset += length.div_ceil(4_096) * 4_096;
            span
        })
        .collect()
}

/// Synthetic shard records: the 128 BF16 shards in four-shard export files, then the 128 `Q4_0`
/// shards back to back in one table file (the converter's arrangement).
fn shard_records() -> Vec<StreamTableShard> {
    let rows = 2_500_012_u64;
    let mut records = Vec::new();
    for shard in 0..128_u32 {
        let offset = 8 + u64::from(shard % 4) * rows * 320;
        let start = offset / 4_096 * 4_096;
        records.push(StreamTableShard {
            encoding: TABLE_ROWS_BF16,
            shard,
            file: format!("model-{:05}-of-00131.safetensors", shard / 4 + 5),
            file_sha256: [shard as u8 + 1; 32],
            offset,
            rows,
            stride: 320,
            region_offset: start,
            region_length: (offset + rows * 320).div_ceil(4_096) * 4_096 - start,
            region_tree: [shard as u8 + 2; 32],
        });
    }
    for shard in 0..128_u32 {
        let offset = 61_440 + u64::from(shard) * rows * 90;
        let start = offset / 4_096 * 4_096;
        records.push(StreamTableShard {
            encoding: TABLE_ROWS_Q4_0,
            shard,
            file: "qwen38-flash-next-ngram-q4_0.gguf".to_owned(),
            file_sha256: [0x44; 32],
            offset,
            rows,
            stride: 90,
            region_offset: start,
            region_length: (offset + rows * 90).div_ceil(4_096) * 4_096 - start,
            region_tree: [shard as u8 + 3; 32],
        });
    }
    records
}

/// A converted block's unit layout, for a mutation.
fn unit_mut(block: &mut StreamMetadata) -> &mut StreamUnitLayout {
    match &mut block.encoding {
        StreamEncoding::Converted { unit, .. } => unit,
        StreamEncoding::Stored { .. } => panic!("a converted block"),
    }
}

/// A converted block's shard records, for a mutation.
fn shards_mut(block: &mut StreamMetadata) -> &mut Vec<StreamTableShard> {
    match &mut block.encoding {
        StreamEncoding::Converted { shards, .. } => shards,
        StreamEncoding::Stored { .. } => panic!("a converted block"),
    }
}

fn block() -> StreamMetadata {
    StreamMetadata::flash_next(shard_records()).expect("the block")
}

fn admitted(spans: &[StreamSourceSpan]) -> AdmittedSourceDescriptor {
    let end = spans
        .iter()
        .map(|span| span.offset + span.length)
        .max()
        .expect("spans");
    AdmittedSourceDescriptor {
        identity: hash("gguf-artifact", 7),
        length: end,
    }
}

fn flash_next_metadata(spans: &[StreamSourceSpan]) -> ResidentMetadata {
    stream_resident_metadata(
        block(),
        flash_next_shape(),
        hash("model-snapshot", 9),
        &admitted(spans).identity,
        spans,
    )
    .expect("Flash-Next metadata")
}

fn encode_context<'a>(
    admitted: &'a AdmittedSourceDescriptor,
    snapshot: &'a ContentHash,
    binding: &'a BindingSchemaExpectation,
) -> ResidentMetadataContext<'a> {
    ResidentMetadataContext {
        profile: profile(),
        manifest: None,
        admitted_source: admitted,
        expected_model_snapshot: snapshot,
        expected_binding_schema: binding,
    }
}

/// Synthetic leaves: one per `TREE_CHUNK_BYTES` of each destination.
fn leaves(metadata: &ResidentMetadata) -> Vec<Vec<crate::ChunkDigest>> {
    metadata
        .sources
        .iter()
        .map(|source| vec![[8; 32]; chunk_count(source.destination_length).expect("chunks")])
        .collect()
}

/// **The profile body is kind 14, recipe kind 14, the three rows, and the independent golden byte
/// for byte**; the kind runs schedule class 5, is not the 32-row interleave and not the mixed
/// schedule. Kind 13 stays the transducer draft's and unassigned, as does 15.
///
/// **Mutation caught.** Another kind code, recipe row or class; a body the Python packer did not
/// produce.
#[test]
fn the_routed_stream_profile_is_kind_fourteen_on_schedule_class_five() {
    let profile = profile();
    assert_eq!(profile.version, 1);
    assert_eq!(profile.body, PROFILE_GOLDEN);
    assert_eq!(profile.body.len(), 205);
    let body = profile.decode_body().expect("profile body");
    assert_eq!(body.profile_kind, ResidentProfileKind::RoutedStream);
    assert_eq!(body.recipes.len(), 1);
    assert_eq!(body.recipes[0].recipe_kind, 14);
    assert_eq!(body.recipes[0].formats, stream_format_recipes());
    let rows: Vec<(u32, u32)> = body.recipes[0]
        .formats
        .iter()
        .map(|row| (row.source_encoding, row.destination_encoding))
        .collect();
    assert_eq!(rows, vec![(1, 1), (94, 95), (180, 95)]);
    for row in &body.recipes[0].formats[1..] {
        assert_eq!(
            (row.block_elements, row.block_bytes, row.interleave_rows),
            (32, 17, 16),
            "the mxfp4-unit-r16 tile's geometry"
        );
    }
    let kind = body.profile_kind;
    assert_eq!(kind.schedule_class(), STREAM_SCHEDULE_CLASS);
    assert_eq!(STREAM_SCHEDULE_CLASS, 5);
    assert!(!kind.interleaves());
    assert!(!kind.is_mixed());
    assert_eq!(
        decode_resident_profile_body(PROFILE_GOLDEN).expect("golden"),
        body
    );
    assert_eq!(ResidentProfileKind::from_code(14), Ok(kind));
    assert!(ResidentProfileKind::from_code(13).is_err());
    assert_eq!(
        ResidentProfileKind::from_code(15),
        Ok(ResidentProfileKind::PostNormEncoder)
    );
    assert_eq!(
        ResidentProfileKind::from_code(16),
        Ok(ResidentProfileKind::Gemma4Text)
    );
    assert_eq!(
        ResidentProfileKind::from_code(17),
        Ok(ResidentProfileKind::VoxCpm2)
    );
    assert_eq!(
        ResidentProfileKind::from_code(18),
        Ok(ResidentProfileKind::MuseGlimmerText)
    );
    assert_eq!(
        ResidentProfileKind::from_code(19),
        Ok(ResidentProfileKind::NemoChonkNano)
    );
    assert!(ResidentProfileKind::from_code(21).is_err());
    for code in 0..13 {
        let other = ResidentProfileKind::from_code(code).expect("registered kind");
        assert_ne!(other.schedule_class(), STREAM_SCHEDULE_CLASS, "kind {code}");
    }
}

/// **The stream block's fixed part is the independent golden** (the Python packer derives the unit
/// layout from the widths and the table's sizes, offsets and multipliers from its own rule), and a
/// whole block decodes back to itself, its counts the shape's routed and stream blocks.
#[test]
fn the_flash_next_stream_block_is_the_golden() {
    let block = block();
    assert_eq!(block.fixed_bytes(), BLOCK_GOLDEN);
    assert_eq!(BLOCK_GOLDEN.len(), 532);
    block
        .admit(&flash_next_shape())
        .expect("Flash-Next's block is admitted");
    let mut writer = crate::Writer { bytes: Vec::new() };
    block.encode(&mut writer).expect("encoded");
    let mut length = 0;
    block.encoded_len(&mut length).expect("length");
    assert_eq!(writer.bytes.len(), length);
    let mut reader = crate::Reader {
        bytes: &writer.bytes,
        pos: 0,
    };
    assert_eq!(StreamMetadata::decode(&mut reader).expect("decoded"), block);
    assert_eq!(reader.pos, writer.bytes.len());
    let shape = flash_next_shape();
    assert_eq!(shape.moe, Some(block.moe_shape()));
    assert_eq!(shape.stream, Some(block.stream));
    assert_eq!(
        block.unit(),
        Some(&StreamUnitLayout {
            unit_bytes: 2_613_248,
            payload_bytes: 2_611_200,
            tile_rows: 16,
            tile_bytes: 272,
            gate_up_bytes: 1_740_800,
            down_bytes: 870_400,
        })
    );
    assert_eq!(block.table.padded_rows(), Some(320_001_536));
}

/// **Qwen3.8-Flash-Next's 1,047 sources are the converted file's, and their byte totals are the
/// converter's figures** (`converter-20261112.md` §3): 98 unit tensors of 25,137 units totalling
/// 65,689,214,976 bytes, 160 dense MXFP4 matrices of 1,446,952,960, 789 BF16 tensors of
/// 4,147,492,096 (gated residual maps, the other BF16 tensors, embedding and head). The resident
/// arena keeps every byte and starts every tensor on a page.
#[test]
fn the_flash_next_sources_are_the_converted_files() {
    let spans = flash_next_spans();
    let mut names: Vec<String> = spans.iter().map(|span| span.name.clone()).collect();
    names.sort_unstable_by(|left, right| left.as_bytes().cmp(right.as_bytes()));
    assert_eq!(
        stream_source_names(&flash_next_shape()).expect("names"),
        names
    );
    assert_eq!(names.len(), 1_047);
    let total = |encoding: u32| -> (usize, u64) {
        let of: Vec<_> = spans
            .iter()
            .filter(|span| span.encoding == encoding)
            .collect();
        (of.len(), of.iter().map(|span| span.length).sum())
    };
    assert_eq!(total(SOURCE_UNIT), (98, 65_689_214_976));
    assert_eq!(total(SOURCE_GGML_MXFP4), (160, 1_446_952_960));
    assert_eq!(total(SOURCE_BF16), (789, 4_147_492_096));
    let units: u64 = spans
        .iter()
        .filter(|span| span.encoding == SOURCE_UNIT)
        .map(|span| span.dimensions[1])
        .sum();
    assert_eq!(units, 25_137);
    let metadata = flash_next_metadata(&spans);
    for source in &metadata.sources {
        assert_eq!(source.destination_offset % 4_096, 0, "{}", source.name);
        assert_eq!(
            source.destination_length, source.source_byte_length,
            "every family keeps its bytes: {}",
            source.name
        );
        match source.source_encoding {
            SOURCE_UNIT => {
                assert_eq!(source.destination_encoding, 95);
                assert_eq!(source.destination_columns, 2_613_248);
                assert_eq!(source.destination_groups, (1_280 + 2_560) / 16);
            }
            SOURCE_GGML_MXFP4 => {
                assert_eq!(source.destination_encoding, 95);
                assert_eq!(
                    source.destination_groups * 16,
                    source.destination_rows,
                    "{}",
                    source.name
                );
            }
            _ => assert_eq!(source.destination_encoding, 1),
        }
    }
    let arena: u64 = spans
        .iter()
        .map(|span| span.length.div_ceil(4_096) * 4_096)
        .sum();
    assert_eq!(stream_layout(&metadata).expect("layout"), arena);
    assert!(arena > 64 * 1024 * 1024 * 1024 && arena <= crate::MAX_ARENA_BYTES);
    // Every layer record names its sources by role: 21 a layer, 27 on the table layer.
    assert_eq!(metadata.layers.len(), 49);
    assert_eq!(metadata.layers[1].planes.len(), 27);
    assert_eq!(metadata.layers[1].layer_kind, ROUTED_RECURRENT_LAYER);
    assert_eq!(metadata.layers[3].layer_kind, ROUTED_SPARSE_ATTENTION_LAYER);
    assert_eq!(
        metadata.layers[48].layer_kind,
        ROUTED_SPARSE_ATTENTION_LAYER
    );
    assert!(
        metadata
            .layers
            .iter()
            .enumerate()
            .all(|(index, layer)| index == 1 || layer.planes.len() == 21)
    );
}

/// **The metadata encodes, finalizes into a class-5 manifest and decodes back** with its stream
/// block; the decoded shape carries the routed and stream blocks; the manifest's weights span is
/// the arena and every tensor is a source.
#[test]
fn flash_next_metadata_round_trips_through_a_manifest() {
    let spans = flash_next_spans();
    let metadata = flash_next_metadata(&spans);
    let admitted = admitted(&spans);
    let snapshot = hash("model-snapshot", 9);
    let binding = stream_binding();
    let bytes = metadata
        .encode(&encode_context(&admitted, &snapshot, &binding))
        .expect("encoded");
    assert_eq!(&bytes[..27], STREAM_METADATA_DOMAIN);
    let manifest = stream_manifest(&metadata, &bytes, profile(), &binding, leaves(&metadata))
        .expect("manifest");
    assert_eq!(manifest.schedule_class, 5);
    assert_eq!(manifest.tensors.len(), 1_047);
    assert_eq!(
        manifest.spans[0].length,
        stream_layout(&metadata).expect("layout")
    );
    let encoded = manifest.encode().expect("manifest bytes");
    assert_eq!(
        ExecutionManifest::decode(&encoded).expect("decoded"),
        manifest
    );
    let decoded = ResidentMetadata::decode(
        &bytes,
        &ResidentMetadataContext {
            manifest: Some(&manifest),
            ..encode_context(&admitted, &snapshot, &binding)
        },
    )
    .expect("decoded");
    assert_eq!(decoded, metadata);
    assert_eq!(decoded.shape, flash_next_shape());
    // Nano owns class 7. A legacy profile cannot claim it.
    let mut class_seven = manifest;
    class_seven.schedule_class = 7;
    let class_seven = class_seven.with_derived_hashes().expect("rehashed");
    assert!(class_seven.encode().is_err());
}

/// **The stream block and a stream shape are refused under another profile**, version 8 is refused
/// without its block, and the routed-experts profile does not read it either.
#[test]
fn the_stream_block_is_refused_under_another_profile() {
    let spans = flash_next_spans();
    let metadata = flash_next_metadata(&spans);
    let admitted = admitted(&spans);
    let snapshot = hash("model-snapshot", 9);
    let binding = stream_binding();
    for other in ["amd-qwen38-mixed", "routed-experts", "amd-qwen38-mxfp4"] {
        let profile = resident_profiles()
            .expect("profiles")
            .iter()
            .find(|candidate| candidate.name == other)
            .expect("profile");
        let context = ResidentMetadataContext {
            profile,
            ..encode_context(&admitted, &snapshot, &binding)
        };
        assert!(metadata.encode(&context).is_err(), "{other}");
    }
    let mut no_block = metadata.clone();
    no_block.routed_stream = None;
    assert!(
        no_block
            .encode(&encode_context(&admitted, &snapshot, &binding))
            .is_err()
    );
    let mut wrong_version = metadata;
    wrong_version.metadata_version = 6;
    assert!(
        wrong_version
            .encode(&encode_context(&admitted, &snapshot, &binding))
            .is_err()
    );
}

/// **A routed-stream manifest is bound to `decode-routed-stream`**: `decode-routed`, another version
/// or another hash is refused by the metadata codec and by the manifest builder.
#[test]
fn another_binding_schema_is_refused() {
    let spans = flash_next_spans();
    let metadata = flash_next_metadata(&spans);
    let admitted = admitted(&spans);
    let snapshot = hash("model-snapshot", 9);
    let routed = BindingSchemaExpectation {
        id: MOE_BINDING_SCHEMA_ID.to_owned(),
        version: MOE_BINDING_SCHEMA_VERSION,
        hash: ContentHash::new(
            SchemaId::new("binding-schema", 1).expect("schema"),
            MOE_BINDING_SCHEMA_DIGEST,
        ),
    };
    let mut other_version = stream_binding();
    other_version.version = 2;
    let mut other_hash = stream_binding();
    other_hash.hash = hash("binding-schema", 3);
    for binding in [routed, other_version, other_hash] {
        let error = metadata
            .encode(&encode_context(&admitted, &snapshot, &binding))
            .expect_err("refused");
        assert!(
            error.to_string().contains("decode-routed-stream"),
            "{error}"
        );
        assert!(stream_manifest(&metadata, &[], profile(), &binding, leaves(&metadata)).is_err());
    }
}

/// **Roles 61 to 96 are refused under every other kind**, and no other kind's layer roles name them.
#[test]
fn stream_roles_are_refused_under_every_other_kind() {
    for code in 0..13 {
        let kind = ResidentProfileKind::from_code(code).expect("kind");
        for role in STREAM_ROLES {
            assert!(
                super::super::expected_name_for_role(0, role, kind).is_err(),
                "kind {code} role {role}"
            );
            for layer_kind in 0..8 {
                let (planes, norms) = super::super::expected_roles(kind, layer_kind);
                assert!(!planes.contains(&role) && !norms.contains(&role));
            }
        }
    }
    for role in STREAM_ROLES {
        assert!(role_suffix(role).is_ok(), "role {role} names a source");
    }
    assert!(role_suffix(60).is_err() && role_suffix(97).is_err());
}

/// **The hostile blocks and records**: a router word, a stream word, the unit layout or a table
/// constant that is not Flash-Next's; a missing, reordered or misplaced shard record; `Q4_0` shards
/// in two files or overlapping.
#[test]
fn hostile_stream_blocks_are_refused() {
    let mutations: [fn(&mut StreamMetadata); 14] = [
        |block| block.router.top_k = 8,
        |block| block.router.normalise_topk = 0,
        |block| block.router.qk_norm = 1,
        |block| block.stream.branch_rank = 256,
        |block| block.stream.table_rows += 128,
        |block| unit_mut(block).unit_bytes = 2_611_200,
        |block| block.table.seed = 1,
        |block| block.table.multipliers[0] += 2,
        |block| {
            shards_mut(block).pop();
        },
        |block| shards_mut(block).swap(0, 1),
        |block| shards_mut(block)[130].stride = 92,
        |block| shards_mut(block)[5].region_offset += 4_096,
        |block| shards_mut(block)[200].file = "other.gguf".to_owned(),
        |block| shards_mut(block)[140].offset -= 90,
    ];
    for (index, mutate) in mutations.iter().enumerate() {
        let mut block = block();
        mutate(&mut block);
        assert!(
            block.admit(&flash_next_shape()).is_err(),
            "mutation {index}"
        );
    }
    let mut hidden = block();
    shards_mut(&mut hidden)[3].file = "../model.safetensors".to_owned();
    assert!(hidden.admit(&flash_next_shape()).is_err());
    let mut zero = block();
    shards_mut(&mut zero)[7].region_tree = [0; 32];
    assert!(zero.admit(&flash_next_shape()).is_err());
}

/// **A file whose tensors are not the shape's is refused**: a missing tensor, another dimension, a
/// dense matrix stored BF16, a unit tensor of another unit size.
#[test]
fn a_file_of_other_tensors_is_refused() {
    let spans = flash_next_spans();
    let admitted = admitted(&spans);
    let build = |spans: &[StreamSourceSpan]| {
        stream_resident_metadata(
            block(),
            flash_next_shape(),
            hash("model-snapshot", 9),
            &admitted.identity,
            spans,
        )
    };
    let mut missing = spans.clone();
    missing.pop();
    assert!(build(&missing).is_err());
    let index = |name: &str| {
        spans
            .iter()
            .position(|span| span.name == name)
            .expect("the span")
    };
    let mut wider = spans.clone();
    wider[index("layers.0.mlp.gate.weight")].dimensions = vec![2_560, 513];
    assert!(build(&wider).is_err());
    let mut bf16 = spans.clone();
    let qkv = index("layers.0.linear_attn.in_proj_qkv.weight");
    bf16[qkv].encoding = SOURCE_BF16;
    bf16[qkv].length = 2_560 * 10_240 * 2;
    assert!(build(&bf16).is_err());
    let mut units = spans.clone();
    units[index("layers.5.mlp.expert_units")].dimensions = vec![2_611_200, 512];
    assert!(build(&units).is_err());
    let mut other_shape = flash_next_shape();
    other_shape.layers = 47;
    assert!(
        stream_resident_metadata(
            block(),
            other_shape,
            hash("model-snapshot", 9),
            &admitted.identity,
            &spans,
        )
        .is_err()
    );
}

/// **Qwen4-35B-A3B's shape, as its own file states it** (`config.json`, the GGUF's `qwen4exp.*` keys): 40 layers of
/// 2,048, every fourth sparse attention of 16 query heads over two key heads of 256 (a rotary of 64), Gated DeltaNet
/// of 16 key and 32 value heads of 128, 256 experts of 512 (8 used) and a shared one of 512, a stream of four
/// branches of rank 256, an indexer of four heads and one key of 128 over blocks of four within 2,048, the table of
/// 16 heads of 128 at layer 1 (160,003,584 rows), one drafter layer.
fn qwen4_35b_a3b_shape() -> ModelShape {
    ModelShape {
        kv_layout: None,
        layers: 40,
        hidden: 2_048,
        feed_forward: 512,
        query_heads: 16,
        kv_heads: 2,
        head_dim: 256,
        kv_elements: 512,
        rotary_dim: 64,
        rope_base: 10_000_000.0,
        epsilon: 1.0e-6,
        context: 1_048_576,
        vocabulary: 248_320,
        recurrence: Some(RecurrenceShape {
            gdp: None,
            state: 128,
            key_heads: 16,
            value_heads: 32,
            conv_kernel: 4,
            full_attention_interval: 4,
        }),
        moe: Some(MoeShape {
            expert_count: 256,
            top_k: 8,
            expert_width: 512,
            shared_experts: 1,
            shared_width: 512,
            moe_layers: 40,
            shared_gate: true,
        }),
        stream: Some(StreamShape {
            table_rows: 160_003_584,
            table_width: 128,
            branch_rank: 256,
            ..flash_next_stream()
        }),
    }
}

/// Every shard of both variants of a table of `rows` rows of `width` values in 128 shards, laid as
/// [`shard_records`] lays Flash-Next's.
fn shard_records_of(rows: u64, width: u64) -> Vec<StreamTableShard> {
    let per = rows / 128;
    let (bf16, q4) = (width * 2, width / 32 * 18);
    let region = |offset: u64, length: u64| {
        let start = offset / 4_096 * 4_096;
        (start, (offset + length).div_ceil(4_096) * 4_096 - start)
    };
    let mut records = Vec::new();
    for (encoding, stride) in [(TABLE_ROWS_BF16, bf16), (TABLE_ROWS_Q4_0, q4)] {
        for shard in 0..128_u32 {
            let offset = if encoding == TABLE_ROWS_BF16 {
                8
            } else {
                61_440 + u64::from(shard) * per * q4
            };
            let (region_offset, region_length) = region(offset, per * stride);
            records.push(StreamTableShard {
                encoding,
                shard,
                file: if encoding == TABLE_ROWS_BF16 {
                    format!("model-{shard:05}.safetensors")
                } else {
                    "table-q4_0.gguf".to_owned()
                },
                file_sha256: if encoding == TABLE_ROWS_BF16 {
                    [shard as u8 + 1; 32]
                } else {
                    [0x44; 32]
                },
                offset,
                rows: per,
                stride,
                region_offset,
                region_length,
                region_tree: [shard as u8 + 2; 32],
            });
        }
    }
    records
}

/// **Kind 14 is shape-general** (ADR-0068 amendment of 2026-12-08): Qwen4-35B-A3B's block, its table from the
/// derivation its `config.json` records or from the buffers its GGUF states alone, is admitted at its own shape; its
/// sources are named and sized by that shape; and neither member's block is admitted at the other's shape.
#[test]
fn a_second_member_of_the_family_is_admitted_at_its_own_shape() {
    let shape = qwen4_35b_a3b_shape();
    admit_stream_shape(&shape).expect("Qwen4-35B-A3B's shape");
    let config = tenta_ngram::NgramConfig::qwen4_35b_a3b();
    let hash = tenta_ngram::NgramHash::derive(&config, 248_044).expect("derive");
    let derived = StreamTable::of_hash(&hash, config.base, config.divisor as u32, config.seed, 128);
    let block = StreamMetadata::of_shape(&shape, derived, shard_records_of(160_003_584, 128))
        .expect("the block");
    block.admit(&shape).expect("the derived table");
    assert_eq!(block.router.top_k, 8);
    assert_eq!(block.router.normalise_topk, 1);
    assert_eq!(block.unit(), StreamUnitLayout::of(2_048, 512).as_ref());
    let stated = StreamMetadata::of_shape(
        &shape,
        StreamTable::of_hash(&hash, 0, 0, 0, 128),
        shard_records_of(160_003_584, 128),
    )
    .expect("the block");
    stated.admit(&shape).expect("the file's own buffers");
    let mut wrong_seed = block.clone();
    wrong_seed.table.seed = 1;
    assert!(wrong_seed.admit(&shape).is_err());
    let mut wrong_heads = stated.clone();
    wrong_heads.table.sizes.pop();
    assert!(wrong_heads.admit(&shape).is_err());
    assert!(block.admit(&flash_next_shape()).is_err());
    assert!(self::block().admit(&shape).is_err());
    let names = stream_source_names(&shape).expect("names");
    // 40 layers and the drafter: two gated residuals of four sources, four routed sources and nine mixer sources each;
    // the table layer's six; twelve globals
    assert_eq!(names.len(), 41 * (8 + 4 + 9) + 6 + 12);
    let dims = |name: &str| source_dimensions(&shape, name).expect(name).0;
    assert_eq!(
        dims("layers.0.linear_attn.in_proj_qkv.weight"),
        [2_048, 8_192]
    );
    assert_eq!(dims("layers.3.self_attn.q_proj.weight"), [2_048, 8_192]);
    assert_eq!(dims("layers.1.ple.key_proj.weight"), [2_048, 8_192]);
    assert_eq!(dims("layers.39.mlp.gate.weight"), [2_048, 256]);
    assert_eq!(
        dims("layers.3.self_attn.indexer.index_qk_proj.weight"),
        [2_048, 640]
    );
    let mut wide_table = shape;
    if let Some(stream) = wide_table.stream.as_mut() {
        stream.table_width = 160;
    }
    assert!(admit_stream_shape(&wide_table).is_err());
    let mut unshared = shape;
    if let Some(moe) = unshared.moe.as_mut() {
        moe.shared_width = 640;
    }
    assert!(admit_stream_shape(&unshared).is_err());
}

// ---- a member kept as stored: a llama.cpp `qwen4exp` GGUF or an MLX release (profile version 3) ----------------------------------------------

const PROFILE_V3_GOLDEN: &[u8] = include_bytes!("../goldens/qwen4-exp-v3.bin");

/// The profile version 3 a member kept as stored is encoded under.
fn gguf_profile() -> &'static ResidentProfile {
    resident_profiles()
        .expect("profiles")
        .iter()
        .find(|profile| profile.name == "qwen4-exp" && profile.version == 3)
        .expect("qwen4-exp version 3 is registered")
}

/// Qwen4-35B-A3B as the published `Q4_K_M` file states it: the prediction block is the sidecar's, so none here.
fn qwen4_35b_a3b_gguf_shape() -> ModelShape {
    let mut shape = qwen4_35b_a3b_shape();
    if let Some(stream) = shape.stream.as_mut() {
        stream.draft_layers = 0;
    }
    shape
}

/// Where the synthetic file's table lies (its first byte; the tensors follow it).
const GGUF_TABLE_OFFSET: u64 = 8_192;

/// The table tensor of the published file: `IQ4_NL`, 72 bytes a row of 128.
fn gguf_table_tensor() -> StreamTableTensor {
    StreamTableTensor {
        name: STREAM_TABLE_TENSOR.to_owned(),
        encoding: tenta_ngram::RowEncoding::Iq4Nl,
        offset: GGUF_TABLE_OFFSET,
        rows: 160_003_584,
        stride: 72,
        content_sha256: [0x51; 32],
        parameter_offsets: None,
    }
}

/// The table of the MLX release `Qwen4-35B-A3B-oQ4e-mtp` over its virtual stream: affine 4 bits a group of 32 with
/// `BF16` scales and biases, 64 code bytes a row of 128, its scales and biases after its codes.
fn release_table_tensor() -> StreamTableTensor {
    let rows = 160_003_584_u64;
    StreamTableTensor {
        name: STREAM_TABLE_TENSOR.to_owned(),
        encoding: tenta_ngram::RowEncoding::mlx_affine(4, 32, tenta_ngram::AffineParameter::Bf16)
            .expect("an admitted setting"),
        offset: GGUF_TABLE_OFFSET,
        rows,
        stride: 64,
        content_sha256: [0x52; 32],
        parameter_offsets: Some([GGUF_TABLE_OFFSET + 64 * rows, GGUF_TABLE_OFFSET + 72 * rows]),
    }
}

/// The GGUF member's block: the table's buffers the file's own (no derivation recorded), one shard.
fn gguf_block(shape: &ModelShape) -> StreamMetadata {
    let config = tenta_ngram::NgramConfig::qwen4_35b_a3b();
    let hash = tenta_ngram::NgramHash::derive(&config, 248_044).expect("derive");
    StreamMetadata::of_stored(
        shape,
        StreamTable::of_hash(&hash, 0, 0, 0, 1),
        StreamForm::LlamaCpp,
        gguf_table_tensor(),
    )
    .expect("the block")
}

/// The test's own table of a kept encoding's block: `(values, bytes)`, written out here.
fn kept_block(encoding: u32) -> (u64, u64) {
    match encoding {
        0 => (1, 4),
        1 | 2 => (1, 2),
        3 => (256, 144),
        4 => (256, 210),
        9 => (32, 34),
        _ => unreachable!("the test's table"),
    }
}

/// **Qwen4-35B-A3B's `Q4_K_M` tensors** (the published header and `convert.log`, ADR-0068 amendment of 2026-12-08
/// decision 2): routed experts `Q4_K` as three 3-D planes a layer; attention, the GDN projections, the shared expert,
/// the n-gram projections, the embedding and the head `Q8_0`; the gated residual's maps, `ssm_beta_alpha` and the n-gram
/// convolution `BF16`; norms, routers, `ssm_a` and `ssm_dt` `F32`. Each laid after the table, back to back.
fn qwen4_35b_a3b_gguf_spans() -> Vec<StreamSourceSpan> {
    const F32: u32 = 0;
    const BF16: u32 = 1;
    const Q4_K: u32 = 3;
    const Q8_0: u32 = 9;
    let (hidden, width, rank, vocabulary) = (2_048_u64, 8_192_u64, 256_u64, 248_320_u64);
    let (experts, expert) = (256_u64, 512_u64);
    let (channels, inner, value_heads) = ((2 * 16 + 32) * 128_u64, 32 * 128_u64, 32_u64);
    let mut tensors: Vec<(String, Vec<u64>, u32)> = vec![
        ("token_embd.weight".into(), vec![hidden, vocabulary], Q8_0),
        ("output.weight".into(), vec![hidden, vocabulary], Q8_0),
        ("output_hc_norm.weight".into(), vec![width], F32),
        ("output_hc_down.weight".into(), vec![width, rank], BF16),
        ("output_hc_up.weight".into(), vec![rank, width], BF16),
    ];
    for layer in 0..40_u64 {
        let mut push = |suffix: &str, dimensions: Vec<u64>, encoding: u32| {
            tensors.push((format!("blk.{layer}.{suffix}"), dimensions, encoding));
        };
        for part in ["attn", "ffn"] {
            push(&format!("hc_{part}_norm.weight"), vec![width], F32);
            push(&format!("hc_{part}_up.weight"), vec![rank, width], BF16);
            push(
                &format!("hc_{part}_down_inject.weight"),
                vec![width, rank + 4],
                BF16,
            );
        }
        if (layer + 1) % 4 == 0 {
            push("attn_q.weight", vec![hidden, 2 * 16 * 256], Q8_0);
            push("attn_k.weight", vec![hidden, 512], Q8_0);
            push("attn_v.weight", vec![hidden, 512], Q8_0);
            push("attn_output.weight", vec![16 * 256, hidden], Q8_0);
            push("attn_q_norm.weight", vec![256], F32);
            push("attn_k_norm.weight", vec![256], F32);
            push("indexer.q_proj.weight", vec![hidden, 4 * 128], Q8_0);
            push("indexer.k_proj.weight", vec![hidden, 128], Q8_0);
            push("indexer.q_norm.weight", vec![128], F32);
            push("indexer.k_norm.weight", vec![128], F32);
        } else {
            push("attn_qkv_gate.weight", vec![hidden, channels + inner], Q8_0);
            push("ssm_beta_alpha.weight", vec![hidden, 2 * value_heads], BF16);
            push("ssm_conv1d.weight", vec![4, channels], F32);
            push("ssm_dt.bias", vec![value_heads], F32);
            push("ssm_a", vec![value_heads], F32);
            push("ssm_norm.weight", vec![128], F32);
            push("ssm_out.weight", vec![inner, hidden], Q8_0);
        }
        if layer == 1 {
            push("ple_key.weight", vec![hidden, width], Q8_0);
            push("ple_value.weight", vec![hidden, hidden], Q8_0);
            push("ple_norm_key.weight", vec![width], F32);
            push("ple_norm_query.weight", vec![width], F32);
            push("ple_norm_conv.weight", vec![width], F32);
            push("ple_conv1d.weight", vec![4, width], BF16);
        }
        push("ffn_gate_inp.weight", vec![hidden, experts], F32);
        push("ffn_gate_exps.weight", vec![hidden, expert, experts], Q4_K);
        push("ffn_up_exps.weight", vec![hidden, expert, experts], Q4_K);
        push("ffn_down_exps.weight", vec![expert, hidden, experts], Q4_K);
        push("ffn_gate_inp_shexp.weight", vec![hidden], F32);
        push("ffn_gate_shexp.weight", vec![hidden, expert], Q8_0);
        push("ffn_up_shexp.weight", vec![hidden, expert], Q8_0);
        push("ffn_down_shexp.weight", vec![expert, hidden], Q8_0);
    }
    let table = gguf_table_tensor();
    let mut cursor = table.spans()[0].1.div_ceil(32) * 32;
    tensors
        .into_iter()
        .enumerate()
        .map(|(index, (name, dimensions, encoding))| {
            let (values, bytes) = kept_block(encoding);
            let length = dimensions.iter().product::<u64>() / values * bytes;
            let span = StreamSourceSpan {
                name,
                offset: cursor,
                length,
                dimensions,
                encoding,
                content_hash: hash("tentaforge-model-source", (index % 250) as u8 + 1),
            };
            cursor = (cursor + length).div_ceil(32) * 32;
            span
        })
        .collect()
}

fn gguf_metadata(spans: &[StreamSourceSpan]) -> ResidentMetadata {
    let shape = qwen4_35b_a3b_gguf_shape();
    stream_stored_resident_metadata(
        gguf_block(&shape),
        shape,
        hash("model-snapshot", 9),
        &admitted(spans).identity,
        spans,
    )
    .expect("the GGUF member's metadata")
}

fn gguf_context<'a>(
    admitted: &'a AdmittedSourceDescriptor,
    snapshot: &'a ContentHash,
    binding: &'a BindingSchemaExpectation,
) -> ResidentMetadataContext<'a> {
    ResidentMetadataContext {
        profile: gguf_profile(),
        ..encode_context(admitted, snapshot, binding)
    }
}

/// **`qwen4-exp` version 3 is kind 14 with a stored member's kept rows (version 2's six and the MLX affine code words), the independent golden byte for byte**
/// (`pack_profile_bodies.py`), registered beside version 1, whose body is unchanged.
///
/// **Mutation caught.** A row added, dropped or re-laid; version 1's body moved.
#[test]
fn the_stored_profile_is_version_three_of_kind_fourteen() {
    let profile = gguf_profile();
    assert_eq!(profile.body, PROFILE_V3_GOLDEN);
    assert_eq!(profile.body.len(), 353);
    let body = profile.decode_body().expect("profile body");
    assert_eq!(body.profile_kind, ResidentProfileKind::RoutedStream);
    assert_eq!(body.recipes[0].recipe_kind, 14);
    assert_eq!(body.recipes[0].formats, stream_stored_format_recipes());
    let rows: Vec<(u32, u32, u32, u32)> = body.recipes[0]
        .formats
        .iter()
        .map(|row| {
            assert_eq!(
                (
                    row.interleave_rows,
                    row.row_padding_multiple,
                    row.group_shift
                ),
                (1, 1, 0),
                "row-major as stored"
            );
            assert_eq!(row.value_bytes, row.block_bytes);
            (
                row.source_encoding,
                row.destination_encoding,
                row.block_elements,
                row.block_bytes,
            )
        })
        .collect();
    assert_eq!(
        rows,
        [
            (0, 0, 1, 4),
            (1, 1, 1, 2),
            (2, 2, 1, 2),
            (3, 3, 256, 144),
            (4, 4, 256, 210),
            (9, 9, 32, 34),
            (184, 184, 1, 4)
        ]
    );
    assert_eq!(self::profile().version, 1);
    assert_eq!(self::profile().body, PROFILE_GOLDEN);
}

/// **A GGUF member's block** is admitted at its shape, round-trips through its bytes, writes six zero words where a
/// unit's layout stands and its table tensor's record where the shard records stand; its fixed part is a converted
/// block's of the same shape but for those six words, and Flash-Next's fixed part is still the golden.
#[test]
fn a_gguf_block_round_trips_and_leaves_the_converted_bytes_alone() {
    let shape = qwen4_35b_a3b_gguf_shape();
    let block = gguf_block(&shape);
    block.admit(&shape).expect("the GGUF member's block");
    assert!(block.is_stored() && block.unit().is_none() && block.shards().is_empty());
    assert_eq!(block.table_tensor(), Some(&gguf_table_tensor()));
    let bytes = block.to_bytes().expect("bytes");
    let mut reader = crate::Reader {
        bytes: &bytes,
        pos: 0,
    };
    assert_eq!(StreamMetadata::decode(&mut reader).expect("decoded"), block);
    assert_eq!(reader.pos, bytes.len());
    let converted = StreamMetadata::of_shape(&shape, block.table.clone(), Vec::new())
        .expect("a converted block of the shape");
    let (gguf, unit) = (block.fixed_bytes(), converted.fixed_bytes());
    assert_eq!(gguf.len(), unit.len());
    // the router record, then the fourteen stream words, then the unit's six words
    let at = MoeMetadata::encoded_len() + STREAM_WORDS * 8;
    assert_eq!(gguf[..at], unit[..at]);
    assert_eq!(gguf[at..at + 24], [0; 24]);
    assert_ne!(unit[at..at + 24], [0; 24]);
    assert_eq!(gguf[at + 24..], unit[at + 24..]);
    assert_eq!(self::block().fixed_bytes(), BLOCK_GOLDEN);
}

/// **The source's form rides the block** (ADR-0068 amendment of 2026-12-09): a llama.cpp file's and a release's blocks
/// round-trip with their form, differ in that one word alone, and a form word past the two is refused.
///
/// **Mutation caught.** The form dropped from the bytes or decoded as llama.cpp's whatever it says.
#[test]
fn the_stored_form_round_trips_in_the_block() {
    let shape = qwen4_35b_a3b_gguf_shape();
    let llama = gguf_block(&shape);
    assert_eq!(llama.form(), Some(StreamForm::LlamaCpp));
    let checkpoint = StreamMetadata::of_stored(
        &shape,
        llama.table.clone(),
        StreamForm::Checkpoint,
        gguf_table_tensor(),
    )
    .expect("the block");
    assert_eq!(checkpoint.form(), Some(StreamForm::Checkpoint));
    assert_eq!(
        self::block().form(),
        None,
        "a converted block names no form"
    );
    let (left, right) = (
        llama.to_bytes().expect("bytes"),
        checkpoint.to_bytes().expect("bytes"),
    );
    assert_eq!(left.len(), right.len());
    let differ: Vec<usize> = (0..left.len())
        .filter(|at| left[*at] != right[*at])
        .collect();
    assert_eq!(differ.len(), 1, "one form word");
    let mut reader = crate::Reader {
        bytes: &right,
        pos: 0,
    };
    assert_eq!(
        StreamMetadata::decode(&mut reader).expect("decoded"),
        checkpoint
    );
    let mut hostile = right.clone();
    hostile[differ[0]] = 7;
    let mut reader = crate::Reader {
        bytes: &hostile,
        pos: 0,
    };
    assert!(StreamMetadata::decode(&mut reader).is_err());
}

/// **An MLX affine matrix is three sources under the checkpoint's form alone** (ADR-0068 amendment of 2026-12-09,
/// decision 1): `blk.3.attn_q.weight` as 4-bit code words a group of 64 beside its `BF16` scales and biases is admitted
/// in a release, its setting read by the shared list; the same sources in a llama.cpp file, codes without their biases,
/// a scales record of other rows and scales with no codes are refused by name.
///
/// **Mutation caught.** Affine codes admitted under llama.cpp's form; a missing or mis-shaped sidecar admitted; an
/// orphan scales record admitted; the setting read from the wrong widths.
#[test]
fn mlx_affine_sources_are_admitted_whole_in_a_release_alone() {
    use crate::{StreamMixerTensors, StreamTensors};
    let shape = qwen4_35b_a3b_gguf_shape();
    let base = qwen4_35b_a3b_gguf_spans();
    let name = "blk.3.attn_q.weight";
    let at = base.iter().position(|span| span.name == name).expect(name);
    let (hidden, rows) = (2_048_u64, base[at].dimensions[1]);
    let mut affine = base.clone();
    let codes = &mut affine[at];
    codes.encoding = STREAM_MLX_AFFINE;
    codes.dimensions = vec![hidden * 4 / 32, rows];
    codes.length = hidden * 4 / 32 * rows * 4;
    let sidecar = |part: &str, value: u8, offset: u64| StreamSourceSpan {
        name: format!("blk.3.attn_q.{part}"),
        offset,
        length: hidden / 64 * rows * 2,
        dimensions: vec![hidden / 64, rows],
        encoding: STREAM_GGUF_BF16,
        content_hash: hash("tentaforge-model-source", value),
    };
    let end = affine
        .iter()
        .map(|span| span.offset + span.length)
        .max()
        .expect("spans")
        .div_ceil(32)
        * 32;
    affine.push(sidecar("scales", 251, end));
    affine.push(sidecar("biases", 252, end + hidden / 64 * rows * 2));
    affine.sort_by(|left, right| left.name.as_bytes().cmp(right.name.as_bytes()));
    let build = |form: StreamForm, spans: &[StreamSourceSpan]| {
        let block =
            StreamMetadata::of_stored(&shape, gguf_block(&shape).table, form, gguf_table_tensor())
                .expect("block");
        stream_stored_resident_metadata(
            block,
            shape,
            hash("model-snapshot", 9),
            &admitted(spans).identity,
            spans,
        )
    };
    let metadata = build(StreamForm::Checkpoint, &affine).expect("a release's affine matrix");
    let tensors = StreamTensors::of_sources(&shape, StreamForm::Checkpoint, &metadata.sources)
        .expect("the tensors");
    let StreamMixerTensors::Qsa(qsa) = &tensors.layers[3].mixer else {
        panic!("layer 3 attends");
    };
    let setting = qsa
        .q
        .affine(&metadata.sources)
        .expect("whole")
        .expect("affine");
    assert_eq!(
        (setting.bits, setting.group, setting.parameter),
        (4, 64, STREAM_GGUF_BF16)
    );
    qsa.q
        .source(&metadata.sources)
        .expect("the logical dimensions");
    assert!(
        build(StreamForm::LlamaCpp, &affine)
            .expect_err("a llama.cpp file keeps no affine codes")
            .to_string()
            .contains(name)
    );
    let without = |suffix: &str| -> Vec<StreamSourceSpan> {
        affine
            .iter()
            .filter(|span| !span.name.ends_with(suffix))
            .cloned()
            .collect()
    };
    assert!(
        build(StreamForm::Checkpoint, &without(".biases"))
            .expect_err("no biases")
            .to_string()
            .contains(name)
    );
    let mut other_rows = affine.clone();
    let scales = other_rows
        .iter()
        .position(|span| span.name == "blk.3.attn_q.scales")
        .expect("scales");
    other_rows[scales].dimensions[1] -= 1;
    other_rows[scales].length -= hidden / 64 * 2;
    assert!(build(StreamForm::Checkpoint, &other_rows).is_err());
    let mut orphan = base.clone();
    orphan.push(sidecar("scales", 251, end));
    orphan.sort_by(|left, right| left.name.as_bytes().cmp(right.name.as_bytes()));
    assert!(
        build(StreamForm::Checkpoint, &orphan)
            .expect_err("scales of no codes")
            .to_string()
            .contains("blk.3.attn_q.scales")
    );
}

/// **An MLX release's table record** (ADR-0068 amendment of 2026-12-09) is a GGUF record and, after it, its scales'
/// and biases' row zero (sixteen bytes, little-endian): admitted at the shape, round-tripped, its three spans the
/// codes', scales' and biases' (8 bytes a row each of the parameters); without its parameters, or with them beside an
/// `IQ4_NL` table, it is refused.
///
/// **Mutation caught.** The parameters written for every encoding (the GGUF record's bytes grow); their order swapped.
#[test]
fn a_release_table_record_carries_its_scales_and_biases() {
    let shape = qwen4_35b_a3b_gguf_shape();
    let config = tenta_ngram::NgramConfig::qwen4_35b_a3b();
    let hash = tenta_ngram::NgramHash::derive(&config, 248_044).expect("derive");
    let table = StreamTable::of_hash(&hash, 0, 0, 0, 1);
    let block = StreamMetadata::of_stored(
        &shape,
        table.clone(),
        StreamForm::Checkpoint,
        release_table_tensor(),
    )
    .expect("block");
    block.admit(&shape).expect("the release's block");
    let bytes = block.to_bytes().expect("bytes");
    let mut reader = crate::Reader {
        bytes: &bytes,
        pos: 0,
    };
    assert_eq!(StreamMetadata::decode(&mut reader).expect("decoded"), block);
    assert_eq!(reader.pos, bytes.len());
    let gguf = gguf_block(&shape).to_bytes().expect("bytes");
    let rows = 160_003_584_u64;
    let tail: Vec<u8> = [GGUF_TABLE_OFFSET + 64 * rows, GGUF_TABLE_OFFSET + 72 * rows]
        .iter()
        .flat_map(|offset| offset.to_le_bytes())
        .collect();
    assert_eq!(bytes[bytes.len() - 16..], tail);
    // the encoding's name is longer than `iq4_nl` by 16 bytes; the record is the GGUF one's and the tail
    let name = "mlx_affine_q4_g32_bf16".len() - "iq4_nl".len();
    assert_eq!(bytes.len(), gguf.len() + name + 16);
    let record = release_table_tensor();
    assert_eq!(
        record.spans(),
        [
            (GGUF_TABLE_OFFSET, GGUF_TABLE_OFFSET + 64 * rows),
            (GGUF_TABLE_OFFSET + 64 * rows, GGUF_TABLE_OFFSET + 72 * rows),
            (GGUF_TABLE_OFFSET + 72 * rows, GGUF_TABLE_OFFSET + 80 * rows),
        ]
    );
    let mut bare = release_table_tensor();
    bare.parameter_offsets = None;
    let bare = StreamMetadata::of_stored(&shape, table.clone(), StreamForm::Checkpoint, bare)
        .expect("block");
    assert!(bare.admit(&shape).is_err());
    assert!(bare.to_bytes().is_err());
    let mut stray = gguf_table_tensor();
    stray.parameter_offsets = Some([0, 0]);
    let stray =
        StreamMetadata::of_stored(&shape, table, StreamForm::Checkpoint, stray).expect("block");
    assert!(stray.admit(&shape).is_err());
}

/// **The hostile GGUF blocks**: another tensor named, a stride not its encoding's, rows not the stream's, no digest, a
/// table in two parts, a span past the address space, or a converted block's layout beside a GGUF table.
#[test]
fn hostile_gguf_blocks_are_refused() {
    let shape = qwen4_35b_a3b_gguf_shape();
    fn table(block: &mut StreamMetadata) -> &mut StreamTableTensor {
        match &mut block.encoding {
            StreamEncoding::Stored { table, .. } => table,
            StreamEncoding::Converted { .. } => panic!("a GGUF block"),
        }
    }
    let mutations: [fn(&mut StreamTableTensor); 6] = [
        |table| table.name = "token_embd.weight".to_owned(),
        |table| table.encoding = tenta_ngram::RowEncoding::Q8_0,
        |table| table.stride = 64,
        |table| table.rows += 1,
        |table| table.content_sha256 = [0; 32],
        |table| table.offset = u64::MAX - 8,
    ];
    for (index, mutate) in mutations.iter().enumerate() {
        let mut block = gguf_block(&shape);
        mutate(table(&mut block));
        assert!(block.admit(&shape).is_err(), "mutation {index}");
    }
    let mut parts = gguf_block(&shape);
    parts.table.parts = 2;
    assert!(parts.admit(&shape).is_err());
    let mut routed = gguf_block(&shape);
    routed.router.top_k = 10;
    assert!(routed.admit(&shape).is_err());
}

/// **Qwen4-35B-A3B's `Q4_K_M` file becomes kind-14 metadata with every tensor in its file's encoding**: the sources in
/// byte order of their names, each kept as stored on a page of the weights span (the routed experts 17,280 MiB of
/// `Q4_K`), no layer records, the head, the final mixer's norm and the embedding by name; it encodes under version 3,
/// finalizes into a class-5 manifest and decodes back.
#[test]
fn qwen4_35b_a3b_gguf_metadata_round_trips_through_a_manifest() {
    let spans = qwen4_35b_a3b_gguf_spans();
    let metadata = gguf_metadata(&spans);
    assert_eq!(metadata.sources.len(), spans.len());
    assert!(metadata.layers.is_empty());
    let q4_k: u64 = metadata
        .sources
        .iter()
        .filter(|source| source.source_encoding == 3)
        .map(|source| source.source_byte_length)
        .sum();
    assert_eq!(q4_k, 17_280 << 20);
    for source in &metadata.sources {
        assert_eq!(source.destination_encoding, source.source_encoding);
        assert_eq!(source.destination_length, source.source_byte_length);
        assert_eq!(source.destination_offset % 4_096, 0, "{}", source.name);
    }
    let name_at = |index: u32| metadata.sources[index as usize].name.as_str();
    assert_eq!(name_at(metadata.head_source_index), "output.weight");
    assert_eq!(
        name_at(metadata.output_norm_source_index),
        "output_hc_norm.weight"
    );
    assert_eq!(
        name_at(metadata.embedding_source_index),
        "token_embd.weight"
    );
    let admitted = admitted(&spans);
    let snapshot = hash("model-snapshot", 9);
    let binding = stream_binding();
    let bytes = metadata
        .encode(&gguf_context(&admitted, &snapshot, &binding))
        .expect("encoded");
    let manifest = stream_manifest(
        &metadata,
        &bytes,
        gguf_profile(),
        &binding,
        leaves(&metadata),
    )
    .expect("manifest");
    assert_eq!(manifest.schedule_class, 5);
    assert_eq!(manifest.tensors.len(), spans.len());
    let decoded = ResidentMetadata::decode(
        &bytes,
        &ResidentMetadataContext {
            manifest: Some(&manifest),
            ..gguf_context(&admitted, &snapshot, &binding)
        },
    )
    .expect("decoded");
    assert_eq!(decoded, metadata);
    assert_eq!(decoded.shape, qwen4_35b_a3b_gguf_shape());
    // the converted profile does not read a GGUF member's metadata, nor version 3 a converted artifact's
    assert!(
        metadata
            .encode(&encode_context(&admitted, &snapshot, &binding))
            .is_err()
    );
    let converted = flash_next_spans();
    let flash_next = flash_next_metadata(&converted);
    let converted_admitted = self::admitted(&converted);
    assert!(
        flash_next
            .encode(&gguf_context(&converted_admitted, &snapshot, &binding))
            .is_err()
    );
}

/// **A GGUF member's sources are refused by name**: the table's tensor among them, an encoding the profile does not
/// keep (`IQ4_NL` as a source), a payload not its dimensions' bytes, a block past the shape's, a name twice, a source
/// lying over the table, and the head missing.
#[test]
fn gguf_sources_are_refused_by_name() {
    let shape = qwen4_35b_a3b_gguf_shape();
    let spans = qwen4_35b_a3b_gguf_spans();
    let build = |spans: &[StreamSourceSpan]| {
        stream_stored_resident_metadata(
            gguf_block(&shape),
            shape,
            hash("model-snapshot", 9),
            &admitted(spans).identity,
            spans,
        )
    };
    build(&spans).expect("the base file");
    let first = |spans: &mut Vec<StreamSourceSpan>, name: &str| -> usize {
        spans.iter().position(|span| span.name == name).expect(name)
    };
    let mut table = spans.clone();
    table.push(StreamSourceSpan {
        name: STREAM_TABLE_TENSOR.to_owned(),
        offset: GGUF_TABLE_OFFSET,
        length: 160_003_584 * 72,
        dimensions: vec![128, 160_003_584],
        encoding: 20,
        content_hash: hash("tentaforge-model-source", 3),
    });
    assert!(
        build(&table)
            .expect_err("the table is no source")
            .to_string()
            .contains(STREAM_TABLE_TENSOR)
    );
    let mut iq4 = spans.clone();
    let at = first(&mut iq4, "blk.0.ffn_gate_exps.weight");
    iq4[at].encoding = 20;
    assert!(build(&iq4).is_err());
    let mut short = spans.clone();
    let at = first(&mut short, "blk.3.attn_q.weight");
    short[at].length -= 34;
    assert!(
        build(&short)
            .expect_err("short")
            .to_string()
            .contains("blk.3.attn_q.weight")
    );
    let mut past = spans.clone();
    let at = first(&mut past, "blk.0.ssm_a");
    past[at].name = "blk.40.ssm_a".to_owned();
    assert!(build(&past).is_err());
    let mut padded = spans.clone();
    let at = first(&mut padded, "blk.0.ssm_a");
    padded[at].name = "blk.01.ssm_a".to_owned();
    assert!(build(&padded).is_err());
    let mut twice = spans.clone();
    let copy = twice[3].clone();
    twice.push(copy);
    assert!(build(&twice).is_err());
    let mut no_head = spans.clone();
    let at = first(&mut no_head, "output.weight");
    no_head.remove(at);
    assert!(build(&no_head).is_err());
    // a source over the table's rows is refused when the metadata is encoded
    let mut over = spans.clone();
    let at = first(&mut over, "blk.0.ssm_a");
    over[at].offset = GGUF_TABLE_OFFSET + 72;
    let metadata = build(&over).expect("placed");
    let admitted = admitted(&over);
    let snapshot = hash("model-snapshot", 9);
    let binding = stream_binding();
    assert!(
        metadata
            .encode(&gguf_context(&admitted, &snapshot, &binding))
            .is_err()
    );
}

/// **The tensors an engine reads hold to the published file's sources**: every one present in an admitted encoding
/// and of its dimensions, the experts' gate and up as the file splits them; a source in another encoding and a source
/// of other dimensions are refused by name.
#[test]
fn qwen4_35b_a3b_stream_tensors_hold_to_the_published_sources() {
    use crate::{StreamGateUp, StreamMixerTensors, StreamTensors};
    let shape = qwen4_35b_a3b_gguf_shape();
    let mut metadata = gguf_metadata(&qwen4_35b_a3b_gguf_spans());
    let tensors = StreamTensors::of_sources(&shape, StreamForm::LlamaCpp, &metadata.sources)
        .expect("the tensors");
    assert!(matches!(
        tensors.layers[0].routed.gate_up,
        StreamGateUp::Split { .. }
    ));
    assert!(matches!(
        tensors.layers[3].mixer,
        StreamMixerTensors::Qsa(_)
    ));
    assert!(matches!(
        tensors.layers[2].mixer,
        StreamMixerTensors::Gdn(_)
    ));
    let figures = tensors.figures;
    assert_eq!(
        (figures.stream_width(), figures.channels(), figures.inner()),
        (8_192, 8_192, 4_096)
    );
    assert_eq!((figures.table_values(), figures.history_rows()), (2_048, 9));
    tensors.admit(&metadata.sources).expect("admitted");
    // every source but the table's is one the engine reads (nothing of the file is left unread)
    let read: std::collections::BTreeSet<&str> =
        tensors.all().map(|tensor| tensor.name.as_str()).collect();
    for source in &metadata.sources {
        assert!(
            read.contains(source.name.as_str()),
            "{} is read by no engine",
            source.name
        );
    }
    let at = |metadata: &ResidentMetadata, name: &str| {
        metadata
            .sources
            .iter()
            .position(|source| source.name == name)
            .expect("a source")
    };
    let router = at(&metadata, "blk.5.ffn_gate_inp.weight");
    metadata.sources[router].source_encoding = 1;
    let refusal = tensors
        .admit(&metadata.sources)
        .expect_err("a BF16 router")
        .to_string();
    assert!(refusal.contains("blk.5.ffn_gate_inp.weight"), "{refusal}");
    metadata.sources[router].source_encoding = 0;
    let out = at(&metadata, "blk.2.ssm_out.weight");
    metadata.sources[out].source_dimensions = vec![2_048, 4_096];
    let refusal = tensors
        .admit(&metadata.sources)
        .expect_err("a turned plane")
        .to_string();
    assert!(refusal.contains("blk.2.ssm_out.weight"), "{refusal}");
}
