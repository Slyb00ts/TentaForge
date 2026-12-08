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
    ContentHash::new(SchemaId::new(name, 1).expect("schema"), [value; 32])
}

fn profile() -> &'static ResidentProfile {
    resident_profiles()
        .expect("profiles")
        .iter()
        .find(|profile| profile.name == "qwen4-exp")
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
    assert!(ResidentProfileKind::from_code(17).is_err());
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
        block.unit,
        StreamUnitLayout {
            unit_bytes: 2_613_248,
            payload_bytes: 2_611_200,
            tile_rows: 16,
            tile_bytes: 272,
            gate_up_bytes: 1_740_800,
            down_bytes: 870_400,
        }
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
    // A class past 5 is refused by the manifest grammar.
    let mut class_six = manifest;
    class_six.schedule_class = 6;
    let class_six = class_six.with_derived_hashes().expect("rehashed");
    assert!(class_six.encode().is_err());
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
        |block| block.unit.unit_bytes = 2_611_200,
        |block| block.table.seed = 1,
        |block| block.table.multipliers[0] += 2,
        |block| {
            block.shards.pop();
        },
        |block| block.shards.swap(0, 1),
        |block| block.shards[130].stride = 92,
        |block| block.shards[5].region_offset += 4_096,
        |block| block.shards[200].file = "other.gguf".to_owned(),
        |block| block.shards[140].offset -= 90,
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
    hidden.shards[3].file = "../model.safetensors".to_owned();
    assert!(hidden.admit(&flash_next_shape()).is_err());
    let mut zero = block();
    zero.shards[7].region_tree = [0; 32];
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
    assert_eq!(
        block.unit,
        StreamUnitLayout::of(2_048, 512).expect("a unit")
    );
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
